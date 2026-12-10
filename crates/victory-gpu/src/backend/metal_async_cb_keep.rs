//! `VICTORY_METAL_ASYNC_CB_KEEP=off|shadow|1` (W12-229, Stage A of W12-226):
//! with the async compute lanes on (`VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1`), a
//! compute-lane command buffer may stay open in the one open slot
//! (`NativeEncoding::open`) across consecutive compute-lane submissions, as a
//! direct-lane buffer does, instead of being committed at the end of each.
//!
//! - `off` (unset, or any value but `shadow` and `1`): nothing changes. Every
//!   hook is one load of the cached mode. Unset on Series S without
//!   `VICTORY_RT=native` reads as `1` when `VICTORY_METAL_CB_COALESCE_V2=1` is
//!   active (`metal_async_queue::series_default`).
//! - `shadow`: every compute-lane buffer is still committed at the end of its
//!   submission; a model of the open compute buffer counts what `1` would do.
//! - `1`: keeps the compute-lane buffer open. Needs
//!   `VICTORY_METAL_CB_COALESCE_V2=1`: a compute queue's fence signal then
//!   parks on the open buffer's reserved serial and every waiter commits it
//!   (`metal_cb_coalesce`). Without it `1` is `off` (one INFO line).
//!
//! Why it is safe (`metal_async_queue`'s rules, unchanged):
//! - One open slot: the reserved serial (`latest_submission() + 1`) stays
//!   unique, whatever the open buffer's lane.
//! - A direct-lane submission finds the open compute buffer of the other lane
//!   (`must_close`): it is committed before the direct buffer begins, so
//!   that buffer's cross-lane wait (`Joins::begin`), its passed waits
//!   (`depend_on_flight`, `depend_on_latest`) and any RT op (`MetalOp::Rt`
//!   is always on the direct lane) see it committed. The RT settle never
//!   targets past `latest_submission()` (`settle_target`).
//! - A compute-lane submission that owes a cross-lane wait (`Joins::owes`)
//!   closes it too: a wait only goes at a buffer's start.
//! - Texture uploads (among them the first fills of textures made while
//!   recording, `recorded_uploads`) and the other primary-queue side
//!   buffers (regrow and upgrade copies): one committed after the open
//!   compute buffer began must complete before that buffer commits
//!   (`order_commit`, a CPU wait under the native state and the rings). With `1` the open compute
//!   buffer is closed at the start of the submission, before the boundary's
//!   first upload, when it must close anyway, when the residency flush may
//!   upload ([`may_upload`]) or when the frame's title-texture refresh runs
//!   ([`close_at_start`]); the sampled CPU texture refresh and the late
//!   format upgrades commit it before their own uploads. An upload the
//!   boundary's slot writes commit is not foreseen: it closes the buffer at
//!   the lane check, behind that upload (`upload_commit_waits` counts the
//!   commits held for one). The upload then runs before compute work
//!   encoded ahead of it, which its GPU wait (`wait_async_lane`) is there
//!   to prevent.
//! - `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE=1` (E2, with `1`; anything
//!   else is off): the open compute buffer is lent for the boundary's slot
//!   writes (`metal_render::LentOpen`). The first upload they commit
//!   commits it first, before that upload reads the compute lane's boundary
//!   (`close_lent_for_upload`, [`upload_close`]). The upload then waits for
//!   it on the GPU, and its commit holds nothing on the CPU: the commit
//!   order is taken before the test and kept for the commit, so no upload
//!   falls behind in between. When an upload committed after the buffer
//!   began still runs, that commit would wait under the heaps lock. In that case the buffer stays lent and
//!   closes at the lane check as before (`upload_close_skips`). A buffer
//!   nothing closed goes back to the submission. This needs no new order
//!   rule: closing earlier is always allowed (`BaseKeepCFree`).
//! - Shutdown: a keep turns into a commit, as for the direct lane.
//!
//! The shadow's buffer closes where `1`'s would: at the same checks, at a
//! forced or due open-buffer flush (`flush_open_metal`, the submission's
//! reclaim check; its encoder count and age are the model's), at a CPU wait
//! for a serial it would hold (`wait_submission`), and at a CPU waiter on a
//! fence signal it would hold parked (`VICTORY_METAL_CB_COALESCE_V2`).
//!
//! `[vm-async-cb-keep]`, one line per presented frame while the lanes are on
//! and `VICTORY_METAL_FRAME_PROFILE=1` or `VICTORY_METAL_COMMIT_STATS=1`:
//! `compute_packets` (compute-lane submissions), `would_keep` (of them, ended
//! with the buffer kept, or that `1` would keep), the closes of an open
//! compute buffer by reason (`would_close_lane_switch`, `_owes`, `_uploads`,
//! `_waiter`: every other commit of the open buffer, a fence waiter, a wait
//! for the reserved serial, a settle, a present, a held line's head, age),
//! `would_be_cbs` (compute-lane buffers begun by a submission),
//! `upload_commit_waits` (compute-lane commits held on the CPU for an upload),
//! `upload_closes` (lent buffers committed before an upload, among
//! `would_close_uploads`) and `upload_close_skips` (uploads that left a
//! lent buffer open because one still running was already behind it).
//! The formal model: `scripts/formal/async_queue_rt_sync/check.py` (`KeepC`,
//! the `KeepUpload` scenario).

use std::ffi::OsStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::metal_async_queue::Lane;
use super::metal_submit_plan::BufferEnd;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    /// Strictly `1` or `shadow`; anything else is off.
    pub(crate) fn parse(value: Option<&OsStr>) -> Self {
        match value.and_then(OsStr::to_str) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    /// `1` needs `VICTORY_METAL_CB_COALESCE_V2=1`.
    pub(crate) fn effective(self, coalesce_v2: bool) -> Self {
        if self == Self::On && !coalesce_v2 { Self::Off } else { self }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "1",
        }
    }
}

/// Why an open compute-lane buffer was (or would be) committed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Close {
    /// A direct-lane submission (`must_close`: the other lane's buffer).
    LaneSwitch,
    /// The compute lane owes a cross-lane wait (`Joins::owes`).
    Owes,
    /// A texture upload committed after it began, or about to be.
    Uploads,
    /// Any other commit of the open buffer (waiters, settle, present, age).
    Waiter,
}

/// The end of a submission of `lane` with `end` planned by `buffer_end`: a
/// keep turns into a commit at a shutdown request and, unless `mode` is
/// `On`, for a compute-lane buffer.
pub(crate) fn end_for(mode: Mode, lane: Lane, shutdown: bool, end: BufferEnd) -> BufferEnd {
    match end {
        BufferEnd::Keep if shutdown || (lane == Lane::Compute && mode != Mode::On) => BufferEnd::Commit,
        end => end,
    }
}

/// With `On`, whether the open buffer of `open` closes at the start of the
/// submission, before the boundary's first upload: `close`, the async-queue
/// reason it must close anyway, or an upload the boundary may commit.
pub(crate) fn start_close(mode: Mode, open: Lane, close: impl FnOnce() -> Option<Close>, may_upload: impl FnOnce() -> bool) -> Option<Close> {
    if mode != Mode::On || open != Lane::Compute {
        return None;
    }
    close().or_else(|| may_upload().then_some(Close::Uploads))
}

/// `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE`: defaults on (`true`) when unset
/// (and `VICTORY_METAL_ASYNC_CB_KEEP=1`, checked by [`lends_for`] /
/// [`metal::upload_close_on`]); explicit `1` is on, explicit `0` (or any other
/// value) is off.
pub(crate) fn parse_upload_close(value: Option<&OsStr>) -> bool {
    match value {
        None => true,
        Some(v) => v.to_str() == Some("1"),
    }
}

/// Whether the open buffer of `open` is lent for the boundary's slot writes:
/// a compute-lane buffer, with `mode` `On` and the upload close on.
pub(crate) fn lends_for(mode: Mode, upload_close: bool, open: Option<Lane>) -> bool {
    mode == Mode::On && upload_close && open == Some(Lane::Compute)
}

/// A lent buffer, at an upload about to commit: it closes for the upload
/// unless an upload committed after it began still runs, `behind` (then its
/// commit would wait on the CPU, under the heaps lock).
pub(crate) fn upload_close(behind: bool) -> Option<Close> {
    (!behind).then_some(Close::Uploads)
}

/// What the shadow's open compute buffer would close for at a submission of
/// `lane`: the compute lane's join target against the wait it began with
/// (`encoded`), and the newest committed upload against the one it waited for.
pub(crate) fn shadow_close(lane: Lane, target: u64, encoded: u64, uploads: u64, uploads_waited: u64) -> Option<Close> {
    if lane != Lane::Compute {
        Some(Close::LaneSwitch)
    } else if target > encoded {
        Some(Close::Owes)
    } else if uploads > uploads_waited {
        Some(Close::Uploads)
    } else {
        None
    }
}

/// What the shadow's open compute buffer would close for at the start of
/// a submission of `lane`, where `1`'s closes: `due`, the open-buffer flush
/// check (full, old, or a boundary reclaim); then [`shadow_close`]; then an
/// upload the boundary may commit.
pub(crate) fn shadow_start_close(due: bool, lane: Lane, target: u64, encoded: u64, uploads: u64, uploads_waited: u64,
    may_upload: impl FnOnce() -> bool) -> Option<Close> {
    if due {
        return Some(Close::Waiter);
    }
    shadow_close(lane, target, encoded, uploads, uploads_waited)
        .or_else(|| (lane == Lane::Compute && may_upload()).then_some(Close::Uploads))
}

const COUNTS: usize = 10;

/// The per-frame counts and the model of the open compute buffer.
pub(crate) struct Tracker {
    /// A compute-lane buffer is (`On`) or would be (`Shadow`) open.
    open: AtomicBool,
    /// The shadow's buffer: its join and upload waits when it began.
    encoded: AtomicU64,
    uploads_waited: AtomicU64,
    /// The shadow's buffer: encoders so far, when it began (ns since
    /// [`epoch`]) and the serial of its first submission.
    encoders: AtomicU64,
    started: AtomicU64,
    first_serial: AtomicU64,
    /// The shadow's buffer: fence signals `1` would park on it.
    parked: Mutex<Vec<(usize, u64)>>,
    parked_any: AtomicBool,
    counts: [AtomicU64; COUNTS],
}

fn epoch() -> Instant {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn now_ns() -> u64 {
    u64::try_from(epoch().elapsed().as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy)]
enum Count {
    Packets,
    Keep,
    LaneSwitch,
    Owes,
    Uploads,
    Waiter,
    Cbs,
    UploadWaits,
    UploadCloses,
    UploadCloseSkips,
}

impl Tracker {
    pub(crate) const fn new() -> Self {
        Self {
            open: AtomicBool::new(false),
            encoded: AtomicU64::new(0),
            uploads_waited: AtomicU64::new(0),
            encoders: AtomicU64::new(0),
            started: AtomicU64::new(0),
            first_serial: AtomicU64::new(0),
            parked: Mutex::new(Vec::new()),
            parked_any: AtomicBool::new(false),
            counts: [const { AtomicU64::new(0) }; COUNTS],
        }
    }

    fn add(&self, count: Count) {
        self.counts[count as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Relaxed)
    }

    /// The open compute buffer was (would be) committed for `close`.
    pub(crate) fn closed(&self, close: Close) {
        if self.open.swap(false, Ordering::Relaxed) {
            self.unpark();
            self.add(match close {
                Close::LaneSwitch => Count::LaneSwitch,
                Close::Owes => Count::Owes,
                Close::Uploads => Count::Uploads,
                Close::Waiter => Count::Waiter,
            });
        }
    }

    /// A submission of `lane` begins encoding, after any close.
    pub(crate) fn begin(&self, lane: Lane) {
        if lane != Lane::Compute { return; }
        self.add(Count::Packets);
        if !self.is_open() {
            self.add(Count::Cbs);
        }
    }

    /// A submission of `lane` ended: `keep`, its buffer stays (would stay)
    /// open; `encoded` and `uploads_waited`, the waits its buffer began with
    /// (kept from the buffer's first submission); `encoders`, what it
    /// encoded; `serial`, the serial it commits (or reserves).
    pub(crate) fn end(&self, lane: Lane, keep: bool, encoded: u64, uploads_waited: u64, encoders: u64, serial: u64) {
        if lane != Lane::Compute { return; }
        if keep {
            self.add(Count::Keep);
            if self.open.swap(true, Ordering::Relaxed) {
                self.encoders.fetch_add(encoders, Ordering::Relaxed);
            } else {
                self.encoded.store(encoded, Ordering::Relaxed);
                self.uploads_waited.store(uploads_waited, Ordering::Relaxed);
                self.encoders.store(encoders, Ordering::Relaxed);
                self.started.store(now_ns(), Ordering::Relaxed);
                self.first_serial.store(serial, Ordering::Relaxed);
            }
        } else if self.open.swap(false, Ordering::Relaxed) {
            self.unpark();
        }
    }

    /// The open buffer's encoder count and age.
    pub(crate) fn held(&self) -> Option<(usize, Duration)> {
        self.is_open().then(|| (
            usize::try_from(self.encoders.load(Ordering::Relaxed)).unwrap_or(usize::MAX),
            Duration::from_nanos(now_ns().saturating_sub(self.started.load(Ordering::Relaxed))),
        ))
    }

    /// Whether a CPU wait for `serial` waits for the open buffer.
    pub(crate) fn holds_serial(&self, serial: u64) -> bool {
        self.is_open() && serial >= self.first_serial.load(Ordering::Relaxed)
    }

    /// A fence signal after `serial`: parked on the open buffer when it
    /// holds `serial`.
    pub(crate) fn park(&self, serial: u64, fence: usize, value: u64) -> bool {
        if !self.holds_serial(serial) { return false; }
        self.parked.lock().unwrap_or_else(|e| e.into_inner()).push((fence, value));
        self.parked_any.store(true, Ordering::Release);
        true
    }

    pub(crate) fn parked_any(&self) -> bool {
        self.parked_any.load(Ordering::Acquire)
    }

    /// Whether a parked signal moves `fence` past `above`.
    pub(crate) fn parked_waits_on(&self, fence: usize, above: u64) -> bool {
        self.parked_any() && self.parked.lock().unwrap_or_else(|e| e.into_inner())
            .iter().any(|&(parked, value)| parked == fence && value > above)
    }

    fn unpark(&self) {
        if self.parked_any.swap(false, Ordering::AcqRel) {
            self.parked.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// The shadow buffer's waits (`encoded`, `uploads_waited`).
    pub(crate) fn began_with(&self) -> (u64, u64) {
        (self.encoded.load(Ordering::Relaxed), self.uploads_waited.load(Ordering::Relaxed))
    }

    pub(crate) fn upload_commit_wait(&self) {
        self.add(Count::UploadWaits);
    }

    /// A lent buffer at an upload: committed first (`closed`), or left open.
    pub(crate) fn upload_close(&self, closed: bool) {
        self.add(if closed { Count::UploadCloses } else { Count::UploadCloseSkips });
    }

    /// The frame's line, counts reset.
    pub(crate) fn take_line(&self, frame: u64, mode: Mode) -> String {
        let [packets, keep, lane, owes, uploads, waiter, cbs, upload_waits, upload_closes, upload_close_skips] =
            std::array::from_fn::<u64, COUNTS, _>(|i| self.counts[i].swap(0, Ordering::Relaxed));
        format!(
            "[vm-async-cb-keep] frame={frame} mode={} lane=compute compute_packets={packets} would_keep={keep} \
             would_close_lane_switch={lane} would_close_owes={owes} would_close_uploads={uploads} \
             would_close_waiter={waiter} would_be_cbs={cbs} upload_commit_waits={upload_waits} \
             upload_closes={upload_closes} upload_close_skips={upload_close_skips} open={}",
            mode.name(),
            u8::from(self.is_open()),
        )
    }
}

#[cfg(windows)]
pub(crate) use metal::*;

#[cfg(windows)]
mod metal {
    use super::{Close, Mode, Tracker};
    use super::super::metal_async_queue::{self as async_queue, Lane};
    use super::super::metal_render::MetalOp;
    use super::super::metal_submit_plan::BufferEnd;
    use std::cell::Cell;
    use std::sync::OnceLock;

    static TRACKER: Tracker = Tracker::new();

    thread_local! {
        /// The reason the next commit of an open compute buffer on this
        /// thread closes it (the submission's lane check); else a waiter.
        static REASON: Cell<Option<Close>> = const { Cell::new(None) };
    }

    /// The switch, read once; `1` without `VICTORY_METAL_CB_COALESCE_V2=1` is off.
    pub(crate) fn mode() -> Mode {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| {
            let raw = std::env::var_os("VICTORY_METAL_ASYNC_CB_KEEP");
            let bubble_cut = super::super::metal_cb_overlap::bubble_cut_active();
            let coalesce = super::super::metal_cb_coalesce::mode() == super::super::metal_cb_coalesce::Mode::On;
            // The Series S default goes with an active `VICTORY_METAL_CB_COALESCE_V2=1` only.
            let series = coalesce
                && super::super::metal_async_queue::series_default(
                    raw.as_deref(),
                    crate::console::current(),
                    crate::rt::mode(),
                );
            let asked = if raw.is_none() && bubble_cut || series {
                Mode::On
            } else {
                Mode::parse(raw.as_deref())
            };
            let mode = asked.effective(coalesce);
            if asked != mode {
                tracing::info!("VICTORY_METAL_ASYNC_CB_KEEP=1 ignored: it needs VICTORY_METAL_CB_COALESCE_V2=1; compute-lane buffers commit per submission");
            } else if mode != Mode::Off {
                tracing::info!(mode = mode.name(), auto_bubble_cut = raw.is_none() && bubble_cut, series_default = series, "VICTORY_METAL_ASYNC_CB_KEEP");
            }
            mode
        })
    }

    /// Counted only with the lanes on and the switch not off.
    fn tracking() -> bool {
        async_queue::active() && mode() != Mode::Off
    }

    /// [`super::end_for`] for this submission, in the switch's mode.
    pub(crate) fn end_now(lane: Lane, shutdown: bool, end: BufferEnd) -> BufferEnd {
        super::end_for(mode(), lane, shutdown, end)
    }

    /// Whether `ops` may commit a texture upload in their residency flush
    /// (`prepare_texture_writes`): a texture copy, a buffer-to-texture copy or
    /// a resolve.
    pub(crate) fn may_upload(ops: &[&MetalOp]) -> bool {
        ops.iter().any(|op| matches!(op,
            MetalOp::CopyTexture { .. } | MetalOp::CopyTextureToBuffer { .. } | MetalOp::CopyBufferToTexture { .. } | MetalOp::Resolve { .. }))
    }

    /// At the start of a submission, before the boundary's first upload.
    /// With `1`: whether the open buffer of `open` closes now (the reason
    /// set for its commit): it must close, or `may_upload` foresees an
    /// upload (counted in `async_q_lane_commits`). With `shadow`: the
    /// model's buffer closes here as `1`'s would, `reclaim` standing for the
    /// boundary reclaim the real open buffer is checked for just before.
    pub(crate) fn close_at_start(open: Option<Lane>, may_upload: impl FnOnce() -> bool, reclaim: impl FnOnce() -> bool) -> bool {
        match mode() {
            Mode::Off => false,
            Mode::On => {
                let Some(open) = open.filter(|_| async_queue::active()) else { return false };
                // `close_reason` counts its own closes; only a foreseen upload is counted here.
                let mut counted = false;
                let close = super::start_close(Mode::On, open, || {
                    let close = async_queue::close_reason(open);
                    counted = close.is_some();
                    close
                }, may_upload);
                if close.is_some() && !counted {
                    async_queue::count_lane_commit();
                }
                if close.is_some() {
                    REASON.set(close);
                }
                close.is_some()
            }
            Mode::Shadow => {
                if !async_queue::active() { return false; }
                let Some((encoders, age)) = TRACKER.held() else { return false };
                let due = crate::queue::should_flush_open(false, encoders, age) || reclaim();
                let (encoded, uploads_waited) = TRACKER.began_with();
                let (target, uploads) = async_queue::keep_probe();
                if let Some(close) = super::shadow_start_close(due, async_queue::current(), target, encoded, uploads, uploads_waited, may_upload) {
                    TRACKER.closed(close);
                }
                false
            }
        }
    }

    /// `async_queue::close_reason` for the open buffer of `open`, the reason
    /// set for its commit when it is a compute-lane buffer.
    pub(crate) fn must_close(open: Lane) -> bool {
        let close = async_queue::close_reason(open);
        if open == Lane::Compute && close.is_some() && mode() == Mode::On {
            REASON.set(close);
        }
        close.is_some()
    }

    /// `shadow`, at the lane check of a submission of `lane`: whether the
    /// modelled open compute buffer would close now.
    pub(crate) fn shadow_check(lane: Lane) {
        if mode() != Mode::Shadow || !async_queue::active() || !TRACKER.is_open() { return; }
        let (encoded, uploads_waited) = TRACKER.began_with();
        let (target, uploads) = async_queue::keep_probe();
        if let Some(close) = super::shadow_close(lane, target, encoded, uploads, uploads_waited) {
            TRACKER.closed(close);
        }
    }

    /// An open buffer of `open` (`None`: none) is committed now.
    pub(crate) fn committing(open: Option<Lane>) {
        if !tracking() { return; }
        let reason = REASON.take().unwrap_or(Close::Waiter);
        match mode() {
            Mode::On if open == Some(Lane::Compute) => TRACKER.closed(reason),
            Mode::Shadow => TRACKER.closed(reason),
            _ => {}
        }
    }

    /// A submission of `lane` begins encoding.
    pub(crate) fn begin(lane: Lane) {
        if tracking() {
            TRACKER.begin(lane);
        }
    }

    /// A submission of `lane` ended: `planned`, before [`end_now`]; `end`,
    /// after; `encoders`, what its buffer holds.
    pub(crate) fn end(lane: Lane, planned: BufferEnd, end: BufferEnd, encoders: usize) {
        if !tracking() { return; }
        let keep = match mode() {
            Mode::On => matches!(end, BufferEnd::Keep),
            // What `1` would do: only the lane's own cancel is lifted.
            _ => matches!(end_for_on(lane, planned), BufferEnd::Keep),
        };
        let (encoded, uploads_waited) = async_queue::keep_began();
        // The serial this buffer commits with or reserves.
        let serial = super::super::metal_render::latest_submission() + 1;
        TRACKER.end(lane, keep, encoded, uploads_waited, encoders as u64, serial);
    }

    /// `shadow`, at an open-buffer flush check with no real buffer due
    /// (`flush_open_metal`): the model's buffer closes when `1`'s would.
    pub(crate) fn shadow_flush(force: bool) {
        if mode() != Mode::Shadow || !async_queue::active() { return; }
        if TRACKER.held().is_some_and(|(encoders, age)| crate::queue::should_flush_open(force, encoders, age)) {
            TRACKER.closed(Close::Waiter);
        }
    }

    /// `shadow`, at a CPU wait for `serial` not yet complete
    /// (`wait_submission`): a wait `1` would make on its reserved serial
    /// commits the model's buffer (`commit_reserved_serial`).
    pub(crate) fn shadow_wait(serial: u64) {
        if mode() == Mode::Shadow && TRACKER.holds_serial(serial) {
            TRACKER.closed(Close::Waiter);
        }
    }

    /// `shadow`, a queue's fence signal behind `serial`, attached to its
    /// flight: `1` would park it on the model's buffer when that holds
    /// `serial`, and commit it at once for a CPU wait already registered.
    /// The caller holds a reference to `fence` (`MetalSignal::send_then_awaited`).
    pub(crate) fn shadow_signal(serial: u64, fence: usize, value: u64) {
        if mode() != Mode::Shadow || !async_queue::active() { return; }
        if TRACKER.park(serial, fence, value) && crate::fence::awaited(fence as crate::object::This, value) {
            TRACKER.closed(Close::Waiter);
        }
    }

    /// `shadow`: a signal is parked on the model's buffer.
    pub(crate) fn shadow_parked() -> bool {
        TRACKER.parked_any()
    }

    /// `shadow`: a CPU waiter on `fence` past `above` (a poll or a
    /// registered wait) commits the model's buffer when a signal parked on
    /// it moves the fence there (`try_flush_open_for_waiter`).
    pub(crate) fn shadow_waiter(fence: usize, above: u64) {
        if TRACKER.parked_waits_on(fence, above) {
            TRACKER.closed(Close::Waiter);
        }
    }

    fn end_for_on(lane: Lane, planned: BufferEnd) -> BufferEnd {
        super::end_for(Mode::On, lane, super::super::metal_shutdown::requested(), planned)
    }

    /// `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE`, read once (defaults on when
    /// unset and `mode() == Mode::On`; explicit `0` keeps it off).
    fn upload_close_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let env = victory_flags::flag_var_os!("VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE");
            let on = mode() == Mode::On && super::parse_upload_close(env.as_deref());
            if on {
                tracing::info!(
                    keep = mode().name(),
                    default = env.is_none(),
                    "VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE=1"
                );
            }
            on
        })
    }

    /// Whether the open buffer of `open` is lent for the boundary's slot
    /// writes ([`super::lends_for`], with the lanes on).
    pub(crate) fn lends(open: Option<Lane>) -> bool {
        open == Some(Lane::Compute) && super::lends_for(mode(), upload_close_on(), open) && async_queue::active()
    }

    /// A lent buffer, at an upload about to commit on this thread: whether
    /// it commits first ([`super::upload_close`]; the reason set for its
    /// commit, counted in `async_q_lane_commits`). When it does, this thread
    /// holds the commit order for that commit
    /// (`async_queue::hold_order_for_upload_close`).
    pub(crate) fn close_for_upload() -> bool {
        let close = super::upload_close(!async_queue::hold_order_for_upload_close());
        if let Some(close) = close {
            async_queue::count_lane_commit();
            REASON.set(Some(close));
        }
        if tracking() {
            TRACKER.upload_close(close.is_some());
        }
        close.is_some()
    }

    /// `order_commit` held a compute-lane commit for an upload.
    pub(crate) fn upload_commit_wait() {
        if tracking() {
            TRACKER.upload_commit_wait();
        }
    }

    /// At a present, with the lanes on.
    pub(crate) fn frame_done(frame: u64) {
        let mode = mode();
        if mode == Mode::Off { return; }
        let line = TRACKER.take_line(frame, mode);
        if super::super::metal_frame_profile::enabled() || victory_metal::commit_stats_on() {
            tracing::info!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_one_and_shadow_only() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("1"))), Mode::On);
        assert_eq!(Mode::parse(Some(OsStr::new("shadow"))), Mode::Shadow);
        for off in ["", "0", "off", "on", "true", " 1", "1 ", "Shadow", "2"] {
            assert_eq!(Mode::parse(Some(OsStr::new(off))), Mode::Off, "{off:?}");
        }
    }

    #[test]
    fn one_needs_cb_coalesce_v2() {
        assert_eq!(Mode::On.effective(true), Mode::On);
        assert_eq!(Mode::On.effective(false), Mode::Off);
        assert_eq!(Mode::Shadow.effective(false), Mode::Shadow);
        assert_eq!(Mode::Off.effective(true), Mode::Off);
    }

    /// `off` and `shadow` end a submission exactly as before W12-229: a
    /// compute-lane keep and any keep at shutdown commit.
    #[test]
    fn off_and_shadow_keep_the_old_end() {
        let old = |lane: Lane, shutdown: bool, end: BufferEnd| match end {
            BufferEnd::Keep if shutdown || lane == Lane::Compute => BufferEnd::Commit,
            end => end,
        };
        for mode in [Mode::Off, Mode::Shadow] {
            for lane in [Lane::Direct, Lane::Compute] {
                for shutdown in [false, true] {
                    for end in [BufferEnd::Keep, BufferEnd::Commit, BufferEnd::Discard] {
                        assert_eq!(end_for(mode, lane, shutdown, end), old(lane, shutdown, end), "{mode:?} {lane:?} {shutdown} {end:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn one_keeps_a_compute_buffer_but_never_at_shutdown() {
        assert_eq!(end_for(Mode::On, Lane::Compute, false, BufferEnd::Keep), BufferEnd::Keep);
        assert_eq!(end_for(Mode::On, Lane::Compute, true, BufferEnd::Keep), BufferEnd::Commit);
        assert_eq!(end_for(Mode::On, Lane::Direct, false, BufferEnd::Keep), BufferEnd::Keep);
        assert_eq!(end_for(Mode::On, Lane::Compute, false, BufferEnd::Commit), BufferEnd::Commit);
        assert_eq!(end_for(Mode::On, Lane::Compute, false, BufferEnd::Discard), BufferEnd::Discard);
    }

    #[test]
    fn start_close_only_closes_an_open_compute_buffer_with_one() {
        let never = || -> Option<Close> { panic!("asked the lanes off the compute lane") };
        assert_eq!(start_close(Mode::Off, Lane::Compute, never, || true), None);
        assert_eq!(start_close(Mode::Shadow, Lane::Compute, never, || true), None);
        assert_eq!(start_close(Mode::On, Lane::Direct, never, || true), None);
        // A lane switch or an owed wait comes first; an upload only otherwise.
        assert_eq!(start_close(Mode::On, Lane::Compute, || Some(Close::LaneSwitch), || true), Some(Close::LaneSwitch));
        assert_eq!(start_close(Mode::On, Lane::Compute, || Some(Close::Owes), || false), Some(Close::Owes));
        assert_eq!(start_close(Mode::On, Lane::Compute, || None, || true), Some(Close::Uploads));
        assert_eq!(start_close(Mode::On, Lane::Compute, || None, || false), None);
        // An owed wait never asks whether the boundary uploads.
        assert_eq!(start_close(Mode::On, Lane::Compute, || Some(Close::Owes), || panic!("asked for uploads")), Some(Close::Owes));
    }

    /// The shadow closes at a submission's start where `1` does: a due
    /// flush first (as the reclaim check precedes the start close), then
    /// the lane check's reasons, then a foreseen upload (compute lane only).
    #[test]
    fn shadow_start_close_mirrors_the_start_close() {
        let never = || -> bool { panic!("asked for uploads") };
        assert_eq!(shadow_start_close(true, Lane::Direct, 9, 0, 9, 0, never), Some(Close::Waiter));
        assert_eq!(shadow_start_close(false, Lane::Direct, 0, 0, 0, 0, never), Some(Close::LaneSwitch));
        assert_eq!(shadow_start_close(false, Lane::Compute, 3, 2, 0, 0, never), Some(Close::Owes));
        assert_eq!(shadow_start_close(false, Lane::Compute, 2, 2, 5, 4, never), Some(Close::Uploads));
        assert_eq!(shadow_start_close(false, Lane::Compute, 2, 2, 4, 4, || true), Some(Close::Uploads));
        assert_eq!(shadow_start_close(false, Lane::Compute, 2, 2, 4, 4, || false), None);
    }

    #[test]
    fn shadow_close_reasons_in_must_close_order() {
        assert_eq!(shadow_close(Lane::Direct, 9, 0, 9, 0), Some(Close::LaneSwitch));
        assert_eq!(shadow_close(Lane::Compute, 3, 2, 9, 0), Some(Close::Owes));
        assert_eq!(shadow_close(Lane::Compute, 2, 2, 5, 4), Some(Close::Uploads));
        assert_eq!(shadow_close(Lane::Compute, 2, 2, 4, 4), None);
    }

    fn counts(tracker: &Tracker) -> String {
        tracker.take_line(1, Mode::On)
    }

    /// Consecutive compute packets: one buffer for all of them; a direct
    /// packet then closes it for the lane switch.
    #[test]
    fn consecutive_compute_packets_count_one_buffer() {
        let t = Tracker::new();
        for _ in 0..4 {
            t.begin(Lane::Compute);
            t.end(Lane::Compute, true, 1, 0, 1, 1);
        }
        assert!(t.is_open());
        t.closed(Close::LaneSwitch);
        t.begin(Lane::Direct);
        t.end(Lane::Direct, true, 0, 0, 1, 1);
        assert!(!t.is_open());
        assert_eq!(counts(&t), "[vm-async-cb-keep] frame=1 mode=1 lane=compute compute_packets=4 would_keep=4 \
            would_close_lane_switch=1 would_close_owes=0 would_close_uploads=0 would_close_waiter=0 would_be_cbs=1 \
            upload_commit_waits=0 upload_closes=0 upload_close_skips=0 open=0");
    }

    /// Each close reason counts once per open buffer; a close with nothing
    /// open counts nothing; a commit ends the model's buffer.
    #[test]
    fn closes_count_once_per_open_buffer() {
        let t = Tracker::new();
        t.begin(Lane::Compute);
        t.end(Lane::Compute, true, 0, 0, 1, 1);
        t.closed(Close::Waiter);
        t.closed(Close::Waiter);
        t.begin(Lane::Compute);
        t.end(Lane::Compute, true, 0, 0, 1, 1);
        t.closed(Close::Owes);
        t.begin(Lane::Compute);
        t.end(Lane::Compute, true, 0, 0, 1, 1);
        t.closed(Close::Uploads);
        t.begin(Lane::Compute);
        t.end(Lane::Compute, false, 0, 0, 1, 1);
        t.upload_commit_wait();
        assert_eq!(counts(&t), "[vm-async-cb-keep] frame=1 mode=1 lane=compute compute_packets=4 would_keep=3 \
            would_close_lane_switch=0 would_close_owes=1 would_close_uploads=1 would_close_waiter=1 would_be_cbs=4 \
            upload_commit_waits=1 upload_closes=0 upload_close_skips=0 open=0");
        // Reset by the line.
        assert!(counts(&t).contains("compute_packets=0 "));
    }

    /// The shadow buffer adds up its packets' encoders from its first
    /// submission's serial, which any later CPU wait would commit.
    #[test]
    fn shadow_buffer_counts_encoders_and_holds_serials_from_its_first() {
        let t = Tracker::new();
        assert_eq!(t.held(), None);
        assert!(!t.holds_serial(u64::MAX));
        t.end(Lane::Compute, true, 0, 0, 3, 10);
        t.end(Lane::Compute, true, 0, 0, 4, 11);
        assert_eq!(t.held().map(|(encoders, _)| encoders), Some(7));
        assert!(!t.holds_serial(9));
        assert!(t.holds_serial(10) && t.holds_serial(11));
        t.closed(Close::Waiter);
        assert_eq!(t.held(), None);
        assert!(!t.holds_serial(11));
        // A new buffer starts its own count and serial.
        t.end(Lane::Compute, true, 0, 0, 2, 12);
        assert_eq!(t.held().map(|(encoders, _)| encoders), Some(2));
        assert!(!t.holds_serial(11));
    }

    /// A fence signal behind a serial the shadow buffer holds parks on it;
    /// a waiter past the signal's predecessor closes it as a waiter, and
    /// the close drops every parked signal.
    #[test]
    fn shadow_parked_signal_closes_for_its_waiter() {
        let t = Tracker::new();
        assert!(!t.park(5, 0xf, 1), "nothing open: attached to the flight");
        t.end(Lane::Compute, true, 0, 0, 1, 5);
        assert!(!t.park(4, 0xf, 1), "an older serial: already committed");
        assert!(t.park(5, 0xf, 2));
        assert!(t.parked_any());
        assert!(!t.parked_waits_on(0xe, 1), "another fence");
        assert!(!t.parked_waits_on(0xf, 2), "already past the signal");
        assert!(t.parked_waits_on(0xf, 1));
        t.closed(Close::Waiter);
        assert!(!t.parked_any());
        assert!(!t.parked_waits_on(0xf, 1));
        assert!(counts(&t).contains("would_close_waiter=1 "));
        // A commit of the buffer (keep off) drops them too.
        t.end(Lane::Compute, true, 0, 0, 1, 6);
        assert!(t.park(6, 0xf, 3));
        t.end(Lane::Compute, false, 0, 0, 1, 7);
        assert!(!t.parked_any());
    }

    /// The shadow buffer keeps the waits of the submission that began it.
    #[test]
    fn shadow_buffer_keeps_its_first_waits() {
        let t = Tracker::new();
        t.end(Lane::Compute, true, 3, 7, 1, 1);
        t.end(Lane::Compute, true, 5, 9, 1, 1);
        assert_eq!(t.began_with(), (3, 7));
        assert_eq!(shadow_close(Lane::Compute, 5, t.began_with().0, 7, t.began_with().1), Some(Close::Owes));
        t.end(Lane::Compute, false, 0, 0, 1, 1);
        t.end(Lane::Compute, true, 5, 9, 1, 1);
        assert_eq!(t.began_with(), (5, 9));
    }

    #[test]
    fn upload_close_defaults_on_when_unset_and_respects_explicit_off() {
        assert!(parse_upload_close(None), "unset defaults on when ASYNC_CB_KEEP=1");
        assert!(parse_upload_close(Some(OsStr::new("1"))));
        for off in ["", "0", "off", "on", "shadow", " 1", "2"] {
            assert!(!parse_upload_close(Some(OsStr::new(off))), "{off:?}");
        }
        // Only active alongside `Mode::On`; unset still does nothing when `ASYNC_CB_KEEP` is off/shadow.
        assert!(lends_for(Mode::On, parse_upload_close(None), Some(Lane::Compute)));
        assert!(!lends_for(Mode::On, parse_upload_close(Some(OsStr::new("0"))), Some(Lane::Compute)));
        assert!(!lends_for(Mode::Off, parse_upload_close(None), Some(Lane::Compute)));
        assert!(!lends_for(Mode::Shadow, parse_upload_close(None), Some(Lane::Compute)));
    }

    /// Only an open compute-lane buffer under `1` with the upload close on
    /// is lent: the shadow models no lent buffer, and a direct-lane buffer
    /// never waits for an upload at its commit.
    #[test]
    fn lends_only_an_open_compute_buffer_under_one() {
        assert!(lends_for(Mode::On, true, Some(Lane::Compute)));
        assert!(!lends_for(Mode::On, false, Some(Lane::Compute)));
        assert!(!lends_for(Mode::On, true, Some(Lane::Direct)));
        assert!(!lends_for(Mode::On, true, None));
        assert!(!lends_for(Mode::Shadow, true, Some(Lane::Compute)));
        assert!(!lends_for(Mode::Off, true, Some(Lane::Compute)));
    }

    /// A lent buffer closes for the upload unless one is already behind it:
    /// that commit would wait for it on the CPU under the heaps lock.
    #[test]
    fn a_lent_buffer_closes_for_an_upload_unless_one_is_behind() {
        assert_eq!(upload_close(false), Some(Close::Uploads));
        assert_eq!(upload_close(true), None);
    }

    /// An upload close counts among the closes for uploads (the commit's
    /// reason) and on its own; a skip only on its own.
    #[test]
    fn upload_closes_and_skips_count_on_the_line() {
        let t = Tracker::new();
        t.begin(Lane::Compute);
        t.end(Lane::Compute, true, 0, 0, 1, 1);
        t.upload_close(false);
        t.upload_close(true);
        t.closed(Close::Uploads);
        let line = counts(&t);
        assert!(line.contains(" would_close_uploads=1 "), "{line}");
        assert!(line.contains(" upload_commit_waits=0 upload_closes=1 upload_close_skips=1 open=0"), "{line}");
    }
}
