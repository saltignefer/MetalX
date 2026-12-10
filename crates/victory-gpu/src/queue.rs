//! Guest command queues, memory waits, and GPU fence signals.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(windows)]
use crate::backend::metal_frame_profile::{self as frame_profile, Counter as FrameCounter, Stage as FrameStage};
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: std::sync::Mutex<std::collections::VecDeque<Held>>,
    /// The most recent Metal submission of this guest queue.
    #[cfg(windows)]
    metal_submission: AtomicU64,
    /// Submit mailbox items of this queue not yet processed
    /// (`crate::held_sync`; counted only with its switch on).
    #[cfg(windows)]
    queued: AtomicU64,
    /// The submit thread runs a packet taken from this queue's line
    /// (`crate::held_sync`; set only with its switch on, under `held`).
    #[cfg(windows)]
    encoding: AtomicBool,
    /// Frame profile only: the serial a forced commit at this line's head
    /// committed when its memory wait then blocked unrecorded (0: none), so
    /// the pass that clears the block can tell whether that flight had
    /// completed ([`ForcedLine`]).
    #[cfg(windows)]
    forced_block: AtomicU64,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(crate::fence::FenceRef, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// Metal commands between two memory waits or bottom-of-pipe writes,
    /// and their list's prepared ordinary slots (`VICTORY_METAL_PREPARE_ORDINARY`).
    Metal(CommandBatch<crate::backend::metal_render::MetalOp>, Option<crate::backend::metal_refresh_ahead::Prepared>),
    /// `host`: a value write into CPU-only title memory left to the
    /// completion worker, and its frame (`deferred::HostLanding`).
    MetalWrite { address: u64, what: Written, bytes: usize, host: Option<u64> },
    MetalCopy { dst: usize, src: usize, len: usize },
    MetalSignal { signal: crate::fence::MetalSignal, fence: usize, value: u64 },
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
    /// Where `frame` was presented. The presenting queue shows `planes`
    /// here, after what it held before the present.
    Presented { frame: u64, planes: Vec<PlaneRef> },
}

#[cfg(windows)]
impl Held {
    fn name(&self) -> &'static str {
        match self {
            Held::Wait(..) => "fence wait",
            Held::Value(_) => "memory wait",
            Held::Run(..) => "lists",
            Held::Metal(..) => "commands",
            Held::MetalWrite { .. } => "write after the GPU",
            Held::MetalCopy { .. } => "copy after the GPU",
            Held::MetalSignal { .. } | Held::Signal(..) => "signal",
            Held::Presented { .. } => "present",
        }
    }
}

/// A presented plane's resource, kept until its present is shown.
#[cfg(windows)]
struct PlaneRef(usize, usize);

#[cfg(windows)]
impl PlaneRef {
    fn new((index, resource): (usize, This)) -> Self {
        object::slot::<extern "system" fn(This) -> u32>(resource, 0x08)(resource);
        Self(index, resource as usize)
    }
}

#[cfg(windows)]
impl Drop for PlaneRef {
    fn drop(&mut self) {
        let resource = self.1 as This;
        object::slot::<extern "system" fn(This) -> u32>(resource, 0x10)(resource);
    }
}

/// What a drain runs besides the work that is free to run.
#[cfg(any(windows, test))]
#[derive(Clone, Copy)]
enum Force {
    None,
    /// What a queue held when a present was called.
    Presented,
    All,
}

#[cfg(windows)]
impl Force {
    fn applies(self, held: &std::collections::VecDeque<Held>) -> bool {
        match self {
            Force::None => false,
            Force::Presented => held.iter().any(|h| matches!(h, Held::Presented { .. })),
            Force::All => true,
        }
    }
}

/// The presented frames whose work is still held or on the GPU.
#[cfg(windows)]
static PACER: std::sync::Mutex<crate::backend::metal_present_pace::Pacer> =
    std::sync::Mutex::new(crate::backend::metal_present_pace::Pacer::new());

/// How many presented frames the GPU may still owe at a present
/// (`VICTORY_METAL_MAX_IN_FLIGHT`); 0 drains each frame at its own present.
#[cfg(windows)]
fn in_flight_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let set = std::env::var("VICTORY_METAL_MAX_IN_FLIGHT").ok();
        // As `metal_fx` reads it: frame generation takes two drawables a frame.
        let framegen = std::env::var_os("VICTORY_METALFX_FG").is_some_and(|value| value == "1");
        let limit = crate::backend::metal_present_pace::in_flight(set.as_deref(), framegen);
        tracing::info!(limit, ?set, framegen, "Metal presents in flight");
        limit
    })
}

/// The GPU's submissions and the guest queues' lines, for pacing.
#[cfg(windows)]
struct Lines;

#[cfg(windows)]
impl crate::backend::metal_present_pace::Flights for Lines {
    fn stopping(&self) -> bool {
        crate::backend::metal_shutdown::requested()
    }
    fn completed(&self) -> u64 {
        crate::backend::metal_render::completed_submission()
    }
    fn latest(&self) -> u64 {
        crate::backend::metal_render::latest_submission()
    }
    fn wait(&mut self, serial: u64) {
        crate::backend::metal_render::wait_submission(serial);
    }
    fn release(&mut self, presented: bool) {
        run_held(if presented { Force::Presented } else { Force::None });
    }
}

/// The default age past which an open command buffer is committed.
#[cfg(any(windows, test))]
const OPEN_MAX_AGE: std::time::Duration = std::time::Duration::from_millis(2);
/// The bounds of `VICTORY_METAL_OPEN_CB_AGE_US`: below 100 us nearly every
/// submission commits its own buffer; past 50 ms one buffer spans frames.
#[cfg(any(windows, test))]
const OPEN_AGE_US: std::ops::RangeInclusive<u64> = 100..=50_000;

/// A configured open-buffer age in microseconds, clamped to [`OPEN_AGE_US`].
/// `None` when unset or unparsable.
#[cfg(any(windows, test))]
pub(crate) fn open_age_explicit_from(value: Option<&str>) -> Option<std::time::Duration> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).map(|us| {
        std::time::Duration::from_micros(us.clamp(*OPEN_AGE_US.start(), *OPEN_AGE_US.end()))
    })
}

/// A configured open-buffer age in microseconds, clamped to [`OPEN_AGE_US`].
/// Unset or unparsable values give the 2 ms default.
#[cfg(any(windows, test))]
pub(crate) fn open_age_limit(value: Option<&str>) -> std::time::Duration {
    open_age_explicit_from(value).unwrap_or(OPEN_MAX_AGE)
}

#[cfg(any(windows, test))]
fn open_age_explicit() -> Option<std::time::Duration> {
    static EXPLICIT: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EXPLICIT.get_or_init(|| open_age_explicit_from(std::env::var("VICTORY_METAL_OPEN_CB_AGE_US").ok().as_deref()))
}

/// The age past which an open command buffer is committed
/// (`VICTORY_METAL_OPEN_CB_AGE_US`, 2 ms by default).
#[cfg(any(windows, test))]
pub(crate) fn open_max_age() -> std::time::Duration {
    static AGE: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *AGE.get_or_init(|| open_age_limit(std::env::var("VICTORY_METAL_OPEN_CB_AGE_US").ok().as_deref()))
}

#[cfg(any(windows, test))]
fn in_flight_for_age() -> u64 {
    #[cfg(windows)]
    { crate::backend::metal_render::in_flight_native_cbs() }
    #[cfg(not(windows))]
    { 0 }
}

/// Effective open-CB age limit, applying `VICTORY_METAL_CB_BUBBLE_CUT` or
/// `VICTORY_METAL_CB_COALESCE_V3` adaptive tiers when active.
#[cfg(any(windows, test))]
pub(crate) fn open_max_age_now() -> std::time::Duration {
    let bubble_mode = crate::backend::metal_cb_overlap::bubble_cut_mode();
    if bubble_mode == crate::backend::metal_cb_overlap::BubbleCutMode::On {
        return crate::backend::metal_cb_overlap::bubble_adaptive_age_limit(
            bubble_mode,
            in_flight_for_age(),
            open_age_explicit(),
            open_max_age(),
        );
    }
    let v3_mode = crate::backend::metal_cb_coalesce_v3::mode();
    if v3_mode != crate::backend::metal_cb_coalesce_v3::Mode::On {
        return open_max_age();
    }
    crate::backend::metal_cb_coalesce_v3::adaptive_age_limit(
        v3_mode,
        in_flight_for_age(),
        open_age_explicit(),
        open_max_age(),
    )
}

/// Why an open command buffer is due, in the order [`open_due`] checks.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenDue {
    /// A wait, present, signal or boundary needs it committed now.
    Forced,
    /// It reached the encoder limit.
    Full,
    /// It reached the age limit.
    Age,
}

#[cfg(any(windows, test))]
pub(crate) fn should_flush_open(sync: bool, encoders: usize, age: std::time::Duration) -> bool {
    let limit = crate::backend::metal_submit_plan::open_flush_encoders();
    let count_telemetry = !sync && encoders < limit;
    let in_flight = in_flight_for_age();
    let explicit = open_age_explicit();
    let base_age = open_max_age();
    let bubble_mode = crate::backend::metal_cb_overlap::bubble_cut_mode();
    let v3_mode = crate::backend::metal_cb_coalesce_v3::mode();
    let (max_age, v3_event) = resolve_flush_open_age(
        bubble_mode,
        v3_mode,
        in_flight,
        age,
        explicit,
        base_age,
        count_telemetry,
    );
    if count_telemetry && let Some(event) = v3_event {
        crate::backend::metal_cb_coalesce_v3::note_age_event(event);
    }
    open_due(sync, encoders, age, limit, max_age).is_some()
}

/// Resolves the live open-CB age limit for `should_flush_open` without letting
/// `CB_BUBBLE_CUT=shadow` alter `CB_COALESCE_V3` age tiers or telemetry events.
#[cfg(any(windows, test))]
fn resolve_flush_open_age(
    bubble_mode: crate::backend::metal_cb_overlap::BubbleCutMode,
    v3_mode: crate::backend::metal_cb_coalesce_v3::Mode,
    in_flight: u64,
    age: std::time::Duration,
    explicit: Option<std::time::Duration>,
    base_age: std::time::Duration,
    count_telemetry: bool,
) -> (std::time::Duration, Option<crate::backend::metal_cb_coalesce_v3::AgeEvent>) {
    use crate::backend::metal_cb_coalesce_v3::{Mode as V3Mode, evaluate_age};
    use crate::backend::metal_cb_overlap::{BubbleCutMode, evaluate_bubble_cut_age};

    if bubble_mode == BubbleCutMode::On {
        let limit = evaluate_bubble_cut_age(bubble_mode, in_flight, age, explicit, base_age, count_telemetry);
        return (limit, None);
    }

    let (live_age, v3_event) = if v3_mode == V3Mode::Off {
        (base_age, None)
    } else {
        let (v3_age, event) = evaluate_age(v3_mode, in_flight, age, explicit, base_age);
        (v3_age, Some(event))
    };

    if bubble_mode == BubbleCutMode::Shadow {
        // Shadow mode behaves 100% identically to Off on live CB age/splitting,
        // while logging what `On` would elide relative to the live age limit.
        let _ = evaluate_bubble_cut_age(bubble_mode, in_flight, age, explicit, live_age, count_telemetry);
    }

    (live_age, v3_event)
}

/// Why an open buffer committed now is due: full or old, else committed
/// early by a wait, present or boundary.
#[cfg(any(windows, test))]
pub(crate) fn open_commit_reason(encoders: usize, age: std::time::Duration) -> OpenDue {
    open_due(false, encoders, age, crate::backend::metal_submit_plan::open_flush_encoders(), open_max_age_now())
        .unwrap_or(OpenDue::Forced)
}

/// `limit` is at most the open-buffer cap (≤ 512 encoders by default).
#[cfg(any(windows, test))]
fn open_due(sync: bool, encoders: usize, age: std::time::Duration, limit: usize, max_age: std::time::Duration) -> Option<OpenDue> {
    if sync {
        Some(OpenDue::Forced)
    } else if encoders >= limit {
        Some(OpenDue::Full)
    } else if age >= max_age {
        Some(OpenDue::Age)
    } else {
        None
    }
}

/// An opt-in switch: on only when set to something other than `0`.
#[cfg(any(windows, test))]
pub(crate) fn opt_in(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// What a retirement seals at a boundary.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetirementScope {
    /// Title memory released by address (staging, aliases): a packet still
    /// in the ordered mailbox or held by a queue may name it.
    TitleMemory,
    /// Textures whose last hold went: no packet, queued or held, names them
    /// (each holds its textures), so only native encoding gates them.
    Textures,
}

/// Whether the ordered queues let `scope` seal: title memory only with
/// nothing accepted but not yet encoded.
#[cfg(any(windows, test))]
fn queues_allow(scope: RetirementScope, asynchronous: bool, mailbox_empty: bool, waiting_empty: bool) -> bool {
    match scope {
        RetirementScope::TitleMemory => !asynchronous || (mailbox_empty && waiting_empty),
        RetirementScope::Textures => true,
    }
}

#[cfg(any(windows, test))]
mod submit_timing;

#[cfg(any(windows, test))]
mod submit_events;
#[cfg(any(windows, test))]
mod deferred;
#[cfg(windows)]
pub(crate) use submit_events::AfterMark;
#[cfg(windows)]
pub(crate) use deferred::{
    Count as DeferCount, CpuOp, CpuWork, GpuCopied, Refused as CpuRefused, Skips as CpuSkips, copy_written,
    count as count_deferred, cpu_work_runs, newest_producer, newest_user, note_release_wait, note_skips as note_cpu_skips,
    producers_on_cpu, run_late_copies, run_ops as run_cpu_ops,
};
#[cfg(all(test, not(windows)))]
pub(crate) use deferred::{CpuOp, CpuWork, newest_user};

/// The ordered mailbox bounds frames until their present has been encoded.
#[cfg(any(windows, test))]
struct SubmitMailbox<T> {
    state: std::sync::Mutex<MailboxState<T>>,
    // Packet arrival changes the worker's predicate; only frame completion
    // changes admission for producers waiting for a frame slot.
    ready: std::sync::Condvar,
    frame_space: std::sync::Condvar,
}

#[cfg(any(windows, test))]
struct MailboxState<T> {
    items: std::collections::VecDeque<(T, bool)>,
    queued_frames: usize,
    closed: bool,
    /// Wake causes since the last pop ([`submit_events::NUDGE`], ...).
    wakes: u8,
    /// The worker is outside its wait in [`SubmitMailbox::pop_caused`]: it
    /// runs an item, or the housekeeping after a wake without one
    /// (`crate::held_sync`'s quiet check).
    busy: bool,
    /// Pauses in force ([`SubmitMailbox::pause_if`]): the worker takes no
    /// item and handles no wake until the last one ends.
    paused: u32,
}

/// A pause of the mailbox's worker; dropping it ends the pause.
#[cfg(any(windows, test))]
#[must_use]
struct Paused<'a, T>(&'a SubmitMailbox<T>);

#[cfg(any(windows, test))]
impl<T> Drop for Paused<'_, T> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.paused -= 1;
        // One worker waits on `ready`; it re-checks what it waits for.
        if state.paused == 0 { self.0.ready.notify_all(); }
    }
}

#[cfg(any(windows, test))]
impl<T> SubmitMailbox<T> {
    const fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(MailboxState {
                items: std::collections::VecDeque::new(), queued_frames: 0, closed: false, wakes: 0, busy: false, paused: 0,
            }),
            ready: std::sync::Condvar::new(),
            frame_space: std::sync::Condvar::new(),
        }
    }

    fn push(&self, item: T, frame: bool) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.frame_space.wait_while(state, |s| frame && s.queued_frames >= 2 && !s.closed)
            .unwrap_or_else(|e| e.into_inner());
        if state.closed { return false; }
        let idle = state.items.is_empty() && state.wakes == 0;
        state.queued_frames += usize::from(frame);
        state.items.push_back((item, frame));
        if idle { self.ready.notify_one(); }
        true
    }

    #[cfg(test)]
    fn pop(&self, timeout: Option<std::time::Duration>) -> (Option<(T, bool)>, bool) {
        self.pop_observed(timeout, |_| {})
    }

    #[cfg(test)]
    fn pop_observed(&self, timeout: Option<std::time::Duration>, locked: impl FnOnce(bool)) -> (Option<(T, bool)>, bool) {
        let (item, done, _) = self.pop_caused(timeout, locked);
        (item, done)
    }

    /// [`Self::pop_observed`], with the wake causes recorded since the last pop.
    fn pop_caused(&self, timeout: Option<std::time::Duration>, locked: impl FnOnce(bool)) -> (Option<(T, bool)>, bool, u8) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.busy = false;
        let idle = |s: &mut MailboxState<T>| s.items.is_empty() && s.wakes == 0 && !s.closed;
        let held = |s: &mut MailboxState<T>| idle(s) || (s.paused != 0 && !s.closed);
        locked(idle(&mut state));
        let mut state = if let Some(timeout) = timeout {
            self.ready.wait_timeout_while(state, timeout, held).unwrap_or_else(|e| e.into_inner()).0
        } else {
            self.ready.wait_while(state, held).unwrap_or_else(|e| e.into_inner())
        };
        // A pause outlasts the timeout: nothing is taken until it ends.
        if state.paused != 0 && !state.closed {
            state = self.ready.wait_while(state, |s| s.paused != 0 && !s.closed).unwrap_or_else(|e| e.into_inner());
        }
        let causes = std::mem::take(&mut state.wakes);
        let item = state.items.pop_front();
        state.busy = true;
        let done = state.closed && item.is_none();
        (item, done, causes)
    }

    /// Pauses the worker if `quiet` holds for the state, checked in the same
    /// critical section that starts the pause; `None`: not quiet. The worker
    /// finishes no item meanwhile (it is between items when `quiet` asks
    /// for that) and takes none until every pause has ended.
    fn pause_if(&self, quiet: impl FnOnce(&MailboxState<T>) -> bool) -> Option<Paused<'_, T>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || !quiet(&state) { return None; }
        state.paused += 1;
        Some(Paused(self))
    }

    fn frame_encoded(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.queued_frames -= 1;
        self.frame_space.notify_one();
    }

    fn is_empty(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).items.is_empty()
    }

    fn wake(&self) {
        self.wake_by(submit_events::NUDGE);
    }

    fn wake_by(&self, cause: u8) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let idle = state.items.is_empty() && state.wakes == 0;
        state.wakes |= cause;
        if idle { self.ready.notify_one(); }
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        self.ready.notify_one();
        self.frame_space.notify_all();
    }
}

/// A guest queue held by a submit mailbox item. With `crate::held_sync`
/// on, it counts as one of the queue's queued items until it drops, after
/// the item was processed (its packets are in the queue's line by then).
#[cfg(windows)]
struct QueueRef(usize, bool);
#[cfg(windows)]
impl QueueRef {
    fn new(this: This) -> Self {
        object::add_ref(this);
        let counted = crate::held_sync::mode() != crate::held_sync::Mode::Off;
        if counted { queue(this).queued.fetch_add(1, Ordering::AcqRel); }
        Self(this as usize, counted)
    }
}
#[cfg(windows)]
impl Drop for QueueRef {
    fn drop(&mut self) {
        if self.1 { queue(self.0 as This).queued.fetch_sub(1, Ordering::AcqRel); }
        release(self.0 as This);
    }
}

#[cfg(windows)]
struct PresentResources(Vec<(usize, usize)>);
#[cfg(windows)]
impl PresentResources {
    fn new(resources: &[(usize, This)]) -> Self {
        Self(resources.iter().map(|&(index, resource)| {
            object::add_ref(resource);
            (index, resource as usize)
        }).collect())
    }
}
#[cfg(windows)]
impl Drop for PresentResources {
    fn drop(&mut self) {
        for &(_, resource) in &self.0 {
            let this = resource as This;
            // SAFETY: retained guest resource; IUnknown Release is slot 2.
            unsafe {
                let table = *this.cast::<*const *const ()>();
                let release: extern "system" fn(This) -> u32 = std::mem::transmute(*table.add(2));
                release(this);
            }
        }
    }
}

/// A consecutive GPU segment can span several recordings, skip dropped
/// waits, and contain new GPU writes/copies. The submit thread borrows the
/// operations in order from these owned chunks.
#[cfg(any(windows, test))]
struct CommandBatch<T> {
    chunks: Vec<CommandChunk<T>>,
    /// The ops so far.
    len: usize,
    /// The op indices that open a later command list of the execute,
    /// ascending (`MetalBackend::submit_ops_listed`).
    list_starts: Vec<usize>,
    /// `VICTORY_METAL_STATE_CONTRACT`: snapshots of this execute's lists, applied
    /// when this batch reaches GPU submission order in `drain_lines`.
    #[cfg(windows)]
    state_contract: Vec<(std::sync::Arc<crate::backend::metal_state_contract::ListEvents>, usize)>,
    /// `VICTORY_METAL_DEPS_CENSUS`: execution-order barrier events aligned to this batch's op indices.
    #[cfg(windows)]
    deps_barriers: Vec<crate::backend::metal_deps_census::BarrierEvent>,
    /// `VICTORY_METAL_DEPS_CENSUS`: per-list dispatch/unexact-compute summaries applied in execution order.
    #[cfg(windows)]
    deps_lists: Vec<std::sync::Arc<crate::backend::metal_deps_census::ListBarriers>>,
}

#[cfg(any(windows, test))]
enum CommandChunk<T> {
    Recorded(std::sync::Arc<Vec<T>>, std::ops::Range<usize>),
    Owned(Vec<T>),
}

#[cfg(any(windows, test))]
impl<T> Default for CommandBatch<T> {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
            list_starts: Vec::new(),
            #[cfg(windows)]
            state_contract: Vec::new(),
            #[cfg(windows)]
            deps_barriers: Vec::new(),
            #[cfg(windows)]
            deps_lists: Vec::new(),
        }
    }
}

#[cfg(any(windows, test))]
impl<T> CommandBatch<T> {
    fn is_empty(&self) -> bool {
        #[cfg(windows)]
        {
            self.chunks.is_empty() && self.state_contract.is_empty() && self.deps_barriers.is_empty() && self.deps_lists.is_empty()
        }
        #[cfg(not(windows))]
        {
            self.chunks.is_empty()
        }
    }

    fn range(&mut self, recording: &std::sync::Arc<Vec<T>>, range: std::ops::Range<usize>) {
        if !range.is_empty() {
            self.len += range.len();
            self.chunks.push(CommandChunk::Recorded(std::sync::Arc::clone(recording), range));
        }
    }

    /// Marks that the ops added next come from another command list.
    fn begin_list(&mut self) {
        if self.len > 0 && self.list_starts.last() != Some(&self.len) {
            self.list_starts.push(self.len);
        }
    }

    fn list_starts(&self) -> &[usize] {
        &self.list_starts
    }

    fn push(&mut self, op: T) {
        self.len += 1;
        if let Some(CommandChunk::Owned(ops)) = self.chunks.last_mut() {
            ops.push(op);
        } else {
            self.chunks.push(CommandChunk::Owned(vec![op]));
        }
    }

    fn iter(&self) -> impl Iterator<Item = &T> {
        self.chunks.iter().flat_map(CommandChunk::as_slice)
    }

    #[cfg(windows)]
    fn refs(&self) -> Vec<&T> {
        let mut refs = Vec::with_capacity(self.chunks.iter().map(|chunk| chunk.as_slice().len()).sum());
        refs.extend(self.iter());
        refs
    }
}

#[cfg(any(windows, test))]
impl<T> CommandChunk<T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Recorded(ops, range) => &ops[range.clone()],
            Self::Owned(ops) => ops.as_slice(),
        }
    }
}

/// Only Metal-owned, sendable packets may cross the submit mailbox. Host
/// lists contain apartment-bound D3D interfaces and remain on their old path.
#[cfg(windows)]
enum MetalPacket {
    Wait(crate::fence::FenceRef, u64),
    Value(crate::list::ValueWait),
    /// With the cell its list's prepared ordinary slots go to (set when queued).
    Metal(CommandBatch<crate::backend::metal_render::MetalOp>, Option<crate::backend::metal_refresh_ahead::Prepared>),
    /// `host`: `deferred::host_value_write`.
    MetalWrite { address: u64, what: Written, bytes: usize, host: bool },
    MetalCopy { dst: usize, src: usize, len: usize },
    MetalSignal { signal: crate::fence::MetalSignal, fence: usize, value: u64 },
}

#[cfg(windows)]
impl MetalPacket {
    /// What the packet may read when it is encoded (`crate::held_sync` `range`).
    fn reads(&self) -> crate::held_sync::Packet {
        use crate::held_sync::Packet;
        match self {
            MetalPacket::Metal(..) => Packet::Commands,
            MetalPacket::Wait(..) | MetalPacket::MetalSignal { .. } => Packet::Fence,
            MetalPacket::Value(wait) => {
                let (at, len) = wait.memory();
                Packet::Memory(at, len)
            }
            MetalPacket::MetalWrite { address, bytes, .. } => Packet::Memory(*address as usize, *bytes),
            &MetalPacket::MetalCopy { dst, src, len } => Packet::Copy { dst, src, len },
        }
    }
}

#[cfg(windows)]
impl From<MetalPacket> for Held {
    /// On the submit thread, as the packet reaches its line: a host value
    /// write takes its frame there.
    fn from(packet: MetalPacket) -> Self {
        match packet {
            MetalPacket::Wait(fence, value) => Self::Wait(fence, value),
            MetalPacket::Value(wait) => Self::Value(wait),
            MetalPacket::Metal(ops, prepared) => Self::Metal(ops, prepared),
            MetalPacket::MetalWrite { address, what, bytes, host } =>
                Self::MetalWrite { address, what, bytes, host: host.then(deferred::host_value_issued) },
            MetalPacket::MetalCopy { dst, src, len } => Self::MetalCopy { dst, src, len },
            MetalPacket::MetalSignal { signal, fence, value } => Self::MetalSignal { signal, fence, value },
        }
    }
}

#[cfg(windows)]
enum SubmitItem {
    /// With its `crate::held_sync` `range` ticket, handed to the line.
    Packets(QueueRef, Vec<MetalPacket>, Option<crate::held_sync::Ticket<'static>>),
    /// A present of the queue (`None`: none named). `in_flight`: it goes
    /// into the queue's line ([`present_in_flight`]); else what queues hold
    /// is settled and forced first.
    /// `ticket`: `crate::held_sync` `range` (reads every page until processed).
    Present { queue: Option<QueueRef>, resources: PresentResources, frame: u64, in_flight: bool, ticket: Option<crate::held_sync::Ticket<'static>> },
    /// Whether the range may be freed (`release_direct_title_memory`).
    DirectRelease { at: u64, len: u64, done: std::sync::mpsc::Sender<bool> },
    Retire,
    /// The VRAM ceiling was hit off the submit thread: commit, reclaim, ack.
    Reclaim(std::sync::mpsc::Sender<()>),
    /// A synchronous drain asked for off the submit thread: what it holds
    /// runs in order behind what was submitted before, then the ack.
    Drain(Force, std::sync::mpsc::Sender<()>),
}

/// The completion worker asked for a pacing settle ([`wake_metal_queues`]);
/// the submit thread runs it, as it runs every native encode.
#[cfg(windows)]
static SETTLE_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
static SUBMIT: SubmitMailbox<SubmitItem> = SubmitMailbox::new();
#[cfg(windows)]
static SUBMIT_WORKER: std::sync::Mutex<Option<std::thread::JoinHandle<()>>> = std::sync::Mutex::new(None);
#[cfg(windows)]
static SUBMIT_STARTED: std::sync::Once = std::sync::Once::new();
#[cfg(windows)]
// Completion-only workers must keep the synchronous backend's retirement
// policy. Only a submit/open-buffer owner may wait there for reclamation.
thread_local! { static SUBMIT_THREAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// Metal submissions go through the submit thread whenever Metal renders.
#[cfg(windows)]
pub(crate) fn async_metal_submit() -> bool {
    crate::backend::metal::mode().renders()
}

/// Seals retirement only at a boundary: no native command buffer is being
/// encoded or left open (an open one is committed first when possible, so
/// `latest_submission()` covers all work), and for title memory, nothing
/// sits in the ordered mailbox or a waiting queue. The short locks exclude
/// a new encode or accepted packet while the snapshot is taken; no GPU wait
/// or resource destruction may run inside this callback. `None`: held back.
#[cfg(windows)]
pub(crate) fn at_metal_retirement_boundary<T>(scope: RetirementScope, seal: impl FnOnce() -> T) -> Option<T> {
    crate::backend::metal_render::at_native_boundary(|| {
        let asynchronous = async_metal_submit();
        // Only title memory needs the mailbox held still while it seals.
        let mailbox = (asynchronous && scope == RetirementScope::TitleMemory).then(|| lock(&SUBMIT.state));
        let mailbox_empty = mailbox.as_ref().is_none_or(|m| m.items.is_empty());
        let waiting_empty = mailbox.is_none() || lock(&WAITING).is_empty();
        queues_allow(scope, asynchronous, mailbox_empty, waiting_empty).then(seal)
    }).flatten()
}

#[cfg(windows)]
pub(crate) fn on_submit_thread() -> bool { SUBMIT_THREAD.with(|flag| flag.get() == Some(true)) }

/// Packets the drains have run, while the frame profile is on: whether a
/// wake found work.
#[cfg(windows)]
static DRAINED: AtomicU64 = AtomicU64::new(0);

/// One sleep of the submit thread: its timer, and what its counters need.
#[cfg(windows)]
struct SubmitSleep {
    timer: submit_events::Timer,
    /// The fronts the drains before it stopped at, while a queue holds work.
    blocked: u8,
    since: Option<std::time::Instant>,
    drained: u64,
}

#[cfg(windows)]
impl SubmitSleep {
    /// `tick` as before; with events, until one comes or a timer runs out.
    fn plan(events: bool, tick: Option<std::time::Duration>) -> (Option<std::time::Duration>, Self) {
        use crate::backend::metal_render::{completed_submission, latest_submission, open_metal_age};
        let mut sleep = Self { timer: submit_events::Timer::Poll, blocked: 0, since: None, drained: 0 };
        let profile = frame_profile::enabled();
        if !events && !profile { return (tick, sleep); }
        let held = !lock(&WAITING).is_empty();
        let blocked = if held { submit_events::blocked() } else { 0 };
        let mut timeout = tick;
        if events {
            let due = open_metal_age().map(|age| open_max_age_now().saturating_sub(age));
            let retiring = crate::backend::metal::backend().is_some_and(|backend| backend.retirement_pending());
            let (limit, timer) = submit_events::sleep_for(due, held, latest_submission() > completed_submission(), blocked, retiring);
            (timeout, sleep.timer) = (Some(limit), timer);
        }
        if profile {
            if blocked != 0 {
                (sleep.blocked, sleep.since) = (blocked, Some(std::time::Instant::now()));
            }
            sleep.drained = DRAINED.load(Ordering::Relaxed);
        }
        (timeout, sleep)
    }

    fn woke(&self, item: bool, causes: u8) -> submit_events::Woke {
        use submit_events::{Block, Timer, Woke};
        let woke = submit_events::woke(item, causes, self.timer);
        if !frame_profile::enabled() { return woke; }
        frame_profile::count(match woke {
            Woke::Push => FrameCounter::SubmitWakePush,
            Woke::Nudge => FrameCounter::SubmitWakeNudge,
            Woke::Completion => FrameCounter::SubmitWakeCompletion,
            Woke::Timer(Timer::Deadline) => FrameCounter::SubmitWakeDeadline,
            Woke::Timer(Timer::Poll) => FrameCounter::SubmitWakePoll,
            Woke::Timer(Timer::Safety) => FrameCounter::SubmitWakeSafety,
        }, 1);
        if woke == Woke::Completion && let Some(latency) = submit_events::since_completion_wake() {
            frame_profile::count(FrameCounter::SubmitWakeLatencyUs, latency.as_micros() as u64);
        }
        if let Some(since) = self.since {
            let us = since.elapsed().as_micros() as u64;
            frame_profile::count(FrameCounter::SubmitBlockedSleeps, 1);
            frame_profile::count(FrameCounter::SubmitBlockedUs, us);
            for block in submit_events::blocks(self.blocked) {
                let (n, time) = match block {
                    Block::ValueRecorded => (FrameCounter::SubmitBlockValueRecorded, FrameCounter::SubmitBlockValueRecordedUs),
                    Block::ValueUnrecorded => (FrameCounter::SubmitBlockValueUnrecorded, FrameCounter::SubmitBlockValueUnrecordedUs),
                    Block::WriteTimestamp => (FrameCounter::SubmitBlockWriteTimestamp, FrameCounter::SubmitBlockWriteTimestampUs),
                    Block::WriteValue => (FrameCounter::SubmitBlockWriteValue, FrameCounter::SubmitBlockWriteValueUs),
                    Block::Copy => (FrameCounter::SubmitBlockCopy, FrameCounter::SubmitBlockCopyUs),
                    Block::Fence => (FrameCounter::SubmitBlockFence, FrameCounter::SubmitBlockFenceUs),
                };
                frame_profile::count(n, 1);
                frame_profile::count(time, us);
            }
        }
        woke
    }

    /// After the wake's work: a safety timeout whose drain ran something
    /// stood in for a wake that never came.
    fn handled(&self, woke: submit_events::Woke) {
        if woke == submit_events::Woke::Timer(submit_events::Timer::Safety) && frame_profile::enabled()
            && DRAINED.load(Ordering::Relaxed) != self.drained
        {
            frame_profile::count(FrameCounter::SubmitWakeSafetyMoved, 1);
        }
    }
}

/// A held CPU write or copy the submit thread runs or leaves to the
/// completion worker (`crate::held_sync` shadow checks).
#[cfg(windows)]
fn note_cpu_touch(op: CpuOp) {
    crate::backend::metal_depth_uav_scope::note_deferred_cpu_op(op);
    match op {
        CpuOp::Write { address, bytes, .. } => crate::held_sync::note_touch(address as usize, bytes),
        CpuOp::Copy { dst, src, len } => {
            crate::held_sync::note_touch(src, len);
            crate::held_sync::note_touch(dst, len);
        }
    }
}

#[cfg(windows)]
fn note_drained() {
    if frame_profile::enabled() { DRAINED.fetch_add(1, Ordering::Relaxed); }
}

/// Whether drains note the fronts they stop at: for the event sleep or the counters.
#[cfg(windows)]
fn tracks_blocks() -> bool {
    submit_events_enabled() || frame_profile::enabled()
}

#[cfg(windows)]
fn blocked_at(block: submit_events::Block) {
    if tracks_blocks() { submit_events::note_block(block); }
}

/// The submit thread sleeps on events whenever it is the only drainer.
#[cfg(windows)]
pub(crate) fn submit_events_enabled() -> bool { async_metal_submit() }

/// The submit thread's QoS class and the process's role (frontmost or
/// not), logged once at the first 3D frame and once at exit; read-only,
/// whatever `VICTORY_METAL_THREAD_QOS` says.
#[cfg(windows)]
#[derive(Default)]
struct QosWatch { first_3d: bool, exit: bool }

#[cfg(windows)]
impl QosWatch {
    fn check(&mut self) {
        if !self.first_3d && crate::backend::metal_render::three_d_frame_count() > 0 {
            self.first_3d = true;
            victory_metal::thread_qos::observe("first_3d");
        }
        if crate::backend::metal_shutdown::requested() { self.exit(); }
    }

    fn exit(&mut self) {
        if !std::mem::replace(&mut self.exit, true) { victory_metal::thread_qos::observe("exit"); }
    }
}

#[cfg(windows)]
fn start_submit_worker() {
    SUBMIT_STARTED.call_once(|| {
        let mut worker = lock(&SUBMIT_WORKER);
        if lock(&SUBMIT.state).closed { return; }
        *worker = Some(std::thread::Builder::new().name("metal-submit".into()).spawn(|| {
            // Its priority, then its QoS class (VICTORY_METAL_THREAD_QOS).
            crate::backend::metal_submit_threads::submit_thread_started();
            let tick = (async_metal_submit() || crate::backend::metal_render::open_cb_enabled())
                .then_some(std::time::Duration::from_millis(2));
            SUBMIT_THREAD.with(|flag| flag.set(Some(tick.is_some())));
            let events = submit_events_enabled();
            use std::time::Instant;
            let mut timeline = std::env::var_os("VICTORY_METAL_SUBMIT_TIMELINE")
                .is_some_and(|v| v == "1").then(submit_timing::Timeline::new);
            let mut qos = QosWatch::default();
            loop {
                let trace = timeline.as_mut().filter(|_| (1..=90).contains(&crate::backend::metal_render::three_d_frame_count()));
                let mut points = trace.as_ref().map(|_| [Instant::now(); 5]);
                let mut empty = false;
                let mut presented = false;
                let (timeout, sleep) = SubmitSleep::plan(events, tick);
                let (item, done, causes) = SUBMIT.pop_caused(timeout, |idle| {
                    if let Some(points) = &mut points {
                        points[1] = Instant::now();
                        empty = idle;
                    }
                });
                if let Some(points) = &mut points { points[2] = Instant::now(); }
                qos.check();
                if done { break; }
                if matches!(item, Some((SubmitItem::Packets(..), _))) && crate::backend::metal::refresh_ahead_on() {
                    crate::backend::metal_refresh_ahead::note_taken();
                }
                let woke = sleep.woke(item.is_some(), causes);
                if crate::backend::metal_shutdown::requested() {
                    if matches!(item, Some((_, true))) { SUBMIT.frame_encoded(); }
                    continue;
                }
                let kind = trace.as_ref().map(|_| match &item {
                    None => 0,
                    Some((SubmitItem::Packets(..), _)) => 1,
                    Some((SubmitItem::Present { .. }, _)) => 2,
                    Some((SubmitItem::Drain(..), _)) => 3,
                    Some((SubmitItem::Reclaim(..), _)) => 4,
                    Some((SubmitItem::DirectRelease { .. }, _)) => 5,
                    Some((SubmitItem::Retire, _)) => 6,
                });
                match item {
                    Some((SubmitItem::Packets(queue, packets, ticket), _)) => {
                        append_metal_packets(queue.0 as This, packets, ticket);
                        release_held(false);
                    }
                    Some((SubmitItem::Present { queue, resources, frame, in_flight, ticket }, _)) => {
                        // Every host value write of frames up to this one is in a line now.
                        deferred::host_values_presented(frame);
                        let mut profile = crate::backend::metal_frame_profile::present();
                        profile.set_frame(frame);
                        let planes: Vec<_> = resources.0.iter().map(|&(index, resource)| (index, resource as This)).collect();
                        match &queue {
                            Some(queue) if in_flight => present_in_flight(queue.0 as This, frame, &planes),
                            _ => {
                                if forces() { settle_metal_present(); }
                                release_held(forces());
                                let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::Present);
                                crate::backend::metal_render::flush_open_metal(true);
                                drop(forced);
                                if let Some(backend) = crate::backend::metal::backend()
                                    && !planes.is_empty()
                                {
                                    backend.present_planes(&planes, frame);
                                }
                            }
                        }
                        drop(resources);
                        drop(ticket);
                        deferred::finish_frame(frame);
                        SUBMIT.frame_encoded();
                        presented = true;
                    }
                    Some((SubmitItem::DirectRelease { at, len, done }, _)) => {
                        if forces() { settle_metal_present(); }
                        release_held(forces());
                        let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::TitleRelease);
                        crate::backend::metal_render::flush_open_metal(true);
                        drop(forced);
                        let freed = crate::backend::metal::backend()
                            .is_none_or(|backend| backend.release_direct_title_memory_on_submit(at, len));
                        let _ = done.send(freed);
                    }
                    Some((SubmitItem::Drain(force, done), _)) => {
                        release_held_sync(force);
                        let _ = done.send(());
                    }
                    Some((SubmitItem::Retire, _)) => {}
                    Some((SubmitItem::Reclaim(done), _)) => {
                        release_held(false);
                        let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::Reclaim);
                        crate::backend::metal_render::flush_open_metal(true);
                        drop(forced);
                        if let Some(backend) = crate::backend::metal::backend() {
                            backend.reclaim_on_submit_thread();
                        }
                        let _ = done.send(());
                    }
                    None if async_metal_submit() || crate::backend::metal_render::open_cb_enabled() => release_held(false),
                    None => {}
                }
                if let Some(points) = &mut points { points[3] = Instant::now(); }
                sleep.handled(woke);
                // Held lines are rarely all empty while the title keeps up,
                // so the idle reclaim below can skip many frames. Textures
                // need only the native boundary.
                if presented && async_metal_submit()
                    && !crate::backend::metal_shutdown::requested()
                    && let Some(backend) = crate::backend::metal::backend()
                {
                    let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::Reclaim);
                    crate::backend::metal_render::flush_open_metal(true);
                    drop(forced);
                    backend.reclaim_at_present();
                }
                if SETTLE_REQUESTED.swap(false, Ordering::AcqRel) {
                    // A present may stand in a line behind what just finished.
                    if async_metal_submit() {
                        crate::backend::metal_present_pace::settle(&PACER, &mut Lines);
                    } else {
                        RELEASING.nudge_bounded(settle_batch, wake_metal_queues);
                    }
                }
                // A waiter on a signal parked on the open buffer (`VICTORY_METAL_CB_COALESCE_V2`) commits it now.
                crate::backend::metal_render::flush_open_metal(crate::backend::metal_cb_coalesce::take_flush_request());
                if async_metal_submit() && !crate::backend::metal_shutdown::requested() && SUBMIT.is_empty() && lock(&WAITING).is_empty()
                    && let Some(backend) = crate::backend::metal::backend()
                    && backend.retirement_pending()
                {
                    let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::Reclaim);
                    crate::backend::metal_render::flush_open_metal(true);
                    drop(forced);
                    backend.reclaim_on_submit_thread();
                }
                if let (Some(trace), Some(mut points), Some(kind)) = (trace, points, kind) {
                    points[4] = Instant::now();
                    trace.record(points, empty, kind);
                }
            }
            if let Some(trace) = &mut timeline { trace.flush(); }
            qos.exit();
            if async_metal_submit() && !crate::backend::metal_shutdown::requested() {
                if forces() { settle_metal_present(); }
                release_held_sync(if forces() { Force::All } else { Force::None });
                crate::backend::metal_render::flush_open_metal(true);
            }
        }).expect("start Metal submit worker"));
    });
}

#[cfg(windows)]
pub(crate) fn stop_metal_submit() {
    SUBMIT.close();
    if SUBMIT_THREAD.with(|flag| flag.get().is_some()) { return; }
    let worker = lock(&SUBMIT_WORKER).take();
    if let Some(worker) = worker { let _ = worker.join(); }
    if !async_metal_submit() {
        // atexit calls this before requesting shutdown. Commit the open
        // buffer and leave GPU completion to the bounded shutdown wait.
        crate::backend::metal_render::flush_open_metal(true);
    }
}

/// Where a release of direct title memory runs ([`queue_direct_release`]).
#[cfg(windows)]
pub(crate) enum DirectRelease {
    /// On the submit thread, done: whether the range may be freed.
    Queued(bool),
    /// On the calling thread, now. With `crate::held_sync`'s bypass the
    /// submit worker is paused until this drops: keep it for the release.
    Here(ReleaseHere),
}

/// Holds the submit worker paused while a release runs off it.
#[cfg(windows)]
pub(crate) struct ReleaseHere(#[allow(dead_code)] Option<Paused<'static, SubmitItem>>);

/// `release_direct_title_memory` on the submit thread, in order behind what
/// was submitted before. [`DirectRelease::Here`]: run it on this thread
/// (synchronous submission, this is the submit thread, or the
/// `crate::held_sync` bypass found nothing queued and paused the worker).
/// Dropped on shutdown or device loss: not freed.
#[cfg(windows)]
pub(crate) fn queue_direct_release(at: u64, len: u64) -> DirectRelease {
    use crate::held_sync::{self as held, Mode, Site};
    if !async_metal_submit() || on_submit_thread() { return DirectRelease::Here(ReleaseHere(None)); }
    start_submit_worker();
    let mode = held::mode();
    // Nothing queued, held or being processed: the worker is paused in the
    // same critical section, so no item it takes can resolve addresses or
    // retire wrappers while the release runs here, as without the submit
    // thread.
    if matches!(mode, Mode::On | Mode::Strict)
        && let Some(paused) = SUBMIT.pause_if(|state| quiet_state(state).is_none())
    {
        held::quiet(Site::Release);
        held::skipped(Site::Release);
        return DirectRelease::Here(ReleaseHere(Some(paused)));
    }
    let left = (mode != Mode::Off).then(|| {
        let left = submit_left();
        if left.is_none() { held::quiet(Site::Release); }
        left
    });
    let armed = (mode == Mode::Shadow && left == Some(None)).then(|| {
        held::skipped(Site::Release);
        held::arm(vec![(at as usize, len as usize)])
    });
    let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::SubmitSync);
    let start = std::time::Instant::now();
    let (done, wait) = std::sync::mpsc::channel();
    let freed = SUBMIT.push(SubmitItem::DirectRelease { at, len, done }, false) && wait.recv().unwrap_or(false);
    if let Some(left) = left {
        if let Some(id) = armed { held::disarm(Site::Release, id, held::Skips { on: true, range: false }); }
        held::waited(Site::Release, left, start.elapsed().as_micros() as u64);
    }
    DirectRelease::Queued(freed)
}

#[cfg(windows)]
pub(crate) fn queue_metal_retirement() -> bool {
    if !async_metal_submit() { return false; }
    start_submit_worker();
    SUBMIT.push(SubmitItem::Retire, false);
    true
}

/// At the VRAM ceiling off the submit thread: has the submit thread commit
/// what is open and reclaim what completed work freed, and waits up to
/// `timeout` for it. False if it could not be asked or did not finish.
#[cfg(windows)]
pub(crate) fn reclaim_on_submit_and_wait(timeout: std::time::Duration) -> bool {
    if !async_metal_submit() || on_submit_thread() { return false; }
    start_submit_worker();
    let (done, wait) = std::sync::mpsc::channel();
    SUBMIT.push(SubmitItem::Reclaim(done), false) && wait.recv_timeout(timeout).is_ok()
}

#[cfg(windows)]
fn append_metal_packets(this: This, packets: Vec<MetalPacket>, ticket: Option<crate::held_sync::Ticket<'static>>) {
    let mut held = lock(&queue(this).held);
    let was_empty = held.is_empty();
    held.extend(packets.into_iter().map(Held::from));
    // Under the line's lock, where the drainer finds it idle.
    if let Some(ticket) = ticket { ticket.into_line(this as usize); }
    // Only the drainer removes a live line, while holding this same mutex
    // and after it has become empty. A nonempty line is already registered.
    if was_empty { mark_waiting(this); }
}

#[cfg(windows)]
fn enqueue_metal_packets(this: This, packets: Vec<MetalPacket>) {
    if packets.is_empty() || crate::backend::metal_shutdown::requested() { return; }
    if async_metal_submit() {
        start_submit_worker();
        if crate::backend::metal::refresh_ahead_on() {
            enqueue_ahead(this, packets);
        } else {
            let ticket = crate::held_sync::packets_ticket(packets.iter().map(MetalPacket::reads));
            SUBMIT.push(SubmitItem::Packets(QueueRef::new(this), packets, ticket), false);
        }
    } else {
        if crate::backend::metal_render::open_cb_enabled() { start_submit_worker(); }
        append_metal_packets(this, packets, None);
        release_held(false);
    }
}

/// [`enqueue_metal_packets`] with `VICTORY_METAL_REFRESH_AHEAD` on: the
/// slots the packets' commands read also go to the `metal-refresh-ahead`
/// helper, unless the mode for these packets is off (one side of
/// `VICTORY_AB`). The order lock numbers every packet list in mailbox
/// order, offered or not, which the submit thread counts as it takes them.
#[cfg(windows)]
fn enqueue_ahead(this: This, mut packets: Vec<MetalPacket>) {
    use crate::backend::metal_refresh_ahead as ahead;
    use crate::backend::metal_render::MetalOp;
    let mode = ahead::mode();
    let slots = if mode == ahead::Mode::Off {
        Vec::new()
    } else {
        ahead::collect(packets.iter().filter_map(|packet| match packet {
            MetalPacket::Metal(ops, _) => Some(ops.iter()),
            _ => None,
        }).flatten().filter_map(|op| match op {
            MetalOp::Draw(cmd) => Some(cmd.deferred_slots.as_slice()),
            MetalOp::Compute(cmd) => Some(cmd.deferred_slots.as_slice()),
            _ => None,
        }))
    };
    // Before the packets can run: once they have, the title may release a heap.
    let holds = ahead::hold_heaps(&slots);
    // One new cell per list, before it is pushed: its Metal segments carry
    // it to the boundary, the helper publishes the list's descriptions in it.
    // Live pool modes only: PARREC=shadow must not reach a heap.
    let prepared = (mode.prepares() && !slots.is_empty())
        .then(crate::backend::metal_prepare_ordinary::new_cell).flatten();
    if let Some(cell) = &prepared {
        for packet in &mut packets {
            if let MetalPacket::Metal(_, at) = packet { *at = Some(cell.clone()); }
        }
    }
    // The helper gets the job only once the mailbox took the list, after
    // the order lock: its heap holds never drop under that lock.
    let ticket = crate::held_sync::packets_ticket(packets.iter().map(MetalPacket::reads));
    ahead::admit(|| SUBMIT.push(SubmitItem::Packets(QueueRef::new(this), packets, ticket), false),
        (!slots.is_empty()).then_some((slots, holds, prepared)),
        |job, (slots, holds, prepared)| ahead::offer(job, mode, slots, holds, prepared, crate::backend::metal::refresh_ahead_job));
}

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
impl Drop for Queue {
    fn drop(&mut self) {
        // Remove the address before the allocation can be reused by a new
        // queue. Release owns RELEASING whenever the queue is in WAITING.
        let address = std::ptr::from_ref(self) as usize;
        lock(&WAITING).retain(|&q| q != address);
        crate::held_sync::line_emptied(address);
        // Host value writes dropped with the line: a present waits for them no more.
        let held = self.held.get_mut().unwrap_or_else(|e| e.into_inner());
        for packet in held.iter() {
            if let Held::MetalWrite { host: Some(frame), .. } = *packet { deferred::host_value_landed(frame); }
        }
    }
}

/// Serializes queue draining and final queue release while a queue may be in WAITING.
#[cfg(windows)]
static RELEASING: ReleaseDrain = ReleaseDrain::new(wake_metal_queues);

/// Pins the raw queue addresses in a present's WAITING snapshot until
/// every line has its marker. Never held while acquiring drain ownership.
#[cfg(windows)]
static PRESENT_LINES: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(any(windows, test))]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// One drainer owns the submission order. A nudge publishes its request
/// before trying to become that drainer; a busy drainer consumes the request
/// before relinquishing ownership. The handoff mutex covers only the try-lock
/// and the final check/unlock, so neither can race past the other.
#[cfg(any(windows, test))]
struct ReleaseDrain {
    releasing: std::sync::Mutex<()>,
    // A worker settle includes the idle-GPU force decision. A plain drain
    // performed by a synchronous owner cannot consume that decision.
    handoff: std::sync::Mutex<bool>,
    wake_worker: fn(),
    retry_needed: AtomicBool,
}

#[cfg(any(windows, test))]
impl ReleaseDrain {
    const fn new(wake_worker: fn()) -> Self {
        Self {
            releasing: std::sync::Mutex::new(()),
            handoff: std::sync::Mutex::new(false),
            wake_worker,
            retry_needed: AtomicBool::new(false),
        }
    }

    fn nudge(&self, drain: impl FnMut()) {
        let handoff = lock(&self.handoff);
        self.retry_needed.store(true, Ordering::Release);
        let guard = match self.releasing.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        drop(handoff);
        self.finish(guard, drain);
    }

    /// Run at most one batch on the calling thread. If a producer raced
    /// with that batch, or the budget ran out, the worker owns the retry.
    fn nudge_bounded(&self, batch: impl FnOnce() -> bool, wake: impl FnOnce()) {
        let mut handoff = lock(&self.handoff);
        self.retry_needed.store(true, Ordering::Release);
        let guard = match self.releasing.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                *handoff = true;
                return;
            }
        };
        self.retry_needed.store(false, Ordering::Release);
        drop(handoff);
        let more = batch();
        let mut handoff = lock(&self.handoff);
        let retry = self.retry_needed.swap(false, Ordering::AcqRel);
        let worker = std::mem::take(&mut *handoff);
        drop(guard);
        drop(handoff);
        if more || retry || worker { wake(); }
    }

    /// A boundary must wait for the current drainer and service requests
    /// already published before performing its action (e.g. freeing a queue).
    #[track_caller]
    fn synchronize<R>(&self, mut drain: impl FnMut(), action: impl FnOnce() -> R) -> R {
        #[cfg(windows)]
        let start = tracing::enabled!(tracing::Level::DEBUG).then(std::time::Instant::now);
        let guard = {
            #[cfg(windows)]
            let _stage = frame_profile::scope(FrameStage::ReleasingWait);
            lock(&self.releasing)
        };
        #[cfg(windows)]
        let waited = start.map(|start| start.elapsed());
        if self.retry_needed.swap(false, Ordering::AcqRel) {
            drain();
        }
        let result = action();
        self.finish(guard, drain);
        #[cfg(windows)]
        if let Some(waited) = waited.filter(|waited| *waited >= std::time::Duration::from_millis(1)) {
            tracing::debug!(caller = %std::panic::Location::caller(), wait_us = waited.as_micros() as u64,
                "Metal queue drain contention");
        }
        result
    }

    fn finish(&self, guard: std::sync::MutexGuard<'_, ()>, mut drain: impl FnMut()) {
        loop {
            if self.retry_needed.swap(false, Ordering::AcqRel) {
                drain();
            }
            let mut handoff = lock(&self.handoff);
            if !self.retry_needed.load(Ordering::Acquire) {
                // Unlock while the handoff is held. A later nudge either
                // takes ownership itself or finds another owner that will
                // observe its request. No retry can be stranded at exit.
                let worker = std::mem::take(&mut *handoff);
                drop(guard);
                drop(handoff);
                if worker { (self.wake_worker)(); }
                return;
            }
        }
    }
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push_back(Held::Run(taken, order));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push_back(what());
    true
}

/// Keep waits and writes at their recording positions. A blocked queue can
/// resume after another queue submits the GPU work that produces its value.
#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))]
fn submit_metal(this: This, lists: impl IntoIterator<Item = std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>>) {
    submit_metal_with_contract(this, lists, Vec::new(), Vec::new());
}

#[cfg(windows)]
fn attach_state_contracts(
    packets: &mut Vec<MetalPacket>,
    state_contracts: Vec<(std::sync::Arc<crate::backend::metal_state_contract::ListEvents>, usize)>,
) {
    if state_contracts.is_empty() {
        return;
    }
    if let Some(MetalPacket::Metal(batch, _)) = packets.iter_mut().find(|p| matches!(p, MetalPacket::Metal(..))) {
        batch.state_contract = state_contracts;
    } else {
        packets.push(MetalPacket::Metal(
            CommandBatch { state_contract: state_contracts, ..CommandBatch::default() },
            None,
        ));
    }
}

#[cfg(windows)]
fn execute_state_contracts(
    titles: &[This],
) -> Vec<(std::sync::Arc<crate::backend::metal_state_contract::ListEvents>, usize)> {
    if !crate::backend::metal_state_contract::enabled() {
        return Vec::new();
    }
    titles.iter().filter_map(|&list| crate::list::state_contract_snapshot(list)).collect()
}

#[cfg(windows)]
fn execute_deps_barriers(
    titles: &[This],
) -> Vec<Option<std::sync::Arc<crate::backend::metal_deps_census::ListBarriers>>> {
    if !crate::backend::metal_deps_census::enabled() {
        return Vec::new();
    }
    titles.iter().map(|&list| crate::list::deps_census_snapshot(list)).collect()
}

#[cfg(windows)]
fn run_deps_lists(lists: &[std::sync::Arc<crate::backend::metal_deps_census::ListBarriers>]) {
    if !crate::backend::metal_deps_census::enabled() || lists.is_empty() {
        return;
    }
    for list in lists {
        crate::backend::metal_deps_census::note_list_dispatches(list.dispatches, &list.unexact);
    }
}

#[cfg(windows)]
fn run_state_contracts(
    contracts: &[(std::sync::Arc<crate::backend::metal_state_contract::ListEvents>, usize)],
) {
    if contracts.is_empty() {
        return;
    }
    let frame = crate::backend::metal_render::recording_frame();
    for (events, heap) in contracts {
        let heap = *heap;
        crate::backend::metal_state_contract::close_list(events, frame, || {
            crate::backend::metal_state_contract::heap_uav_texture_views(heap)
        });
    }
}

#[cfg(windows)]
fn submit_metal_with_contract(
    this: This,
    lists: impl IntoIterator<Item = std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>>,
    state_contracts: Vec<(std::sync::Arc<crate::backend::metal_state_contract::ListEvents>, usize)>,
    deps_barriers: Vec<Option<std::sync::Arc<crate::backend::metal_deps_census::ListBarriers>>>,
) {
    if crate::backend::metal_shutdown::requested() {
        return;
    }
    if crate::free_run::null_sink() {
        let lists: Vec<_> = lists.into_iter().collect();
        let mut packets = null_packets(lists.iter().flat_map(|ops| ops.iter()));
        attach_state_contracts(&mut packets, state_contracts);
        enqueue_metal_packets(this, packets);
        return;
    }
    let mut packets = metal_packets_with_deps(lists, waits(), &deps_barriers);
    attach_state_contracts(&mut packets, state_contracts);
    enqueue_metal_packets(this, packets);
}

#[cfg(all(windows, test))]
fn metal_packets(lists: impl IntoIterator<Item = std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>>, keep_waits: bool) -> Vec<MetalPacket> {
    metal_packets_with_deps(lists, keep_waits, &[])
}

/// Whether `metal_packets_with_deps` should attach `deps_lists` / `deps_barriers` to the current
/// batch slice. False for an empty pre-sync slice (`range_start == range_end && !is_tail`) so an
/// empty `MetalPacket::Metal` is never emitted before `MetalPacket::Value(wait)`.
#[inline]
const fn should_push_deps_range(range_start: usize, range_end: usize, is_tail: bool) -> bool {
    is_tail || range_start < range_end
}

#[cfg(windows)]
fn metal_packets_with_deps(
    lists: impl IntoIterator<Item = std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>>,
    keep_waits: bool,
    deps_lists: &[Option<std::sync::Arc<crate::backend::metal_deps_census::ListBarriers>>],
) -> Vec<MetalPacket> {
    use crate::backend::metal_frame_profile::{self as profile, Counter};
    use crate::backend::metal_render::MetalOp;
    let mut packets = Vec::new();
    let mut commands = CommandBatch::default();
    let profile_draws = profile::enabled();
    let (mut draws, mut meshes) = (0, 0);
    for (list_idx, ops) in lists.into_iter().enumerate() {
        commands.begin_list();
        let deps = deps_lists.get(list_idx).and_then(Option::as_ref);
        let mut deps_cursor = 0usize;
        let mut deps_list_pushed = false;
        let push_deps_range = |commands: &mut CommandBatch<MetalOp>,
                                   deps_cursor: &mut usize,
                                   deps_list_pushed: &mut bool,
                                   batch_offset: usize,
                                   range_start: usize,
                                   range_end: usize,
                                   is_tail: bool| {
            let Some(deps) = deps else { return };
            // Never populate `deps_lists` or `deps_barriers` on an empty pre-sync slice
            // (`start == at`, 0 GPU ops): doing so would make `commands.is_empty()` false
            // and emit an empty `MetalPacket::Metal` before `MetalPacket::Value(wait)`,
            // causing `attach_state_contracts` to run before the wait.
            if !should_push_deps_range(range_start, range_end, is_tail) {
                return;
            }
            if !*deps_list_pushed {
                commands.deps_lists.push(std::sync::Arc::clone(deps));
                *deps_list_pushed = true;
            }
            while let Some(&ev) = deps.events.get(*deps_cursor) {
                if !is_tail && ev.op_index > range_end {
                    break;
                }
                let shifted = batch_offset + ev.op_index.saturating_sub(range_start).min(range_end.saturating_sub(range_start));
                commands.deps_barriers.push(crate::backend::metal_deps_census::BarrierEvent {
                    op_index: shifted,
                    ..ev
                });
                *deps_cursor += 1;
            }
        };
        let mut start = 0;
        for (at, op) in ops.iter().enumerate() {
            if profile_draws && let MetalOp::Draw(draw) = op {
                draws += 1;
                meshes += u64::from(draw.pso.mesh);
            }
            // Ordinary commands stay in a single range until a wait,
            // translated GPU op or CPU operation cuts it.
            if !matches!(op, MetalOp::Wait(_) | MetalOp::Write { .. } | MetalOp::CopyMemory { .. }) {
                continue;
            }
            let batch_offset = commands.len;
            commands.range(&ops, start..at);
            push_deps_range(&mut commands, &mut deps_cursor, &mut deps_list_pushed, batch_offset, start, at, false);
            start = at + 1;
            let sync = match *op {
                MetalOp::Wait(wait) if keep_waits => MetalPacket::Value(wait),
                MetalOp::Wait(_) => continue,
                MetalOp::Write { address, what, bytes } => {
                    if let Some(write) = crate::backend::metal_render::gpu_write(address, what, bytes) {
                        commands.push(write);
                        continue;
                    }
                    MetalPacket::MetalWrite { address, what, bytes, host: deferred::host_value_write(address, what, bytes) }
                }
                MetalOp::CopyMemory { dst, src, len } => {
                    if dst == 0 || src == 0 || len == 0 || dst == src {
                        continue;
                    }
                    if let Some(copy) = crate::backend::metal_render::gpu_copy(dst, src, len) {
                        commands.push(copy);
                        continue;
                    }
                    MetalPacket::MetalCopy { dst, src, len }
                }
                _ => unreachable!(),
            };
            if !commands.is_empty() {
                packets.push(MetalPacket::Metal(std::mem::take(&mut commands), None));
            }
            packets.push(sync);
        }
        let batch_offset = commands.len;
        commands.range(&ops, start..ops.len());
        push_deps_range(&mut commands, &mut deps_cursor, &mut deps_list_pushed, batch_offset, start, ops.len(), true);
    }
    if !commands.is_empty() {
        packets.push(MetalPacket::Metal(commands, None));
    }
    profile::count(Counter::GuestSubmitDraws, draws);
    profile::count(Counter::GuestSubmitMeshDraws, meshes);
    packets
}

/// [`submit_metal`] with the Metal backend a null sink (`crate::free_run`):
/// memory waits, value writes and copies between title buffers stay in the
/// line in order and run on the CPU as the drain reaches them; every other
/// op (draws, dispatches, clears, texture copies, readbacks) is dropped.
#[cfg(windows)]
fn null_packets<'a>(ops: impl IntoIterator<Item = &'a crate::backend::metal_render::MetalOp>) -> Vec<MetalPacket> {
    use crate::backend::metal_render::MetalOp;
    let (mut draws, mut dispatches) = (0, 0);
    let packets = ops.into_iter().filter_map(|op| match *op {
        MetalOp::Wait(wait) if waits() => Some(MetalPacket::Value(wait)),
        MetalOp::Write { address, what, bytes } =>
            Some(MetalPacket::MetalWrite { address, what, bytes, host: deferred::host_value_write(address, what, bytes) }),
        MetalOp::CopyMemory { dst, src, len } if dst != 0 && src != 0 && len != 0 && dst != src =>
            Some(MetalPacket::MetalCopy { dst, src, len }),
        MetalOp::Draw(_) => { draws += 1; None }
        MetalOp::Compute(_) => { dispatches += 1; None }
        _ => None,
    }).collect();
    crate::free_run::note_null(draws, dispatches);
    packets
}

/// Commands that were queued before the null sink opened
/// (`crate::free_run`): the value writes and buffer copies they would have
/// made on the GPU are made on the CPU; nothing is encoded.
#[cfg(windows)]
fn run_null_ops(ops: &CommandBatch<crate::backend::metal_render::MetalOp>) {
    use crate::backend::metal_render::MetalOp;
    let cpu: Vec<CpuOp> = ops.iter().filter_map(|op| match *op {
        MetalOp::WriteBuffer { address, value, bytes, .. } =>
            Some(CpuOp::Write { address, what: Written::Value(value), bytes }),
        MetalOp::CopyBuffer { ranges, .. } => Some(CpuOp::Copy {
            dst: ranges.dst.0 as usize, src: ranges.src.0 as usize, len: (ranges.src.1 - ranges.src.0) as usize,
        }),
        _ => None,
    }).collect();
    let committed = |at: usize, len: usize| crate::texture::committed(at as *const u8, len);
    run_cpu_ops(&cpu, true, committed, copy_written);
    let draws = ops.iter().filter(|op| matches!(op, MetalOp::Draw(_))).count() as u64;
    let dispatches = ops.iter().filter(|op| matches!(op, MetalOp::Compute(_))).count() as u64;
    crate::free_run::note_null(draws, dispatches);
}

#[cfg(windows)]
fn mark_waiting(this: This) {
    let mut waiting = lock(&WAITING);
    if !waiting.contains(&(this as usize)) {
        waiting.push(this as usize);
    }
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Metal queue
/// calls publish owned packets (including retained fence signals) in `held`
/// before nudging. All packets run through the same FIFO under its mutex,
/// even when another thread performs the drain after the call returns.
/// Host submissions retain their existing synchronous behavior.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    run_held(if all { Force::All } else { Force::None });
}

#[cfg(windows)]
#[track_caller]
fn run_held(force: Force) {
    if crate::backend::metal_shutdown::device_lost() {
        return;
    }
    // With the submit thread, it alone drains: the queues' packets reach
    // `held` in its order.
    if async_metal_submit() && !on_submit_thread() {
        match force {
            Force::None => {
                start_submit_worker();
                SUBMIT.wake();
            }
            _ => release_held_sync(force),
        }
        return;
    }
    if lock(&WAITING).is_empty() {
        return;
    }
    match force {
        Force::None if crate::backend::metal::mode().renders() && !async_metal_submit() => {
            RELEASING.nudge_bounded(|| drain_batch(Force::None, RELEASE_BATCH), wake_metal_queues);
        }
        Force::None if crate::backend::metal::mode().renders() => RELEASING.nudge(|| drain_held(Force::None)),
        _ => release_held_sync(force),
    }
}

/// The present must see every ready submission issued before inspecting
/// GPU serials or forcing waits. Immediate page mappings likewise must
/// follow earlier ready submissions, so these callers wait for the drain.
/// So does a forced drain (`Force::All`, or what a present left held).
#[cfg(windows)]
#[track_caller]
fn release_held_sync(force: Force) {
    if crate::backend::metal_shutdown::device_lost() {
        return;
    }
    if async_metal_submit() && !on_submit_thread() {
        // Behind the packets already in the mailbox, as a synchronous
        // drain is behind what was submitted before it.
        start_submit_worker();
        let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::SubmitSync);
        let (done, wait) = std::sync::mpsc::channel();
        if SUBMIT.push(SubmitItem::Drain(force, done), false) {
            let _ = wait.recv();
        }
        return;
    }
    if lock(&WAITING).is_empty() {
        return;
    }
    RELEASING.synchronize(|| drain_held(Force::None), || drain_before_force(force, drain_held, || true));
}

#[cfg(any(windows, test))]
fn drain_before_force(force: Force, mut drain: impl FnMut(Force), may_force: impl FnOnce() -> bool) {
    // A bounded owner can yield with ready producers still in a later line.
    drain(Force::None);
    if !matches!(force, Force::None) && may_force() { drain(force); }
}

/// GPU completion must be able to advance while a queue drain is waiting
/// for staging space. A separate, coalescing wakeup handles guest queues.
#[cfg(windows)]
pub(crate) fn wake_metal_queues() {
    wake_metal_queues_by(submit_events::NUDGE);
}

/// [`wake_metal_queues`] for a completed native command buffer whose CPU
/// wait returned at `returned` (timed while the frame profile is on).
#[cfg(windows)]
pub(crate) fn wake_metal_queues_completed(returned: Option<std::time::Instant>) {
    if let Some(returned) = returned {
        frame_profile::count(FrameCounter::CompletionWakes, 1);
        frame_profile::count(FrameCounter::CompletionWakeUs, returned.elapsed().as_micros() as u64);
        submit_events::mark_completion_wake();
    }
    wake_metal_queues_by(submit_events::COMPLETION);
}

#[cfg(windows)]
fn wake_metal_queues_by(cause: u8) {
    if crate::backend::metal_shutdown::requested() { return; }
    if !async_metal_submit() && lock(&WAITING).is_empty() { return; }
    start_submit_worker();
    SETTLE_REQUESTED.store(true, Ordering::Release);
    SUBMIT.wake_by(cause);
}

/// Wakes the submit thread to commit the open buffer for a waiter on a
/// parked signal (`VICTORY_METAL_CB_COALESCE_V2`); never blocks on the
/// native state.
#[cfg(windows)]
pub(crate) fn nudge_open_flush() {
    if crate::backend::metal_shutdown::requested() { return; }
    start_submit_worker();
    SUBMIT.wake();
}

#[cfg(any(windows, test))]
const RELEASE_BATCH: usize = 8;

#[cfg(windows)]
fn settle_batch() -> bool {
    // Decide to force while owning the drain. An encoder busy when the
    // wake was published could have submitted the producer meanwhile.
    let before = crate::backend::metal_render::latest_submission();
    if before > crate::backend::metal_render::completed_submission() || !lock(&PACER).outstanding() {
        return drain_batch(Force::None, RELEASE_BATCH);
    }
    drain_before_force(Force::Presented, drain_held, || {
        before == crate::backend::metal_render::latest_submission() && lock(&PACER).outstanding()
    });
    false
}

/// The open buffer stays open at a held line's head for a memory wait
/// that passes already (met, or behind a committed flight): the commit orders nothing the pass does not
/// (SUBMIT-REST.md 21.7). A blocked wait still commits it, since its
/// producer may sit in the open buffer. `VICTORY_METAL_FEWER_CUTS=shadow`
/// commits as before and counts the commits the rule leaves out
/// (`fewer_cuts_value`).
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum FewerCuts { On, Shadow }

#[cfg(windows)]
fn fewer_cuts() -> FewerCuts {
    static MODE: std::sync::OnceLock<FewerCuts> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_METAL_FEWER_CUTS").as_deref() {
        Ok("shadow") => FewerCuts::Shadow,
        _ => FewerCuts::On,
    })
}

/// Frame profile only: whether a forced commit of the open buffer at a held
/// line's head (`cb_forced_memory_wait` / `_held_*`) was needed.
/// - A CPU write, copy or fence signal attaches to the queue's newest
///   flight: needed if that is the open buffer (the queue's serial is past
///   the newest commit), else needless (`cb_forced_line_needed` /
///   `cb_forced_line_needless`).
/// - A memory wait: its step before the commit and after it. Passing or
///   behind a committed flight before: needless; blocked before, passing or
///   behind after: unblocked; blocked after, by a recorded or an unrecorded
///   producer. An unrecorded block is followed to the pass that clears it:
///   the committed flight had completed by then, or not (then something
///   else, such as a CPU write of the title, met the value).
#[cfg(windows)]
#[derive(Clone, Copy)]
struct ForcedLine {
    /// The value step before the commit: blocked.
    blocked: bool,
    /// Commits forced on this thread before it (`metal_render::forced_commits`).
    commits: u64,
    /// Not a memory wait: the queue's serial was past the newest commit.
    line_needed: Option<bool>,
}

#[cfg(windows)]
impl ForcedLine {
    fn before(queue: &Queue, front: Option<&Held>, all: bool) -> Option<Self> {
        use crate::backend::metal_render::{forced_commits, latest_submission, pending_memory_wait};
        if !crate::backend::metal_frame_profile::enabled() || all { return None; }
        let (blocked, line_needed) = match front? {
            Held::Value(wait) => (matches!(deferred::value_step(pending_memory_wait(wait), || value_met(wait)), deferred::ValueStep::Block(_)), None),
            _ => (false, Some(queue.metal_submission.load(Ordering::Relaxed) > latest_submission())),
        };
        Some(Self { blocked, commits: forced_commits(), line_needed })
    }

    /// `Some` if the flush committed a buffer; counts a line head's need.
    fn committed(self) -> Option<Self> {
        if crate::backend::metal_render::forced_commits() == self.commits { return None; }
        if let Some(needed) = self.line_needed {
            frame_profile::count(if needed { FrameCounter::CbForcedLineNeeded } else { FrameCounter::CbForcedLineNeedless }, 1);
        }
        Some(self)
    }

    /// The memory wait's step after the commit, and the pass that clears
    /// an unrecorded block a forced commit left.
    fn value_after(queue: &Queue, forced: Option<Self>, step: &deferred::ValueStep) {
        if !crate::backend::metal_frame_profile::enabled() { return; }
        let passes = matches!(step, deferred::ValueStep::Pass | deferred::ValueStep::Behind(_));
        if passes {
            let serial = queue.forced_block.swap(0, Ordering::Relaxed);
            if serial != 0 {
                frame_profile::count(if crate::backend::metal_render::completed_submission() >= serial {
                    FrameCounter::CbForcedValueClearedAfter
                } else {
                    FrameCounter::CbForcedValueClearedBefore
                }, 1);
            }
        }
        let Some(forced) = forced else { return };
        frame_profile::count(match step {
            _ if !forced.blocked => FrameCounter::CbForcedValueNeedless,
            _ if passes => FrameCounter::CbForcedValueUnblocked,
            deferred::ValueStep::Block(submit_events::Block::ValueUnrecorded) => {
                let _ = queue.forced_block.compare_exchange(0, crate::backend::metal_render::latest_submission(),
                    Ordering::Relaxed, Ordering::Relaxed);
                FrameCounter::CbForcedValueBlockedUnrecorded
            }
            _ => FrameCounter::CbForcedValueBlockedRecorded,
        }, 1);
    }
}

/// A held line's head for `VICTORY_METAL_CB_COALESCE_V2`: what it is, the
/// line's newest submission, and whether a write or copy may go to the
/// completion worker (`deferred::front_step` then calls `write_after`).
#[cfg(windows)]
fn coalesce_head(queue: &Queue, front: Option<&Held>, forced: bool, events: bool) -> Option<crate::backend::metal_cb_coalesce::Head> {
    use crate::backend::metal_cb_coalesce::{Front, Head};
    let serial = queue.metal_submission.load(Ordering::Relaxed);
    let latest = crate::backend::metal_render::latest_submission();
    let (front, defers, host_skip_attach) = match front? {
        Held::Value(_) => (Front::Value, false, false),
        Held::MetalWrite { address, what, bytes, host } => {
            let defers = deferred::defers(deferred::Front::of(*what, host.is_some()));
            let skip = if !forced && events && defers
                && crate::backend::metal_cb_overlap::bubble_cut_mode()
                    != crate::backend::metal_cb_overlap::BubbleCutMode::Off
            {
                let len = if *bytes == 4 { 4u64 } else { 8u64 };
                let gpu_reachable = host.is_none()
                    && crate::backend::title_memory::title_memory_resolve(*address, len)
                        != crate::backend::metal_memory::TitleRange::Host;
                crate::backend::metal_cb_overlap::check_host_write_skip_split(serial, latest, gpu_reachable)
            } else {
                false
            };
            (Front::Write, defers, skip)
        }
        Held::MetalCopy { .. } => (Front::Copy, deferred::defers(deferred::Front::Copy), false),
        Held::MetalSignal { .. } => (Front::Signal, false, false),
        _ => return None,
    };
    Some(Head {
        front,
        serial,
        latest,
        attaches: !forced && events && defers && !host_skip_attach,
    })
}

/// The open buffer commit a held line's head needs, by what it is (none:
/// it needs no commit).
#[cfg(windows)]
fn held_commit_site(held: &Held) -> Option<crate::backend::metal_render::ForcedBy> {
    use crate::backend::metal_render::ForcedBy;
    match held {
        Held::Value(_) => Some(ForcedBy::MemoryWait),
        Held::MetalWrite { .. } => Some(ForcedBy::HeldWrite),
        Held::MetalCopy { .. } => Some(ForcedBy::HeldCopy),
        Held::MetalSignal { .. } => Some(ForcedBy::HeldSignal),
        _ => None,
    }
}

#[cfg(windows)]
fn drain_held(force: Force) {
    drain_batch(force, usize::MAX);
}

/// True when a worker should continue from the next FIFO entry. Device
/// loss or a pass with only unmet dependencies does not need a retry.
#[cfg(windows)]
fn drain_batch(force: Force, budget: usize) -> bool {
    drain_lines(&WAITING, force, budget)
}

#[cfg(windows)]
fn drain_lines(lines: &std::sync::Mutex<Vec<usize>>, force: Force, mut budget: usize) -> bool {
    use crate::backend::metal_render::{completed_submission, pending_fence_wait, pending_memory_wait, wait_submission, write_after};
    use submit_events::Block;
    // Passing a front early needs every later command buffer to run after
    // the flight it names.
    let events = submit_events_enabled() && crate::backend::metal_render::submissions_chained();
    // With the null sink (`crate::free_run`) no shader writes the value a
    // memory wait may stand for: when a pass moves nothing and such a wait
    // stopped a line, the next pass lets unmet memory waits through.
    let mut lenient = false;
    loop {
        if tracks_blocks() { submit_events::drain_pass(); }
        let queues = lock(lines).clone();
        let mut moved = false;
        let pass_lenient = std::mem::take(&mut lenient);
        let mut stalled = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            let queue = unsafe { &*(q as *const Queue) };
            let mut held = lock(&queue.held);
            let mut all = force.applies(&held);
            loop {
                if crate::backend::metal_shutdown::device_lost() { return false; }
                // Leave the open buffer open for a memory wait that passes
                // without it.
                let cuts = fewer_cuts();
                let mut keep_open = false;
                if !all && crate::backend::metal_render::open_metal_uncommitted()
                    && let Some(Held::Value(wait)) = held.front()
                    && matches!(deferred::value_step(pending_memory_wait(wait), || value_met(wait)),
                        deferred::ValueStep::Pass | deferred::ValueStep::Behind(_))
                {
                    frame_profile::count(FrameCounter::FewerCutsValue, 1);
                    keep_open = cuts == FewerCuts::On;
                }
                // VICTORY_METAL_CB_COALESCE_V2: a head whose commit orders nothing it does.
                let coalesce = crate::backend::metal_cb_coalesce::mode();
                if !keep_open && coalesce != crate::backend::metal_cb_coalesce::Mode::Off
                    && let Some(head) = coalesce_head(queue, held.front(), all, events)
                {
                    use crate::backend::metal_cb_coalesce::{Cut, note_head};
                    keep_open = matches!(note_head(coalesce, head), Cut::Skip | Cut::Park);
                }
                // A fence wait for a signal parked on the open buffer commits it now.
                if !all && crate::backend::metal_cb_coalesce::parked_any()
                    && let Some(Held::Wait(fence, value)) = held.front()
                    && crate::fence::completed(fence.get()) < *value
                    && crate::backend::metal_cb_coalesce::waits_on(fence.get() as usize, value - 1,
                        crate::backend::metal_cb_coalesce::Waiter::Queue)
                {
                    drop(held);
                    let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::FenceWaiter);
                    crate::backend::metal_render::flush_open_metal(true);
                    drop(forced);
                    held = lock(&queue.held);
                    all = force.applies(&held);
                }
                let mut forced_line = None;
                let mut v3_shadow_open_match = None;
                if !keep_open && let Some(site) = held.front().and_then(held_commit_site) {
                    if matches!(held.front(), Some(Held::MetalWrite { what: Written::GpuTimestamp | Written::SystemTimestamp, .. })) {
                        crate::backend::metal_cb_coalesce_v3::note_ts_held();
                    }
                    if !all && crate::backend::metal_cb_coalesce_v3::mode() == crate::backend::metal_cb_coalesce_v3::Mode::Shadow
                        && crate::backend::metal_render::open_metal_uncommitted()
                        && let Some(Held::Value(wait)) = held.front()
                    {
                        v3_shadow_open_match = crate::backend::metal_render::shadow_probe_open_memory_wait(wait);
                    }
                    let probe = ForcedLine::before(queue, held.front(), all);
                    drop(held);
                    let forced = crate::backend::metal_render::forced_by(site);
                    crate::backend::metal_render::flush_open_metal(true);
                    drop(forced);
                    forced_line = probe.and_then(ForcedLine::committed);
                    held = lock(&queue.held);
                    all = force.applies(&held);
                }
                match held.front() {
                    None => break,
                    Some(Held::Wait(fence, value))
                        if !all && crate::fence::completed(fence.get()) < *value =>
                    {
                        // The flight that signals it runs on the GPU before
                        // anything encoded after it.
                        match events.then(|| pending_fence_wait(fence.get() as usize, *value)).flatten() {
                            Some(serial) => {
                                queue.metal_submission.fetch_max(serial, Ordering::Relaxed);
                                crate::backend::metal_async_queue::depend_on_flight(queue.desc.kind, serial);
                                frame_profile::count(FrameCounter::SubmitPassFence, 1);
                            }
                            None => {
                                blocked_at(Block::Fence);
                                break;
                            }
                        }
                    }
                    Some(Held::Value(wait)) if !all => {
                        let step = deferred::value_step(pending_memory_wait(wait), || value_met(wait));
                        if v3_shadow_open_match.is_some() {
                            crate::backend::metal_cb_coalesce_v3::shadow_verify_after_flush(
                                v3_shadow_open_match,
                                matches!(step, deferred::ValueStep::Behind(_) | deferred::ValueStep::Pass),
                                matches!(step, deferred::ValueStep::Behind(_)),
                            );
                        }
                        ForcedLine::value_after(queue, forced_line, &step);
                        match step {
                            deferred::ValueStep::Behind(serial) => {
                                queue.metal_submission.fetch_max(serial, Ordering::Relaxed);
                                crate::backend::metal_async_queue::depend_on_flight(queue.desc.kind, serial);
                            }
                            deferred::ValueStep::Block(_) if pass_lenient => {
                                crate::backend::metal_async_queue::depend_on_latest(queue.desc.kind);
                                crate::free_run::note_forced_wait(wait.place().0, wait);
                            }
                            deferred::ValueStep::Block(block) => {
                                stalled |= crate::free_run::null_sink();
                                blocked_at(block);
                                break;
                            }
                            deferred::ValueStep::Pass => {}
                        }
                    }
                    Some(_) => {}
                }
                // A CPU write or copy behind the queue's GPU work: the completion
                // worker runs it when that work completes, and later buffers
                // wait for it on the GPU; or the line stops until then.
                let cpu = match held.front() {
                    Some(&Held::MetalWrite { address, what, bytes, host }) =>
                        Some((deferred::Front::of(what, host.is_some()), CpuOp::Write { address, what, bytes }, host)),
                    Some(&Held::MetalCopy { dst, src, len }) => Some((deferred::Front::Copy, CpuOp::Copy { dst, src, len }, None)),
                    _ => None,
                };
                if let Some((front, op, host)) = cpu {
                    let pending = || queue.metal_submission.load(Ordering::Relaxed) > completed_submission();
                    let line = deferred::Line { forced: all, events, defers: deferred::defers(front) };
                    // Only this drainer moves the queue's serial.
                    let serial = queue.metal_submission.load(Ordering::Relaxed);
                    let step = deferred::front_step(front, line, pending, || {
                        crate::backend::metal_async_queue::attached(queue.desc.kind, serial);
                        write_after(serial, op)
                    });
                    if deferred::wanted(front) { deferred::note_step(front, step); }
                    match step {
                        deferred::Step::Deferred => {
                            note_cpu_touch(op);
                            // The producer of its cell for memory waits; a present waits for its flight.
                            if let Some(frame) = host { deferred::host_value_deferred(frame, serial); }
                            held.pop_front();
                            if front == deferred::Front::Timestamp { frame_profile::count(FrameCounter::SubmitPassTimestamp, 1); }
                            note_drained();
                            moved = true;
                            budget -= 1;
                            if budget == 0 { break; }
                            continue;
                        }
                        deferred::Step::Block(block, _) => {
                            blocked_at(block);
                            break;
                        }
                        deferred::Step::Run => {}
                    }
                }
                let packet = held.pop_front().expect("checked the front of the queue");
                // Set under the line's lock: a page mapping that finds the
                // line empty also finds the packet being run.
                let marked = crate::held_sync::mode() != crate::held_sync::Mode::Off;
                if marked { queue.encoding.store(true, Ordering::Release); }
                note_drained();
                // Only this drainer consumes. Metal producers and present
                // markers can append while native encoding or a GPU wait runs.
                // WAITING keeps this queue under RELEASING until we relock.
                let presented = matches!(packet, Held::Presented { .. });
                let mut line = Some(held);
                if matches!(packet, Held::Metal(..) | Held::MetalWrite { .. } | Held::MetalCopy { .. } | Held::MetalSignal { .. } | Held::Presented { .. }) {
                    drop(line.take());
                }
                match packet {
                    // Passed at a present, met or not: after the other lane's work.
                    Held::Wait(..) if all => crate::backend::metal_async_queue::depend_on_latest(queue.desc.kind),
                    Held::Wait(..) => {}
                    Held::Value(wait) => {
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            crate::backend::metal_async_queue::depend_on_latest(queue.desc.kind);
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order) => {
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let held = line.as_ref().expect("host line");
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held.iter().take(waits).all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            host.execute_late(lists, order);
                        } else {
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    Held::Metal(ops, _) if crate::free_run::null_sink() => {
                        run_state_contracts(&ops.state_contract);
                        run_null_ops(&ops);
                    }
                    Held::Metal(ops, prepared) => {
                        run_state_contracts(&ops.state_contract);
                        run_deps_lists(&ops.deps_lists);
                        if !ops.chunks.is_empty()
                            && let Some(m) = crate::backend::metal::backend()
                        {
                            // Compute queues encode on the compute lane (`VICTORY_METAL_ASYNC_COMPUTE_QUEUE`),
                            // but MetalFX upscaling, ray tracing (one bridge fence and
                            // scratch ring) and ambient stand-ins (the helper's cells)
                            // stay on the primary queue.
                            let _lane = crate::backend::metal_async_queue::enter_guest(queue.desc.kind, || {
                                crate::backend::metal_async_queue::first_private(ops.iter().map(crate::backend::metal_render::MetalOp::private))
                            });
                            if let Some(serial) = m.submit_ops_listed_with_deps(&ops.refs(), prepared.as_ref(), ops.list_starts(), &ops.deps_barriers) {
                                queue.metal_submission.store(serial, Ordering::Relaxed);
                            }
                        } else if !ops.deps_barriers.is_empty() {
                            for &ev in &ops.deps_barriers {
                                crate::backend::metal_deps_census::apply_barrier(ev);
                            }
                        }
                    }
                    Held::MetalWrite { address, what, bytes, host } => {
                        {
                            let _stage = frame_profile::scope(FrameStage::FenceWait);
                            let _site = crate::backend::metal_fence_sites::guard(crate::backend::metal_fence_sites::Site::HeldWrite);
                            let serial = queue.metal_submission.load(Ordering::Relaxed);
                            if frame_profile::enabled() && serial > completed_submission() {
                                frame_profile::count(FrameCounter::CpuCopyDrains, 1);
                            }
                            if serial > completed_submission() && deferred::wanted(deferred::Front::of(what, host.is_some())) {
                                count_deferred(DeferCount::HeldWrite);
                            }
                            wait_submission(serial);
                        }
                        if crate::backend::metal_shutdown::device_lost() {
                            if let Some(frame) = host { deferred::host_value_landed(frame); }
                            return false;
                        }
                        crate::held_sync::note_touch(address as usize, bytes);
                        what.write(address as *mut u8, bytes);
                        if let Some(frame) = host { deferred::host_value_landed(frame); }
                    }
                    Held::MetalCopy { dst, src, len } => {
                        {
                            let _stage = frame_profile::scope(FrameStage::FenceWait);
                            let _site = crate::backend::metal_fence_sites::guard(crate::backend::metal_fence_sites::Site::HeldCopy);
                            let serial = queue.metal_submission.load(Ordering::Relaxed);
                            if frame_profile::enabled() && serial > completed_submission() {
                                frame_profile::count(FrameCounter::CpuCopyDrains, 1);
                            }
                            if serial > completed_submission() && deferred::wanted(deferred::Front::Copy) {
                                count_deferred(DeferCount::HeldCopy);
                            }
                            wait_submission(serial);
                        }
                        if crate::backend::metal_shutdown::device_lost() { return false; }
                        crate::held_sync::note_touch(src, len);
                        crate::held_sync::note_touch(dst, len);
                        if crate::texture::committed(src as *const u8, len)
                            && crate::texture::committed(dst as *const u8, len)
                        {
                            // SAFETY: both ranges are committed and the producing GPU work has finished.
                            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::MetalSignal { signal, fence, value } => {
                        let serial = queue.metal_submission.load(Ordering::Relaxed);
                        crate::backend::metal_async_queue::attached(queue.desc.kind, serial);
                        // Parked on the open buffer: a CPU wait registered before it commits that buffer now.
                        // The shadow asks `awaited` under the signal's own reference: the signal may be gone.
                        if signal.send_then_awaited(|signal| crate::backend::metal_render::signal_after(serial, signal, fence, value),
                            || crate::backend::metal_async_cb_keep::shadow_signal(serial, fence, value)) {
                            crate::backend::metal_cb_coalesce::waits_on(fence, value.saturating_sub(1), crate::backend::metal_cb_coalesce::Waiter::Event);
                            let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::FenceWaiter);
                            crate::backend::metal_render::flush_open_metal(true);
                            drop(forced);
                        }
                    }
                    Held::Signal(fence, value) => {
                        if !crate::host::late_signal(fence, value) {
                            crate::fence::set(fence as This, value);
                        }
                    }
                    Held::Presented { frame, planes } => {
                        if !planes.is_empty()
                            && let Some(m) = crate::backend::metal::backend()
                        {
                            let planes: Vec<_> = planes.iter().map(|p| (p.0, p.1 as This)).collect();
                            m.present_planes(&planes, frame);
                        }
                        let mut pacer = lock(&PACER);
                        pacer.submitted(frame, crate::backend::metal_render::latest_submission());
                        pacer.reached(frame);
                        drop(pacer);
                    }
                }
                held = line.unwrap_or_else(|| lock(&queue.held));
                if marked { queue.encoding.store(false, Ordering::Release); }
                if presented { all = force.applies(&held); }
                moved = true;
                budget -= 1;
                if budget == 0 { break; }
            }
            if held.is_empty() {
                // Nothing of the line is queued or being encoded now.
                crate::held_sync::line_emptied(q);
                let mut waiting = lock(lines);
                waiting.retain(|&w| w != q);
                // Release may free a queue as soon as it sees that the
                // queue is absent from WAITING. Drop the last borrow of
                // the queue before publishing its removal.
                drop(held);
            }
            if budget == 0 { return true; }
        }
        if !moved {
            if stalled && !pass_lenient {
                lenient = true;
                continue;
            }
            return false;
        }
    }
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn settle_metal_present() {
    use crate::backend::metal_render::{completed_submission, oldest_pending_submission, pending_memory_wait, pending_fence_wait, wait_submission};
    let profile = crate::backend::metal_render::profiling().then(std::time::Instant::now);
    loop {
        release_held_sync(Force::None);
        if crate::backend::metal_shutdown::device_lost() || lock(&WAITING).is_empty() {
            break;
        }
        let forced = crate::backend::metal_render::forced_by(crate::backend::metal_render::ForcedBy::Settle);
        crate::backend::metal_render::flush_open_metal(true);
        drop(forced);
        // The earliest submission that can move a queue's front: what its
        // memory or fence wait needs, or the producer of its CPU write.
        let serial = RELEASING.synchronize(|| drain_held(Force::None), || {
            let queues = lock(&WAITING).clone();
            queues.into_iter().filter_map(|q| {
                // SAFETY: a live queue: one released is taken off the list under RELEASING.
                let queue = unsafe { &*(q as *const Queue) };
                let held = lock(&queue.held);
                match held.front()? {
                    Held::Value(wait) => pending_memory_wait(wait).map(|(_, serial)| serial)
                        // Arbitrary shader-address writes have no recorded producer.
                        // Recheck after the oldest flight instead of draining all.
                        .or_else(oldest_pending_submission),
                    Held::Wait(fence, value) => pending_fence_wait(fence.get() as usize, *value),
                    Held::MetalWrite { .. } | Held::MetalCopy { .. } => Some(queue.metal_submission.load(Ordering::Relaxed)),
                    _ => None,
                }
            }).filter(|&serial| serial > completed_submission()).min()
        });
        let Some(serial) = serial else { break; };
        // Keep the existing force-at-Present fallback for unsatisfied guest
        // waits, after work already on the GPU has had a chance to satisfy them.
        frame_profile::count(FrameCounter::PresentDrains, 1);
        wait_submission(serial);
    }
    if let Some(start) = profile {
        tracing::info!(wait_us = start.elapsed().as_micros() as u64, "Metal present queue dependencies");
    }
}

/// A present with frames in flight. It waits for the frame
/// [`in_flight_limit`] presents before it, then goes into its queue's line:
/// what the queue still holds (commands behind a write or a wait that need
/// this frame's GPU work) runs first, when that work has finished, and the
/// title records the next frame meanwhile. Other queues that hold work get
/// a mark, so a wait nothing meets is still not kept across frames.
#[cfg(windows)]
fn present_in_flight(this: This, frame: u64, planes: &[(usize, This)]) {
    use crate::backend::metal_present_pace as pace;
    let profile = crate::backend::metal_render::profiling().then(std::time::Instant::now);
    let drains = pace::pace(&PACER, in_flight_limit(), frame, &mut Lines);
    frame_profile::count(FrameCounter::PresentDrains, u64::from(drains));
    let planes = planes.iter().copied().map(PlaneRef::new).collect();
    let behind = {
        let _queues = lock(&PRESENT_LINES);
        let waiting = lock(&WAITING).clone();
        let others = waiting.iter().filter(|&&q| q != this as usize).count();
        // A drainer can reach a marker immediately after it is appended.
        let mut pacer = lock(&PACER);
        for q in waiting.into_iter().filter(|&q| q != this as usize) {
            // Final release holds PRESENT_LINES. If the drainer just
            // emptied this line, publish it in WAITING again with the mark.
            let mut held = lock(&queue(q as This).held);
            let was_empty = held.is_empty();
            held.push_back(Held::Presented { frame, planes: Vec::new() });
            crate::held_sync::line_presented(q);
            if was_empty { mark_waiting(q as This); }
        }
        let line = queue(this);
        let mut held = lock(&line.held);
        let behind = held.front().map(|front| (front.name(), held.len(), line.metal_submission.load(Ordering::Relaxed)));
        held.push_back(Held::Presented { frame, planes });
        crate::held_sync::line_presented(this as usize);
        if behind.is_none() { mark_waiting(this); }
        pacer.presented(frame, 1 + others as u32);
        behind
    };
    if let Some((behind, held, submission)) = behind {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(frame, behind, held, submission, completed = crate::backend::metal_render::completed_submission(),
                "a present goes behind what its queue holds");
        }
    }
    let forced = if on_submit_thread() {
        pace::settle(&PACER, &mut Lines)
    } else {
        wake_metal_queues();
        false
    };
    if let Some(start) = profile {
        tracing::info!(
            frame, wait_us = start.elapsed().as_micros() as u64, drains, forced,
            "Metal present queue dependencies"
        );
    }
}

#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
        #[cfg(windows)]
        metal_submission: AtomicU64::new(0),
        #[cfg(windows)]
        queued: AtomicU64::new(0),
        #[cfg(windows)]
        encoding: AtomicBool::new(false),
        #[cfg(windows)]
        forced_block: AtomicU64::new(0),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    #[cfg(windows)]
    {
        // No drainer can still access a queue absent from WAITING: only
        // the drainer removes it, after its last use, or Release does so
        // under RELEASING. An unrelated queue release need not wait.
        {
            let _queues = lock(&PRESENT_LINES);
            if !lock(&WAITING).contains(&(this as usize)) {
                return object::release_boxed::<Queue>(this);
            }
        }
        // WAITING contains raw queue addresses. Finish any deferred drain
        // before final release can free a queue and discard its packets.
        RELEASING.synchronize(|| drain_held(Force::None), || {
            let _queues = lock(&PRESENT_LINES);
            object::release_boxed::<Queue>(this)
        })
    }
    #[cfg(not(windows))]
    object::release_boxed::<Queue>(this)
}

/// What a command list boundary of one execute borders on, for
/// [`join_lists`].
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListEdge {
    /// A title dispatch; `concurrent` if a compute encoder it heads may be
    /// concurrent.
    Dispatch { concurrent: bool },
    /// A command a title compute encoder takes in between dispatches
    /// (a skin fill, or a value write under
    /// `VICTORY_METAL_WRITE_BUFFER_IN_CS`).
    Within,
    /// A UAV barrier: it orders the boundary, and a compute encoder takes it.
    Barrier,
    /// A command `submit_metal` may drop (a memory wait or copy), so it
    /// may not end a compute encoder.
    Droppable,
    /// Anything else: it ends a compute encoder.
    Other,
}

/// The commands of one execute's lists, in order, with `barrier()` between
/// two lists wherever their dispatches could share one concurrent compute
/// encoder: the last command of the first that is not [`ListEdge::Within`]
/// and the first of the second are both dispatches, and a dispatch since the
/// last [`ListEdge::Other`] may head a concurrent encoder. Before the first
/// list the encoder's head is unknown, so it may. A serial encoder drops a
/// barrier it gets (`fill_compute_pass_plan`). The count of barriers put in.
#[cfg(any(windows, test))]
fn join_lists<T>(lists: impl IntoIterator<Item = std::sync::Arc<Vec<T>>>, barrier: impl Fn() -> T, edge: impl Fn(&T) -> ListEdge) -> (Vec<std::sync::Arc<Vec<T>>>, u64) {
    let is_dispatch = |edge: Option<ListEdge>| matches!(edge, Some(ListEdge::Dispatch { .. }));
    let mut ops = Vec::new();
    let mut barriers = 0;
    let mut concurrent_run = true;
    let mut last = None;
    for list in lists {
        let first = list.iter().map(&edge).find(|edge| *edge != ListEdge::Within);
        if concurrent_run && is_dispatch(first) && is_dispatch(last) {
            ops.push(std::sync::Arc::new(vec![barrier()]));
            barriers += 1;
        }
        for op in list.iter() {
            let kind = edge(op);
            if kind != ListEdge::Within { last = Some(kind); }
            match kind {
                ListEdge::Dispatch { concurrent } => concurrent_run |= concurrent,
                ListEdge::Within | ListEdge::Barrier | ListEdge::Droppable => {}
                ListEdge::Other => concurrent_run = false,
            }
        }
        ops.push(list);
    }
    (ops, barriers)
}

/// `per_title` (one entry per title list) aligned to `joined`, the lists
/// [`join_lists`] made of `titles`: the barrier lists it put in get `None`.
/// `titles` empty (no join happened): `per_title` as is.
#[cfg(any(windows, test))]
fn align_to_joined<T, D>(titles: &[std::sync::Arc<Vec<T>>], joined: &[std::sync::Arc<Vec<T>>], per_title: Vec<Option<D>>) -> Vec<Option<D>> {
    if titles.is_empty() || joined.len() == per_title.len() {
        return per_title;
    }
    let mut per_title = per_title.into_iter();
    let mut next = 0;
    joined.iter().map(|list| {
        if titles.get(next).is_some_and(|title| std::sync::Arc::ptr_eq(title, list)) {
            next += 1;
            per_title.next().flatten()
        } else {
            None
        }
    }).collect()
}

/// The Metal commands of an execute's lists. With concurrent title compute
/// (`VICTORY_METAL_CONCURRENT_CS` unset, `1` or `2`) a UAV barrier separates
/// two lists whose dispatches meet at the boundary inside a run that may be
/// encoded concurrent: a title may rely on it, and the encoder otherwise
/// lets them overlap. With `0` (or the diagnostic mode 3) the lists are
/// concatenated, as before.
#[cfg(windows)]
fn execute_ops(titles: &[This]) -> Vec<std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>> {
    execute_ops_keeping(titles, None)
}

/// [`execute_ops`]; `kept`: also each title list's own commands, so a
/// per-title snapshot can be aligned to the joined lists ([`align_to_joined`]).
#[cfg(windows)]
fn execute_ops_keeping(
    titles: &[This],
    mut kept: Option<&mut Vec<std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>>>,
) -> Vec<std::sync::Arc<Vec<crate::backend::metal_render::MetalOp>>> {
    use crate::backend::metal_render::{MetalOp, cs_list_boundary_barriers, cs_may_head_concurrent, note_cs_list_boundary_barriers};
    let commands = titles.iter().map(|&list| crate::list::metal_commands(list));
    if titles.len() < 2 || !cs_list_boundary_barriers() {
        return commands.collect();
    }
    let commands = commands.inspect(|ops| {
        if let Some(kept) = kept.as_deref_mut() {
            kept.push(std::sync::Arc::clone(ops));
        }
    });
    let keep_writes = crate::backend::metal_write_in_cs::enabled();
    let (ops, barriers) = join_lists(commands, || MetalOp::UavBarrier(crate::backend::metal_submit_plan::BarrierScope::all()), |op| match op {
        MetalOp::Compute(cmd) => ListEdge::Dispatch { concurrent: cs_may_head_concurrent(cmd) },
        op => execute_edge(op, keep_writes),
    });
    note_cs_list_boundary_barriers(barriers);
    ops
}

/// [`execute_ops`]'s [`ListEdge`] of a command other than a dispatch, with
/// `VICTORY_METAL_WRITE_BUFFER_IN_CS` as `keep_writes`.
#[cfg(windows)]
fn execute_edge(op: &crate::backend::metal_render::MetalOp, keep_writes: bool) -> ListEdge {
    use crate::backend::metal_render::{MetalOp, may_keep_write};
    match op {
        MetalOp::SkinFill(_) => ListEdge::Within,
        // A kept value write does not end the encoder: the dispatches before
        // it still head the run, so a dispatch after it meeting the next
        // list gets its barrier. The lists hold it as recorded (`Write`).
        MetalOp::Write { .. } | MetalOp::WriteBuffer { .. } if keep_writes && may_keep_write(op) => ListEdge::Within,
        MetalOp::UavBarrier(_) => ListEdge::Barrier,
        MetalOp::Wait(_) | MetalOp::CopyMemory { .. } => ListEdge::Droppable,
        _ => ListEdge::Other,
    }
}

/// Submits the lists on their guest queue. A queue that waits for a fence
/// keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Execute);
    if lists.is_null() {
        return;
    }
    #[cfg(windows)]
    if crate::backend::metal::mode().renders() {
        // SAFETY: the title passes `count` lists.
        let titles = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if !this.is_null() {
            // `VICTORY_METAL_DEPS_CENSUS`: list boundary barriers add lists, so
            // the per-title snapshots follow the joined lists.
            let mut kept = Vec::new();
            let census = crate::backend::metal_deps_census::enabled();
            let ops = execute_ops_keeping(titles, census.then_some(&mut kept));
            let contracts = execute_state_contracts(titles);
            let deps = align_to_joined(&kept, &ops, execute_deps_barriers(titles));
            submit_metal_with_contract(this, ops, contracts, deps);
        }
        return;
    }
    #[cfg(windows)]
    if let Some(m) = crate::backend::metal::backend() {
        // SAFETY: the title passes `count` lists.
        let titles = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        run_state_contracts(&execute_state_contracts(titles));
        let ops = execute_ops(titles);
        let refs: Vec<_> = ops.iter().flat_map(|ops| ops.iter()).collect();
        let list_starts: Vec<_> = ops.iter().scan(0, |at, list| Some(std::mem::replace(at, *at + list.len()))).skip(1).collect();
        if let Some(serial) = m.submit_ops_listed(&refs, None, &list_starts) {
            crate::backend::metal_render::wait_submission(serial);
        }
    }
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (72 bytes on Xbox Series X|S:
/// token, resource count, ppResources, then 48 bytes of color-space/rect/blend fields).
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _rest: [u64; 6],
}
const _: () = assert!(size_of::<Plane>() == 72);
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with console sync settings, ordered after the queue's work.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if !this.is_null() && crate::backend::metal::mode().renders() {
        enqueue_metal_packets(this, vec![MetalPacket::MetalSignal { signal: crate::fence::MetalSignal::new(fence, value), fence: fence as usize, value }]);
        return S_OK;
    }
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || Held::Signal(fence as usize, value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if !this.is_null() && async_metal_submit() {
        if waits() { enqueue_metal_packets(this, vec![MetalPacket::Wait(crate::fence::FenceRef::new(fence), value)]); }
        return S_OK;
    }
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push_back(Held::Wait(crate::fence::FenceRef::new(fence), value));
                mark_waiting(this);
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        crate::note_write(at as usize, bytes, 1);
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Enables per-present and per-call counters for live runtime measurements.
pub fn live_stats() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_LIVE_STATS").is_some_and(|v| v == "1"))
}

/// T8: present-to-present times, p50/p95/max every 64 frames.
fn frame_interval(frame: u64) {
    use std::sync::Mutex;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static TIMES: Mutex<Vec<f64>> = Mutex::new(Vec::new());
    let now = std::time::Instant::now();
    let elapsed = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now).map(|before| now.duration_since(before));
    if live_stats() {
        tracing::info!(frame, interval_ns = ?elapsed.map(|time| time.as_nanos()), "PresentX frame interval");
    }
    let Some(elapsed) = elapsed else {
        return;
    };
    let mut times = TIMES.lock().unwrap_or_else(|e| e.into_inner());
    times.push(elapsed.as_secs_f64() * 1000.0);
    if times.len() >= 64 {
        times.sort_by(f64::total_cmp);
        let at = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
        tracing::info!(
            frame,
            p50_ms = format!("{:.1}", at(0.5)),
            p95_ms = format!("{:.1}", at(0.95)),
            max_ms = format!("{:.1}", at(1.0)),
            "T8 present-to-present over the last 64 frames"
        );
        times.clear();
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// 1-based `PresentX` frame number currently being recorded on the title thread.
#[cfg(windows)]
pub(crate) fn current_title_frame() -> u64 {
    FRAMES.load(Ordering::Relaxed).saturating_add(1)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    // The free run's interval and blocked times end here; this present's
    // own time counts toward the next one (`crate::free_run`).
    #[cfg(windows)]
    crate::free_run::title_present(FRAMES.load(Ordering::Relaxed) + 1, crate::backend::metal_render::three_d_frame_count());
    #[cfg(windows)]
    let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::Present);
    #[cfg(windows)]
    let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Present);
    // Ends the profiled frame when it drops, on every return path.
    #[cfg(windows)]
    let mut frame_profile =
        (crate::backend::metal::mode().is_on() && !async_metal_submit()).then(crate::backend::metal_frame_profile::present);
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if crate::host::late() && !crate::host::late_free_present() {
        crate::host::settle_for_present();
        release_held_sync(Force::None);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held_sync(Force::None);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames. With frames in flight
    // the present goes behind it instead ([`present_in_flight`]).
    #[cfg(windows)]
    let in_flight = !this.is_null()
        && crate::backend::metal::mode().renders()
        && forces()
        && in_flight_limit() != 0;
    // With the submit thread, the present's settle runs there, in order.
    #[cfg(windows)]
    if !in_flight && !async_metal_submit() {
        if crate::backend::metal::mode().renders() && forces() {
            settle_metal_present();
        }
        release_held_sync(if forces() { Force::All } else { Force::None });
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    if let Some(profile) = frame_profile.as_mut() {
        profile.set_frame(frame);
    }
    #[cfg(windows)]
    if crate::backend::metal::mode().is_on() {
        crate::backend::metal_telemetry::finish_frame(frame);
        crate::backend::metal_host_relief::frame_end();
        crate::draw::metal_zero_line(frame);
        crate::backend::metal::begin_pso_frame(frame.saturating_add(1));
    }
    frame_interval(frame);
    #[cfg(windows)]
    crate::held_sync::frame(frame);
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
            let [given, off, exports] = victory_shader::emit::early_depth_counts();
            if given + off + exports > 0 {
                tracing::info!(given, off, exports, "early depth requests in translated pixel shaders");
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    if crate::backend::metal::mode().renders()
        && (async_metal_submit() || (planes > 0 && !plane_parameters.is_null()))
        && let Some(m) = crate::backend::metal::backend()
    {
        if !plane_parameters.is_null() && (frame == 1 || frame == 150) {
            // SAFETY: inspect raw words of plane_parameters to confirm struct stride.
            let raw = unsafe { std::slice::from_raw_parts(plane_parameters.cast::<u64>(), (planes as usize * 6).min(16)) };
            tracing::info!(
                frame,
                planes,
                raw = ?raw.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>(),
                "Metal PresentX planes"
            );
        }
        // SAFETY: the title passes `planes` `D3D12XBOX_PRESENT_PLANE_PARAMETERS` structs.
        let slice = if plane_parameters.is_null() || planes == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(plane_parameters, (planes as usize).min(4)) }
        };
        let mut resources = Vec::with_capacity(slice.len());
        for (index, p) in slice.iter().enumerate() {
            if p.count > 0 && !p.resources.is_null() {
                // SAFETY: `p.resources` holds `p.count` resource pointers.
                let res = unsafe { *p.resources };
                if !res.is_null() {
                    resources.push((index, res));
                }
            }
        }
        if crate::backend::metal_ui_draw_dump::active()
            || crate::backend::metal_prompt_replace::tracking_plane1()
        {
            let plane_id = |slot: usize| -> Option<crate::backend::metal_ui_draw_dump::PlaneIdentity> {
                let &(_, res) = resources.iter().find(|(s, _)| *s == slot)?;
                let (guest_address, width, height, dxgi_format) = crate::resource::texture_memory(res)
                    .map_or((0, 0, 0, 0), |(addr, desc)| {
                        (addr as u64, desc.width, desc.height, desc.format)
                    });
                Some(crate::backend::metal_ui_draw_dump::PlaneIdentity {
                    resource_key: res as usize,
                    guest_address,
                    width,
                    height,
                    dxgi_format,
                })
            };
            let p1 = plane_id(1);
            if crate::backend::metal_ui_draw_dump::active() {
                crate::backend::metal_ui_draw_dump::on_present(frame, plane_id(0), p1);
            }
            if crate::backend::metal_prompt_replace::tracking_plane1() {
                crate::backend::metal_prompt_replace::on_present(p1);
            }
        }
        if async_metal_submit() {
            start_submit_worker();
            let queue = (!this.is_null()).then(|| QueueRef::new(this));
            {
                let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::PresentQueue);
                let ticket = crate::held_sync::present_ticket();
                SUBMIT.push(SubmitItem::Present { queue, resources: PresentResources::new(&resources), frame, in_flight, ticket }, true);
            }
            // Host value writes of earlier frames land before the title goes on.
            let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::HostValues);
            deferred::wait_host_values(frame);
        } else if in_flight {
            present_in_flight(this, frame, &resources);
        } else if !resources.is_empty() {
            m.present_planes(&resources, frame);
        }
        if !async_metal_submit() { deferred::finish_frame(frame); }
        return S_OK;
    }
    #[cfg(windows)]
    if in_flight {
        // No plane to show: the frame still ends here for what queues hold.
        present_in_flight(this, frame, &[]);
        if !async_metal_submit() { deferred::finish_frame(frame); }
        return S_OK;
    }
    #[cfg(windows)]
    if planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let resource = unsafe { *plane.resources }
        && let Some(texture) = crate::resource::host_resource(resource)
        && !crate::host::null_gpu()
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        let shown = host.present(texture, state, frame);
        crate::resource::host_transition(resource, state);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    #[cfg(not(windows))]
    let _ = (this, planes, plane_parameters);
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run.
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::PageMap);
    let _call = crate::free_run::xmem::call(crate::free_run::xmem::Kind::PageCopy);
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = match count {
        0 => &[][..],
        // SAFETY: the title passes `count` batches.
        _ => unsafe { std::slice::from_raw_parts(batches, count as usize) },
    };
    let map_all = || match crate::resource::page_batch_mapper().filter(|_| remap_batch()) {
        Some(batch) => batch(&mut |map| map_batches(batches, pool, pool_pages, map)),
        None => map_batches(batches, pool, pool_pages, &mut |to, from, len| map(to, from, len)),
    };
    #[cfg(windows)]
    let ok = if crate::backend::metal::mode().renders() { page_map_sync(this, batches, map_all) } else { map_all() };
    #[cfg(not(windows))]
    let ok = {
        let _ = this;
        map_all()
    };
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

/// Why the submit side is not quiet: an item in the mailbox, a held line,
/// or the worker between taking an item and coming back for the next.
#[cfg(windows)]
fn submit_left() -> Option<crate::held_sync::Left> {
    quiet_state(&lock(&SUBMIT.state))
}

/// [`submit_left`] for a mailbox state already locked (then `WAITING`, the
/// order `at_metal_retirement_boundary` takes them in).
#[cfg(windows)]
fn quiet_state(state: &MailboxState<SubmitItem>) -> Option<crate::held_sync::Left> {
    crate::held_sync::release_left(!state.items.is_empty(), !lock(&WAITING).is_empty(), state.busy)
}

/// A page mapping (`map`, its result returned) after what the queue
/// `this` was given before is encoded. Unless `crate::held_sync` lets it
/// skip, every queue's ready work is (`release_held_sync`), as always.
#[cfg(windows)]
fn page_map_sync(this: This, batches: &[PageBatch], map: impl FnOnce() -> bool) -> bool {
    // The drain phase ends where the mapping begins.
    let drain = crate::free_run::xmem::phase(crate::free_run::xmem::Phase::Drain);
    let map = move || {
        drop(drain);
        map()
    };
    page_map_drain(this, batches, map).unwrap_or_else(|map| map())
}

/// [`page_map_sync`]'s wait: `Ok` when `range` mapped already, in the
/// same step as its check.
#[cfg(windows)]
fn page_map_drain<F: FnOnce() -> bool>(this: This, batches: &[PageBatch], map: F) -> Result<bool, F> {
    use crate::held_sync::{self as held, Left, Mode, Site, Skips};
    let mode = held::mode();
    if mode == Mode::Off || !async_metal_submit() || on_submit_thread() {
        release_held_sync(Force::None);
        return Err(map);
    }
    let busy = submit_left();
    if busy.is_none() { held::quiet(Site::PageMap); }
    if mode == Mode::Range {
        let mut us = 0;
        let (mapped, wait) = held::range_page_map(held::range(), &page_ranges(batches), map, || {
            let start = std::time::Instant::now();
            release_held_sync(Force::None);
            us = start.elapsed().as_micros() as u64;
        });
        held::range_decided(wait);
        if wait.is_none() { held::skipped(Site::PageMap); } else { held::page_map_waited(None, Some((wait, false)), us); }
        return Ok(mapped);
    }
    // Shadow: the range decision, made and counted, checked while it waits.
    let ranges = (mode == Mode::Shadow).then(|| page_ranges(batches));
    let range_wait = ranges.as_deref().map(|ranges| {
        let wait = held::range().decide(ranges);
        held::range_decided(wait);
        wait
    });
    let range_skip = range_wait.is_some_and(|wait| wait.is_none());
    let left = if mode == Mode::Strict {
        busy
    } else if this.is_null() {
        Some(Left::NoQueue)
    } else {
        let line = queue(this);
        // Counted before the line is looked at: an item leaves the count
        // only once its packets are in the line.
        let queued = line.queued.load(Ordering::Acquire);
        let held = lock(&line.held);
        held::page_map_left(queued, !held.is_empty(), line.encoding.load(Ordering::Acquire))
    };
    if left.is_none() {
        held::skipped(Site::PageMap);
        if mode != Mode::Shadow { return Err(map); }
    }
    let skips = Skips { on: left.is_none(), range: range_skip };
    let armed = (skips.on || skips.range).then(|| held::arm(ranges.unwrap_or_else(|| page_ranges(batches))));
    let start = std::time::Instant::now();
    release_held_sync(Force::None);
    let touched = armed.is_some_and(|id| held::disarm(Site::PageMap, id, skips));
    held::page_map_waited(left, range_wait.map(|wait| (wait, touched)), start.elapsed().as_micros() as u64);
    Err(map)
}

/// The destination ranges `batches` change (all but kind 3), joined where adjacent.
#[cfg(any(windows, test))]
fn page_ranges(batches: &[PageBatch]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for b in batches.iter().filter(|b| !b.ranges.is_null()) {
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            if r.kind != 3 && len != 0 {
                match out.last_mut() {
                    Some(last) if (last.0 + last.1) as u64 == at => last.1 += len as usize,
                    _ => out.push((at as usize, len as usize)),
                }
            }
            at += len;
        }
    }
    out
}

/// Whether one call's page mappings hold title memory still once, for all
/// of them (`VICTORY_REMAP_BATCH=1`; off by default). From
/// soldsawn/victory-nvidia-8gb a0c13526.
///
/// The runtime maps page by page (`map_alias`), and each page took the
/// lock that keeps reads of title memory in place from meeting a change of
/// mapping (`crate::watch::title_memory_remapping_range`) on its own: about
/// 850 takings a frame while the world streams in, each one waiting until
/// every read in place under way is done (a texture refresh holds it for
/// its hash and detile: `crate::texture`). With the switch the runtime
/// takes it once for the call (`resource::use_page_batch_mapper`), and each
/// page finds it held by its own thread: the title waits for the readers
/// once a call. Readers wait for the whole batch instead.
fn remap_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_BATCH").is_some_and(|v| v == "1"))
}

/// Maps `batches` with `map` (`(to, from, len)`, `from` 0 unmaps), as
/// [`copy_page_mappings`] does. False if a mapping failed.
fn map_batches(
    batches: &[PageBatch],
    pool: u64,
    pool_pages: u32,
    map: &mut dyn FnMut(u64, u64, u64) -> bool,
) -> bool {
    let mut ok = true;
    for b in batches {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        note_page_ranges(ranges);
        let mut at = b.destination;
        let mut i = 0;
        while i < ranges.len() {
            let r = &ranges[i];
            // Copies of consecutive pool pages to
            // consecutive addresses are one mapping (one view).
            // A one-page constant range is a one-page copy.
            let copy = |r: &PageRange| r.kind == 0 || (r.kind == 1 && r.count == 1);
            let mut count = r.count;
            let mut kind = r.kind;
            let mut next = i + 1;
            if copy(r) {
                while let Some(n) = ranges.get(next)
                    && copy(n)
                    && r.start.checked_add(count) == Some(n.start)
                {
                    count += n.count;
                    kind = 0;
                    next += 1;
                }
            }
            let r = &PageRange { kind, start: r.start, count };
            i = next;
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    ok
}


/// `VICTORY_VM_CENSUS=1`: the shapes of the title's page copies, every
/// 64th batch: ranges and pages by kind, and kind-0 ranges that continue
/// the previous one (consecutive pool pages at consecutive addresses).
fn note_page_ranges(ranges: &[PageRange]) {
    use std::sync::atomic::AtomicU64;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static N: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_VM_CENSUS").is_some_and(|v| v == "1")) { return; }
    let mut previous: Option<&PageRange> = None;
    for r in ranges {
        let kind = (r.kind as usize).min(3);
        N[kind * 2].fetch_add(1, Ordering::Relaxed);
        N[kind * 2 + 1].fetch_add(u64::from(r.count), Ordering::Relaxed);
        let copy = |r: &PageRange| r.kind == 0 || (r.kind == 1 && r.count == 1);
        if copy(r) && previous.is_some_and(|p| copy(p) && p.start.checked_add(p.count) == Some(r.start)) {
            N[8].fetch_add(1, Ordering::Relaxed);
        }
        previous = Some(r);
    }
    if N[9].fetch_add(1, Ordering::Relaxed).is_multiple_of(64) {
        let v: Vec<u64> = N.iter().map(|n| n.load(Ordering::Relaxed)).collect();
        tracing::info!(
            copy_ranges = v[0], copy_pages = v[1], constant_ranges = v[2], constant_pages = v[3],
            unmap_ranges = v[4], unmap_pages = v[5], other_ranges = v[6], continuing_copies = v[8], batches = v[9],
            "page mapping shapes since the start"
        );
    }
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    /// Class 2 of `backend::metal_invalid_writes`: timestamps are written on
    /// the CPU, also for a failed flight, and never run backwards.
    #[test]
    fn gpu_timestamps_written_on_the_cpu_are_monotonic() {
        let mut cell = [0u64; 2];
        super::Written::GpuTimestamp.write(cell.as_mut_ptr().cast(), 8);
        std::thread::sleep(std::time::Duration::from_millis(1));
        super::Written::GpuTimestamp.write(cell[1..].as_mut_ptr().cast(), 8);
        assert!(cell[1] >= cell[0] && cell[1] != 0, "{cell:?}");
    }

    use super::*;
    use crate::object::slot;

    #[test]
    fn page_ranges_join_changed_runs_and_leave_kept_pages_out() {
        let first = [
            PageRange { kind: 0, start: 0, count: 2 },
            PageRange { kind: 2, start: 0, count: 1 },
            PageRange { kind: 3, start: 0, count: 4 },
            PageRange { kind: 1, start: 7, count: 1 },
        ];
        let second = [PageRange { kind: 2, start: 0, count: 1 }];
        let base = 0x4000_0000u64;
        let batches = [
            PageBatch { destination: base, count: first.len() as u32, ranges: first.as_ptr() },
            PageBatch { destination: base + 8 * PAGE, count: 1, ranges: second.as_ptr() },
            PageBatch { destination: 0, count: 3, ranges: std::ptr::null() },
        ];
        let page = PAGE as usize;
        assert_eq!(page_ranges(&batches), [(base as usize, 3 * page), (base as usize + 7 * page, 2 * page)]);
    }

    /// `d` a dispatch that may head a concurrent encoder, `n` one that
    /// cannot, `s` a skin fill, `v` a value write a compute encoder keeps
    /// (`VICTORY_METAL_WRITE_BUFFER_IN_CS`), `b` a UAV barrier, `m` a memory
    /// wait or copy, `w` anything else.
    fn joined(lists: &[&str], boundary: bool) -> (String, u64) {
        let lists = lists.iter().map(|list| list.chars().collect::<Vec<_>>());
        if !boundary {
            return (lists.flatten().collect(), 0);
        }
        let (ops, barriers) = join_lists(lists.map(std::sync::Arc::new), || 'B', |op| match *op {
            'd' => ListEdge::Dispatch { concurrent: true },
            'n' => ListEdge::Dispatch { concurrent: false },
            's' | 'v' => ListEdge::Within,
            'b' => ListEdge::Barrier,
            'm' => ListEdge::Droppable,
            _ => ListEdge::Other,
        });
        (ops.iter().flat_map(|ops| ops.iter()).collect(), barriers)
    }

    #[test]
    fn per_title_snapshots_follow_the_joined_lists() {
        // E13 review: a list boundary barrier is a list of its own; the
        // titles' snapshots must stay on their own lists.
        let titles: Vec<_> = ["dd", "dd", "w", "d"].iter().map(|l| std::sync::Arc::new(l.chars().collect::<Vec<_>>())).collect();
        let (joined, barriers) = join_lists(titles.iter().cloned(), || 'B', |op| match *op {
            'd' => ListEdge::Dispatch { concurrent: true },
            _ => ListEdge::Other,
        });
        assert_eq!(barriers, 1);
        assert_eq!(joined.len(), 5);
        let aligned = align_to_joined(&titles, &joined, vec![Some(0), Some(1), None, Some(3)]);
        assert_eq!(aligned, vec![Some(0), None, Some(1), None, Some(3)]);
        // The same list twice in one execute.
        let twice = vec![titles[0].clone(), titles[0].clone()];
        let (joined, _) = join_lists(twice.iter().cloned(), || 'B', |_| ListEdge::Dispatch { concurrent: true });
        assert_eq!(align_to_joined(&twice, &joined, vec![Some(7), Some(8)]), vec![Some(7), None, Some(8)]);
        // No join: as is.
        assert_eq!(align_to_joined::<char, u8>(&[], &joined, vec![Some(1)]), vec![Some(1)]);
    }

    #[test]
    fn list_boundary_barriers_go_only_where_dispatches_meet() {
        // Modes 1 and 2: between dispatches, also across skin fills and
        // empty lists.
        assert_eq!(joined(&["dd", "dd"], true), ("ddBdd".into(), 1));
        assert_eq!(joined(&["ds", "sd", "d"], true), ("dsBsdBd".into(), 2));
        assert_eq!(joined(&["d", "", "d"], true), ("dBd".into(), 1));
        // Already ordered, or not two dispatches: nothing is added.
        assert_eq!(joined(&["db", "d"], true), ("dbd".into(), 0));
        assert_eq!(joined(&["d", "bd"], true), ("dbd".into(), 0));
        assert_eq!(joined(&["dw", "d", "wd"], true), ("dwdwd".into(), 0));
        assert_eq!(joined(&["", "d"], true), ("d".into(), 0));
        assert_eq!(joined(&["s", "d"], true), ("sd".into(), 0));
        assert_eq!(joined(&["dm", "d"], true), ("dmd".into(), 0));
        // Only a run that may be encoded concurrent gets them: its head is a
        // dispatch at or before the boundary, back to the last command that
        // ends an encoder (unknown before the first list).
        assert_eq!(joined(&["wnn", "nn"], true), ("wnnnn".into(), 0));
        assert_eq!(joined(&["wn", "dn"], true), ("wndn".into(), 0));
        assert_eq!(joined(&["wnbn", "n"], true), ("wnbnn".into(), 0));
        assert_eq!(joined(&["wd", "n", "n"], true), ("wdBnBn".into(), 2));
        assert_eq!(joined(&["wdbn", "sn"], true), ("wdbnBsn".into(), 1));
        assert_eq!(joined(&["wdmn", "n"], true), ("wdmnBn".into(), 1));
        assert_eq!(joined(&["wd", "w", "nn", "n"], true), ("wdwnnn".into(), 0));
        assert_eq!(joined(&["nn", "nn"], true), ("nnBnn".into(), 1));
        // `0` or mode 3: the lists are concatenated as before.
        assert_eq!(joined(&["dd", "dd", "ds", "sd"], false), ("dddddssd".into(), 0));
    }

    #[test]
    fn joined_recordings_share_the_original_ops() {
        use std::sync::Arc;
        // No Clone implementation: joining must move only Arc owners.
        struct Op(u8);
        let first = Arc::new(vec![Op(1), Op(2)]);
        let second = Arc::new(vec![Op(3)]);
        let (joined, barriers) = join_lists([first.clone(), second.clone(), first.clone()], || Op(0), |_| ListEdge::Dispatch { concurrent: true });
        assert_eq!(barriers, 2);
        assert!(Arc::ptr_eq(&joined[0], &first));
        assert!(Arc::ptr_eq(&joined[2], &second));
        assert!(Arc::ptr_eq(&joined[4], &first));
        let mut batch = CommandBatch::default();
        assert!(batch.is_empty());
        batch.begin_list();
        batch.range(&joined[0], 0..2);
        batch.push(Op(0));
        batch.begin_list();
        batch.begin_list();
        batch.range(&joined[2], 0..1);
        batch.push(Op(0));
        batch.begin_list();
        batch.range(&joined[4], 0..2);
        assert_eq!(batch.list_starts(), [3, 5]);
        drop(joined);
        assert!(!batch.is_empty());
        let actual: Vec<_> = batch.iter().collect();
        assert_eq!(actual.iter().map(|op| op.0).collect::<Vec<_>>(), [1, 2, 0, 3, 0, 1, 2]);
        assert!(std::ptr::eq(actual[0], &first[0]));
        assert!(std::ptr::eq(actual[5], &first[0]));
        assert!(std::ptr::eq(actual[3], &second[0]));
    }

    #[cfg(windows)]
    #[test]
    fn metal_packets_join_and_filter_without_copying_ops() {
        use crate::backend::metal_render::MetalOp;
        use crate::list::ValueWait;
        use std::sync::Arc;
        let wait = || MetalOp::Wait(ValueWait::new(0x1000, 3, 1, true));
        let marker = |resource| MetalOp::DepthToNative { resource };
        let first = Arc::new(vec![wait(), marker(1), wait(), marker(2), MetalOp::CopyMemory { dst: 0, src: 1, len: 4 }]);
        let second = Arc::new(vec![marker(3), wait()]);
        // Single unfiltered recording: one packet and one shared range.
        let single = Arc::new(vec![marker(4), marker(5)]);
        let packets = metal_packets([single.clone()], false);
        let [MetalPacket::Metal(batch, None)] = packets.as_slice() else { panic!("one GPU segment") };
        assert_eq!(batch.chunks.len(), 1);
        assert!(batch.iter().zip(single.iter()).all(|(a, b)| std::ptr::eq(a, b)));

        // VICTORY_QUEUE_WAIT=0: waits and no-op copies are dropped, but the
        // surrounding GPU commands still share one submission and its order.
        let packets = metal_packets([first.clone(), second.clone(), first.clone()], false);
        let [MetalPacket::Metal(batch, None)] = packets.as_slice() else { panic!("one joined GPU segment") };
        let expected: Vec<_> = [first.as_ref(), second.as_ref(), first.as_ref()].into_iter()
            .flatten().filter(|op| !matches!(op, MetalOp::Wait(_) | MetalOp::CopyMemory { .. })).collect();
        let actual: Vec<_> = batch.iter().collect();
        assert_eq!(actual.len(), expected.len());
        assert!(actual.into_iter().zip(expected).all(|(a, b)| std::ptr::eq(a, b)));

        // Enabling waits cuts that same stream at exactly the original waits.
        let packets = metal_packets([first.clone(), second.clone()], true);
        let [MetalPacket::Value(_), MetalPacket::Metal(a, None), MetalPacket::Value(_), MetalPacket::Metal(b, None), MetalPacket::Value(_)] = packets.as_slice()
            else { panic!("GPU segments separated by three waits") };
        let a: Vec<_> = a.iter().collect();
        let b: Vec<_> = b.iter().collect();
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 2);
        assert!(std::ptr::eq(a[0], &first[1]));
        assert!(std::ptr::eq(b[0], &first[3]));
        assert!(std::ptr::eq(b[1], &second[0]));
    }

    #[test]
    fn should_push_deps_range_skips_empty_pre_wait_slice() {
        assert!(!should_push_deps_range(0, 0, false));
        assert!(!should_push_deps_range(5, 5, false));
        assert!(should_push_deps_range(0, 1, false));
        assert!(should_push_deps_range(0, 0, true));
        assert!(should_push_deps_range(2, 5, true));
    }

    #[cfg(windows)]
    #[test]
    fn metal_packets_with_deps_no_empty_pre_wait_packet_and_zero_carried_bad() {
        use crate::backend::metal_deps_census::{BarrierEvent, BarrierKind, ListBarriers};
        use crate::backend::metal_render::MetalOp;
        use crate::backend::metal_state_contract::{
            Access, Counts, Event, ListEvents, RENDER_TARGET, SubresourceRange, Table,
        };
        use crate::list::ValueWait;
        use std::sync::Arc;

        // List starts with `MetalOp::Wait(...)` followed by a GPU op, with both a `ListBarriers`
        // entry and a `state_contract` list attached.
        let wait = MetalOp::Wait(ValueWait::new(0x1000, 1, 1, true));
        let marker = MetalOp::DepthToNative { resource: 7 };
        let list_ops = Arc::new(vec![wait, marker]);

        let mut deps = ListBarriers::default();
        deps.dispatches = 1;
        deps.push_barrier(BarrierEvent {
            op_index: 0,
            texture: 42,
            kind: BarrierKind::Legacy { state_after: RENDER_TARGET, whole: true },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        let deps = Arc::new(deps);

        // Producer list (before wait completes) leaves texture 42 in SHADER_RESOURCE (0x40),
        // then consumer list (after wait) reads texture 42 as SRV.
        let mut producer = ListEvents::default();
        producer.push(Event::Barrier { texture: 42, whole: true, states: Some((RENDER_TARGET, 0x40)) });
        let mut consumer = ListEvents::default();
        consumer.push(Event::Access {
            resource: 0x100,
            texture: 42,
            access: Access::Srv,
            range: SubresourceRange::All,
            shader: 0x1,
        });

        let mut packets = metal_packets_with_deps([list_ops], true, &[Some(deps.clone())]);
        attach_state_contracts(&mut packets, vec![(Arc::new(consumer), 0)]);

        // Must NOT emit an empty MetalPacket::Metal before MetalPacket::Value(wait)!
        let [MetalPacket::Value(_), MetalPacket::Metal(batch, None)] = packets.as_slice() else {
            panic!("expected [Value(wait), Metal(post-wait)], got {} packets", packets.len());
        };
        assert_eq!(batch.chunks.len(), 1);
        assert_eq!(batch.deps_lists.len(), 1);
        assert_eq!(batch.deps_barriers.len(), 1);
        assert_eq!(batch.deps_barriers[0].op_index, 0);
        assert_eq!(batch.state_contract.len(), 1);

        // Simulate execution order: producer runs before wait, then consumer's state_contract runs
        // on the post-wait MetalPacket -> carried_bad MUST be 0.
        let mut table = Table::default();
        let mut counts = Counts::default();
        table.close_list(&producer, &mut counts);
        for (list, _) in &batch.state_contract {
            table.close_list(list, &mut counts);
        }
        assert_eq!(counts.carried_checked, 1);
        assert_eq!(counts.carried_bad, 0);
    }

    #[test]
    fn a_kept_value_write_does_not_hide_a_list_boundary() {
        // `[allowlisted A, write, unlisted B] + [C]`: an encoder the write
        // does not end may still be A's concurrent one at the boundary, so
        // B and C get their barrier and cannot race.
        assert_eq!(joined(&["dvn", "n"], true), ("dvnBn".into(), 1));
        assert_eq!(joined(&["dv", "vn"], true), ("dvBvn".into(), 1));
        // A write that ends the encoder (`w`) still resets the run.
        assert_eq!(joined(&["dwn", "n"], true), ("dwnn".into(), 0));
        // A run that cannot be concurrent gets none, write or not.
        assert_eq!(joined(&["wnvn", "n"], true), ("wnvnn".into(), 0));
    }

    /// The lists hold a value write as recorded (`MetalOp::Write`): an
    /// eligible one keeps `[A, write, B] + [C]`'s B|C barrier.
    #[cfg(windows)]
    #[test]
    fn a_recorded_value_write_does_not_hide_a_list_boundary() {
        use crate::backend::metal_render::MetalOp;
        let write = |address, what, bytes| MetalOp::Write { address, what, bytes };
        let kept = write(0x1_0000_0010, Written::Value(7), 8);
        assert_eq!(execute_edge(&kept, true), ListEdge::Within);
        assert_eq!(execute_edge(&write(0x40, Written::Value(7), 4), true), ListEdge::Within);
        // Lever off, misaligned, other sizes and timestamps end the encoder.
        assert_eq!(execute_edge(&kept, false), ListEdge::Other);
        assert_eq!(execute_edge(&write(0x42, Written::Value(7), 4), true), ListEdge::Other);
        assert_eq!(execute_edge(&write(0x40, Written::Value(7), 2), true), ListEdge::Other);
        assert_eq!(execute_edge(&write(0x40, Written::GpuTimestamp, 8), true), ListEdge::Other);
        // `None` stands for a dispatch that may head a concurrent encoder.
        let lists = vec![vec![None, Some(kept.clone()), None], vec![None]];
        let (ops, barriers) = join_lists(lists.into_iter().map(std::sync::Arc::new), || Some(MetalOp::UavBarrier(crate::backend::metal_submit_plan::BarrierScope::all())), |op| match op {
            None => ListEdge::Dispatch { concurrent: true },
            Some(op) => execute_edge(op, true),
        });
        assert_eq!(barriers, 1);
        let ops: Vec<_> = ops.iter().flat_map(|ops| ops.iter()).collect();
        assert!(matches!(ops.as_slice(), [None, Some(MetalOp::Write { .. }), None, Some(MetalOp::UavBarrier(_)), None]));
    }

    #[test]
    fn bounded_release_hands_back_ownership_before_waking_the_worker() {
        use std::cell::Cell;
        let gate = ReleaseDrain::new(|| {});
        let remaining = Cell::new(21);
        let batches = Cell::new(0);
        gate.nudge_bounded(|| {
            remaining.set(remaining.get() - 8);
            batches.set(batches.get() + 1);
            true
        }, || {
            assert_eq!(remaining.get(), 13);
            // A forced boundary can own the gate before the next worker batch.
            gate.synchronize(|| unreachable!(), || remaining.set(0));
        });
        assert_eq!((batches.get(), remaining.get()), (1, 0));
    }

    #[test]
    fn forced_release_after_a_bounded_drain_orders_the_fence_signals() {
        use std::cell::Cell;

        for force in [Force::Presented, Force::All] {
            let gate = ReleaseDrain::new(|| {});
            let fence = Cell::new(0);
            let consumer_waiting = Cell::new(true);
            // The consumer waits for 1, then signals 2. The producer signals 1
            // behind more ready packets than fit in the first nudge.
            let producer_packets = Cell::new(2 * RELEASE_BATCH + 1);
            let drain = |mode: Force, mut budget: usize| {
                loop {
                    if consumer_waiting.get() && (fence.get() >= 1 || !matches!(mode, Force::None)) {
                        consumer_waiting.set(false);
                        fence.set(2);
                    }
                    let pending = producer_packets.get();
                    if pending == 0 { return false; }
                    let take = pending.min(budget);
                    producer_packets.set(pending - take);
                    if pending == take { fence.set(1); }
                    budget -= take;
                    if budget == 0 { return true; }
                }
            };
            gate.nudge_bounded(|| drain(Force::None, RELEASE_BATCH), || {});
            assert_eq!(producer_packets.get(), RELEASE_BATCH + 1);
            assert_eq!(fence.get(), 0);
            gate.synchronize(|| unreachable!("bounded owner handed off the retry"), || {
                drain_before_force(force, |mode| { drain(mode, usize::MAX); }, || true)
            });
            assert_eq!(fence.get(), 2, "the consumer must signal after the producer");
        }
    }

    #[test]
    fn racing_nudges_schedule_one_continuation_even_when_the_batch_finishes() {
        use std::sync::mpsc;
        let gate = ReleaseDrain::new(|| {});
        let (entered, running) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let (returned, done) = mpsc::channel();
        let wakes = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let (gate, wakes) = (&gate, &wakes);
            scope.spawn(move || gate.nudge_bounded(|| {
                entered.send(()).unwrap();
                paused.recv().unwrap();
                false
            }, || { wakes.fetch_add(1, Ordering::Relaxed); }));
            running.recv().unwrap();
            scope.spawn(move || {
                for _ in 0..16 {
                    gate.nudge_bounded(|| panic!("busy drainer"), || panic!("owner schedules the retry"));
                }
                returned.send(()).unwrap();
            });
            let result = done.recv_timeout(std::time::Duration::from_secs(5));
            resume.send(()).unwrap();
            result.expect("producers return while the owner is busy");
        });
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        gate.synchronize(|| panic!("retry already handed off"), || {});
    }

    #[test]
    fn concurrent_drain_nudges_return_while_submission_is_running() {
        use std::sync::{Mutex, mpsc};
        use std::time::Duration;

        let gate = ReleaseDrain::new(|| {});
        let pending = Mutex::new(vec![0]);
        let drained = Mutex::new(Vec::new());
        let (entered, running) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let (returned, done) = mpsc::channel();
        std::thread::scope(|scope| {
            let (gate, pending, drained) = (&gate, &pending, &drained);
            scope.spawn(move || {
                gate.nudge(|| {
                    let batch = std::mem::take(&mut *lock(pending));
                    if batch == [0] {
                        entered.send(()).unwrap();
                        paused.recv().unwrap();
                    }
                    lock(drained).extend(batch);
                });
            });
            running.recv().unwrap();
            scope.spawn(move || {
                for value in 1..=32 {
                    lock(pending).push(value);
                    gate.nudge(|| panic!("another drainer already owns the submission"));
                }
                returned.send(()).unwrap();
            });
            let result = done.recv_timeout(Duration::from_secs(5));
            resume.send(()).unwrap();
            assert!(result.is_ok(), "the nudge waited for the active submission");
        });
        assert_eq!(*lock(&drained), (0..=32).collect::<Vec<_>>());
        assert!(lock(&pending).is_empty());
    }

    #[test]
    fn drain_nudges_racing_with_unlock_are_not_lost() {
        use std::sync::{Barrier, Mutex};

        let gate = ReleaseDrain::new(|| {});
        let pending = Mutex::new(Vec::new());
        let drained = Mutex::new(Vec::new());
        let start = Barrier::new(8);
        std::thread::scope(|scope| {
            for thread in 0..8 {
                let (gate, pending, drained, start) = (&gate, &pending, &drained, &start);
                scope.spawn(move || {
                    start.wait();
                    for item in 0..256 {
                        lock(pending).push(thread * 256 + item);
                        gate.nudge(|| {
                            let batch = std::mem::take(&mut *lock(pending));
                            lock(drained).extend(batch);
                        });
                        std::thread::yield_now();
                    }
                });
            }
        });
        // No extra nudge after the producers return: the last owner must
        // have caught every request, including ones made as it unlocked.
        assert!(lock(&pending).is_empty());
        let mut result = lock(&drained);
        for thread in 0..8 {
            assert!(
                result.iter().copied().filter(|&item| item / 256 == thread)
                    .eq(thread * 256..(thread + 1) * 256)
            );
        }
        result.sort_unstable();
        assert_eq!(*result, (0..2048).collect::<Vec<_>>());
    }

    #[test]
    fn synchronous_boundary_services_deferred_drains() {
        let gate = ReleaseDrain::new(|| {});
        let drained = std::cell::Cell::new(0);
        gate.synchronize(|| drained.set(drained.get() + 1), || {
            // This models a nudge arriving while final queue release owns
            // the mutex. It must return and be serviced by that owner.
            gate.nudge(|| panic!("the synchronous boundary owns the drain"));
            assert_eq!(drained.get(), 0);
        });
        assert_eq!(drained.get(), 1);
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    #[test]
    fn synchronous_owner_wakes_a_worker_whose_settle_raced_with_teardown() {
        static WAKES: AtomicU64 = AtomicU64::new(0);
        let gate = ReleaseDrain::new(|| { WAKES.fetch_add(1, Ordering::Relaxed); });
        gate.synchronize(|| {}, || {
            gate.nudge_bounded(|| unreachable!(), || unreachable!());
        });
        assert_eq!(WAKES.load(Ordering::Relaxed), 1);
    }

    #[cfg(windows)]
    fn test_queue() -> This {
        let mut q = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        q
    }

    #[cfg(windows)]
    fn test_fence() -> This {
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        fence
    }

    #[cfg(windows)]
    fn metal_signal(fence: This, value: u64) -> Held {
        Held::MetalSignal { signal: crate::fence::MetalSignal::new(fence, value), fence: fence as usize, value }
    }

    #[cfg(windows)]
    #[test]
    fn presented_release_encodes_a_ready_producer_before_passing_its_consumer_wait() {
        use crate::backend::metal_present_pace::Flights;
        let (consumer, producer, fence) = (test_queue(), test_queue(), test_fence());
        let mut waiting = lock(&queue(consumer).held);
        waiting.push_back(Held::Wait(crate::fence::FenceRef::new(fence), 1));
        waiting.push_back(metal_signal(fence, 2));
        waiting.extend((0..2 * RELEASE_BATCH).map(|_| Held::Wait(crate::fence::FenceRef::new(fence), 3)));
        waiting.push_back(Held::Presented { frame: u64::MAX, planes: Vec::new() });
        drop(waiting);
        let mut ready = lock(&queue(producer).held);
        ready.extend((0..RELEASE_BATCH).map(|_| Held::Wait(crate::fence::FenceRef::new(fence), 0)));
        ready.push_back(metal_signal(fence, 1));
        drop(ready);

        let lines = std::sync::Mutex::new(vec![consumer as usize, producer as usize]);
        let gate = ReleaseDrain::new(|| {});
        gate.nudge_bounded(|| drain_lines(&lines, Force::None, RELEASE_BATCH), || {});
        assert_eq!(crate::fence::completed(fence), 0);
        assert_eq!(lock(&queue(producer).held).len(), 1);
        // Publish both lines together in their original order, as the idle
        // GPU branch of pace sees them after the bounded owner yields.
        lock(&WAITING).extend(lock(&lines).iter().copied());
        Lines.release(true);
        assert_eq!(crate::fence::completed(fence), 2);
        assert!(lock(&queue(consumer).held).is_empty(), "the forced pass must reach the present");
        assert_eq!(release(consumer), 0);
        assert_eq!(release(producer), 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    }

    #[cfg(windows)]
    #[test]
    fn a_producer_can_append_while_a_present_packet_is_executing() {
        use std::time::{Duration, Instant};
        let (q, fence) = (test_queue(), test_fence());
        let held = &queue(q).held;
        lock(held).push_back(Held::Presented { frame: u64::MAX, planes: Vec::new() });
        let lines = std::sync::Mutex::new(vec![q as usize]);
        std::thread::scope(|scope| {
            // The present cannot finish until the producer releases PACER.
            let pacer = lock(&PACER);
            scope.spawn(|| drain_lines(&lines, Force::None, usize::MAX));
            let deadline = Instant::now() + Duration::from_secs(5);
            let appended = loop {
                if let Ok(mut line) = held.try_lock() && line.is_empty() {
                    line.push_back(metal_signal(fence, 1));
                    break true;
                }
                if Instant::now() >= deadline { break false; }
                std::thread::yield_now();
            };
            drop(pacer);
            assert!(appended, "the executing packet kept the producer out of the line");
        });
        assert!(lock(&lines).is_empty());
        assert_eq!(crate::fence::completed(fence), 1);
        assert_eq!(release(q), 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    }

    #[cfg(windows)]
    #[test]
    fn force_all_finishes_a_line_left_by_a_bounded_drain() {
        let null = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let (mut q, mut fence) = (null, null);
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        let lines = std::sync::Mutex::new(vec![q as usize]);
        let mut held = lock(&queue(q).held);
        for value in [0, 0, 1, 0] {
            held.push_back(Held::Wait(crate::fence::FenceRef::new(fence), value));
        }
        drop(held);
        let gate = ReleaseDrain::new(|| {});
        gate.nudge_bounded(|| drain_lines(&lines, Force::None, 1), || {});
        assert_eq!(lock(&queue(q).held).len(), 3);
        assert!(!drain_lines(&lines, Force::None, RELEASE_BATCH));
        assert_eq!(lock(&queue(q).held).len(), 2);
        gate.synchronize(|| unreachable!(), || {
            assert!(!drain_lines(&lines, Force::All, usize::MAX));
            assert!(lock(&lines).is_empty());
            assert_eq!(release(q), 0);
        });
        assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    }

    #[cfg(windows)]
    #[test]
    fn metal_queue_resumes_at_memory_wait_and_keeps_write_order() {
        use crate::backend::metal_render::MetalOp;
        use crate::list::ValueWait;

        let null = std::ptr::null();
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let (mut graphics, mut compute) = (null, null);
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut graphics), S_OK);
        let desc = QueueDesc { kind: 2, ..desc };
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut compute), S_OK);
        let (mut depth_ready, mut light_ready, mut finished) = (0u64, 0u64, 0u64);
        let mut bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let src = bytes.as_mut_ptr() as usize;
        let copy = MetalOp::CopyMemory { src, dst: src + 1, len: 7 };
        let depth = (&raw mut depth_ready) as u64;
        let light = (&raw mut light_ready) as u64;
        let end = (&raw mut finished) as u64;
        let write = |address| MetalOp::Write { address, what: Written::Value(1), bytes: 8 };
        let wait = |address| MetalOp::Wait(ValueWait::new(address, 3, 1, true));

        submit_metal(graphics, [std::sync::Arc::new(vec![write(depth), wait(light), copy])]);
        // Append to the graphics queue while it is still registered as
        // waiting. Its last write must remain behind both the wait and copy.
        submit_metal(graphics, [std::sync::Arc::new(vec![write(end)])]);
        assert_eq!((depth_ready, light_ready, finished), (1, 0, 0));
        assert_eq!(bytes, [1, 2, 3, 4, 5, 6, 7, 8]);
        submit_metal(compute, [std::sync::Arc::new(vec![wait(depth), write(light)])]);
        assert_eq!((depth_ready, light_ready, finished), (1, 1, 1));
        assert_eq!(bytes, [1, 1, 2, 3, 4, 5, 6, 7]);

        release(graphics);
        release(compute);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}

#[cfg(test)]
mod batch_tests {
    use super::{PAGE, PageBatch, PageRange, map_batches};

    /// The mappings a call's ranges make, in order, whichever way they are
    /// held (`VICTORY_REMAP_BATCH`): each kind of range, and a source past
    /// the pool refused.
    #[test]
    fn a_batch_maps_each_kind_of_range_in_order() {
        let ranges = [
            PageRange { kind: 0, start: 2, count: 3 }, // pool pages 2..5
            PageRange { kind: 1, start: 7, count: 2 }, // pool page 7, twice
            PageRange { kind: 2, start: 0, count: 1 }, // unmapped
            PageRange { kind: 3, start: 0, count: 4 }, // left alone
            PageRange { kind: 0, start: 9, count: 1 },
        ];
        let (dest, pool) = (0x10_0000_0000u64, 0x20_0000_0000u64);
        let batches = [
            PageBatch { destination: dest, count: ranges.len() as u32, ranges: ranges.as_ptr() },
            PageBatch { destination: 0, count: 3, ranges: std::ptr::null() },
        ];
        let mut seen = Vec::new();
        assert!(map_batches(&batches, pool, 16, &mut |to, from, len| {
            seen.push((to, from, len));
            true
        }));
        assert_eq!(
            seen,
            [
                (dest, pool + 2 * PAGE, 3 * PAGE),
                (dest + 3 * PAGE, pool + 7 * PAGE, PAGE),
                (dest + 4 * PAGE, pool + 7 * PAGE, PAGE),
                (dest + 5 * PAGE, 0, PAGE),
                (dest + 10 * PAGE, pool + 9 * PAGE, PAGE),
            ]
        );
        let bad = [PageRange { kind: 0, start: 15, count: 2 }];
        let batches = [PageBatch { destination: dest, count: 1, ranges: bad.as_ptr() }];
        assert!(!map_batches(&batches, pool, 16, &mut |_, _, _| true));
    }

    /// Copies of consecutive pool pages to consecutive addresses are one
    /// mapping, one-page constant ranges included; a repeated page, a gap
    /// in the pool or another kind ends the run.
    #[test]
    fn consecutive_page_copies_are_one_mapping() {
        let ranges = [
            PageRange { kind: 1, start: 4, count: 1 },
            PageRange { kind: 1, start: 5, count: 1 },
            PageRange { kind: 0, start: 6, count: 2 }, // run: pool 4..8
            PageRange { kind: 1, start: 9, count: 1 }, // gap in the pool
            PageRange { kind: 1, start: 10, count: 2 }, // one page, twice
            PageRange { kind: 2, start: 0, count: 1 },
        ];
        let (dest, pool) = (0x10_0000_0000u64, 0x20_0000_0000u64);
        let batches = [PageBatch { destination: dest, count: ranges.len() as u32, ranges: ranges.as_ptr() }];
        let mut seen = Vec::new();
        assert!(map_batches(&batches, pool, 16, &mut |to, from, len| {
            seen.push((to, from, len));
            true
        }));
        assert_eq!(
            seen,
            [
                (dest, pool + 4 * PAGE, 4 * PAGE),
                (dest + 4 * PAGE, pool + 9 * PAGE, PAGE),
                (dest + 5 * PAGE, pool + 10 * PAGE, PAGE),
                (dest + 6 * PAGE, pool + 10 * PAGE, PAGE),
                (dest + 7 * PAGE, 0, PAGE),
            ]
        );
    }
}

#[cfg(test)]
mod submit_mailbox_tests {
    use super::{
        OpenDue, RetirementScope, SubmitMailbox, open_age_limit, open_commit_reason, open_due, open_max_age, opt_in,
        queues_allow, should_flush_open,
    };
    use crate::backend::metal_submit_plan::{OPEN_ENCODERS_PER_BUFFER, open_flush_encoders};
    use std::ffi::OsStr;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    #[test]
    fn receive_probe_distinguishes_an_empty_wait_from_already_queued_work() {
        let mailbox = Arc::new(SubmitMailbox::new());
        let (entered, start_producer) = mpsc::channel();
        let sender = Arc::clone(&mailbox);
        let producer = std::thread::spawn(move || {
            start_producer.recv().unwrap();
            sender.push(42, false)
        });
        let (received, closed) = mailbox.pop_observed(Some(Duration::from_secs(5)), |empty| {
            assert!(empty);
            entered.send(()).unwrap();
        });
        assert!(producer.join().unwrap());
        assert_eq!((received, closed), (Some((42, false)), false));
        assert!(mailbox.push(43, false));
        assert_eq!(mailbox.pop_observed(None, |empty| assert!(!empty)), (Some((43, false)), false));
    }

    #[test]
    fn open_buffer_boundaries_flush() {
        let age = Duration::from_millis(2);
        assert_eq!(open_due(false, 447, Duration::from_micros(1999), 448, age), None);
        assert_eq!(open_due(false, 448, Duration::ZERO, 448, age), Some(OpenDue::Full));
        assert_eq!(open_due(false, 1, Duration::from_millis(2), 448, age), Some(OpenDue::Age));
        // Present, signal, CPU write/copy and memory-value sync all force a flush.
        assert_eq!(open_due(true, 0, Duration::ZERO, 448, age), Some(OpenDue::Forced));
        // The order of the checks names one reason when several hold.
        assert_eq!(open_due(true, 448, age, 448, age), Some(OpenDue::Forced));
        assert_eq!(open_due(false, 448, age, 448, age), Some(OpenDue::Full));
        // A longer age limit keeps a 2 ms buffer open.
        assert_eq!(open_due(false, 1, age, 448, Duration::from_millis(8)), None);
        assert_eq!(open_due(false, 1, Duration::from_millis(8), 448, Duration::from_millis(8)), Some(OpenDue::Age));
    }

    #[test]
    fn open_age_defaults_to_2_ms_and_is_clamped() {
        assert_eq!(open_age_limit(None), Duration::from_millis(2));
        assert_eq!(open_age_limit(Some("")), Duration::from_millis(2));
        assert_eq!(open_age_limit(Some("4ms")), Duration::from_millis(2));
        assert_eq!(open_age_limit(Some("-1")), Duration::from_millis(2));
        assert_eq!(open_age_limit(Some("2000")), Duration::from_millis(2));
        assert_eq!(open_age_limit(Some(" 8000 ")), Duration::from_millis(8));
        assert_eq!(open_age_limit(Some("0")), Duration::from_micros(100));
        assert_eq!(open_age_limit(Some("1000000")), Duration::from_millis(50));
        // The test process runs with the switch unset.
        assert_eq!(open_max_age(), Duration::from_millis(2));
    }

    #[test]
    fn an_open_buffer_committed_before_it_is_due_was_forced() {
        let limit = open_flush_encoders();
        assert_eq!(open_commit_reason(1, Duration::ZERO), OpenDue::Forced);
        assert_eq!(open_commit_reason(limit, Duration::ZERO), OpenDue::Full);
        assert_eq!(open_commit_reason(1, Duration::from_millis(2)), OpenDue::Age);
    }

    #[test]
    fn an_open_buffer_is_committed_before_512_encoders() {
        let limit = open_flush_encoders();
        assert!(limit <= OPEN_ENCODERS_PER_BUFFER);
        assert!(should_flush_open(false, limit, Duration::ZERO));
        assert!(should_flush_open(false, OPEN_ENCODERS_PER_BUFFER, Duration::ZERO));
        // The old 900-encoder threshold is far past the cap.
        assert!(should_flush_open(false, 512, Duration::ZERO));
        assert!(!should_flush_open(false, limit - 1, Duration::ZERO));
    }

    #[test]
    fn opt_in_switches() {
        assert!(!opt_in(None));
        assert!(!opt_in(Some(OsStr::new("0"))));
        assert!(!opt_in(Some(OsStr::new(""))));
        assert!(opt_in(Some(OsStr::new("1"))));
        assert!(opt_in(Some(OsStr::new("yes"))));
    }

    #[test]
    fn title_memory_seals_only_at_quiet_queues_and_textures_always() {
        use RetirementScope::*;
        // Synchronous submission encodes in ExecuteCommandLists itself.
        assert!(queues_allow(TitleMemory, false, false, false));
        assert!(queues_allow(TitleMemory, true, true, true));
        // A packet accepted but not encoded may still name title memory.
        assert!(!queues_allow(TitleMemory, true, false, true));
        assert!(!queues_allow(TitleMemory, true, true, false));
        // Released textures hold no packet: a busy mailbox (frames queued
        // under steady load) never starves their reclaim at the ceiling.
        assert!(queues_allow(Textures, true, false, false));
        assert!(queues_allow(Textures, false, false, false));
    }

    #[test]
    fn a_ceiling_reclaim_request_is_answered_in_order() {
        // The title thread waits for the submit thread's ack of its reclaim,
        // which runs after everything submitted before it.
        let mailbox = Arc::new(SubmitMailbox::new());
        assert!(mailbox.push(Err(1), false));
        let (done, acked) = mpsc::channel();
        assert!(mailbox.push(Ok(done), false));
        let worker = Arc::clone(&mailbox);
        let submit = std::thread::spawn(move || {
            let mut order = Vec::new();
            loop {
                match worker.pop(Some(Duration::from_secs(1))) {
                    (Some((Err(n), _)), _) => order.push(n),
                    (Some((Ok(done), _)), _) => {
                        order.push(0);
                        done.send(()).unwrap();
                    }
                    (None, true) => return order,
                    (None, false) => {}
                }
            }
        });
        assert!(acked.recv_timeout(Duration::from_secs(5)).is_ok());
        mailbox.close();
        assert_eq!(submit.join().unwrap(), vec![1, 0]);
        // A closed mailbox drops the request: the waiter does not hang.
        let (done, acked) = mpsc::channel::<()>();
        assert!(!mailbox.push(Ok(done), false));
        assert!(acked.recv_timeout(Duration::from_millis(10)).is_err());
    }

    #[test]
    fn mailbox_preserves_order_and_close_drains() {
        let mailbox = SubmitMailbox::new();
        assert!(mailbox.push("execute", false));
        assert!(mailbox.push("signal", false));
        assert!(mailbox.push("present", true));
        mailbox.close();
        assert!(!mailbox.push("after close", false));
        for (expected, frame) in [("execute", false), ("signal", false), ("present", true)] {
            assert_eq!(mailbox.pop(Some(Duration::ZERO)), (Some((expected, frame)), false));
            if frame { mailbox.frame_encoded(); }
        }
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (None, true));
        assert!(mailbox.is_empty());
    }

    #[test]
    fn a_pause_keeps_the_worker_from_a_pushed_item_until_it_ends() {
        let mailbox = Arc::new(SubmitMailbox::new());
        let paused = mailbox.pause_if(|state| state.items.is_empty() && !state.busy).expect("quiet");
        let worker = Arc::clone(&mailbox);
        let (taken, got) = mpsc::channel();
        let thread = std::thread::spawn(move || taken.send(worker.pop(None)).unwrap());
        let producer = Arc::clone(&mailbox);
        std::thread::spawn(move || assert!(producer.push(7, false))).join().unwrap();
        assert!(got.recv_timeout(Duration::from_millis(150)).is_err(), "the worker took an item while paused");
        drop(paused);
        assert_eq!(got.recv_timeout(Duration::from_secs(5)).unwrap(), (Some((7, false)), false), "taken promptly after");
        thread.join().unwrap();
    }

    #[test]
    fn a_pause_outlasts_the_workers_timed_wait() {
        let mailbox = Arc::new(SubmitMailbox::new());
        let paused = mailbox.pause_if(|_| true).unwrap();
        assert!(mailbox.push(1, false));
        let worker = Arc::clone(&mailbox);
        let (taken, got) = mpsc::channel();
        let thread = std::thread::spawn(move || taken.send(worker.pop(Some(Duration::from_millis(5)))).unwrap());
        assert!(got.recv_timeout(Duration::from_millis(150)).is_err());
        drop(paused);
        assert_eq!(got.recv_timeout(Duration::from_secs(5)).unwrap(), (Some((1, false)), false));
        thread.join().unwrap();
    }

    #[test]
    fn pauses_count_and_a_busy_or_closed_mailbox_refuses_one() {
        let mailbox = Arc::new(SubmitMailbox::new());
        assert!(mailbox.pause_if(|_| false).is_none(), "not quiet: no pause");
        let first = mailbox.pause_if(|_| true).unwrap();
        let second = mailbox.pause_if(|_| true).unwrap();
        assert!(mailbox.push(1, false));
        let worker = Arc::clone(&mailbox);
        let (taken, got) = mpsc::channel();
        let thread = std::thread::spawn(move || taken.send(worker.pop(None)).unwrap());
        drop(first);
        assert!(got.recv_timeout(Duration::from_millis(150)).is_err(), "one pause still in force");
        drop(second);
        assert_eq!(got.recv_timeout(Duration::from_secs(5)).unwrap(), (Some((1, false)), false));
        thread.join().unwrap();
        // Back from a pop the worker is busy until it waits again.
        assert!(mailbox.pause_if(|state| !state.busy).is_none());
        mailbox.close();
        assert!(mailbox.pause_if(|_| true).is_none(), "closed: no pause");
    }

    #[test]
    fn close_ends_a_paused_wait() {
        let mailbox = Arc::new(SubmitMailbox::<u32>::new());
        let paused = mailbox.pause_if(|_| true).unwrap();
        let worker = Arc::clone(&mailbox);
        let thread = std::thread::spawn(move || worker.pop(None));
        std::thread::sleep(Duration::from_millis(20));
        mailbox.close();
        assert_eq!(thread.join().unwrap(), (None, true));
        drop(paused);
    }

    #[test]
    fn close_wakes_a_producer_waiting_for_frame_space() {
        let mailbox = Arc::new(SubmitMailbox::new());
        assert!(mailbox.push(1, true));
        assert!(mailbox.push(2, true));
        let producer = Arc::clone(&mailbox);
        let (started, ready) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            started.send(()).unwrap();
            producer.push(3, true)
        });
        ready.recv().unwrap();
        mailbox.close();
        assert!(!thread.join().unwrap());
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (Some((1, true)), false));
        mailbox.frame_encoded();
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (Some((2, true)), false));
        mailbox.frame_encoded();
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (None, true));
    }

    #[test]
    fn third_present_waits_until_first_frame_is_encoded() {
        let mailbox = Arc::new(SubmitMailbox::new());
        assert!(mailbox.push(1, true));
        assert!(mailbox.push(2, true));
        let (started, ready) = mpsc::channel();
        let (finished, done) = mpsc::channel();
        let producer = Arc::clone(&mailbox);
        let thread = std::thread::spawn(move || {
            started.send(()).unwrap();
            finished.send(producer.push(3, true)).unwrap();
        });
        ready.recv().unwrap();
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (Some((1, true)), false));
        assert!(done.recv_timeout(Duration::from_millis(20)).is_err());
        // Dequeuing alone does not free the admission slot.
        mailbox.frame_encoded();
        assert!(done.recv_timeout(Duration::from_secs(1)).unwrap());
        thread.join().unwrap();
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (Some((2, true)), false));
        mailbox.frame_encoded();
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (Some((3, true)), false));
        mailbox.frame_encoded();
        mailbox.wake();
        assert_eq!(mailbox.pop(Some(Duration::ZERO)), (None, false));
    }

    #[test]
    fn mailbox_work_and_completion_wakes_do_not_admit_an_extra_frame() {
        let mailbox = Arc::new(SubmitMailbox::new());
        assert!(mailbox.push(1, true));
        assert!(mailbox.push(2, true));
        let (finished, done) = mpsc::channel();
        let producer = Arc::clone(&mailbox);
        let thread = std::thread::spawn(move || {
            finished.send(producer.push(3, true)).unwrap();
        });
        assert_eq!(mailbox.pop(None), (Some((1, true)), false));
        assert_eq!(mailbox.pop(None), (Some((2, true)), false));
        let (observed, events) = mpsc::channel();
        let worker = Arc::clone(&mailbox);
        let submit = std::thread::spawn(move || {
            while let (item, false) = worker.pop(None) {
                observed.send(item).unwrap();
            }
        });
        assert!(mailbox.push(4, false));
        let packet = events.recv_timeout(Duration::from_secs(5));
        mailbox.wake();
        let wake = events.recv_timeout(Duration::from_secs(5));
        let premature = done.try_recv();
        mailbox.frame_encoded();
        let admitted = done.recv_timeout(Duration::from_secs(5));
        let frame = events.recv_timeout(Duration::from_secs(5));
        mailbox.close();
        thread.join().unwrap();
        submit.join().unwrap();
        assert_eq!(packet.unwrap(), Some((4, false)));
        assert_eq!(wake.unwrap(), None);
        assert_eq!(premature, Err(mpsc::TryRecvError::Empty));
        assert!(admitted.unwrap());
        assert_eq!(frame.unwrap(), Some((3, true)));
    }

    #[test]
    fn bubble_cut_shadow_preserves_v3_age_tiers_and_events() {
        use crate::backend::metal_cb_coalesce_v3::{AgeEvent, Mode as V3Mode};
        use crate::backend::metal_cb_overlap::BubbleCutMode;

        let base = Duration::from_millis(2);
        for v3 in [V3Mode::Off, V3Mode::Shadow, V3Mode::On] {
            for in_flight in [0u64, 1, 2, 4] {
                for age_us in [500u64, 1_500, 3_000, 10_000, 20_000] {
                    let age = Duration::from_micros(age_us);
                    let off = super::resolve_flush_open_age(BubbleCutMode::Off, v3, in_flight, age, None, base, false);
                    let shadow = super::resolve_flush_open_age(BubbleCutMode::Shadow, v3, in_flight, age, None, base, false);
                    assert_eq!(
                        shadow, off,
                        "BubbleCutMode::Shadow diverged from Off for v3={v3:?} in_flight={in_flight} age_us={age_us}"
                    );
                }
            }
        }
        // Explicitly check V3=On busy tier (16 ms) + AgeDeferred event survives under BubbleCutMode::Shadow!
        let (limit, ev) = super::resolve_flush_open_age(
            BubbleCutMode::Shadow,
            V3Mode::On,
            2,
            Duration::from_millis(5),
            None,
            base,
            false,
        );
        assert_eq!(limit, Duration::from_millis(16));
        assert_eq!(ev, Some(AgeEvent::AgeDeferred));
    }
}
