//! `VICTORY_METAL_RT_ORDERED_SETTLE=1|shadow|shadow0|skip` (W12-206, W12-215), with
//! `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1` on: the RT read's CPU settle
//! (`metal_async_queue::settle_lanes`) skips compute-lane flights the RT op
//! is not ordered after.
//!
//! Why the settle stays a CPU wait: the RT bridge reads the TLAS instance
//! table (transforms, masks, BLAS addresses, pointer arrays) from title
//! memory on the CPU while it encodes, to resolve each BLAS address to a
//! native acceleration structure and write the Metal instance descriptors.
//! An `MTLEvent` or `MTLSharedEvent` wait encoded into the RT command buffer
//! orders the GPU's later work, not that CPU read, so it cannot stand in for
//! the settle while the read stays on the CPU.
//!
//! What it can drop: the RT op is a direct-lane op (`Private::Rt`), so the
//! guest orders it after (a) every earlier direct-lane buffer, (b) the
//! compute-lane boundaries the direct lane waits for on the GPU because the
//! title ordered them (a passed fence or memory wait on a compute flight, an
//! unmet wait at a present, a name switch, compute depth copies:
//! `Joins::ordered_compute_serial`), and (c) every CPU write or copy attached
//! to a committed buffer (`write_after`). A compute-lane flight outside (b)
//! is one the title runs concurrently with the RT op; it is still a
//! producer for W12-169c's settle, which waits for it, often the longest
//! buffer in flight (the overlap itself). This lever waits for
//! `max(newest direct-lane producer incl. attached CPU work, newest ordered
//! compute serial)`, never past W12-192's target, so every write the title
//! ordered before the build has landed when the CPU reads it. Completion is
//! a prefix in commit order, so the bound covers every earlier buffer too.
//!
//! What it gives up: a compute-lane write the title did not order before the
//! build is a data race in the title (D3D12 leaves it undefined on hardware
//! with async compute); it may be read torn here. `shadow` keeps W12-192's
//! wait and checks that on the live run: when the ordered settle would have
//! waited less, the first instance read is taken before the wait and
//! compared with the one after it (`parity_mismatch`, must be 0 before `1`
//! is used), and the waits it would have skipped are timed. A narrowed
//! settle waits in two stages ([`wait_stages`]): first for the ordered
//! target, then the sample is read, then on for W12-192's, timed alone, so
//! the sample checks what `1` would read and the time is only the part `1`
//! skips; the total wait is the same.
//!
//! `shadow0` (W12-215) keeps W12-192's wait too, but samples the table before
//! any wait at every settle (as if the bound were 0), times the whole wait,
//! and compares the read after it: it checks what `skip` would read.
//!
//! `skip` (W12-215, opt-in, only once `shadow0` showed `parity_mismatch=0`
//! on the live run): the settle waits for no GPU producer, as with
//! `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=0`, where `RtState::settle` returns at
//! once on `!memory.overlap()`. The GPU-side ordering is untouched (`Joins`,
//! the `MTLEvent` waits encoded into the buffers). What it still waits for:
//! the newest committed buffer a CPU write or copy is attached to
//! (`metal_render::write_after`, [`Bounds::cpu`]), when that buffer has not
//! completed. The completion worker runs that work only once the buffer
//! completes (before it counts as complete), and the title ordered it before
//! the build, so reading the table first would read it stale. With the lanes
//! off the read does not wait for it either (the same early return); `skip`
//! is the stricter of the two. A GPU producer of the table still running
//! when `skip` reads is read as it is, as with the lanes off.
//!
//! `[vm-rt-ordered]` every [`LOG_PERIOD`] frames with RT settles:
//! `settles` (W12-192 targets), `stalls_avoided` (the ordered one waits for
//! nothing), `narrowed` (it waits for an earlier serial), `target_serial_delta`,
//! `mismatch` (ordered past W12-192's: always 0), `avoidable_wait_us`
//! (shadow: wall time of the waits avoided, and of the part past the ordered
//! target of those narrowed; shadow0: of every wait), `parity_checks`,
//! `parity_mismatch`, `bound_direct` (settles whose newest direct-lane
//! producer is W12-192's target or later), `bound_compute` (the same for the
//! newest ordered compute serial), `bound_cpu` (settles where `skip` would
//! still wait for the newest buffer a CPU write rides on, [`Bounds::cpu`]:
//! `min(base, cpu)` not yet completed). Under `skip`, `stalls_avoided` counts the
//! settles with no CPU write pending and `narrowed` those that waited for one.
//!
//! `skip_overlap` (L4-AQ, opt-in, model `rt_skip_overlap.tla`,
//! `docs/w12-206-rt-ordered-settle.md`): `skip`, but only a pending attached
//! CPU write sharing a 4 KiB page with what the run reads on the CPU after
//! its settle ([`ReadSet`]: the instance tables, pointer arrays and pointed
//! descriptors of every top level of the run, and its compacting copies'
//! source stubs) is waited for, by guest page or by any physical view of one
//! ([`Canon`]). `write_after` records each write's bytes with its buffer
//! serial ([`PendingWrites`]); entries drop once their buffer completed. The
//! bound is the newest such serial ([`overlap`]), clamped to W12-192's target
//! as every mode is. The read set is this run's own, computed at its settle;
//! one that cannot be known (an unreadable pointer array, one a pending write
//! still lands on, a range whose views cannot be told) falls back to
//! `skip`'s [`Bounds::cpu`]. A wait that gives up reads nothing, as in every
//! mode ([`settle_outcome`]). Its line adds `overlap_skipped` (settles where
//! `skip` would wait and this mode waits for nothing), `overlap_narrowed` (it
//! waits for an earlier serial than `skip`), `overlap_waits` (it waits for a
//! write meeting the reads), `overlap_unknown` (it waits as `skip` because
//! the read set is unknown), `overlap_timeouts` (those waits that gave up),
//! `overlap_attached` (writes recorded), `overlap_pending_max` (the
//! longest pending list) and `overlap_regen` (settles taken again as `skip`
//! because title memory's views moved between the read set and a read:
//! `metal_rt_exec::RtState::recheck`).

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Frames per `[vm-rt-ordered]` line.
pub(crate) const LOG_PERIOD: u64 = 60;

/// `VICTORY_METAL_RT_ORDERED_SETTLE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset or anything else: W12-192's target, nothing counted.
    #[default]
    Off,
    /// `shadow`: W12-192's target, the ordered one counted and checked.
    Shadow,
    /// `1`: the ordered target.
    On,
    /// `shadow0`: W12-192's target, the sample taken before any wait.
    Shadow0,
    /// `skip`: only a pending attached CPU write ([`Bounds::cpu`]) is waited for.
    Skip,
    /// `skip_overlap`: only a pending attached CPU write meeting the run's
    /// read set ([`overlap`]) is waited for.
    SkipOverlap,
}

impl Mode {
    pub(crate) fn parse(value: Option<&OsStr>) -> Self {
        match value.and_then(OsStr::to_str) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            Some("shadow0") => Self::Shadow0,
            Some("skip") => Self::Skip,
            Some("skip_overlap") => Self::SkipOverlap,
            _ => Self::Off,
        }
    }

    /// Takes the parity sample ([`wait_stages`]).
    fn samples(self) -> bool {
        matches!(self, Self::Shadow | Self::Shadow0)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
            Self::Shadow0 => "shadow0",
            Self::Skip => "skip",
            Self::SkipOverlap => "skip_overlap",
        }
    }
}

/// The newest committed buffers the RT op is ordered after, by kind (0: none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Bounds {
    /// The newest direct-lane producer, attached CPU work included
    /// (`metal_rt_producer_track::Producers::direct_write`).
    pub(crate) direct: u64,
    /// The newest ordered compute flight (`Joins::ordered_compute_serial`).
    pub(crate) compute: u64,
    /// The newest buffer a CPU write or copy is attached to (`write_after`).
    pub(crate) cpu: u64,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(victory_flags::flag_var_os!("VICTORY_METAL_RT_ORDERED_SETTLE").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal RT: ordered settle (VICTORY_METAL_RT_ORDERED_SETTLE)");
        }
        mode
    })
}

pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// The ordered target: `base` (W12-192's, `None` when nothing is in flight)
/// narrowed to the newest buffer the RT op is ordered after, `bound`
/// (`max(direct producer, ordered compute serial)`); `None` once that
/// completed. Never past `base`, so never the buffer being encoded.
pub(crate) fn ordered(base: Option<u64>, bound: u64, completed: u64) -> Option<u64> {
    let target = base?.min(bound);
    (target > completed).then_some(target)
}

/// Page size of the overlap test: a CPU write and a read meet when they
/// touch one 4 KiB page.
const PAGE_SHIFT: u32 = 12;

/// Bytes `[start, end)` of title memory, by guest address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bytes {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

impl Bytes {
    /// `len` bytes at `at`; `None` when the end overflows.
    pub(crate) fn at(at: u64, len: u64) -> Option<Self> {
        Some(Self { start: at, end: at.checked_add(len)? })
    }

    /// The pages it touches; `None` for no byte.
    pub(crate) fn pages(self) -> Option<PageSpan> {
        (self.end > self.start).then(|| PageSpan { first: self.start >> PAGE_SHIFT, last: (self.end - 1) >> PAGE_SHIFT })
    }
}

/// Pages `[first, last]`, both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PageSpan {
    pub(crate) first: u64,
    pub(crate) last: u64,
}

/// Sorted, disjoint page spans: [`Spans::meets`] is a binary search.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spans(Vec<PageSpan>);

impl Spans {
    pub(crate) fn new(mut spans: Vec<PageSpan>) -> Self {
        spans.sort_unstable();
        let mut merged: Vec<PageSpan> = Vec::with_capacity(spans.len());
        for span in spans {
            match merged.last_mut() {
                Some(prev) if span.first <= prev.last.saturating_add(1) => prev.last = prev.last.max(span.last),
                _ => merged.push(span),
            }
        }
        Self(merged)
    }

    /// Whether any page of `span` is in a span.
    pub(crate) fn meets(&self, span: PageSpan) -> bool {
        let at = self.0.partition_point(|s| s.last < span.first);
        self.0.get(at).is_some_and(|s| s.first <= span.last)
    }

    fn meets_any(&self, spans: &Spans) -> bool {
        spans.0.iter().any(|&s| self.meets(s))
    }
}

/// What a run reads on the CPU after its settle, by guest address: `reads`
/// (instance tables, the descriptors pointer arrays name, compacting copy
/// sources' stubs), and the pointer arrays (`tables`) whose contents named
/// descriptors in `reads`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReadSet {
    pub(crate) reads: Vec<Bytes>,
    pub(crate) tables: Vec<Bytes>,
}

/// The physical views behind guest bytes: `canon(va, len, emit)` emits the
/// canonical span `(lo, len)` of every `XMemMapPhysicalPages` view of the
/// range (`title_memory::title_memory_alias_spans`); false when it cannot
/// tell (an overflow, too many spans).
pub(crate) type Canon<'a> = dyn FnMut(u64, u64, &mut dyn FnMut(u64, u64)) -> bool + 'a;

/// The pages of `ranges` by guest address and by every physical view of
/// them; `None` when a view cannot be told. Two ranges sharing a page
/// through any view meet: one physical page may be shown at several guest
/// addresses.
pub(crate) fn page_spans(ranges: &[Bytes], canon: &mut Canon) -> Option<Spans> {
    let mut spans = Vec::with_capacity(ranges.len());
    for &range in ranges {
        let Some(pages) = range.pages() else { continue };
        spans.push(pages);
        let mut views = Vec::new();
        if !canon(range.start, range.end - range.start, &mut |lo, len| views.push(Bytes::at(lo, len))) {
            return None;
        }
        for view in views {
            spans.extend(view?.pages());
        }
    }
    Some(Spans::new(spans))
}

/// What [`overlap`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Overlap {
    /// The newest pending serial whose write meets the read set (0: none).
    Known(u64),
    /// The read set is unknown: wait as `skip` does ([`Bounds::cpu`]).
    Unknown,
}

/// The newest buffer not yet complete (`> completed`) carrying an attached
/// CPU write that meets `reads`, by guest page or by any physical view of
/// one (`canon`, asked at this settle: views move). A pending write on a
/// pointer array makes the descriptors it names unknown until it lands, and
/// a range whose views cannot be told meets everything:
/// [`Overlap::Unknown`]. `reads` is the run's own, from its settle; its
/// absence is unknown too. With nothing pending `reads` is not asked.
pub(crate) fn overlap(
    pending: &[(u64, Bytes)],
    reads: &mut dyn FnMut() -> Option<ReadSet>,
    completed: u64,
    canon: &mut Canon,
) -> Overlap {
    let mut pending = pending.iter().filter(|(serial, _)| *serial > completed).peekable();
    if pending.peek().is_none() { return Overlap::Known(0); }
    let Some(set) = reads() else { return Overlap::Unknown };
    let (Some(read), Some(tables)) = (page_spans(&set.reads, canon), page_spans(&set.tables, canon)) else {
        return Overlap::Unknown;
    };
    let mut newest = 0;
    for &(serial, write) in pending {
        let Some(write) = page_spans(&[write], canon) else { return Overlap::Unknown };
        if tables.meets_any(&write) { return Overlap::Unknown; }
        if read.meets_any(&write) { newest = newest.max(serial); }
    }
    Overlap::Known(newest)
}

/// Under `skip_overlap`: the CPU writes `write_after` attached to committed
/// buffers, as `(serial, bytes)`, until their buffer completed. A leaf lock:
/// nothing else is taken while it is held (the settle copies the list out).
#[derive(Debug, Default)]
pub(crate) struct PendingWrites(Mutex<Vec<(u64, Bytes)>>);

impl PendingWrites {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// A CPU write over `bytes` rides on buffer `serial`; the entries of
    /// buffers up to `completed` are dropped. The list's length once it is
    /// recorded, `None` when there is nothing to record (no byte, or a
    /// buffer already complete).
    pub(crate) fn attached(&self, serial: u64, bytes: Bytes, completed: u64) -> Option<usize> {
        let mut list = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|(s, _)| *s > completed);
        (bytes.end > bytes.start && serial > completed).then(|| {
            list.push((serial, bytes));
            list.len()
        })
    }

    /// The entries not yet complete, dropping the others.
    pub(crate) fn pending(&self, completed: u64) -> Vec<(u64, Bytes)> {
        let mut list = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|(s, _)| *s > completed);
        list.clone()
    }

    /// [`overlap`] on [`Self::pending`], outside the lock.
    pub(crate) fn overlap(&self, reads: &mut dyn FnMut() -> Option<ReadSet>, completed: u64, canon: &mut Canon) -> Overlap {
        overlap(&self.pending(completed), reads, completed, canon)
    }
}

pub(crate) static PENDING: PendingWrites = PendingWrites::new();

/// From `write_after`, under the flights lock: a CPU write over `bytes()`
/// rides on committed buffer `serial` (`completed()`: the newest complete
/// one). Only `skip_overlap` asks either, and keeps it.
pub(crate) fn attached(serial: u64, bytes: impl FnOnce() -> Option<Bytes>, completed: impl FnOnce() -> u64) {
    if mode() != Mode::SkipOverlap { return; }
    let Some(bytes) = bytes() else { return };
    if let Some(len) = PENDING.attached(serial, bytes, completed()) { STATS.attach(len); }
}

/// What the ordered settle saved against W12-192's, since the last line.
#[derive(Debug, Default)]
pub(crate) struct Stats {
    pub(crate) settles: AtomicU64,
    pub(crate) stalls_avoided: AtomicU64,
    pub(crate) narrowed: AtomicU64,
    pub(crate) target_serial_delta: AtomicU64,
    pub(crate) mismatch: AtomicU64,
    pub(crate) avoidable_wait_us: AtomicU64,
    pub(crate) parity_checks: AtomicU64,
    pub(crate) parity_mismatch: AtomicU64,
    pub(crate) bound_direct: AtomicU64,
    pub(crate) bound_compute: AtomicU64,
    pub(crate) bound_cpu: AtomicU64,
    pub(crate) overlap_skipped: AtomicU64,
    pub(crate) overlap_narrowed: AtomicU64,
    pub(crate) overlap_waits: AtomicU64,
    pub(crate) overlap_unknown: AtomicU64,
    pub(crate) overlap_timeouts: AtomicU64,
    pub(crate) overlap_attached: AtomicU64,
    pub(crate) overlap_pending_max: AtomicU64,
    pub(crate) overlap_regen: AtomicU64,
}

/// How the ordered target compares with W12-192's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Saving {
    /// Same target, or nothing to wait for either way.
    None,
    /// The ordered settle waits for nothing.
    Avoided,
    /// It waits for this earlier serial.
    Narrowed(u64),
}

impl Stats {
    pub(crate) const fn new() -> Self {
        Self {
            settles: AtomicU64::new(0),
            stalls_avoided: AtomicU64::new(0),
            narrowed: AtomicU64::new(0),
            target_serial_delta: AtomicU64::new(0),
            mismatch: AtomicU64::new(0),
            avoidable_wait_us: AtomicU64::new(0),
            parity_checks: AtomicU64::new(0),
            parity_mismatch: AtomicU64::new(0),
            bound_direct: AtomicU64::new(0),
            bound_compute: AtomicU64::new(0),
            bound_cpu: AtomicU64::new(0),
            overlap_skipped: AtomicU64::new(0),
            overlap_narrowed: AtomicU64::new(0),
            overlap_waits: AtomicU64::new(0),
            overlap_unknown: AtomicU64::new(0),
            overlap_timeouts: AtomicU64::new(0),
            overlap_attached: AtomicU64::new(0),
            overlap_pending_max: AtomicU64::new(0),
            overlap_regen: AtomicU64::new(0),
        }
    }

    fn note(&self, base: Option<u64>, ordered: Option<u64>, completed: u64) -> Saving {
        let Some(base) = base else {
            if ordered.is_some() { self.mismatch.fetch_add(1, Ordering::Relaxed); }
            return Saving::None;
        };
        self.settles.fetch_add(1, Ordering::Relaxed);
        match ordered {
            None => {
                self.stalls_avoided.fetch_add(1, Ordering::Relaxed);
                self.target_serial_delta.fetch_add(base - completed, Ordering::Relaxed);
                Saving::Avoided
            }
            Some(t) if t > base => {
                self.mismatch.fetch_add(1, Ordering::Relaxed);
                Saving::None
            }
            Some(t) if t < base => {
                self.narrowed.fetch_add(1, Ordering::Relaxed);
                self.target_serial_delta.fetch_add(base - t, Ordering::Relaxed);
                Saving::Narrowed(t)
            }
            Some(_) => Saving::None,
        }
    }

    pub(crate) fn waited(&self, us: u64) {
        self.avoidable_wait_us.fetch_add(us, Ordering::Relaxed);
    }

    pub(crate) fn parity(&self, same: bool) {
        self.parity_checks.fetch_add(1, Ordering::Relaxed);
        if !same { self.parity_mismatch.fetch_add(1, Ordering::Relaxed); }
    }

    /// Which bound reaches W12-192's target `base`, and whether `skip`
    /// would still wait for the attached CPU write ([`Bounds::cpu`]).
    fn bounds(&self, base: u64, bounds: Bounds, completed: u64) {
        if bounds.direct >= base { self.bound_direct.fetch_add(1, Ordering::Relaxed); }
        if bounds.compute >= base { self.bound_compute.fetch_add(1, Ordering::Relaxed); }
        if ordered(Some(base), bounds.cpu, completed).is_some() { self.bound_cpu.fetch_add(1, Ordering::Relaxed); }
    }

    /// `[settles, stalls_avoided, narrowed, target_serial_delta, mismatch,
    /// avoidable_wait_us, parity_checks, parity_mismatch, bound_direct,
    /// bound_compute, bound_cpu]`, reset.
    pub(crate) fn take(&self) -> [u64; 11] {
        [&self.settles, &self.stalls_avoided, &self.narrowed, &self.target_serial_delta, &self.mismatch,
            &self.avoidable_wait_us, &self.parity_checks, &self.parity_mismatch, &self.bound_direct, &self.bound_compute,
            &self.bound_cpu]
            .map(|c| c.swap(0, Ordering::Relaxed))
    }

    /// `skip_overlap` against `skip` at one settle: `skip`'s target `cpu`,
    /// this mode's `target`, and whether the read set was `known`.
    fn note_overlap(&self, cpu: Option<u64>, target: Option<u64>, known: bool) {
        let count = |c: &AtomicU64| { c.fetch_add(1, Ordering::Relaxed); };
        match (cpu, target) {
            (Some(_), None) => count(&self.overlap_skipped),
            (Some(c), Some(t)) if t < c => count(&self.overlap_narrowed),
            _ => {}
        }
        if target.is_some() { count(if known { &self.overlap_waits } else { &self.overlap_unknown }); }
    }

    /// A write was recorded; `len` entries are pending with it.
    fn attach(&self, len: usize) {
        self.overlap_attached.fetch_add(1, Ordering::Relaxed);
        self.overlap_pending_max.fetch_max(len as u64, Ordering::Relaxed);
    }

    /// The views moved after a settle: it is taken again as `skip`.
    pub(crate) fn regen(&self) {
        self.overlap_regen.fetch_add(1, Ordering::Relaxed);
    }

    /// `[overlap_skipped, overlap_narrowed, overlap_waits, overlap_unknown,
    /// overlap_timeouts, overlap_attached, overlap_pending_max,
    /// overlap_regen]`, reset.
    pub(crate) fn take_overlap(&self) -> [u64; 8] {
        [&self.overlap_skipped, &self.overlap_narrowed, &self.overlap_waits, &self.overlap_unknown, &self.overlap_timeouts,
            &self.overlap_attached, &self.overlap_pending_max, &self.overlap_regen]
            .map(|c| c.swap(0, Ordering::Relaxed))
    }
}

/// The target `settle_lanes` waits for under `mode`, and what the ordered
/// one would save: `base` off, in shadow and in shadow0, the ordered one on,
/// the pending attached CPU write under skip. `bounds` is asked only when the
/// lever is on. Shadow0 reports every wait as [`Saving::Avoided`], so the
/// sample is taken before any of it. `settle_lanes` calls
/// [`choose_overlap`]; this is its form with no read set (`skip_overlap`
/// then waits as `skip`).
#[cfg(test)]
pub(crate) fn choose(mode: Mode, base: Option<u64>, bounds: impl FnOnce() -> Bounds, completed: u64, stats: &Stats) -> (Option<u64>, Saving) {
    choose_overlap(mode, base, bounds, || Overlap::Unknown, completed, stats)
}

/// [`choose`], with `overlap` asked only under `skip_overlap` (after
/// `bounds`): the bound there is the newest pending CPU write meeting the
/// run's read set, or `skip`'s [`Bounds::cpu`] when that set is unknown.
pub(crate) fn choose_overlap(
    mode: Mode,
    base: Option<u64>,
    bounds: impl FnOnce() -> Bounds,
    overlap: impl FnOnce() -> Overlap,
    completed: u64,
    stats: &Stats,
) -> (Option<u64>, Saving) {
    let Some(serial) = base.filter(|_| mode != Mode::Off) else { return (base, Saving::None) };
    let bounds = bounds();
    stats.bounds(serial, bounds, completed);
    let bound = match mode {
        Mode::Skip => bounds.cpu,
        Mode::SkipOverlap => {
            let found = overlap();
            let bound = match found { Overlap::Known(newest) => newest, Overlap::Unknown => bounds.cpu };
            stats.note_overlap(ordered(base, bounds.cpu, completed), ordered(base, bound, completed), found != Overlap::Unknown);
            bound
        }
        _ => bounds.direct.max(bounds.compute),
    };
    let ordered = ordered(base, bound, completed);
    let saving = stats.note(base, ordered, completed);
    match mode {
        Mode::On | Mode::Skip | Mode::SkipOverlap => (ordered, saving),
        Mode::Shadow0 => (base, Saving::Avoided),
        Mode::Off | Mode::Shadow => (base, saving),
    }
}

/// What `settle_lanes` reports for the result of [`wait_stages`]: nothing to
/// wait for, settled, or a wait that gave up, after which the run reads
/// nothing (`TimedOut`). Under `skip_overlap` a give-up is counted.
#[cfg(any(windows, test))]
pub(crate) fn settle_outcome(mode: Mode, done: Option<bool>, stats: &Stats) -> super::metal_rt_exec::SettleOutcome {
    use super::metal_rt_exec::SettleOutcome;
    match done {
        None => SettleOutcome::Idle,
        Some(true) => SettleOutcome::Settled,
        Some(false) => {
            if mode == Mode::SkipOverlap { stats.overlap_timeouts.fetch_add(1, Ordering::Relaxed); }
            SettleOutcome::TimedOut
        }
    }
}

/// How `settle_lanes` waits for `target`, the one [`choose`] gave. In shadow
/// or shadow0 with a saving, in two stages: first, untimed, for the ordered target
/// (nothing when the stall is avoided), so everything the RT op is ordered
/// after has landed; then `at_ordered` runs (the parity sample's first read,
/// what `1` would read); then on for `target` (W12-192's), and only that
/// stage is timed (`now_us`) into `avoidable_wait_us`. The total wait is the
/// one without the shadow. Otherwise one wait. `None` with nothing to wait
/// for, else whether `target` completed; `at_ordered` runs only before a
/// stage 2 that is waited for.
pub(crate) fn wait_stages(
    mode: Mode,
    target: Option<u64>,
    saving: Saving,
    wait: &mut dyn FnMut(u64) -> bool,
    at_ordered: &mut dyn FnMut(),
    now_us: &mut dyn FnMut() -> u64,
    stats: &Stats,
) -> Option<bool> {
    let target = target?;
    if !mode.samples() || saving == Saving::None {
        return Some(wait(target));
    }
    if let Saving::Narrowed(ordered) = saving && !wait(ordered) {
        return Some(false);
    }
    at_ordered();
    let started = now_us();
    let done = wait(target);
    stats.waited(now_us().saturating_sub(started));
    Some(done)
}

pub(crate) static STATS: Stats = Stats::new();

/// The `[vm-rt-ordered]` line for `frame`, if one is due.
pub(crate) fn line(frame: u64, mode: Mode, stats: &Stats) -> Option<String> {
    if mode == Mode::Off || !frame.is_multiple_of(LOG_PERIOD) { return None; }
    let [settles, avoided, narrowed, delta, mismatch, us, checks, torn, direct, compute, cpu] = stats.take();
    let line = format!("[vm-rt-ordered] frame={frame} mode={} settles={settles} stalls_avoided={avoided} \
        narrowed={narrowed} target_serial_delta={delta} mismatch={mismatch} avoidable_wait_us={us} \
        parity_checks={checks} parity_mismatch={torn} bound_direct={direct} bound_compute={compute} bound_cpu={cpu}", mode.name());
    if mode != Mode::SkipOverlap { return Some(line); }
    let [skipped, narrower, waits, unknown, timeouts, attached, pending_max, regen] = stats.take_overlap();
    Some(format!("{line} overlap_skipped={skipped} overlap_narrowed={narrower} overlap_waits={waits} \
        overlap_unknown={unknown} overlap_timeouts={timeouts} overlap_attached={attached} overlap_pending_max={pending_max} \
        overlap_regen={regen}"))
}

/// At a present (lanes on).
pub(crate) fn frame_done(frame: u64) {
    if let Some(line) = line(frame, mode(), &STATS) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_one_shadow_shadow0_and_skip_only() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("1"))), Mode::On);
        assert_eq!(Mode::parse(Some(OsStr::new("shadow"))), Mode::Shadow);
        assert_eq!(Mode::parse(Some(OsStr::new("shadow0"))), Mode::Shadow0);
        assert_eq!(Mode::parse(Some(OsStr::new("skip"))), Mode::Skip);
        for off in ["", "0", "true", " 1", "Shadow", "on", "Shadow0", "shadow1", "skip ", "Skip", "2"] {
            assert_eq!(Mode::parse(Some(OsStr::new(off))), Mode::Off, "{off:?}");
        }
    }

    #[test]
    fn ordered_never_passes_the_base_and_skips_completed_bounds() {
        // An unordered compute flight 9 after direct producer 6: wait for 6.
        assert_eq!(ordered(Some(9), 6, 2), Some(6));
        // The ordered producers completed: no wait while 9 runs.
        assert_eq!(ordered(Some(9), 6, 6), None);
        // Nothing in flight.
        assert_eq!(ordered(None, 6, 0), None);
        // A bound past the base (an ordered serial newer than W12-192's
        // producer cannot be: both come from the same commits) is clamped.
        assert_eq!(ordered(Some(9), 12, 2), Some(9));
    }

    fn direct(serial: u64) -> Bounds {
        Bounds { direct: serial, ..Bounds::default() }
    }

    #[test]
    fn off_and_shadow_wait_for_the_base_and_only_on_narrows() {
        let s = Stats::new();
        let mut asked = false;
        assert_eq!(choose(Mode::Off, Some(9), || { asked = true; direct(4) }, 2, &s), (Some(9), Saving::None));
        assert!(!asked, "off asks the joins nothing");
        assert_eq!(choose(Mode::Shadow, Some(9), || direct(4), 2, &s), (Some(9), Saving::Narrowed(4)));
        assert_eq!(choose(Mode::Shadow, Some(9), || direct(4), 4, &s), (Some(9), Saving::Avoided));
        assert_eq!(choose(Mode::On, Some(9), || direct(4), 2, &s), (Some(4), Saving::Narrowed(4)));
        assert_eq!(choose(Mode::On, Some(9), || direct(4), 4, &s), (None, Saving::Avoided));
        assert_eq!(choose(Mode::On, Some(9), || direct(9), 4, &s), (Some(9), Saving::None));
        assert_eq!(choose(Mode::On, None, || direct(9), 4, &s), (None, Saving::None));
        // The ordered compute serial bounds too.
        assert_eq!(choose(Mode::On, Some(9), || Bounds { direct: 3, compute: 6, cpu: 0 }, 2, &s), (Some(6), Saving::Narrowed(6)));
        s.waited(1500);
        s.parity(true);
        s.parity(false);
        let line = line(120, Mode::Shadow, &s).expect("due");
        assert_eq!(line, "[vm-rt-ordered] frame=120 mode=shadow settles=6 stalls_avoided=2 narrowed=3 \
            target_serial_delta=23 mismatch=0 avoidable_wait_us=1500 parity_checks=2 parity_mismatch=1 \
            bound_direct=1 bound_compute=0 bound_cpu=0");
        assert!(super::line(121, Mode::On, &s).is_none());
        assert!(super::line(180, Mode::Off, &s).is_none());
    }

    /// W12-215 shadow0: W12-192's target at every settle, the sample before
    /// any wait (always `Avoided`) whatever the ordered one would save,
    /// while the counters still say what the ordered settle would do.
    /// `bound_direct` / `bound_compute` count the bounds that reach the
    /// base, `bound_cpu` the settles `skip` would still wait at for a
    /// pending attached CPU write, in shadow and shadow0 alike.
    #[test]
    fn shadow0_waits_for_the_base_and_samples_before_every_wait() {
        let s = Stats::new();
        assert_eq!(choose(Mode::Shadow0, Some(9), || direct(4), 2, &s), (Some(9), Saving::Avoided));
        assert_eq!(choose(Mode::Shadow0, Some(9), || direct(9), 2, &s), (Some(9), Saving::Avoided));
        assert_eq!(choose(Mode::Shadow0, Some(9), || Bounds { direct: 2, compute: 9, cpu: 0 }, 2, &s), (Some(9), Saving::Avoided));
        assert_eq!(choose(Mode::Shadow0, None, || direct(9), 2, &s), (None, Saving::None));
        assert_eq!(choose(Mode::Shadow, Some(9), || Bounds { direct: 9, compute: 9, cpu: 0 }, 2, &s), (Some(9), Saving::None));
        // A CPU write rides on 5, not yet complete: skip would wait for it.
        assert_eq!(choose(Mode::Shadow0, Some(9), || Bounds { direct: 9, compute: 0, cpu: 5 }, 2, &s), (Some(9), Saving::Avoided));
        // It completed: skip would not.
        assert_eq!(choose(Mode::Shadow0, Some(9), || Bounds { direct: 9, compute: 0, cpu: 5 }, 5, &s), (Some(9), Saving::Avoided));
        let line = line(60, Mode::Shadow0, &s).expect("due");
        assert_eq!(line, "[vm-rt-ordered] frame=60 mode=shadow0 settles=6 stalls_avoided=0 narrowed=1 \
            target_serial_delta=5 mismatch=0 avoidable_wait_us=0 parity_checks=0 parity_mismatch=0 \
            bound_direct=4 bound_compute=2 bound_cpu=1");
    }

    /// W12-215 skip: no GPU producer is waited for, however new (the direct
    /// producer and the ordered compute serial are ignored), only the newest
    /// buffer a pending `write_after` CPU write rides on; once that buffer
    /// completed, nothing.
    #[test]
    fn skip_waits_only_for_a_pending_attached_cpu_write() {
        let s = Stats::new();
        let gpu = Bounds { direct: 9, compute: 8, cpu: 0 };
        assert_eq!(choose(Mode::Skip, Some(9), || gpu, 2, &s), (None, Saving::Avoided));
        let attached = Bounds { cpu: 5, ..gpu };
        assert_eq!(choose(Mode::Skip, Some(9), || attached, 2, &s), (Some(5), Saving::Narrowed(5)));
        assert_eq!(choose(Mode::Skip, Some(9), || attached, 5, &s), (None, Saving::Avoided), "the write landed");
        // Attached to the newest producer: the whole wait stays.
        assert_eq!(choose(Mode::Skip, Some(9), || Bounds { cpu: 9, ..gpu }, 2, &s), (Some(9), Saving::None));
        assert_eq!(choose(Mode::Skip, None, || attached, 2, &s), (None, Saving::None));
        let line = line(60, Mode::Skip, &s).expect("due");
        assert!(line.starts_with("[vm-rt-ordered] frame=60 mode=skip settles=4 stalls_avoided=2 narrowed=1 "), "{line}");
        assert!(line.ends_with(" parity_checks=0 parity_mismatch=0 bound_direct=4 bound_compute=0 bound_cpu=2"), "{line}");
    }

    /// Shadow, narrowed from W12-192's 9 to the ordered 4: waits for 4, reads
    /// the sample, then waits for 9 and times that stage alone; avoided: the
    /// sample first, then the timed wait for 9; off, on or no saving: one
    /// untimed wait, no sample. A stage 1 that gives up samples nothing.
    #[test]
    fn shadow_waits_in_two_stages_and_times_only_the_second() {
        #[derive(Debug, PartialEq)]
        enum Step { Wait(u64), Sample }
        let run = |mode, target, saving, give_up: Option<u64>| {
            let steps = std::cell::RefCell::new(Vec::new());
            let clock = std::cell::Cell::new(0u64);
            let s = Stats::new();
            let done = wait_stages(
                mode,
                target,
                saving,
                &mut |serial| {
                    steps.borrow_mut().push(Step::Wait(serial));
                    // Stage 1 (to 4) takes 700 us, stage 2 (to 9) 300 us.
                    clock.set(clock.get() + if serial == 4 { 700 } else { 300 });
                    give_up != Some(serial)
                },
                &mut || steps.borrow_mut().push(Step::Sample),
                &mut || clock.get(),
                &s,
            );
            (done, steps.into_inner(), s.take()[5])
        };
        use Step::*;
        assert_eq!(run(Mode::Shadow, Some(9), Saving::Narrowed(4), None), (Some(true), vec![Wait(4), Sample, Wait(9)], 300));
        assert_eq!(run(Mode::Shadow, Some(9), Saving::Avoided, None), (Some(true), vec![Sample, Wait(9)], 300));
        assert_eq!(run(Mode::Shadow, Some(9), Saving::Narrowed(4), Some(4)), (Some(false), vec![Wait(4)], 0));
        assert_eq!(run(Mode::Shadow, Some(9), Saving::Narrowed(4), Some(9)), (Some(false), vec![Wait(4), Sample, Wait(9)], 300));
        assert_eq!(run(Mode::Shadow, Some(9), Saving::None, None), (Some(true), vec![Wait(9)], 0));
        assert_eq!(run(Mode::On, Some(4), Saving::Narrowed(4), None), (Some(true), vec![Wait(4)], 0));
        assert_eq!(run(Mode::Off, Some(9), Saving::None, None), (Some(true), vec![Wait(9)], 0));
        assert_eq!(run(Mode::Shadow, None, Saving::None, None), (None, vec![], 0));
        // Shadow0: the sample first, then the whole wait, timed; skip: no sample.
        assert_eq!(run(Mode::Shadow0, Some(9), Saving::Avoided, None), (Some(true), vec![Sample, Wait(9)], 300));
        assert_eq!(run(Mode::Shadow0, Some(9), Saving::Avoided, Some(9)), (Some(false), vec![Sample, Wait(9)], 300));
        assert_eq!(run(Mode::Skip, Some(4), Saving::Narrowed(4), None), (Some(true), vec![Wait(4)], 0));
        assert_eq!(run(Mode::Skip, None, Saving::Avoided, None), (None, vec![], 0));
    }

    /// Bytes covering exactly the pages `[first, last]`, from inside the first
    /// to inside the last.
    fn bytes(first: u64, last: u64) -> Bytes {
        Bytes { start: (first << PAGE_SHIFT) + 0x10, end: (last << PAGE_SHIFT) + 0xff0 }
    }

    fn span(first: u64, last: u64) -> PageSpan {
        PageSpan { first, last }
    }

    fn set(reads: &[Bytes], tables: &[Bytes]) -> ReadSet {
        ReadSet { reads: reads.to_vec(), tables: tables.to_vec() }
    }

    /// No physical view is shown twice.
    fn plain(_: u64, _: u64, _: &mut dyn FnMut(u64, u64)) -> bool {
        true
    }

    /// [`overlap`] with `set` and no aliases.
    fn found(pending: &[(u64, Bytes)], set: &ReadSet, completed: u64) -> Overlap {
        overlap(pending, &mut || Some(set.clone()), completed, &mut plain)
    }

    #[test]
    fn skip_overlap_parses_and_leaves_the_other_modes_alone() {
        assert_eq!(Mode::parse(Some(OsStr::new("skip_overlap"))), Mode::SkipOverlap);
        for off in ["skip_overlap ", "Skip_overlap", "skip-overlap", "skipoverlap", "overlap"] {
            assert_eq!(Mode::parse(Some(OsStr::new(off))), Mode::Off, "{off:?}");
        }
        assert_eq!(Mode::SkipOverlap.name(), "skip_overlap");
        assert!(!Mode::SkipOverlap.samples());
    }

    #[test]
    fn pages_and_spans_meet_on_shared_pages_only() {
        assert_eq!(Bytes { start: 0x1000, end: 0x1000 }.pages(), None);
        assert_eq!(Bytes { start: 0x1fff, end: 0x2000 }.pages(), Some(span(1, 1)));
        assert_eq!(Bytes { start: 0x1fff, end: 0x2001 }.pages(), Some(span(1, 2)));
        assert_eq!(Bytes::at(u64::MAX - 7, 7), Some(Bytes { start: u64::MAX - 7, end: u64::MAX }));
        assert_eq!(Bytes::at(u64::MAX - 7, 8), None);
        let spans = Spans::new(vec![span(9, 9), span(3, 4), span(5, 6), span(12, 20)]);
        assert_eq!(spans, Spans(vec![span(3, 6), span(9, 9), span(12, 20)]), "sorted, adjacent spans merged");
        for (s, meets) in [((0, 2), false), ((0, 3), true), ((6, 8), true), ((7, 8), false), ((10, 11), false),
            ((10, 12), true), ((20, 30), true), ((21, 30), false), ((1, 30), true)] {
            assert_eq!(spans.meets(span(s.0, s.1)), meets, "{s:?}");
        }
        assert!(!Spans::default().meets(span(0, u64::MAX)));
        // A span inside another never cuts it short.
        let nested = Spans::new(vec![span(10, 12), span(11, 11)]);
        assert_eq!(nested, Spans(vec![span(10, 12)]));
        assert!(nested.meets(span(12, 12)));
    }

    /// The bound is the newest pending write sharing a page with the read
    /// set: a write meeting it only at its last page counts (`StartOnly`,
    /// `HalfOpen`), an older meeting write never hides a newer one
    /// (`Oldest`), a write elsewhere is not waited for (`WaitAnyCpu`), and
    /// one whose buffer completed is gone. A write on a pointer array, or no
    /// read set, is unknown; with nothing pending the reads are not asked.
    #[test]
    fn overlap_is_the_newest_pending_write_meeting_the_reads() {
        let reads = set(&[bytes(10, 12)], &[]);
        assert_eq!(found(&[(5, bytes(8, 10))], &reads, 0), Overlap::Known(5), "its last page only");
        assert_eq!(found(&[(5, bytes(12, 14))], &reads, 0), Overlap::Known(5), "its first page only");
        assert_eq!(found(&[(5, bytes(9, 13))], &reads, 0), Overlap::Known(5), "around the reads");
        assert_eq!(found(&[(7, bytes(11, 11)), (4, bytes(10, 10))], &reads, 0), Overlap::Known(7));
        assert_eq!(found(&[(4, bytes(10, 10)), (7, bytes(11, 11))], &reads, 0), Overlap::Known(7));
        assert_eq!(found(&[(4, bytes(10, 10)), (9, bytes(20, 20)), (8, bytes(13, 19))], &reads, 0), Overlap::Known(4), "elsewhere");
        assert_eq!(found(&[(9, bytes(20, 20))], &reads, 0), Overlap::Known(0));
        assert_eq!(found(&[(3, bytes(10, 10))], &reads, 3), Overlap::Known(0), "landed");
        // One byte short of the reads' page on either side.
        let edge = set(&[Bytes { start: 10 << PAGE_SHIFT, end: 11 << PAGE_SHIFT }], &[]);
        assert_eq!(found(&[(5, Bytes { start: 0x9000, end: 10 << PAGE_SHIFT })], &edge, 0), Overlap::Known(0));
        assert_eq!(found(&[(5, Bytes { start: 11 << PAGE_SHIFT, end: 0xc000 })], &edge, 0), Overlap::Known(0));
        assert_eq!(found(&[(5, Bytes { start: 0x9000, end: (10 << PAGE_SHIFT) + 1 })], &edge, 0), Overlap::Known(5));
        let through = set(&[bytes(10, 12)], &[bytes(30, 30)]);
        assert_eq!(found(&[(5, bytes(30, 31))], &through, 0), Overlap::Unknown, "a pointer array still to land");
        assert_eq!(found(&[(5, bytes(30, 31))], &through, 5), Overlap::Known(0));
        assert_eq!(found(&[(5, bytes(11, 11))], &through, 0), Overlap::Known(5));
        assert_eq!(overlap(&[(5, bytes(11, 11))], &mut || None, 0, &mut plain), Overlap::Unknown);
        let mut asked = false;
        assert_eq!(overlap(&[(3, bytes(11, 11))], &mut || { asked = true; None }, 3, &mut plain), Overlap::Known(0));
        assert!(!asked, "nothing pending: the reads are not asked");
    }

    /// One physical page shown at two guest addresses: a write through one
    /// view meets a read through the other, on either side of the test and
    /// for pointer arrays too; a range whose views cannot be told meets
    /// everything.
    #[test]
    fn overlap_meets_through_every_physical_view() {
        // Guest pages 10 and 40 both show section page 0x1_0000.
        let section = 0x1_0000u64 << PAGE_SHIFT;
        let mut views = |va: u64, len: u64, emit: &mut dyn FnMut(u64, u64)| {
            for page in (va >> PAGE_SHIFT)..=((va + len - 1) >> PAGE_SHIFT) {
                if page == 10 || page == 40 { emit(section, 1 << PAGE_SHIFT); }
            }
            true
        };
        let at40 = set(&[bytes(40, 40)], &[]);
        assert_eq!(overlap(&[(5, bytes(10, 10))], &mut || Some(at40.clone()), 0, &mut views), Overlap::Known(5));
        assert_eq!(found(&[(5, bytes(10, 10))], &at40, 0), Overlap::Known(0), "by guest address alone they miss");
        let table40 = set(&[], &[bytes(40, 40)]);
        assert_eq!(overlap(&[(5, bytes(9, 10))], &mut || Some(table40.clone()), 0, &mut views), Overlap::Unknown);
        assert_eq!(overlap(&[(5, bytes(11, 11))], &mut || Some(at40.clone()), 0, &mut views), Overlap::Known(0));
        let mut write_untold = |va: u64, _: u64, _: &mut dyn FnMut(u64, u64)| va >> PAGE_SHIFT != 11;
        assert_eq!(overlap(&[(5, bytes(11, 11))], &mut || Some(at40.clone()), 0, &mut write_untold), Overlap::Unknown);
        let mut read_untold = |va: u64, _: u64, _: &mut dyn FnMut(u64, u64)| va >> PAGE_SHIFT != 40;
        assert_eq!(overlap(&[(5, bytes(11, 11))], &mut || Some(at40.clone()), 0, &mut read_untold), Overlap::Unknown);
        let mut overflow = |_: u64, _: u64, emit: &mut dyn FnMut(u64, u64)| { emit(u64::MAX, 2); true };
        assert_eq!(overlap(&[(5, bytes(11, 11))], &mut || Some(at40.clone()), 0, &mut overflow), Overlap::Unknown);
    }

    /// Each settle is checked against its own read set, never one an
    /// earlier settle asked (`StaleRS`); entries drop once their buffer
    /// completed, at a settle and at an attach alike, so writes that keep
    /// coming with no settle do not pile up.
    #[test]
    fn pending_writes_check_each_settle_against_its_own_reads() {
        let p = PendingWrites::new();
        assert_eq!(p.attached(5, bytes(10, 10), 0), Some(1));
        assert_eq!(p.attached(6, Bytes { start: 0x30_000, end: 0x30_000 }, 0), None, "an empty write carries nothing");
        let (here, there) = (set(&[bytes(10, 10)], &[]), set(&[bytes(20, 20)], &[]));
        let check = |reads: &ReadSet, completed| p.overlap(&mut || Some(reads.clone()), completed, &mut plain);
        assert_eq!(check(&there, 0), Overlap::Known(0));
        assert_eq!(check(&here, 0), Overlap::Known(5));
        assert_eq!(check(&there, 0), Overlap::Known(0));
        assert_eq!(check(&here, 0), Overlap::Known(5));
        assert_eq!(p.attached(4, bytes(10, 10), 3), Some(2));
        assert_eq!(p.attached(3, bytes(10, 10), 3), None, "a write on a buffer already complete has landed");
        assert_eq!(p.overlap(&mut || Some(here.clone()), 4, &mut plain), Overlap::Known(5));
        assert_eq!(p.pending(4).len(), 1);
        assert_eq!(p.overlap(&mut || Some(here.clone()), 5, &mut plain), Overlap::Known(0));
        assert_eq!(p.pending(5).len(), 0);
        // A write per buffer, each buffer complete by the next attach.
        for serial in 10..200 {
            assert_eq!(p.attached(serial, bytes(1, 1), serial - 1), Some(1), "{serial}");
        }
        // Two writes on one buffer both stay.
        assert_eq!(p.attached(300, bytes(2, 2), 199), Some(1));
        assert_eq!(p.attached(300, bytes(3, 3), 199), Some(2));
    }

    /// `skip_overlap` waits for the newest pending write meeting the reads,
    /// as `skip` when they are unknown, never past W12-192's target, and
    /// counts against `skip` on its own line, with the writes recorded and
    /// the longest pending list; `choose` alone (no read set) is `skip`.
    #[test]
    fn skip_overlap_waits_only_for_a_write_meeting_the_reads() {
        let s = Stats::new();
        let gpu = Bounds { direct: 9, compute: 8, cpu: 7 };
        let mode = Mode::SkipOverlap;
        assert_eq!(choose_overlap(mode, Some(9), || gpu, || Overlap::Known(0), 2, &s), (None, Saving::Avoided));
        assert_eq!(choose_overlap(mode, Some(9), || gpu, || Overlap::Known(5), 2, &s), (Some(5), Saving::Narrowed(5)));
        assert_eq!(choose_overlap(mode, Some(9), || gpu, || Overlap::Known(7), 2, &s), (Some(7), Saving::Narrowed(7)));
        assert_eq!(choose_overlap(mode, Some(9), || gpu, || Overlap::Unknown, 2, &s), (Some(7), Saving::Narrowed(7)));
        assert_eq!(choose_overlap(mode, Some(9), || gpu, || Overlap::Known(5), 5, &s), (None, Saving::Avoided), "landed");
        assert_eq!(choose_overlap(mode, Some(6), || gpu, || Overlap::Known(7), 2, &s), (Some(6), Saving::None), "clamped");
        assert_eq!(choose(mode, Some(9), || gpu, 2, &s), (Some(7), Saving::Narrowed(7)), "no read set: skip");
        let mut asked = false;
        assert_eq!(choose_overlap(mode, None, || gpu, || { asked = true; Overlap::Known(0) }, 2, &s), (None, Saving::None));
        assert_eq!(choose_overlap(Mode::Skip, Some(9), || gpu, || { asked = true; Overlap::Known(0) }, 2, &s), (Some(7), Saving::Narrowed(7)));
        assert!(!asked, "only skip_overlap with something in flight asks for the reads");
        assert_eq!(settle_outcome(mode, Some(false), &s), super::super::metal_rt_exec::SettleOutcome::TimedOut);
        s.attach(1);
        s.attach(3);
        s.attach(2);
        s.regen();
        s.regen();
        let line = line(60, mode, &s).expect("due");
        assert!(line.starts_with("[vm-rt-ordered] frame=60 mode=skip_overlap settles=8 stalls_avoided=2 narrowed=5 "), "{line}");
        assert!(line.ends_with(" bound_direct=8 bound_compute=1 bound_cpu=8 overlap_skipped=2 overlap_narrowed=1 \
            overlap_waits=3 overlap_unknown=2 overlap_timeouts=1 overlap_attached=3 overlap_pending_max=3 overlap_regen=2"), "{line}");
        // The other modes' lines carry none of it.
        assert_eq!(choose_overlap(Mode::Skip, Some(9), || gpu, || Overlap::Known(0), 2, &s), (Some(7), Saving::Narrowed(7)));
        assert_eq!(settle_outcome(Mode::Skip, Some(false), &s), super::super::metal_rt_exec::SettleOutcome::TimedOut);
        assert!(super::line(120, Mode::Skip, &s).expect("due").ends_with(" bound_cpu=1"));
        assert_eq!(s.take_overlap(), [0; 8]);
    }

    /// `write_after`'s hook records a write, and asks for its bytes and the
    /// completed serial, only under `skip_overlap` (the lever the process
    /// runs with: this test means something in each mode's run).
    #[test]
    fn write_after_records_only_under_skip_overlap() {
        let on = mode() == Mode::SkipOverlap;
        let (mut asked, mut told) = (false, false);
        // A buffer no test completes.
        attached(u64::MAX, || { asked = true; Some(bytes(0x7_0000, 0x7_0000)) }, || { told = true; 0 });
        assert_eq!((asked, told), (on, on));
        let recorded = PENDING.pending(0).iter().any(|&(serial, b)| serial == u64::MAX && b == bytes(0x7_0000, 0x7_0000));
        assert_eq!(recorded, on);
    }

    /// A wait that gave up reads nothing in every mode (`TimeoutReads`).
    #[test]
    fn a_wait_that_gave_up_reads_nothing() {
        use super::super::metal_rt_exec::SettleOutcome;
        for mode in [Mode::Off, Mode::Shadow, Mode::On, Mode::Shadow0, Mode::Skip, Mode::SkipOverlap] {
            let s = Stats::new();
            assert_eq!(settle_outcome(mode, None, &s), SettleOutcome::Idle);
            assert_eq!(settle_outcome(mode, Some(true), &s), SettleOutcome::Settled);
            assert_eq!(settle_outcome(mode, Some(false), &s), SettleOutcome::TimedOut, "{mode:?}");
            assert_eq!(s.take_overlap()[4], u64::from(mode == Mode::SkipOverlap), "{mode:?}");
        }
    }

    /// `rt_skip_overlap.tla` on the code, with physical views: buffers
    /// committed in one order and completed as a prefix, CPU writes attached
    /// to running buffers, guest pages showing section pages, and RT settles
    /// each with its own read set. The `skip_overlap` target is exactly the
    /// newest pending write sharing a guest or section page with the reads
    /// (so no read is torn, and no wait is for a write elsewhere), `skip`'s
    /// when a pointer array is still to be written, and never later than
    /// `skip`'s.
    mod model {
        use super::*;
        use proptest::prelude::*;
        use std::collections::BTreeSet;

        /// Section pages, far from the guest pages.
        const SECTION: u64 = 1 << 20;

        #[derive(Clone, Debug)]
        enum Step {
            Submit,
            Complete,
            Attach { back: u64, first: u64, last: u64, lo: u64, hi: u64 },
            Settle { pages: Vec<u64>, tables: Vec<u64> },
        }

        fn step() -> impl Strategy<Value = Step> {
            prop_oneof![
                Just(Step::Submit),
                Just(Step::Complete),
                (0u64..4, 0u64..8, 0u64..4, 0u64..2048, 0u64..2048)
                    .prop_map(|(back, first, len, lo, hi)| Step::Attach { back, first, last: first + len, lo, hi }),
                (prop::collection::vec(0u64..12, 0..4), prop::collection::vec(0u64..12, 0..2))
                    .prop_map(|(pages, tables)| Step::Settle { pages, tables }),
            ]
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 2048, failure_persistence: None, ..ProptestConfig::default() })]
            #[test]
            fn skip_overlap_target_is_the_newest_meeting_write(
                views in prop::collection::vec(prop::option::of(0u64..3), 12),
                steps in prop::collection::vec(step(), 1..40),
            ) {
                // Guest page `p` shows section page `views[p]`, if any.
                let mut canon = |va: u64, len: u64, emit: &mut dyn FnMut(u64, u64)| {
                    for page in (va >> PAGE_SHIFT)..=((va + len - 1) >> PAGE_SHIFT) {
                        if let Some(Some(s)) = views.get(page as usize) { emit((SECTION + s) << PAGE_SHIFT, 1 << PAGE_SHIFT); }
                    }
                    true
                };
                let seen = |pages: &mut dyn Iterator<Item = u64>| -> BTreeSet<u64> {
                    pages.flat_map(|p| [Some(p), views.get(p as usize).copied().flatten().map(|s| SECTION + s)]).flatten().collect()
                };
                let pending = PendingWrites::new();
                let stats = Stats::new();
                let (mut latest, mut completed, mut cpu) = (0u64, 0u64, 0u64);
                let mut writes: Vec<(u64, BTreeSet<u64>)> = Vec::new();
                for step in steps {
                    match step {
                        Step::Submit => latest += 1,
                        Step::Complete => completed = (completed + 1).min(latest),
                        Step::Attach { back, first, last, lo, hi } => {
                            let serial = latest.saturating_sub(back);
                            if serial <= completed { continue; }
                            let write = Bytes { start: (first << PAGE_SHIFT) + lo, end: (last << PAGE_SHIFT) + 4096 - hi };
                            prop_assert!(pending.attached(serial, write, completed).is_some());
                            cpu = cpu.max(serial);
                            writes.push((serial, seen(&mut (first..=last))));
                        }
                        Step::Settle { pages, tables } => {
                            let page = |&p: &u64| Bytes { start: p << PAGE_SHIFT, end: (p + 1) << PAGE_SHIFT };
                            let reads = ReadSet { reads: pages.iter().map(page).collect(), tables: tables.iter().map(page).collect() };
                            let (read, table) = (seen(&mut pages.iter().copied()), seen(&mut tables.iter().copied()));
                            let base = (latest > completed).then_some(latest);
                            let bounds = Bounds { direct: latest, compute: 0, cpu };
                            let (target, _) = choose_overlap(Mode::SkipOverlap, base, || bounds,
                                || pending.overlap(&mut || Some(reads.clone()), completed, &mut canon), completed, &stats);
                            let running = writes.iter().filter(|(serial, _)| *serial > completed);
                            let skip = ordered(base, cpu, completed);
                            let expected = if running.clone().any(|(_, w)| !w.is_disjoint(&table)) {
                                skip
                            } else {
                                let newest = running.filter(|(_, w)| !w.is_disjoint(&read)).map(|(s, _)| *s).max().unwrap_or(0);
                                ordered(base, newest, completed)
                            };
                            prop_assert_eq!(target, expected);
                            prop_assert!(target <= skip, "never later than skip");
                        }
                    }
                }
            }
        }
    }
}
