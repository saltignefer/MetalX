//! Where the title's page-mapping calls spend their time, with
//! `VICTORY_FREE_RUN_THREADS=1` in the free-run window (off otherwise).
//!
//! A call ([`Kind`]) is timed whole; inside it, the waits and host work
//! of each [`Phase`] are timed too (only on a thread inside a timed call).
//! Phases do not nest, so `other` = call − phases is the call's own CPU
//! work (records, tables) and what no phase covers.
//!
//! Each title `PresentX` in the window logs a `free-run xmem` line: per
//! kind calls, ms, pages and calls of 10 ms or more; per phase ms and
//! count; per queue of remapped ranges ([`Queue`]) its merges, entries
//! sorted, ms and the longest queue a merge left (`queues=`). Every
//! [`SUMMARY_EVERY`] window frames, `free-run xmem calls` gives each
//! kind's call-time histogram since the settle frames.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// A title call that changes page mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `XMemMapPhysicalPages`.
    Map = 0,
    /// `XMemMapPhysicalPagesScatter`.
    Scatter,
    /// One mapping of `CopyPageMappingsBatchX` (`xmem::map_alias`), or a
    /// batch of them (`map_aliases`, `VICTORY_REMAP_BATCH=1`).
    Alias,
    /// `CopyPageMappingsBatchX` whole: its drain, then its mappings.
    PageCopy,
}

const KINDS: usize = 4;
const KIND_NAMES: [&str; KINDS] = ["map", "scatter", "alias", "page_copy"];

/// Where a mapping call waits or works.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Taking xmem's one lock on its records (`physical()`).
    RecordsLock = 0,
    /// Taking the mapping gate: until every read of title memory in place
    /// over the range is done (`title_memory_remapping*`).
    Gate,
    /// Host page remaps (`host_remap::remap`, `VM_RemapPages`) of mapped
    /// pages and of pages a call left unmapped. Wine view calls (pages not
    /// host-mapped) are not timed: with host remap the window has none.
    Host,
    /// Telling the runtime the pages changed (`title_memory_remapped`:
    /// descriptors, in-place views, Metal wrappers, guard blocks).
    Notify,
    /// `CopyPageMappingsBatchX`'s wait for the submit thread.
    Drain,
}

/// A queue of remapped title ranges the backend drains at submission
/// boundaries (`backend::metal_remap_queue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Queue {
    /// Title-filled textures to evict (`texture_remaps`).
    Texture = 0,
    /// Guest wrappers to rewrap (`guest_remaps`).
    Guest,
}

const QUEUES: usize = 2;
const QUEUE_NAMES: [&str; QUEUES] = ["texture", "guest"];

const PHASES: usize = 5;
const PHASE_NAMES: [&str; PHASES] = ["records_lock", "gate", "host", "notify", "drain"];
const SUMMARY_EVERY: u64 = 120;
/// Call-time histogram bounds, microseconds: <100, <1000, <10000, <100000, more.
const BOUNDS: [u64; 4] = [100, 1_000, 10_000, 100_000];

struct Counts {
    calls: [AtomicU64; KINDS],
    us: [AtomicU64; KINDS],
    pages: [AtomicU64; KINDS],
    long: [AtomicU64; KINDS],
    phase_us: [AtomicU64; PHASES],
    phase_n: [AtomicU64; PHASES],
    merges: [AtomicU64; QUEUES],
    sorted: [AtomicU64; QUEUES],
    merge_us: [AtomicU64; QUEUES],
    longest: [AtomicU64; QUEUES],
}

impl Counts {
    const fn new() -> Self {
        Self {
            calls: [const { AtomicU64::new(0) }; KINDS],
            us: [const { AtomicU64::new(0) }; KINDS],
            pages: [const { AtomicU64::new(0) }; KINDS],
            long: [const { AtomicU64::new(0) }; KINDS],
            phase_us: [const { AtomicU64::new(0) }; PHASES],
            phase_n: [const { AtomicU64::new(0) }; PHASES],
            merges: [const { AtomicU64::new(0) }; QUEUES],
            sorted: [const { AtomicU64::new(0) }; QUEUES],
            merge_us: [const { AtomicU64::new(0) }; QUEUES],
            longest: [const { AtomicU64::new(0) }; QUEUES],
        }
    }
}

static FRAME: Counts = Counts::new();
static HISTOGRAM: [[AtomicU64; 5]; KINDS] = [const { [const { AtomicU64::new(0) }; 5] }; KINDS];
static SETTLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// Calls this thread is inside (phases count only inside one).
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn bucket(us: u64) -> usize {
    BOUNDS.iter().position(|&b| us < b).unwrap_or(BOUNDS.len())
}

/// Times a mapping call until it drops; inert unless the per-thread split is on.
#[must_use]
pub struct Call(Option<(Kind, Instant)>);

pub fn call(kind: Kind) -> Call {
    if !super::threads::enabled() { return Call(None); }
    DEPTH.with(|d| d.set(d.get() + 1));
    Call(Some((kind, Instant::now())))
}

impl Drop for Call {
    fn drop(&mut self) {
        let Some((kind, start)) = self.0 else { return };
        let us = start.elapsed().as_micros() as u64;
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        let k = kind as usize;
        FRAME.calls[k].fetch_add(1, Ordering::Relaxed);
        FRAME.us[k].fetch_add(us, Ordering::Relaxed);
        if us >= 10_000 { FRAME.long[k].fetch_add(1, Ordering::Relaxed); }
        if SETTLED.load(Ordering::Relaxed) { HISTOGRAM[k][bucket(us)].fetch_add(1, Ordering::Relaxed); }
    }
}

/// `n` pages changed by a call of `kind`.
pub fn pages(kind: Kind, n: usize) {
    if super::threads::enabled() { FRAME.pages[kind as usize].fetch_add(n as u64, Ordering::Relaxed); }
}

/// Times a phase until it drops, on a thread inside a timed call.
#[must_use]
pub struct PhaseTime(Option<(Phase, Instant)>);

pub fn phase(phase: Phase) -> PhaseTime {
    if !super::threads::enabled() || DEPTH.with(Cell::get) == 0 { return PhaseTime(None); }
    PhaseTime(Some((phase, Instant::now())))
}

impl Drop for PhaseTime {
    fn drop(&mut self) {
        let Some((phase, start)) = self.0 else { return };
        FRAME.phase_us[phase as usize].fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        FRAME.phase_n[phase as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// The start of a merge, while the per-thread split is on.
pub fn timer() -> Option<Instant> {
    super::threads::enabled().then(Instant::now)
}

/// A merge of `queue` started at `timer`: `sorted` entries in, `left` out.
pub fn merged(queue: Queue, sorted: usize, left: usize, timer: Option<Instant>) {
    let Some(start) = timer else { return };
    let us = start.elapsed().as_micros() as u64;
    let q = queue as usize;
    FRAME.merges[q].fetch_add(1, Ordering::Relaxed);
    FRAME.sorted[q].fetch_add(sorted as u64, Ordering::Relaxed);
    FRAME.merge_us[q].fetch_add(us, Ordering::Relaxed);
    FRAME.longest[q].fetch_max(left as u64, Ordering::Relaxed);
}

/// At a window `PresentX` (`super::threads::frame`).
pub(crate) fn frame(frame: u64, window_frame: u64, settled: bool) {
    SETTLED.store(settled, Ordering::Relaxed);
    let take = |a: &[AtomicU64]| -> Vec<u64> { a.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect() };
    let (calls, us, pages, long) = (take(&FRAME.calls), take(&FRAME.us), take(&FRAME.pages), take(&FRAME.long));
    let (phase_us, phase_n) = (take(&FRAME.phase_us), take(&FRAME.phase_n));
    let (merges, sorted, merge_us, longest) = (take(&FRAME.merges), take(&FRAME.sorted), take(&FRAME.merge_us), take(&FRAME.longest));
    let kinds: Vec<String> = (0..KINDS).filter(|&k| calls[k] != 0)
        .map(|k| format!("{}:{}/{}us/{}p/{}long", KIND_NAMES[k], calls[k], us[k], pages[k], long[k])).collect();
    let phases: Vec<String> = (0..PHASES).filter(|&p| phase_n[p] != 0)
        .map(|p| format!("{}:{}us/{}", PHASE_NAMES[p], phase_us[p], phase_n[p])).collect();
    let queues: Vec<String> = (0..QUEUES).filter(|&q| merges[q] != 0)
        .map(|q| format!("{}:{}/{}e/{}us/{}left", QUEUE_NAMES[q], merges[q], sorted[q], merge_us[q], longest[q])).collect();
    tracing::info!(frame, window_frame,
        calls = %if kinds.is_empty() { "-".into() } else { kinds.join(",") },
        phases = %if phases.is_empty() { "-".into() } else { phases.join(",") },
        queues = %if queues.is_empty() { "-".into() } else { queues.join(",") },
        "free-run xmem (kind:calls/us/pages/calls>=10ms; phase:us/count; queue:merges/entries sorted/us/longest left)");
    if settled && window_frame.is_multiple_of(SUMMARY_EVERY) {
        let rows: Vec<String> = (0..KINDS).map(|k| {
            let h: Vec<String> = HISTOGRAM[k].iter().map(|v| v.load(Ordering::Relaxed).to_string()).collect();
            format!("{}:{}", KIND_NAMES[k], h.join("/"))
        }).collect();
        tracing::info!(frame, histogram = %rows.join(","),
            "free-run xmem calls (since the settle frames; call time <0.1/<1/<10/<100/>=100 ms)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_split_at_the_bounds() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(99), 0);
        assert_eq!(bucket(100), 1);
        assert_eq!(bucket(9_999), 2);
        assert_eq!(bucket(10_000), 3);
        assert_eq!(bucket(100_000), 4);
    }

    #[test]
    fn inert_while_off() {
        // The test process sets no switch.
        assert!(call(Kind::Map).0.is_none());
        assert!(phase(Phase::Gate).0.is_none());
        assert_eq!(DEPTH.with(Cell::get), 0);
    }
}
