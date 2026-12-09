//! Spare texture heaps. A fresh
//! 64 or 256 MiB heap costs one residency commit of new memory, slow about
//! one time in five whatever else the commit carries. Here a background
//! thread keeps one empty heap per size class resident in a residency set
//! of its own, committed off the submission path and outside `chunks`, so
//! a texture that needs a new heap takes one already resident.
//!
//! `VICTORY_METAL_SPARE_TEXTURE_HEAPS_AHEAD=N` (3 when unset or empty, `0` turns it off;
//! spare-ahead 2026-12-01: interval -4.7/-4.9 ms, submit off-CPU -4.6 ms; 3 in the
//! mini-wins pack 2026-12-03): both classes
//! are armed from the start, before the texture path asks, and `N` (1..4)
//! 256 MiB spares are kept ready instead of one, refilled one after another
//! on the thread. Without it a class gets its first spare only after a miss,
//! and two 256 MiB heaps asked within one refill (19-85 ms) make the second on
//! the asking thread: in run tcon (texture-classes) 6 of 38 new 256 MiB heaps,
//! one of them at 3D frame 112 behind an 88.5 ms residency flush on submit.
//!
//! `VICTORY_METAL_SPARE_HEAP_TRIM=1` (off by default): after
//! `VICTORY_METAL_SPARE_HEAP_TRIM_FRAMES` (120 when unset) presented 3D frames
//! with no heap asked of the spares, the depth drops to one spare per class and
//! the ready spares above it are released on the thread (W12-12: 832 MiB held
//! wired for 11 hits a run). The next ask restores the full depth at once.

use super::metal_texture_heap::HEAP_CAPACITIES;

/// `VICTORY_METAL_SPARE_TEXTURE_HEAPS_AHEAD`: `N` 256 MiB spares kept ready,
/// [`AHEAD_DEFAULT`] when unset or empty; `0`, `off` or anything unparsable keeps the
/// miss-armed spares.
pub(super) fn ahead_setting(value: Option<&str>) -> Option<usize> {
    match value.map(str::trim) {
        None | Some("") => Some(AHEAD_DEFAULT),
        Some(v) => v.parse::<usize>().ok().filter(|&n| n != 0),
    }
}

/// 256 MiB spares kept ready with the switch unset (the mini-wins pack).
const AHEAD_DEFAULT: usize = 3;

/// `VICTORY_METAL_SPARE_HEAP_TRIM` and `VICTORY_METAL_SPARE_HEAP_TRIM_FRAMES`:
/// the idle presented 3D frames before the trim, `None` (off) unless the switch
/// is `1`; frames default to [`TRIM_FRAMES_DEFAULT`] when unset, empty, `0` or unparsable.
pub(super) fn trim_setting(on: Option<&str>, frames: Option<&str>) -> Option<u64> {
    if on.map(str::trim) != Some("1") { return None; }
    Some(frames.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n != 0).unwrap_or(TRIM_FRAMES_DEFAULT))
}

/// Idle presented 3D frames before the trim with the frame count unset.
const TRIM_FRAMES_DEFAULT: u64 = 120;

/// The idle trim: the full depth to restore and the idle 3D frames seen.
struct Trim {
    frames: u64,
    idle: u64,
    full_depth: [usize; 2],
    trimmed: bool,
}

/// Bytes the spares may hold, ready or being made: one heap per class.
pub(super) const SPARE_CAP_BYTES: u64 = HEAP_CAPACITIES[0] + HEAP_CAPACITIES[1];
/// A refused refill of a class is asked again after this long.
const REFILL_BACKOFF_MS: u64 = 250;
/// After memory pressure released the spares, none is made for this long.
const PRESSURE_QUIET_MS: u64 = 2000;

fn class(capacity: u64) -> usize {
    HEAP_CAPACITIES.iter().position(|&c| c == capacity).expect("a texture heap size class")
}

/// The spare heaps of each size class and the refills under way. A class
/// gets a spare only once the texture path has asked for a new heap of it,
/// unless armed from the start ([`Spares::ahead`]).
pub(super) struct Spares<H> {
    ready: [Vec<H>; 2],
    /// Spares kept ready per class.
    depth: [usize; 2],
    refilling: [bool; 2],
    armed: [bool; 2],
    not_before: [u64; 2],
    cap: u64,
    closed: bool,
    trim: Option<Trim>,
}

impl<H> Spares<H> {
    pub(super) fn new(cap: u64) -> Self {
        Self { ready: [Vec::new(), Vec::new()], depth: [1, 1], refilling: [false; 2], armed: [false; 2], not_before: [0; 2], cap, closed: false, trim: None }
    }

    /// `VICTORY_METAL_SPARE_TEXTURE_HEAPS_AHEAD`: both classes armed from the
    /// start, one 64 MiB and `large` 256 MiB spares kept ready.
    pub(super) fn ahead(large: usize) -> Self {
        let large = large.clamp(1, 4);
        let cap = HEAP_CAPACITIES[0] + large as u64 * HEAP_CAPACITIES[1];
        Self { depth: [1, large], armed: [true; 2], ..Self::new(cap) }
    }

    /// `VICTORY_METAL_SPARE_HEAP_TRIM`: after `frames` presented 3D frames
    /// with no ask, one spare per class ([`Self::presented_3d`]).
    pub(super) fn with_trim(self, frames: u64) -> Self {
        let full_depth = self.depth;
        Self { trim: Some(Trim { frames: frames.max(1), idle: 0, full_depth, trimmed: false }), ..self }
    }

    /// The depth is trimmed to one spare per class.
    pub(super) fn trimmed(&self) -> bool {
        self.trim.as_ref().is_some_and(|t| t.trimmed)
    }

    /// A 3D frame was presented: once idle long enough, one spare per class
    /// is kept and the ready spares above it are given back to release.
    pub(super) fn presented_3d(&mut self) -> Vec<H> {
        if self.closed { return Vec::new(); }
        let Some(trim) = &mut self.trim else { return Vec::new() };
        trim.idle = trim.idle.saturating_add(1);
        if trim.trimmed || trim.idle < trim.frames { return Vec::new(); }
        trim.trimmed = true;
        self.depth = trim.full_depth.map(|d| d.min(1));
        let mut released = Vec::new();
        for (ready, &depth) in self.ready.iter_mut().zip(&self.depth) {
            if ready.len() > depth { released.extend(ready.drain(depth..)); }
        }
        released
    }

    /// Ready spares and refills under way.
    fn held_bytes(&self) -> u64 {
        (0..2).map(|i| (self.ready[i].len() as u64 + u64::from(self.refilling[i])) * HEAP_CAPACITIES[i]).sum()
    }

    pub(super) fn ready_bytes(&self) -> u64 {
        (0..2).map(|i| self.ready[i].len() as u64 * HEAP_CAPACITIES[i]).sum()
    }

    pub(super) fn cap(&self) -> u64 { self.cap }

    /// The texture path needs a new heap of `capacity`: a ready spare.
    pub(super) fn take(&mut self, capacity: u64) -> Option<H> {
        let i = class(capacity);
        self.armed[i] = true;
        if let Some(trim) = &mut self.trim {
            trim.idle = 0;
            if std::mem::take(&mut trim.trimmed) { self.depth = trim.full_depth; }
        }
        self.ready[i].pop()
    }

    /// The capacity of the next spare to make, marked as under way.
    pub(super) fn next_refill(&mut self, now_ms: u64) -> Option<u64> {
        if self.closed { return None; }
        let held = self.held_bytes();
        let i = (0..2).find(|&i| {
            self.armed[i] && self.ready[i].len() < self.depth[i] && !self.refilling[i]
                && now_ms >= self.not_before[i] && held + HEAP_CAPACITIES[i] <= self.cap
        })?;
        self.refilling[i] = true;
        Some(HEAP_CAPACITIES[i])
    }

    /// A refill made `heap` and committed its residency. It is given back
    /// to release when the spares closed, pressure released them or the
    /// idle trim lowered the depth since.
    pub(super) fn refilled(&mut self, capacity: u64, heap: H, now_ms: u64) -> Option<H> {
        let i = class(capacity);
        self.refilling[i] = false;
        if self.closed || now_ms < self.not_before[i] || self.ready[i].len() >= self.depth[i] {
            return Some(heap);
        }
        self.ready[i].push(heap);
        None
    }

    /// Admission refused the refill: ask again after a back-off.
    pub(super) fn refused(&mut self, capacity: u64, now_ms: u64) {
        let i = class(capacity);
        self.refilling[i] = false;
        self.not_before[i] = now_ms + REFILL_BACKOFF_MS;
    }

    /// Memory pressure: the ready spares, to release; no refill for a while.
    pub(super) fn relieve(&mut self, now_ms: u64) -> Vec<H> {
        self.not_before = [now_ms + PRESSURE_QUIET_MS; 2];
        self.ready.iter_mut().flat_map(std::mem::take).collect()
    }

    /// Shutdown: the ready spares, to release; no refill again.
    pub(super) fn close(&mut self) -> Vec<H> {
        self.closed = true;
        self.ready.iter_mut().flat_map(std::mem::take).collect()
    }

    pub(super) fn closed(&self) -> bool { self.closed }
}

#[cfg(windows)]
pub(super) use metal::{SpareHeaps, totals};

#[cfg(windows)]
mod metal {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
    use std::time::{Duration, Instant};

    use victory_metal::{Device, Heap, Queue, ResidencySet};

    use super::{SPARE_CAP_BYTES, Spares};

    /// How often the thread looks again at the breaker and the budget.
    const POLL: Duration = Duration::from_millis(250);

    static HITS: AtomicU64 = AtomicU64::new(0);
    static MISSES: AtomicU64 = AtomicU64::new(0);
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    static COMMITS: AtomicU64 = AtomicU64::new(0);
    static COMMIT_US_TOTAL: AtomicU64 = AtomicU64::new(0);
    static COMMIT_US_MAX: AtomicU64 = AtomicU64::new(0);
    static READY_BYTES: AtomicU64 = AtomicU64::new(0);

    /// Cumulative counters for the allocation totals line.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct SpareTotals {
        pub(crate) hits: u64,
        pub(crate) misses: u64,
        pub(crate) refused: u64,
        pub(crate) commits: u64,
        pub(crate) commit_ms_total: u64,
        pub(crate) commit_ms_max: u64,
        pub(crate) ready_mib: u64,
    }

    pub(crate) fn totals() -> SpareTotals {
        SpareTotals {
            hits: HITS.load(Ordering::Relaxed),
            misses: MISSES.load(Ordering::Relaxed),
            refused: REFUSED.load(Ordering::Relaxed),
            commits: COMMITS.load(Ordering::Relaxed),
            commit_ms_total: COMMIT_US_TOTAL.load(Ordering::Relaxed) / 1000,
            commit_ms_max: COMMIT_US_MAX.load(Ordering::Relaxed) / 1000,
            ready_mib: READY_BYTES.load(Ordering::Relaxed) >> 20,
        }
    }

    fn now_ms() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    struct State {
        spares: Spares<Heap>,
        /// Members of the spare set to take out and free on the thread:
        /// released spares and emptied heaps the texture path took.
        retire: Vec<Heap>,
        /// The queue is idle: empty the set before the thread ends.
        clear_on_close: bool,
    }

    /// Lock order: `texture_heaps -> spare state`; nothing is taken under
    /// the spare state. Only the spare thread changes the spare set, so no
    /// other thread waits on one of its commits.
    pub(crate) struct SpareHeaps {
        state: Mutex<State>,
        wake: Condvar,
        set: ResidencySet,
        /// `VICTORY_METAL_SPARE_HEAP_TRIM` is on: presents are counted.
        trim: bool,
    }

    impl SpareHeaps {
        /// A spare set every command buffer of `queue` keeps resident.
        pub(crate) fn from_env(device: &Device, queue: &Queue) -> Option<Self> {
            let set = ResidencySet::immediate(device, "spare")
                .inspect_err(|error| tracing::warn!(%error, "Metal: no residency set for spare texture heaps"))
                .ok()?;
            crate::backend::metal_async_queue::add_residency_set(queue, &set);
            let ahead = super::ahead_setting(std::env::var("VICTORY_METAL_SPARE_TEXTURE_HEAPS_AHEAD").ok().as_deref());
            let spares = ahead.map_or_else(|| Spares::new(SPARE_CAP_BYTES), Spares::ahead);
            let trim_frames = super::trim_setting(
                std::env::var("VICTORY_METAL_SPARE_HEAP_TRIM").ok().as_deref(),
                std::env::var("VICTORY_METAL_SPARE_HEAP_TRIM_FRAMES").ok().as_deref(),
            );
            let spares = match trim_frames { Some(frames) => spares.with_trim(frames), None => spares };
            tracing::info!(cap_mib = spares.cap() >> 20, ahead_256mib = ahead.map(|n| n.clamp(1, 4)), trim_frames,
                "Metal spare texture heaps on (ahead_256mib: VICTORY_METAL_SPARE_TEXTURE_HEAPS_AHEAD, armed from the start; trim_frames: VICTORY_METAL_SPARE_HEAP_TRIM=1)");
            Some(Self {
                state: Mutex::new(State { spares, retire: Vec::new(), clear_on_close: false }),
                wake: Condvar::new(),
                set,
                trim: trim_frames.is_some(),
            })
        }

        fn lock(&self) -> MutexGuard<'_, State> {
            self.state.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn publish(state: &State) {
            READY_BYTES.store(state.spares.ready_bytes(), Ordering::Relaxed);
        }

        /// A resident empty heap of `capacity`, if one is ready; the thread
        /// makes the next. A heap from here stays in the spare set: give it
        /// back through [`Self::retire`] once empty.
        pub(crate) fn take(&self, capacity: u64) -> Option<Heap> {
            let mut state = self.lock();
            let rearmed = state.spares.trimmed();
            let heap = state.spares.take(capacity);
            Self::publish(&state);
            drop(state);
            self.wake.notify_one();
            let counter = if heap.is_some() { &HITS } else { &MISSES };
            counter.fetch_add(1, Ordering::Relaxed);
            if rearmed {
                tracing::info!(capacity_mib = capacity >> 20, hit = heap.is_some(), "Metal spare texture heaps re-armed to full depth");
            }
            heap
        }

        /// A 3D frame was presented: with `VICTORY_METAL_SPARE_HEAP_TRIM`,
        /// spares idle long enough go down to one per class, released on
        /// the thread.
        pub(crate) fn presented_3d(&self) {
            if !self.trim { return; }
            let mut state = self.lock();
            let released = state.spares.presented_3d();
            if released.is_empty() { return; }
            let released_mib = released.iter().map(Heap::size).sum::<u64>() >> 20;
            state.retire.extend(released);
            Self::publish(&state);
            drop(state);
            self.wake.notify_one();
            tracing::info!(released_mib, "Metal spare texture heaps trimmed to one per class after idle 3D frames");
        }

        /// Heaps from [`Self::take`] with no texture left that the GPU may
        /// use: the thread takes them out of the set, then frees them.
        pub(crate) fn retire(&self, heaps: Vec<Heap>) {
            if heaps.is_empty() { return; }
            self.lock().retire.extend(heaps);
            self.wake.notify_one();
        }

        /// Memory pressure: release the ready spares, and make none for a while.
        pub(crate) fn relieve_pressure(&self) {
            let mut state = self.lock();
            let released = state.spares.relieve(now_ms());
            if released.is_empty() { return; }
            state.retire.extend(released);
            Self::publish(&state);
            drop(state);
            self.wake.notify_one();
        }

        /// Shutdown: release the spares and end the thread. `idle`: no
        /// command buffer is pending, so the whole set may go.
        pub(crate) fn close(&self, idle: bool) {
            let mut state = self.lock();
            let released = state.spares.close();
            state.retire.extend(released);
            state.clear_on_close = idle;
            Self::publish(&state);
            drop(state);
            self.wake.notify_one();
        }

        /// The spare thread. `admit` lets a heap of the given bytes be made
        /// now, holding its permit while it is; it neither reclaims nor waits.
        pub(crate) fn run<P>(&self, device: &Device, admit: impl Fn(u64) -> Option<P>) {
            loop {
                let (retire, refill, close) = {
                    let mut state = self.lock();
                    loop {
                        let refill = if super::super::metal_shutdown::requested() { None } else { state.spares.next_refill(now_ms()) };
                        let close = state.spares.closed();
                        if refill.is_some() || close || !state.retire.is_empty() {
                            break (std::mem::take(&mut state.retire), refill, close.then_some(state.clear_on_close));
                        }
                        state = self.wake.wait_timeout(state, POLL).unwrap_or_else(|e| e.into_inner()).0;
                    }
                };
                let _pool = victory_metal::Pool::new();
                if !retire.is_empty() {
                    let allocations: Vec<_> = retire.iter().map(Heap::allocation).collect();
                    self.set.remove(&allocations);
                }
                drop(retire);
                if let Some(idle) = close {
                    if idle { self.set.clear_all_for_shutdown(); }
                    return;
                }
                let Some(capacity) = refill else { continue };
                let heap = admit(capacity).and_then(|_permit| device.new_automatic_private_untracked_heap(capacity));
                let Some(heap) = heap else {
                    REFUSED.fetch_add(1, Ordering::Relaxed);
                    self.lock().spares.refused(capacity, now_ms());
                    continue;
                };
                let start = Instant::now();
                // Commits at once: the heap is resident before it is ready.
                self.set.add_removable(&[heap.allocation()]);
                let us = start.elapsed().as_micros() as u64;
                COMMITS.fetch_add(1, Ordering::Relaxed);
                COMMIT_US_TOTAL.fetch_add(us, Ordering::Relaxed);
                COMMIT_US_MAX.fetch_max(us, Ordering::Relaxed);
                let mut state = self.lock();
                let unwanted = state.spares.refilled(capacity, heap, now_ms());
                Self::publish(&state);
                if let Some(heap) = unwanted {
                    state.retire.push(heap);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: u64 = HEAP_CAPACITIES[0];
    const MEDIUM: u64 = HEAP_CAPACITIES[1];

    #[test]
    fn spares_ahead_default_to_three_unless_turned_off() {
        assert_eq!(ahead_setting(None), Some(3));
        assert_eq!(ahead_setting(Some("")), Some(3));
        assert_eq!(ahead_setting(Some(" ")), Some(3));
        // any explicit count is honored (`Spares::ahead` clamps it to 1..4)
        assert_eq!(ahead_setting(Some("1")), Some(1));
        assert_eq!(ahead_setting(Some("2")), Some(2));
        assert_eq!(ahead_setting(Some(" 4 ")), Some(4));
        for off in ["0", "off", "yes"] {
            assert_eq!(ahead_setting(Some(off)), None, "{off:?}");
        }
    }

    #[test]
    fn a_class_gets_a_spare_only_after_the_texture_path_asked_for_one() {
        let mut spares = Spares::<u32>::new(SPARE_CAP_BYTES);
        assert_eq!(spares.next_refill(0), None, "nothing armed at start");
        assert_eq!(spares.take(MEDIUM), None, "a miss arms the class");
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.next_refill(0), None, "one refill per class at a time");
        assert_eq!(spares.ready_bytes(), 0, "not ready before its commit");
        assert_eq!(spares.take(MEDIUM), None, "an uncommitted spare is not handed out");
        assert_eq!(spares.refilled(MEDIUM, 7, 0), None);
        assert_eq!(spares.ready_bytes(), MEDIUM);
        assert_eq!(spares.next_refill(0), None, "one spare per class");
        assert_eq!(spares.take(MEDIUM), Some(7));
        assert_eq!(spares.take(MEDIUM), None, "taken once");
        assert_eq!(spares.next_refill(0), Some(MEDIUM), "taking one refills it");
    }

    #[test]
    fn ahead_arms_both_classes_at_start_and_keeps_its_depth_of_large_spares() {
        let mut spares = Spares::<u32>::ahead(2);
        assert_eq!(spares.cap(), SMALL + 2 * MEDIUM);
        // Armed: refills start before the texture path asks.
        assert_eq!(spares.next_refill(0), Some(SMALL));
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.next_refill(0), None, "one refill per class at a time");
        assert_eq!(spares.refilled(MEDIUM, 1, 0), None);
        assert_eq!(spares.next_refill(0), Some(MEDIUM), "a second large spare");
        assert_eq!(spares.refilled(MEDIUM, 2, 0), None);
        assert_eq!(spares.refilled(SMALL, 3, 0), None);
        assert_eq!(spares.next_refill(0), None, "at depth and at the cap");
        assert_eq!(spares.ready_bytes(), SMALL + 2 * MEDIUM);
        // Two large heaps asked back to back: both served from spares, none made on the asking thread.
        assert_eq!(spares.take(MEDIUM), Some(2));
        assert_eq!(spares.take(MEDIUM), Some(1));
        assert_eq!(spares.take(MEDIUM), None, "a third within one refill misses");
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.relieve(10), vec![3], "pressure releases every ready spare");
        // The default keeps one per class, armed by a miss.
        let mut one = Spares::<u32>::new(SPARE_CAP_BYTES);
        assert_eq!(one.next_refill(0), None);
        assert_eq!(Spares::<u32>::ahead(9).depth, [1, 4], "depth is bounded");
    }

    #[test]
    fn the_cap_bounds_spares_ready_and_under_way() {
        let mut spares = Spares::<u32>::new(MEDIUM);
        spares.take(SMALL);
        spares.take(MEDIUM);
        assert_eq!(spares.next_refill(0), Some(SMALL));
        assert_eq!(spares.next_refill(0), None, "a medium spare would pass the cap");
        assert_eq!(spares.refilled(SMALL, 1, 0), None);
        assert_eq!(spares.next_refill(0), None, "a ready small one still counts");
        assert_eq!(spares.take(SMALL), Some(1));
        assert_eq!(spares.next_refill(0), Some(SMALL), "the small class refills first");
        assert_eq!(spares.next_refill(0), None, "a refill under way counts against the cap");
        spares.refused(SMALL, 0);
        assert_eq!(spares.next_refill(0), Some(MEDIUM), "with nothing held the medium one fits");

        let mut both = Spares::<u32>::new(SPARE_CAP_BYTES);
        both.take(SMALL);
        both.take(MEDIUM);
        assert_eq!(both.next_refill(0), Some(SMALL));
        assert_eq!(both.next_refill(0), Some(MEDIUM));
        both.refilled(SMALL, 1, 0);
        both.refilled(MEDIUM, 2, 0);
        assert_eq!(both.ready_bytes(), SPARE_CAP_BYTES);
    }

    #[test]
    fn a_refused_refill_backs_off() {
        let mut spares = Spares::<u32>::new(SPARE_CAP_BYTES);
        spares.take(SMALL);
        assert_eq!(spares.next_refill(100), Some(SMALL));
        spares.refused(SMALL, 100);
        assert_eq!(spares.next_refill(349), None);
        assert_eq!(spares.next_refill(350), Some(SMALL));
    }

    #[test]
    fn pressure_releases_ready_spares_and_drops_a_refill_under_way() {
        let mut spares = Spares::<u32>::new(SPARE_CAP_BYTES);
        spares.take(SMALL);
        spares.take(MEDIUM);
        assert_eq!(spares.next_refill(0), Some(SMALL));
        spares.refilled(SMALL, 1, 0);
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.relieve(10), vec![1]);
        assert_eq!(spares.ready_bytes(), 0);
        // Admitted before the pressure: given back, not kept.
        assert_eq!(spares.refilled(MEDIUM, 2, 20), Some(2));
        assert_eq!(spares.next_refill(10 + PRESSURE_QUIET_MS - 1), None);
        assert_eq!(spares.next_refill(10 + PRESSURE_QUIET_MS), Some(SMALL));
    }

    #[test]
    fn closing_releases_everything_and_refills_nothing() {
        let mut spares = Spares::<u32>::new(SPARE_CAP_BYTES);
        spares.take(SMALL);
        spares.take(MEDIUM);
        spares.next_refill(0);
        spares.refilled(SMALL, 1, 0);
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.close(), vec![1]);
        assert!(spares.closed());
        assert_eq!(spares.refilled(MEDIUM, 2, 0), Some(2), "a refill finished after close goes");
        spares.take(SMALL);
        assert_eq!(spares.next_refill(u64::MAX), None);
    }

    #[test]
    fn spare_trim_is_off_unless_switched_on() {
        assert_eq!(trim_setting(None, None), None);
        assert_eq!(trim_setting(None, Some("10")), None);
        for off in ["", "0", "off", "yes", "2"] {
            assert_eq!(trim_setting(Some(off), Some("10")), None, "{off:?}");
        }
        assert_eq!(trim_setting(Some("1"), None), Some(TRIM_FRAMES_DEFAULT));
        assert_eq!(trim_setting(Some(" 1 "), Some(" 30 ")), Some(30));
        for frames in ["", "0", "many"] {
            assert_eq!(trim_setting(Some("1"), Some(frames)), Some(TRIM_FRAMES_DEFAULT), "{frames:?}");
        }
    }

    /// Ahead 3, every refill landed: one small and three large spares ready.
    fn full<H>(mut spares: Spares<H>, mut heap: impl FnMut() -> H) -> Spares<H> {
        while let Some(capacity) = spares.next_refill(0) {
            assert_eq!(spares.refilled(capacity, heap(), 0).map(|_| ()), None);
        }
        spares
    }

    #[test]
    fn idle_3d_frames_trim_the_spares_to_one_per_class() {
        let mut n = 0;
        let mut spares = full(Spares::<u32>::ahead(3).with_trim(3), || { n += 1; n });
        assert_eq!(spares.ready_bytes(), SMALL + 3 * MEDIUM);
        assert!(spares.presented_3d().is_empty());
        assert!(spares.presented_3d().is_empty());
        assert!(!spares.trimmed());
        assert_eq!(spares.presented_3d().len(), 2, "two large spares above the trimmed depth");
        assert!(spares.trimmed());
        assert_eq!(spares.ready_bytes(), SMALL + MEDIUM, "one hot spare per class kept");
        assert_eq!(spares.next_refill(0), None, "no refill above the trimmed depth");
        assert!(spares.presented_3d().is_empty(), "trimmed once");
        // Pressure while trimmed: the refill comes back only to the trimmed depth.
        assert_eq!(spares.relieve(0).len(), 2);
        let now = PRESSURE_QUIET_MS;
        assert_eq!(spares.next_refill(now), Some(SMALL));
        assert_eq!(spares.next_refill(now), Some(MEDIUM));
        assert_eq!(spares.next_refill(now), None);
    }

    #[test]
    fn a_refill_landing_above_the_trimmed_depth_is_given_back() {
        let mut spares = Spares::<u32>::ahead(3).with_trim(1);
        assert_eq!(spares.next_refill(0), Some(SMALL));
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.refilled(MEDIUM, 1, 0), None);
        assert_eq!(spares.next_refill(0), Some(MEDIUM), "second large spare under way");
        assert!(spares.presented_3d().is_empty(), "at the trimmed depth already");
        assert!(spares.trimmed());
        assert_eq!(spares.refilled(MEDIUM, 2, 0), Some(2), "above the trimmed depth: released");
        assert_eq!(spares.refilled(SMALL, 3, 0), None, "within the trimmed depth: kept");
    }

    #[test]
    fn the_first_ask_after_the_trim_restores_the_full_depth() {
        let mut n = 0;
        let mut spares = full(Spares::<u32>::ahead(3).with_trim(2), || { n += 1; n });
        spares.presented_3d();
        assert_eq!(spares.presented_3d().len(), 2);
        // The hot spare serves the first ask; the full depth refills behind it.
        assert!(spares.take(MEDIUM).is_some(), "the kept spare is a hit");
        assert!(!spares.trimmed());
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.refilled(MEDIUM, 10, 0), None);
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.refilled(MEDIUM, 11, 0), None);
        assert_eq!(spares.next_refill(0), Some(MEDIUM));
        assert_eq!(spares.refilled(MEDIUM, 12, 0), None);
        assert_eq!(spares.next_refill(0), None);
        assert_eq!(spares.ready_bytes(), SMALL + 3 * MEDIUM);
        // An ask resets the idle count: the trim waits its frames again.
        assert!(spares.presented_3d().is_empty());
        spares.take(SMALL);
        assert!(spares.presented_3d().is_empty(), "idle count restarted by the ask");
        assert!(!spares.trimmed());
        assert_eq!(spares.presented_3d().len(), 2);
    }

    #[test]
    fn without_the_trim_presents_change_nothing() {
        let mut n = 0;
        let mut spares = full(Spares::<u32>::ahead(3), || { n += 1; n });
        for _ in 0..10_000 {
            assert!(spares.presented_3d().is_empty());
        }
        assert!(!spares.trimmed());
        assert_eq!(spares.depth, [1, 3]);
        assert_eq!(spares.ready_bytes(), SMALL + 3 * MEDIUM);
        // Closed spares do not trim either.
        let mut closed = full(Spares::<u32>::ahead(3).with_trim(1), || 0);
        closed.close();
        assert!(closed.presented_3d().is_empty());
        assert!(!closed.trimmed());
    }
}
