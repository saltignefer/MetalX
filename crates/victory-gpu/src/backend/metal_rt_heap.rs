//! Where native acceleration structures live: private, untracked
//! `MTLHeap`s of 256 MiB with a residency set of their own, plus the scratch
//! and staging rings their builds use.
//!
//! The residency rule (the answer to commit tails of 55–423 ms): a heap
//! joins the set once, when it is made, and the set is committed then, on
//! the worker thread that makes it. The submit path only places structures
//! in heaps that are already resident and never sees a [`HeapBackend`], so
//! it cannot commit. A new heap is asked for once the newest is 75 % full
//! (or a structure did not fit), up to `VICTORY_RT_HEAP_MB`.
//!
//! The pool lives under the state lock the submit path takes, so growth is
//! three steps and only the outer two hold that lock:
//! [`HeapPool::plan_grow`] (locked) → [`make_heap`] (unlocked: `new_heap`,
//! residency add, commit) → [`HeapPool::install_heap`] (locked). A commit
//! never runs while the submit path could be waiting on the lock.

/// Bytes of one acceleration-structure heap.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const CHUNK_BYTES: u64 = 256 << 20;
/// The fill of the newest heap at which the next one is made.
pub(crate) const GROW_AT_PERCENT: u64 = 75;
/// Scratch and staging ranges are kept per frame for this many frames.
pub(crate) const RING_FRAMES: usize = 3;

/// The Metal calls only the heap worker makes (Track 1's bridge, step 2c).
pub(crate) trait HeapBackend {
    /// A private, untracked heap of `bytes`; its handle.
    fn new_heap(&mut self, bytes: u64) -> Option<u64>;
    /// Adds `heap` to the structures' residency set.
    fn add_to_residency(&mut self, heap: u64);
    /// Commits the residency set.
    fn commit_residency(&mut self);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Heap {
    handle: u64,
    size: u64,
    used: u64,
    /// A prepare on it made fewer structures than asked.
    full: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PoolStats {
    pub heaps_made: u64,
    pub residency_adds: u64,
    pub commits: u64,
    /// Structures that found no heap and wait for the next one.
    pub deferred: u64,
    /// Growth refused because the next heap would pass the ceiling.
    pub at_cap: u64,
}

/// The heaps' state machine.
#[derive(Debug)]
pub(crate) struct HeapPool {
    chunk: u64,
    cap: u64,
    heaps: Vec<Heap>,
    /// Something did not fit since the last growth.
    starved: bool,
    /// A heap is being made outside the lock ([`HeapPool::plan_grow`]).
    growing: bool,
    /// The most [`HeapPool::used`] reached since the last [`HeapPool::take_peak_used`].
    peak_used: u64,
    pub stats: PoolStats,
}

/// One heap to make, outside the state lock: [`make_heap`], then
/// [`HeapPool::install_heap`].
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a planned heap must be installed (or its failure reported)"]
pub(crate) struct GrowPlan {
    pub bytes: u64,
}

/// Worker thread, without the state lock: makes the planned heap, adds it
/// to the residency set and commits — the only commit there is. The heap's
/// handle, `None` if Metal made none.
pub(crate) fn make_heap(plan: &GrowPlan, backend: &mut dyn HeapBackend) -> Option<u64> {
    let handle = backend.new_heap(plan.bytes)?;
    backend.add_to_residency(handle);
    backend.commit_residency();
    Some(handle)
}

impl HeapPool {
    pub(crate) fn new(chunk: u64, cap: u64) -> Self {
        Self {
            chunk,
            cap,
            heaps: Vec::new(),
            starved: false,
            growing: false,
            peak_used: 0,
            stats: PoolStats::default(),
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn from_env() -> Self {
        Self::new(CHUNK_BYTES, crate::rt::heap_cap_bytes())
    }

    pub(crate) fn total(&self) -> u64 {
        self.heaps.iter().map(|h| h.size).sum()
    }

    pub(crate) fn used(&self) -> u64 {
        self.heaps.iter().map(|h| h.used).sum()
    }

    /// The most [`Self::used`] reached since the last call (the
    /// `"Metal: native ray tracing"` line); the next count starts from what
    /// is used now.
    pub(crate) fn take_peak_used(&mut self) -> u64 {
        let used = self.used();
        std::mem::replace(&mut self.peak_used, used).max(used)
    }

    /// Submit path: the heap new structures go to (the newest that has not
    /// filled), `None` until the worker made one.
    pub(crate) fn current(&self) -> Option<u64> {
        self.heaps.iter().rev().find(|h| !h.full).map(|h| h.handle)
    }

    /// Submit path: a prepare on `heap` made `made` of `asked` structures,
    /// taking `bytes`.
    pub(crate) fn placed(&mut self, heap: u64, bytes: u64, made: usize, asked: usize) {
        if let Some(h) = self.heaps.iter_mut().find(|h| h.handle == heap) {
            h.used += bytes;
            if made < asked {
                h.full = true;
            }
        }
        self.peak_used = self.peak_used.max(self.used());
        if made < asked {
            self.note_deferred((asked - made) as u64);
        }
    }

    /// Submit path: `count` structures found no room.
    pub(crate) fn note_deferred(&mut self, count: u64) {
        if count > 0 {
            self.starved = true;
            self.stats.deferred += count;
        }
    }

    /// A released structure gave `bytes` of `heap` back. A full heap a
    /// quarter of which is free takes structures again.
    pub(crate) fn released(&mut self, heap: u64, bytes: u64) {
        if let Some(h) = self.heaps.iter_mut().find(|h| h.handle == heap) {
            h.used = h.used.saturating_sub(bytes);
            if h.full && h.used * 100 <= h.size * GROW_AT_PERCENT {
                h.full = false;
            }
        }
    }

    /// Whether the pool is under allocation pressure (starved, has no
    /// non-full heap, or its newest heap is at or above [`GROW_AT_PERCENT`]),
    /// regardless of whether it is at `cap` or currently growing.
    pub(crate) fn is_starved_or_near_full(&self) -> bool {
        self.starved
            || self.current().is_none()
            || self.heaps.last().is_none_or(|newest| {
                newest.full || newest.used * 100 >= newest.size * GROW_AT_PERCENT
            })
    }

    /// Whether the worker should make a heap now (not while one is being
    /// made).
    pub(crate) fn wants_heap(&self) -> bool {
        if self.growing {
            return false;
        }
        let pressed = match self.heaps.last() {
            None => true,
            Some(newest) => {
                self.starved || newest.full || newest.used * 100 >= newest.size * GROW_AT_PERCENT
            }
        };
        pressed && self.total() + self.chunk <= self.cap
    }

    /// Under the state lock: the heap to make if one is wanted. Until its
    /// [`HeapPool::install_heap`] no other is planned.
    pub(crate) fn plan_grow(&mut self) -> Option<GrowPlan> {
        if !self.wants_heap() {
            if !self.growing && self.starved && self.total() + self.chunk > self.cap {
                self.stats.at_cap += 1;
            }
            return None;
        }
        self.growing = true;
        Some(GrowPlan { bytes: self.chunk })
    }

    /// Under the state lock: the planned heap was made (`Some`, resident
    /// and committed) or not (`None`: the next plan asks again). True if a
    /// heap joined the pool.
    pub(crate) fn install_heap(&mut self, plan: GrowPlan, handle: Option<u64>) -> bool {
        self.growing = false;
        let Some(handle) = handle else {
            return false;
        };
        self.stats.heaps_made += 1;
        self.stats.residency_adds += 1;
        self.stats.commits += 1;
        self.heaps.push(Heap {
            handle,
            size: plan.bytes,
            used: 0,
            full: false,
        });
        self.starved = false;
        true
    }

    /// The three steps at once, for a caller that holds no lock others
    /// wait on (tests, warm-up). True if a heap was made.
    pub(crate) fn grow(&mut self, backend: &mut dyn HeapBackend) -> bool {
        let Some(plan) = self.plan_grow() else {
            return false;
        };
        let handle = make_heap(&plan, backend);
        self.install_heap(plan, handle)
    }
}

/// A bump allocator over `RING_FRAMES` equal partitions of one buffer, one
/// partition per frame: scratch (private) and staging (shared: 72-byte
/// instances, counts). A partition is reused once the last command buffer
/// that took a range of it has completed; until then a new frame keeps
/// allocating where the last one left off.
#[derive(Debug)]
pub(crate) struct FrameRing {
    partition: u64,
    current: usize,
    used: u64,
    began: bool,
    /// The latest command-buffer serial with a range in each partition.
    last_use: [Option<u64>; RING_FRAMES],
    pub overflows: u64,
    pub stalls: u64,
    /// Overflows [`Self::rescue`] moved to the next partition.
    pub rescues: u64,
    /// The most any partition held since the last [`Self::take_peak`].
    peak: u64,
}

impl FrameRing {
    pub(crate) fn new(bytes: u64) -> Self {
        Self {
            partition: bytes / RING_FRAMES as u64,
            current: 0,
            used: 0,
            began: false,
            last_use: [None; RING_FRAMES],
            overflows: 0,
            stalls: 0,
            rescues: 0,
            peak: 0,
        }
    }

    /// The bytes of one partition.
    pub(crate) fn partition(&self) -> u64 {
        self.partition
    }

    /// What the current partition holds.
    pub(crate) fn used(&self) -> u64 {
        self.used
    }

    /// The most a partition held since the last call (the
    /// `"Metal: native ray tracing"` line); the next count starts from what
    /// the current partition holds.
    pub(crate) fn take_peak(&mut self) -> u64 {
        std::mem::replace(&mut self.peak, self.used).max(self.used)
    }

    /// Moves to the next partition for a new frame. False while that
    /// partition is still on the GPU: the frame goes on in the current one.
    pub(crate) fn begin_frame(&mut self) -> bool {
        let next = if self.began {
            (self.current + 1) % RING_FRAMES
        } else {
            0
        };
        if self.last_use[next].is_some() {
            self.stalls += 1;
            return false;
        }
        self.current = next;
        self.used = 0;
        self.began = true;
        true
    }

    /// `bytes` aligned to `align` (a power of two) for command buffer
    /// `serial`, in the current partition: the offset in the whole buffer.
    /// Zero bytes (a cursor probe) take no range: the partition is not
    /// marked used by `serial`, so a probe whose real allocation then moves
    /// to another partition ([`Self::rescue`]) leaves this one free.
    pub(crate) fn alloc(&mut self, bytes: u64, align: u64, serial: u64) -> Option<u64> {
        if !self.began {
            return None;
        }
        let start = self.used.next_multiple_of(align.max(1));
        if start + bytes > self.partition {
            self.overflows += 1;
            return None;
        }
        self.used = start + bytes;
        self.peak = self.peak.max(self.used);
        if bytes != 0 {
            let last = &mut self.last_use[self.current];
            *last = Some(last.map_or(serial, |s| s.max(serial)));
        }
        Some(self.current as u64 * self.partition + start)
    }

    /// After an overflow, mid-frame: moves to the next partition so `bytes`
    /// fit, if that partition's last command buffer completed or `wait`
    /// saw it complete. Its last buffer `unsealed` (the one being encoded)
    /// is never waited for. False: nothing changed.
    pub(crate) fn rescue(&mut self, bytes: u64, unsealed: u64, wait: impl FnOnce(u64) -> bool) -> bool {
        if !self.began || bytes > self.partition {
            return false;
        }
        let next = (self.current + 1) % RING_FRAMES;
        match self.last_use[next] {
            None => {}
            Some(serial) if serial != unsealed && wait(serial) => self.last_use[next] = None,
            Some(_) => return false,
        }
        self.current = next;
        self.used = 0;
        self.rescues += 1;
        true
    }

    /// Command buffers up to `serial` are done on the GPU.
    pub(crate) fn completed(&mut self, serial: u64) {
        for last in &mut self.last_use {
            if last.is_some_and(|s| s <= serial) {
                *last = None;
            }
        }
    }

    /// The ranges taken for `placeholder` belong to command buffer `serial`.
    pub(crate) fn seal(&mut self, placeholder: u64, serial: u64) {
        for last in &mut self.last_use {
            if *last == Some(placeholder) {
                *last = Some(serial);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The peak a ring gives is at least what any partition held between
    /// two takes, through new frames and a rescue; a take starts the next
    /// count from what the current partition holds.
    #[test]
    fn a_ring_peak_covers_every_partition_between_takes() {
        let mut ring = FrameRing::new(3 * 1000);
        assert_eq!(ring.take_peak(), 0);
        assert!(ring.begin_frame());
        assert_eq!(ring.alloc(600, 1, 1), Some(0));
        assert!(ring.begin_frame());
        assert_eq!(ring.alloc(100, 1, 2), Some(1000));
        assert_eq!(ring.take_peak(), 600, "the first frame's partition held the most");
        assert_eq!(ring.take_peak(), 100, "after a take: what the current partition holds");
        assert_eq!(ring.alloc(850, 1, 2), Some(1100));
        // Past the partition: rescued into the next one, which then holds 300.
        assert_eq!(ring.alloc(300, 1, 2), None);
        assert!(ring.rescue(300, 2, |_| true));
        assert_eq!(ring.alloc(300, 1, 2), Some(2000));
        assert_eq!(ring.take_peak(), 950, "the partition left by the rescue is in the peak");
        assert_eq!(ring.take_peak(), 300);
    }

    #[test]
    fn the_heap_used_peak_outlives_releases_until_taken() {
        let mut pool = HeapPool::new(256, 1024);
        assert!(pool.grow(&mut Backend::default()));
        let heap = pool.current().unwrap();
        pool.placed(heap, 100, 1, 1);
        pool.placed(heap, 60, 1, 1);
        pool.released(heap, 150);
        assert_eq!(pool.used(), 10);
        assert_eq!(pool.take_peak_used(), 160);
        assert_eq!(pool.take_peak_used(), 10, "the next count starts from what is used now");
        pool.placed(heap, 5, 1, 1);
        assert_eq!(pool.take_peak_used(), 15);
    }

    #[derive(Default)]
    struct Backend {
        made: Vec<u64>,
        resident: Vec<u64>,
        commits: u64,
    }

    impl HeapBackend for Backend {
        fn new_heap(&mut self, _bytes: u64) -> Option<u64> {
            let handle = 0x100 + self.made.len() as u64;
            self.made.push(handle);
            Some(handle)
        }
        fn add_to_residency(&mut self, heap: u64) {
            assert!(!self.resident.contains(&heap), "a heap joins the set once");
            self.resident.push(heap);
        }
        fn commit_residency(&mut self) {
            self.commits += 1;
        }
    }

    const MIB: u64 = 1 << 20;

    #[test]
    fn no_commit_on_submit() {
        let mut pool = HeapPool::new(256 * MIB, 1024 * MIB);
        let mut worker = Backend::default();
        assert_eq!(pool.current(), None, "nothing until the worker made a heap");
        assert!(pool.wants_heap());
        assert!(pool.grow(&mut worker), "warm-up");
        assert!(!pool.grow(&mut worker), "an empty heap needs no other");
        let warm = worker.commits;
        assert_eq!(warm, 1);

        // Submits place 10 MiB each; the worker runs between them. Commits
        // only ever come from heaps being made, never from a submit.
        let mut submit_commits = 0;
        for _ in 0..80 {
            let before = worker.commits;
            match pool.current() {
                Some(heap) => pool.placed(heap, 10 * MIB, 1, 1),
                None => pool.note_deferred(1),
            }
            submit_commits += worker.commits - before;
            let heaps = pool.stats.heaps_made;
            pool.grow(&mut worker);
            assert_eq!(worker.commits - before, pool.stats.heaps_made - heaps);
        }
        assert_eq!(submit_commits, 0);
        assert_eq!(worker.commits, pool.stats.heaps_made);
        assert_eq!(worker.resident, worker.made);
        // 1 GiB ceiling: four heaps, the fourth filled at 75 % and more.
        assert_eq!(pool.stats.heaps_made, 4);
        assert_eq!(pool.total(), 1024 * MIB);
        assert!(!pool.wants_heap(), "at the ceiling");
    }

    #[test]
    fn grows_at_three_quarters() {
        let mut pool = HeapPool::new(100, 1000);
        let mut worker = Backend::default();
        pool.grow(&mut worker);
        let heap = pool.current().unwrap();
        pool.placed(heap, 74, 1, 1);
        assert!(!pool.wants_heap());
        pool.placed(heap, 1, 1, 1);
        assert!(pool.wants_heap(), "75 %");
        assert!(pool.grow(&mut worker));
        assert_ne!(
            pool.current(),
            Some(heap),
            "the newest heap takes new structures"
        );
    }

    #[test]
    fn a_full_heap_starves_until_growth_or_release() {
        let mut pool = HeapPool::new(100, 200);
        let mut worker = Backend::default();
        pool.grow(&mut worker);
        let first = pool.current().unwrap();
        // Room for 1 of 3 (fragmentation): the heap is full, 2 wait.
        pool.placed(first, 40, 1, 3);
        assert_eq!(pool.current(), None);
        assert_eq!(pool.stats.deferred, 2);
        assert!(pool.wants_heap(), "starved below 75 %");
        assert!(pool.grow(&mut worker));
        let second = pool.current().unwrap();
        pool.placed(second, 100, 3, 4);
        assert_eq!(pool.current(), None);
        assert!(!pool.grow(&mut worker), "the ceiling");
        assert_eq!(pool.stats.at_cap, 1);
        pool.released(second, 30);
        assert_eq!(
            pool.current(),
            Some(second),
            "a quarter free takes structures again"
        );
        pool.released(first, 1000);
        assert_eq!(pool.used(), 70);
    }

    /// A backend that checks the state lock is free whenever Metal is
    /// called: a commit under it would stall the submit path.
    struct Unlocked<'a> {
        state: &'a std::sync::Mutex<HeapPool>,
        inner: Backend,
    }

    impl HeapBackend for Unlocked<'_> {
        fn new_heap(&mut self, bytes: u64) -> Option<u64> {
            assert!(self.state.try_lock().is_ok(), "new_heap under the lock");
            self.inner.new_heap(bytes)
        }
        fn add_to_residency(&mut self, heap: u64) {
            assert!(self.state.try_lock().is_ok(), "residency under the lock");
            self.inner.add_to_residency(heap);
        }
        fn commit_residency(&mut self) {
            assert!(self.state.try_lock().is_ok(), "commit under the lock");
            self.inner.commit_residency();
        }
    }

    #[test]
    fn growth_commits_outside_the_state_lock() {
        let state = std::sync::Mutex::new(HeapPool::new(100, 300));
        let mut worker = Unlocked {
            state: &state,
            inner: Backend::default(),
        };
        let plan = state.lock().unwrap().plan_grow().expect("no heap yet");
        assert_eq!(plan, GrowPlan { bytes: 100 });
        {
            let mut pool = state.lock().unwrap();
            assert_eq!(pool.plan_grow(), None, "one heap in flight at a time");
            assert_eq!(pool.current(), None, "not placeable before install");
            assert_eq!(pool.stats.at_cap, 0);
        }
        // The submit path can take the lock while the heap is made.
        let handle = make_heap(&plan, &mut worker);
        assert_eq!(worker.inner.commits, 1);
        assert!(state.lock().unwrap().install_heap(plan, handle));
        let mut pool = state.lock().unwrap();
        assert_eq!(pool.current(), handle);
        assert_eq!(
            (pool.stats.heaps_made, pool.stats.commits, pool.stats.residency_adds),
            (1, 1, 1)
        );
        assert_eq!(pool.plan_grow(), None, "an empty heap needs no other");

        // Metal made nothing: the plan is given back and asked again.
        let heap = pool.current().unwrap();
        pool.placed(heap, 80, 1, 1);
        let plan = pool.plan_grow().expect("75 %");
        assert!(!pool.install_heap(plan, None));
        assert_eq!(pool.stats.heaps_made, 1);
        assert!(pool.plan_grow().is_some(), "asked again after a failure");
    }

    /// A range taken before its command buffer has a serial stays taken
    /// until that serial completes, whatever completes before.
    #[test]
    fn seal_rewrites_the_placeholder() {
        let mut ring = FrameRing::new(3 * 1024);
        assert!(ring.begin_frame());
        ring.alloc(64, 16, 5).unwrap();
        ring.alloc(64, 16, u64::MAX).unwrap();
        ring.completed(10);
        assert!(ring.begin_frame() && ring.begin_frame());
        assert!(!ring.begin_frame(), "partition 0 waits for its seal");
        ring.seal(u64::MAX, 7);
        ring.completed(6);
        assert!(!ring.begin_frame(), "sealed as 7: not done at 6");
        ring.completed(7);
        assert!(ring.begin_frame(), "done at 7");
        ring.seal(u64::MAX, 8);
        assert_eq!(ring.last_use, [None; RING_FRAMES], "nothing else to seal");
    }

    #[test]
    fn rings_keep_frames_apart() {
        let mut ring = FrameRing::new(3 * 1024);
        assert_eq!(ring.alloc(16, 16, 1), None, "no frame begun");
        assert!(ring.begin_frame());
        let a = ring.alloc(100, 256, 1).unwrap();
        let b = ring.alloc(100, 256, 2).unwrap();
        assert_eq!(b - a, 256, "aligned, not overlapping");
        assert_eq!(ring.alloc(1024, 256, 2), None, "past the partition");
        assert_eq!(ring.overflows, 1);
        assert!(ring.begin_frame());
        let c = ring.alloc(100, 256, 3).unwrap();
        assert_eq!(c / 1024, a / 1024 + 1, "the next partition");
        assert!(ring.begin_frame());
        ring.alloc(8, 8, 4).unwrap();
        // Partition 0 was last used by command buffer 2.
        ring.completed(1);
        assert!(!ring.begin_frame(), "command buffer 2 is still on the GPU");
        assert_eq!(ring.stalls, 1);
        let d = ring.alloc(8, 8, 5).unwrap();
        assert_eq!(d / 1024, 2, "the frame goes on where the last left off");
        ring.completed(2);
        assert!(ring.begin_frame());
        let e = ring.alloc(8, 8, 6).unwrap();
        assert_eq!(e / 1024, a / 1024, "partition 0 again");
        assert!(!ring.begin_frame(), "partition 1: command buffer 3");
        ring.completed(6);
        assert!(ring.begin_frame() && ring.begin_frame() && ring.begin_frame());
    }

    /// W12-169c P2 (TLC `MutProbeStamps`): the vertex staging's cursor
    /// probe (`alloc(0, ..)`) in a full partition, its real allocation
    /// rescued into the next one: the probed partition keeps only its real
    /// user, so once that completed the open buffer wraps back onto it
    /// instead of deferring a build behind a phantom [`UNSEALED`] stamp.
    #[test]
    fn a_failed_probe_leaves_its_partition_to_its_real_users() {
        const UNSEALED: u64 = u64::MAX;
        let mut ring = FrameRing::new(3 * 1024);
        assert!(ring.begin_frame());
        ring.alloc(1000, 1, 3).unwrap();
        let mut waited = Vec::new();
        let mut take = |ring: &mut FrameRing, bytes: u64| {
            let cursor = ring.alloc(0, 1, UNSEALED).unwrap();
            ring.alloc(bytes, 1, UNSEALED).or_else(|| {
                assert!(ring.rescue(bytes, UNSEALED, |serial| { waited.push(serial); true }), "rescued at {cursor}");
                ring.alloc(bytes, 1, UNSEALED)
            })
        };
        assert_eq!(take(&mut ring, 100).map(|at| at / 1024), Some(1));
        assert_eq!(ring.last_use[0], Some(3), "the probe took no range of partition 0");
        ring.completed(3);
        assert_eq!(ring.last_use[0], None);
        assert_eq!(take(&mut ring, 1000).map(|at| at / 1024), Some(2));
        assert_eq!(take(&mut ring, 1000).map(|at| at / 1024), Some(0), "partition 0 is free: no phantom deferral");
        assert!(waited.is_empty(), "nothing to wait for");
        assert_eq!(ring.last_use, [Some(UNSEALED); RING_FRAMES], "only real ranges are the open buffer's");
    }
}
