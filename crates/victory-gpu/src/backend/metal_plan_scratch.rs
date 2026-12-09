//! `VICTORY_METAL_PLAN_SCRATCH_FAST=1` (default off, W12-130): the submit
//! thread keeps the op plan's index buffers across submissions instead of
//! allocating them each time, and the boundary rebuilds a stale view
//! snapshot under the heaps lock it already holds, so the submission's
//! [`super::metal::MetalBackend::view_heaps`] takes no second heaps lock.
//! Plans and snapshots stay the same; only allocations and lock trips go.
//!
//! `VICTORY_METAL_PLAN_CENSUS=1` (with `VICTORY_METAL_FRAME_PROFILE=1`):
//! per-submission timers of the parts of `submit_op_plan`,
//! `submit_deferred_plan` and `submit_setup_other` (`plan_census_*`), and
//! the view snapshot rebuilds (`view_snapshot_*`). Off, every census guard
//! is one cached flag check and the line carries none of these fields.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::metal_submit_plan::{MergeDraw, Plane};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_METAL_PLAN_SCRATCH_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("Metal op plan keeps its scratch across submissions (VICTORY_METAL_PLAN_SCRATCH_FAST)");
        }
        on
    })
}

/// Elements one kept buffer may hold between submissions; a larger one is
/// freed when it comes back, so a huge submission never pins its memory.
pub(crate) const KEEP: usize = 1 << 16;

/// The op plan's buffers. Each is empty when taken.
#[derive(Default)]
pub(super) struct PlanBufs {
    /// The planned order (`clear_order`, then `hoist_windows` in place).
    pub(super) order: Vec<usize>,
    /// The read-only run plan (`enclose_readonly_draws_refusing`).
    pub(super) planned: Vec<usize>,
    /// `clear_order`'s pending clears and the clears folded into one draw.
    pub(super) pending: Vec<(usize, Plane, u8)>,
    pub(super) fold: Vec<usize>,
    /// The merge facts of each op (`None` for an op that is no draw).
    pub(super) draws: Vec<Option<MergeDraw>>,
}

impl PlanBufs {
    fn clear(&mut self) {
        fn keep<T>(buffer: &mut Vec<T>) {
            buffer.clear();
            if buffer.capacity() > KEEP {
                *buffer = Vec::new();
            }
        }
        keep(&mut self.order);
        keep(&mut self.planned);
        keep(&mut self.pending);
        keep(&mut self.fold);
        keep(&mut self.draws);
    }

    fn is_empty(&self) -> bool {
        self.order.is_empty() && self.planned.is_empty() && self.pending.is_empty()
            && self.fold.is_empty() && self.draws.is_empty()
    }
}

thread_local! {
    static KEPT: RefCell<PlanBufs> = RefCell::new(PlanBufs::default());
}

/// This thread's kept buffers, all empty, or fresh ones when `fast` is off.
/// A plan that never gives them back (an early return, a panic) leaves
/// fresh ones for the next: nothing it held is seen again.
pub(super) fn take(fast: bool) -> PlanBufs {
    if !fast { return PlanBufs::default(); }
    let mut bufs = KEPT.with(|kept| std::mem::take(&mut *kept.borrow_mut()));
    // Given back cleared; cleared again so no path can see old indices.
    bufs.clear();
    debug_assert!(bufs.is_empty());
    bufs
}

/// Keeps `bufs` for this thread's next plan (`fast` only), emptied and
/// within [`KEEP`].
pub(super) fn give(fast: bool, mut bufs: PlanBufs) {
    if !fast { return; }
    bufs.clear();
    KEPT.with(|kept| *kept.borrow_mut() = bufs);
}

/// The heaps' view snapshot (`view_heaps`), kept until view membership
/// changes. Built and stored only under the heaps lock; read without it.
///
/// A writer under the heaps lock drops it *before* it changes anything the
/// snapshot shows ([`Self::rewrite`]): from then until it releases the
/// heaps lock no current snapshot exists, and none can be built, so a
/// reader waits for the writer. No reader ever gets a snapshot (prebuilt by
/// the boundary or not) while a live rewrite of a bound slot is under way.
pub(crate) struct ViewSnapshotCache<S> {
    generation: AtomicU64,
    cached: Mutex<Option<(u64, S)>>,
}

impl<S: Clone> Default for ViewSnapshotCache<S> {
    fn default() -> Self {
        Self { generation: AtomicU64::new(1), cached: Mutex::new(None) }
    }
}

impl<S: Clone> ViewSnapshotCache<S> {
    /// Under the heaps lock, before view membership changes. Drops the old
    /// snapshot promptly so it does not prolong the life of retired views.
    pub(crate) fn invalidate(&self) {
        self.generation.fetch_add(1, Ordering::Release);
        self.cached.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    /// Under the heaps lock: `write` changes what the snapshot shows when
    /// `changes`, so the snapshot goes first.
    pub(crate) fn rewrite<R>(&self, changes: bool, write: impl FnOnce() -> R) -> R {
        if changes { self.invalidate(); }
        write()
    }

    /// The current snapshot, without the heaps lock; `None` sends the
    /// reader to the heaps lock (and so behind any writer holding it).
    pub(crate) fn current(&self) -> Option<S> {
        let generation = self.generation.load(Ordering::Acquire);
        let cached = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        cached.as_ref().filter(|(made, _)| *made == generation).map(|(_, snapshot)| snapshot.clone())
    }

    pub(crate) fn is_current(&self) -> bool {
        let generation = self.generation.load(Ordering::Acquire);
        self.cached.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(made, _)| *made == generation)
    }

    /// Under the heaps lock: `build` the snapshot of the heaps now and keep
    /// it as current.
    pub(crate) fn store(&self, build: impl FnOnce() -> S) -> S {
        let generation = self.generation.load(Ordering::Acquire);
        let mut cached = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = build();
        *cached = Some((generation, snapshot.clone()));
        snapshot
    }
}

/// `VICTORY_METAL_PLAN_CENSUS=1`, read once; also needs the frame profile.
#[cfg(windows)]
pub(crate) fn census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    super::metal_frame_profile::enabled()
        && *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_PLAN_CENSUS").is_some_and(|v| v == "1"))
}

/// Nanoseconds into `counter` from now until dropped (inert off): the
/// own time of this thread's current stage, so a commit or another nested
/// stage inside the lap is left out and the laps sum into that stage's
/// residual (`submit_setup_other`). Nothing outside any stage.
#[cfg(windows)]
pub(crate) struct Lap(Option<(super::metal_frame_profile::Counter, super::metal_frame_profile::Stage, u64)>);

#[cfg(windows)]
pub(crate) fn lap(counter: super::metal_frame_profile::Counter) -> Lap {
    Lap(census().then(super::metal_frame_profile::own_time).flatten().map(|(stage, at)| (counter, stage, at)))
}

#[cfg(windows)]
impl Drop for Lap {
    fn drop(&mut self) {
        if let Some((counter, stage, at)) = self.0 {
            let now = super::metal_frame_profile::own_time_of(stage);
            super::metal_frame_profile::count(counter, now.saturating_sub(at));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::metal_submit_plan::{
        ClearUse, DiscardScope, ScheduleOp, clear_order, clear_order_into, enclose_readonly_draws_refusing,
        enclose_readonly_draws_refusing_into,
    };

    struct Rng(u64);

    impl Rng {
        fn next(&mut self, bound: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }
    }

    fn plane(rng: &mut Rng) -> Plane {
        Plane { texture: 0x100 + rng.next(4), resource: 0x900 + rng.next(4) as usize, level: rng.next(2) as u16, slice: 0, plane: rng.next(2) as u8 }
    }

    fn schedule(rng: &mut Rng, n: usize) -> Vec<ScheduleOp> {
        (0..n).map(|_| match rng.next(10) {
            0..=2 => ScheduleOp::Clear(plane(rng), 1 + rng.next(3) as u8),
            3 => ScheduleOp::Discard(DiscardScope { resource: 0x900 + rng.next(4) as usize, texture: 0x100 + rng.next(4), sub: None }),
            4 | 5 => ScheduleOp::Boundary,
            _ => ScheduleOp::Draw,
        }).collect()
    }

    fn relation(salt: u64) -> impl FnMut(usize, Plane) -> ClearUse {
        move |i, plane| match (i as u64 ^ plane.texture ^ salt) % 3 {
            0 => ClearUse::Attach,
            1 => ClearUse::MayRead,
            _ => ClearUse::Unrelated,
        }
    }

    /// One random run plan: draws with a merge class, barriers, other ops.
    fn runs(rng: &mut Rng, n: usize) -> Vec<u8> {
        (0..n).map(|_| rng.next(7) as u8).collect()
    }

    type Events = Vec<(char, usize, usize)>;

    fn enclose(kinds: &[u8], order: &[usize], planned: Option<&mut Vec<usize>>) -> (Option<Vec<usize>>, Events) {
        let events = RefCell::new(Vec::new());
        let barrier = |i: usize| kinds[i] == 0;
        let same = |a: usize, b: usize, prior: &usize| kinds[a] >= 3 && kinds[b] >= 3 && (kinds[a] + kinds[b]) % 3 != 1 && *prior < 6;
        let accept = |prior: &mut usize, _| *prior += 1;
        let crosses = |head: usize, barrier: usize| (head + barrier) % 5 != 0;
        let on_run = |head, barriers, draws, run: &[usize]| events.borrow_mut().push(('r', head, barriers * 1000 + draws + run.len() * 100_000));
        let on_unfollowed = |head| events.borrow_mut().push(('u', head, 0));
        let on_refused = |head, member, prior: &usize| events.borrow_mut().push(('x', head, member * 16 + prior));
        let result = match planned {
            None => enclose_readonly_draws_refusing(order, barrier, same, accept, crosses, on_run, on_unfollowed, on_refused),
            Some(planned) => enclose_readonly_draws_refusing_into(order, barrier, same, accept, crosses, on_run, on_unfollowed, on_refused, planned)
                .then(|| planned.clone()),
        };
        (result, events.into_inner())
    }

    /// 10,000 random submissions through one thread's kept buffers: the
    /// clear order and the run plan equal the allocating planners', with
    /// every callback in the same order, and no submission sees another's.
    #[test]
    fn kept_buffers_plan_as_fresh_ones() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for submission in 0..10_000u64 {
            // Mostly small, sometimes past KEEP so the kept buffer is freed.
            let n = match rng.next(50) { 0 => KEEP + 1 + rng.next(64) as usize, 1 => 0, _ => rng.next(300) as usize };
            let ops = schedule(&mut rng, n);
            let lazy = rng.next(2) == 0;
            let base = clear_order(ops.iter().copied(), lazy, relation(submission));
            let mut bufs = take(true);
            assert!(bufs.is_empty(), "submission {submission} took a used buffer");
            clear_order_into(ops.iter().copied(), lazy, relation(submission), &mut bufs.order, &mut bufs.pending, &mut bufs.fold);
            assert_eq!(bufs.order, base, "clear order, submission {submission}");
            let kinds = runs(&mut rng, n);
            let (want, want_events) = enclose(&kinds, &base, None);
            let (got, got_events) = enclose(&kinds, &bufs.order, Some(&mut bufs.planned));
            assert_eq!(got, want, "run plan, submission {submission}");
            assert_eq!(got_events, want_events, "callbacks, submission {submission}");
            bufs.draws.extend(kinds.iter().map(|&k| (k >= 3).then(MergeDraw::default)));
            // An error path that never gives the buffers back (every 7th).
            if submission % 7 != 3 { give(true, bufs); }
            KEPT.with(|kept| {
                let kept = kept.borrow();
                assert!(kept.is_empty());
                assert!(kept.order.capacity() <= KEEP && kept.planned.capacity() <= KEEP && kept.draws.capacity() <= KEEP);
            });
        }
    }

    #[test]
    fn off_never_keeps_anything() {
        let mut bufs = take(false);
        bufs.order.extend([3, 1, 2]);
        give(false, bufs);
        KEPT.with(|kept| assert_eq!(kept.borrow().order.capacity(), 0));
        assert!(take(false).order.capacity() == 0);
    }

    /// W12-134b P1: a writer pauses inside a rewrite of a bound slot, after
    /// the boundary prebuilt the snapshot. A reader on another thread finds
    /// no current snapshot (and so would wait for the heaps lock) until the
    /// writer is done; the old order (change, then invalidate) handed it
    /// the prebuilt map.
    #[test]
    fn no_prebuilt_snapshot_during_a_live_rewrite() {
        use std::sync::{Arc, Barrier};
        let cache = Arc::new(ViewSnapshotCache::<u32>::default());
        let membership = Arc::new(AtomicU64::new(7));
        // The boundary's prebuild under the heaps lock.
        assert_eq!(cache.store(|| membership.load(Ordering::Acquire) as u32), 7);
        assert_eq!(cache.current(), Some(7));
        let (paused, resume) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let writer = {
            let (cache, membership, paused, resume) = (cache.clone(), membership.clone(), paused.clone(), resume.clone());
            std::thread::spawn(move || cache.rewrite(true, || {
                membership.store(8, Ordering::Release);
                paused.wait();
                resume.wait();
            }))
        };
        paused.wait();
        // Mid-rewrite: the membership is 8, and no reader may get 7.
        assert_eq!(cache.current(), None, "a reader got the prebuilt snapshot mid-rewrite");
        assert!(!cache.is_current());
        resume.wait();
        writer.join().unwrap();
        // The reader's slow path, after the writer released the heaps lock.
        assert_eq!(cache.store(|| membership.load(Ordering::Acquire) as u32), 8);
        assert_eq!(cache.current(), Some(8));
    }

    /// A rewrite that changes no membership keeps the snapshot.
    #[test]
    fn unrelated_rewrite_keeps_the_snapshot() {
        let cache = ViewSnapshotCache::<u32>::default();
        cache.store(|| 3);
        cache.rewrite(false, || assert_eq!(cache.current(), Some(3)));
        assert_eq!(cache.current(), Some(3));
    }

    /// A buffer given back with stale contents (a plan that filled it and
    /// then returned early, then gave it) is empty when taken again.
    #[test]
    fn stale_contents_never_reach_the_next_plan() {
        let mut bufs = take(true);
        bufs.order.extend([9, 8, 7]);
        bufs.planned.extend([1]);
        bufs.pending.push((0, Plane { texture: 1, resource: 2, level: 0, slice: 0, plane: 0 }, 1));
        bufs.fold.push(4);
        bufs.draws.push(None);
        KEPT.with(|kept| *kept.borrow_mut() = bufs);
        let again = take(true);
        assert!(again.is_empty());
        assert!(again.order.capacity() >= 3, "the allocation is reused");
    }
}
