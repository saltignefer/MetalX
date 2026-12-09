//! W12-70 `VICTORY_METAL_PARALLEL_SUBMIT` (default off): the boundary's
//! pure pass (`metal/pure_slots.rs`, `pure_pass`) hands its pool buffer
//! slots to a small persistent worker pool, then takes their answers back
//! one by one in its own serial loop, under the heaps lock it held all
//! along.
//!
//! The contract is the one TLC verified in
//! `formal/metal-submit-parallel` (`SubmitParallel.tla`, `MAP.md`, verdicts
//! in `out/summary.txt`; the Hold design, `SubmitParallel.cfg`, 12,558,723
//! distinct states, PASS I1–I5):
//!
//! 1. Snapshot under heaps. The pass plans serially: the stamp check, the
//!    prepared (`cbv_wt::judge`) answers and every non-buffer slot stay in
//!    its loop. Only slots whose stamp does not hold and that no prepared
//!    answer covers are planned ([`Planned`]), each with its record key and
//!    `section_retires`, and the pass's `heap_epoch` once ([`Answers`]).
//!    Fewer than [`MIN_BATCH`] planned slots: no dispatch (`serial_small`).
//! 2. Disjoint shards. The plan is deduplicated by `(heap, index)` and cut
//!    into chunks; each chunk is claimed by exactly one participant
//!    ([`resolve_sharded`]), which writes only its own result buffer:
//!    never `MetalHeap`, a stamp or a cache.
//! 3. Workers take no lock that can wait for heaps. A worker reads a table
//!    record through `descriptor::try_table_view_with` only (busy:
//!    [`Outcome::Fallback`]); a constant record is decoded from its words.
//!    It never takes heaps and never publishes, inside a views read or not.
//! 4. Hold: the pass keeps heaps across the join (no new lock edge; the
//!    pool's own mutex is a leaf no one holds while a job runs, and a
//!    round is an `AtomicBool`, not a lock). The join waits only for
//!    workers already inside their loop ([`State::ready`]), never for a
//!    thread still in its start (title TLS and DLL attach callbacks, which
//!    may wait for `metal-submit` and so for heaps); none ready: the
//!    caller resolves the whole plan alone.
//! 5. Guarded publish under heaps, in plan order: an answer is accepted
//!    only while the record key is the one resolved (and live), no section
//!    began retiring since the snapshot and the range's pool memory is the
//!    one read before it resolved ([`accept`], which is `cbv_wt::judge`).
//!    The pass then writes it as it writes a prepared answer: through
//!    `pure_write`, so the indexes move with the entry, and publishes the
//!    Pool stamp as before. A rejected or missing answer resolves serially.
//! 6. Epoch: an answer is taken only while `heap_epoch` is the snapshot's
//!    ([`Answers::take`]). The stamp check of every slot, planned or kept,
//!    runs again in the loop after the join, so an epoch move rechecks all.
//! 7. Locks, outermost first: heaps → VIEWS → SHADER_HEAPS; ORDER only
//!    around the mailbox push (untouched here). [`shutdown`] lets the
//!    workers go at process shutdown without waiting for them.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::metal_cbv_wt as cbv_wt;
use super::metal_record_prep2::Prepared;
use crate::descriptor::SlotMemory;

/// Slots per claimed chunk.
pub(crate) const CHUNK: usize = 16;
/// Fewer planned slots than this stay serial: waking the workers costs
/// more. Two chunks at least, so one worker at least has a share.
pub(crate) const MIN_BATCH: usize = 2 * CHUNK;
/// `VICTORY_METAL_PARALLEL_SUBMIT=1`.
const DEFAULT_WORKERS: usize = 4;
const MAX_WORKERS: usize = 8;

/// The workers `VICTORY_METAL_PARALLEL_SUBMIT` asks for: unset, `0` or
/// anything not a number: none (off); `1`: [`DEFAULT_WORKERS`]; `2..=8`:
/// that many (more: 8).
pub(crate) fn workers_for(value: Option<&str>) -> usize {
    match value.map(str::trim).and_then(|value| value.parse::<usize>().ok()) {
        None | Some(0) => 0,
        Some(1) => DEFAULT_WORKERS,
        Some(n) => n.min(MAX_WORKERS),
    }
}

/// [`workers_for`] of the environment, read once.
pub(crate) fn workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        let workers = workers_for(std::env::var("VICTORY_METAL_PARALLEL_SUBMIT").ok().as_deref());
        if workers > 0 {
            tracing::info!("Metal: the boundary's pool buffer slots resolve on {workers} workers (VICTORY_METAL_PARALLEL_SUBMIT)");
        }
        workers
    })
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// The process's pool: none while the switch is off (no thread is made).
/// Made at backend start (`metal::backend`); a lazy first call (under heaps)
/// is safe too: no round waits for a worker that is not yet [`State::ready`].
pub(crate) fn global() -> Option<&'static Pool> {
    let workers = workers();
    if workers == 0 { return None; }
    Some(POOL.get_or_init(|| Pool::new(workers)))
}

/// Process shutdown: the workers leave once idle; nothing waits for them.
/// A pool never made stays unmade.
pub(crate) fn shutdown() {
    if let Some(pool) = POOL.get() { pool.close(); }
}

type Job = dyn Fn() + Sync;

/// A job borrowed for one [`Pool::broadcast`], which waits until no
/// worker uses it any more.
#[derive(Clone, Copy)]
struct JobPtr(*const Job);

// SAFETY: the job is `Sync`, and `broadcast` keeps it alive while any worker runs it.
unsafe impl Send for JobPtr {}

struct State {
    job: Option<JobPtr>,
    round: u64,
    /// Workers inside [`work`]'s loop. A spawned thread first runs the
    /// title's TLS and DLL attach callbacks (Windows), which may wait for
    /// `metal-submit` and so for heaps: it is counted only once past them.
    ready: usize,
    /// Seats of the current round not yet taken by a ready worker.
    seats: usize,
    /// Seated workers of the current round not yet done.
    remaining: usize,
    panicked: bool,
    closed: bool,
}

struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Persistent worker threads that run one shared job per round beside the
/// caller, which runs it too. Lock order: `state` is a leaf, never held
/// across a job or a wait for anything but its own condvars.
pub(crate) struct Pool {
    shared: Arc<Shared>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// One round at a time; a caller that finds a round running stays serial.
    in_round: AtomicBool,
    workers: usize,
}

impl Pool {
    pub(crate) fn new(workers: usize) -> Self {
        Self::with_start(workers, || {})
    }

    /// [`Pool::new`] with `before_ready` run on each worker before it is
    /// counted ready, as the thread's start (attach callbacks, QoS) runs.
    fn with_start(workers: usize, before_ready: impl Fn() + Send + Sync + 'static) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State { job: None, round: 0, ready: 0, seats: 0, remaining: 0, panicked: false, closed: false }),
            start: Condvar::new(),
            done: Condvar::new(),
        });
        let before_ready = Arc::new(before_ready);
        let mut threads = Vec::with_capacity(workers);
        for n in 0..workers {
            let (shared, before_ready) = (shared.clone(), before_ready.clone());
            match std::thread::Builder::new().name(format!("vm-par-submit-{n}")).spawn(move || {
                #[cfg(windows)]
                victory_metal::thread_qos::own_thread_start();
                before_ready();
                work(&shared);
            }) {
                Ok(thread) => threads.push(thread),
                Err(error) => {
                    tracing::warn!(%error, "Metal: a parallel submit worker could not start (VICTORY_METAL_PARALLEL_SUBMIT)");
                    break;
                }
            }
        }
        let workers = threads.len();
        Self { shared, threads: Mutex::new(threads), in_round: AtomicBool::new(false), workers }
    }

    pub(crate) fn workers(&self) -> usize {
        self.workers
    }

    /// Workers inside their loop now.
    #[cfg(test)]
    fn ready(&self) -> usize {
        self.shared.lock().ready
    }

    /// Runs `job` on the caller and on up to `helpers` ready workers, and
    /// returns once all of them finished: true if none panicked. With no
    /// worker ready (none spawned, all still starting) the caller runs it
    /// alone and waits for no thread. False, with `job` not run at all,
    /// when there are no workers, the pool is closed or another round runs.
    /// A panic is caught on the caller as on a worker: its share is simply
    /// not answered (the serial resolve meets the same panic, if it is real).
    pub(crate) fn broadcast<'a>(&self, helpers: usize, job: &'a (dyn Fn() + Sync + 'a)) -> bool {
        if self.workers == 0 { return false; }
        if self.in_round.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() { return false; }
        struct Round<'a>(&'a AtomicBool);
        impl Drop for Round<'_> {
            fn drop(&mut self) { self.0.store(false, Ordering::Release); }
        }
        let _round = Round(&self.in_round);
        // SAFETY: only the lifetime is erased; `Join` below waits, also
        // while unwinding, until no worker holds the pointer.
        let ptr = JobPtr(unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + 'a), *const Job>(job) });
        let Some(seats) = self.post(helpers, ptr) else { return false };
        if seats == 0 {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_ok();
        }
        self.wake();
        struct Join<'a>(&'a Shared);
        impl Drop for Join<'_> {
            fn drop(&mut self) {
                let mut state = self.0.lock();
                while state.remaining > 0 {
                    state = self.0.done.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                state.job = None;
                state.seats = 0;
            }
        }
        let join = Join(&self.shared);
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_ok();
        drop(join);
        ran && !self.shared.lock().panicked
    }

    /// Posts a round of `job` with up to `helpers` seats, as many as ready
    /// workers: the seats taken. None when the pool is closed.
    fn post(&self, helpers: usize, job: JobPtr) -> Option<usize> {
        let mut state = self.shared.lock();
        if state.closed { return None; }
        let seats = helpers.min(state.ready);
        if seats > 0 {
            state.job = Some(job);
            state.round += 1;
            state.seats = seats;
            state.remaining = seats;
            state.panicked = false;
        }
        Some(seats)
    }

    /// Wakes every parked worker for the posted round. Not one per seat: a
    /// worker that turned ready after the post took the new round as seen
    /// and may park beside an eligible one; a single wake could reach it,
    /// and it parks again while the eligible worker sleeps on and the
    /// caller waits forever (Astra Max P1, W12-70c). The seats still cap
    /// who runs: a woken worker past them just moves `seen` on.
    fn wake(&self) {
        self.shared.start.notify_all();
    }

    /// The workers leave after the round they run, if any; no new round starts.
    pub(crate) fn close(&self) {
        self.shared.lock().closed = true;
        self.shared.start.notify_all();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.close();
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        for thread in threads { let _ = thread.join(); }
    }
}

/// A worker's loop. It becomes ready here, after its thread's start, and
/// joins only rounds posted after that: a round counts only seated workers.
fn work(shared: &Shared) {
    let mut seen = {
        let mut state = shared.lock();
        state.ready += 1;
        state.round
    };
    loop {
        let job = {
            let mut state = shared.lock();
            loop {
                if state.round != seen {
                    seen = state.round;
                    // A posted round runs even if the pool closed since: its caller waits for it.
                    if state.seats > 0 {
                        state.seats -= 1;
                        break state.job;
                    }
                    continue;
                }
                if state.closed {
                    state.ready -= 1;
                    return;
                }
                state = shared.start.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        let ok = job.is_none_or(|job| {
            // SAFETY: the caller of this round waits for `remaining` to reach 0.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.0)() })).is_ok()
        });
        let mut state = shared.lock();
        state.panicked |= !ok;
        state.remaining -= 1;
        if state.remaining == 0 { shared.done.notify_all(); }
    }
}

/// A worker's answer for one planned slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome<A> {
    Answer(A),
    /// Views busy, no pool alias buffer, a pinned range, or not run: the
    /// slot resolves serially.
    Fallback,
}

/// `resolve` of every planned slot, on the caller and at most one ready
/// worker of `pool` per further chunk: the plan in chunks of `chunk`, each
/// claimed by one participant, which writes only its own result buffer. Answers in plan order; a chunk not run (pool
/// busy or closed, a panic) answers [`Outcome::Fallback`] throughout.
pub(crate) fn resolve_sharded<P: Sync, A: Send>(pool: &Pool, plan: &[P], chunk: usize,
    resolve: impl Fn(&P) -> Outcome<A> + Sync) -> Vec<Outcome<A>> {
    let chunk = chunk.max(1);
    let chunks = plan.len().div_ceil(chunk);
    let results: Vec<Mutex<Option<Vec<Outcome<A>>>>> = (0..chunks).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let job = || loop {
        let claimed = next.fetch_add(1, Ordering::Relaxed);
        let Some(part) = plan.chunks(chunk).nth(claimed) else { break };
        let answers: Vec<_> = part.iter().map(&resolve).collect();
        *results[claimed].lock().unwrap_or_else(|e| e.into_inner()) = Some(answers);
    };
    // The caller takes a chunk too: no worker is woken for a share it would not get.
    pool.broadcast(chunks.saturating_sub(1), &job);
    results.into_iter().zip(plan.chunks(chunk)).flat_map(|(result, part)| {
        result.into_inner().unwrap_or_else(|e| e.into_inner())
            .unwrap_or_else(|| part.iter().map(|_| Outcome::Fallback).collect())
    }).collect()
}

/// A slot the pass hands to the workers: its heap and index, the record
/// key read under heaps, and `section_retires` read before any resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    pub(crate) ptr: usize,
    pub(crate) index: u32,
    pub(crate) key: [u32; 2],
    pub(crate) retires: u64,
}

/// One pass's counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) batches: u64,
    pub(crate) parallel_slots: u64,
    pub(crate) fallback_slots: u64,
    pub(crate) guard_rejects: u64,
    pub(crate) serial_small: u64,
}

/// The workers' answers of one pass, by `(heap, index)`, with the pass's
/// `heap_epoch` at the snapshot.
pub(crate) struct Answers<A> {
    answers: crate::fx::Map<(usize, u32), A>,
    epoch: u64,
    pub(crate) tally: Tally,
}

impl<A> Answers<A> {
    /// `slots` and `outcomes` in plan order.
    pub(crate) fn new(slots: impl IntoIterator<Item = (usize, u32)>, outcomes: Vec<Outcome<A>>, epoch: u64) -> Self {
        let mut tally = Tally { batches: 1, ..Tally::default() };
        let mut answers = crate::fx::Map::default();
        for (slot, outcome) in slots.into_iter().zip(outcomes) {
            match outcome {
                Outcome::Answer(answer) => { answers.insert(slot, answer); }
                Outcome::Fallback => tally.fallback_slots += 1,
            }
        }
        Self { answers, epoch, tally }
    }

    /// A plan too small to dispatch: every slot serial.
    pub(crate) fn small() -> Self {
        Self { answers: crate::fx::Map::default(), epoch: 0, tally: Tally { serial_small: 1, ..Tally::default() } }
    }

    /// The answer for `slot`, taken (a later request of the slot resolves
    /// serially), if `heap_epoch` is still the snapshot's and `accept`
    /// holds; a rejected answer is counted and dropped.
    pub(crate) fn take(&mut self, slot: (usize, u32), epoch_now: u64, accept: impl FnOnce(&A) -> bool) -> Option<A> {
        let answer = self.answers.remove(&slot)?;
        if epoch_now == self.epoch && accept(&answer) {
            self.tally.parallel_slots += 1;
            Some(answer)
        } else {
            self.tally.guard_rejects += 1;
            None
        }
    }
}

/// Rule 5: a worker's answer stands for record `key_now` now: the same
/// record, no section began retiring since its snapshot (`retires_now`)
/// and its range's pool memory (asked last) unchanged: `cbv_wt::judge`.
pub(crate) fn accept(answer: &Prepared, key_now: [u32; 2], retires_now: u64,
    memory: impl FnOnce(u64, u64) -> SlotMemory) -> bool {
    answer.key == key_now && cbv_wt::judge(Some(Ok(*answer)), retires_now, memory).1 == cbv_wt::Verdict::Ready
}

static BATCHES: AtomicU64 = AtomicU64::new(0);
static PARALLEL: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static REJECTS: AtomicU64 = AtomicU64::new(0);
static SMALL: AtomicU64 = AtomicU64::new(0);
static LOGGED_SECS: AtomicU64 = AtomicU64::new(0);
/// Seconds between `[vm-par-submit]` lines.
const LOG_SECS: u64 = 10;

/// Adds a pass's counts; every [`LOG_SECS`] the totals are logged.
pub(crate) fn flush(tally: Tally, workers: usize) {
    if tally == Tally::default() { return; }
    BATCHES.fetch_add(tally.batches, Ordering::Relaxed);
    PARALLEL.fetch_add(tally.parallel_slots, Ordering::Relaxed);
    FALLBACK.fetch_add(tally.fallback_slots, Ordering::Relaxed);
    REJECTS.fetch_add(tally.guard_rejects, Ordering::Relaxed);
    SMALL.fetch_add(tally.serial_small, Ordering::Relaxed);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let secs = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let logged = LOGGED_SECS.load(Ordering::Relaxed);
    if secs >= logged + LOG_SECS
        && LOGGED_SECS.compare_exchange(logged, secs, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        tracing::info!(
            "[vm-par-submit] workers={workers} batches={} parallel_slots={} fallback_slots={} guard_rejects={} serial_small={}",
            BATCHES.load(Ordering::Relaxed), PARALLEL.load(Ordering::Relaxed), FALLBACK.load(Ordering::Relaxed),
            REJECTS.load(Ordering::Relaxed), SMALL.load(Ordering::Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    //! Host replays of the TLC counterexamples of
    //! `formal/metal-submit-parallel/out/summary.txt` (no Metal: a model
    //! world stands for the registry, the views table and the heap).
    use super::*;
    use std::sync::RwLock;
    use std::time::Duration;

    /// A pool whose `workers` are all inside their loop.
    fn started(workers: usize) -> Pool {
        let pool = Pool::new(workers);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while pool.ready() < workers {
            assert!(std::time::Instant::now() < deadline, "workers never became ready");
            std::thread::yield_now();
        }
        pool
    }

    fn memory(title: u64) -> SlotMemory {
        SlotMemory { title, wrappers: 0 }
    }

    /// The model: per record key the range it names, per range its pool
    /// memory, the retirement count, and a views table behind an RwLock.
    struct World {
        views: RwLock<Vec<(u64, u64)>>,
        memory: Mutex<Vec<u64>>,
        retires: AtomicU64,
        retired: Mutex<Vec<bool>>,
    }

    impl World {
        fn new(slots: usize) -> Self {
            Self {
                views: RwLock::new((0..slots as u64).map(|i| (0x1000 * (i + 1), 256)).collect()),
                memory: Mutex::new(vec![1; slots]),
                retires: AtomicU64::new(0),
                retired: Mutex::new(vec![false; slots]),
            }
        }

        fn memory_of(&self, va: u64) -> SlotMemory {
            memory(self.memory.lock().unwrap()[(va / 0x1000 - 1) as usize])
        }

        /// The worker's resolve: the views table by `try_read` only.
        fn worker(&self, slot: &Planned) -> Outcome<Prepared> {
            let Ok(views) = self.views.try_read() else { return Outcome::Fallback };
            let (va, bytes) = views[slot.index as usize];
            drop(views);
            self.answer(slot, va, bytes).map_or(Outcome::Fallback, Outcome::Answer)
        }

        /// The serial resolve (blocking read): what the pass would write.
        fn serial(&self, slot: &Planned) -> Option<Prepared> {
            let (va, bytes) = self.views.read().unwrap()[slot.index as usize];
            self.answer(slot, va, bytes)
        }

        fn answer(&self, slot: &Planned, va: u64, bytes: u64) -> Option<Prepared> {
            let pool_memory = self.memory_of(va);
            if self.retired.lock().unwrap()[slot.index as usize] { return None; }
            Some(Prepared {
                key: slot.key, entry: [va + 0x10_0000, 0, bytes], va, bytes, pool_memory,
                retires: slot.retires, table: (0, 0), sampled: None,
            })
        }

        /// `note_section_retire` + `retire_title_backing` of slot `index`'s section.
        fn retire(&self, index: usize) {
            self.retires.fetch_add(1, Ordering::AcqRel);
            self.retired.lock().unwrap()[index] = true;
        }

        fn plan(&self, slots: usize) -> Vec<Planned> {
            let retires = self.retires.load(Ordering::Acquire);
            (0..slots as u32).map(|index| Planned { ptr: 7, index, key: [index, 1], retires }).collect()
        }
    }

    /// The pass's publish loop over a plan, as `pure_pass` runs it: a worker
    /// answer through [`Answers::take`] and [`accept`], else serial.
    /// The model heap: entry and the `gpu_slots`-like index per slot.
    fn publish(world: &World, plan: &[Planned], answers: &mut Answers<Prepared>, epoch_now: u64)
        -> Vec<(Option<[u64; 3]>, bool)> {
        plan.iter().map(|slot| {
            let retires_now = world.retires.load(Ordering::Acquire);
            let taken = answers.take((slot.ptr, slot.index), epoch_now,
                |answer| accept(answer, slot.key, retires_now, |va, _| world.memory_of(va)));
            let written = taken.or_else(|| world.serial(slot));
            // `pure_write`: the entry and its index move together.
            (written.map(|answer| answer.entry), written.is_some())
        }).collect()
    }

    fn serial_only(world: &World, plan: &[Planned]) -> Vec<(Option<[u64; 3]>, bool)> {
        plan.iter().map(|slot| {
            let written = world.serial(slot);
            (written.map(|answer| answer.entry), written.is_some())
        }).collect()
    }

    fn slots(plan: &[Planned]) -> impl Iterator<Item = (usize, u32)> + '_ {
        plan.iter().map(|slot| (slot.ptr, slot.index))
    }

    #[test]
    fn workers_switch_parses() {
        assert_eq!(workers_for(None), 0);
        assert_eq!(workers_for(Some("0")), 0);
        assert_eq!(workers_for(Some("off")), 0);
        assert_eq!(workers_for(Some("1")), DEFAULT_WORKERS);
        assert_eq!(workers_for(Some("2")), 2);
        assert_eq!(workers_for(Some(" 6 ")), 6);
        assert_eq!(workers_for(Some("8")), 8);
        assert_eq!(workers_for(Some("64")), MAX_WORKERS);
    }

    /// Default off: no pool, no thread; a pool of none never runs a job.
    #[test]
    fn default_off_spawns_no_workers() {
        if std::env::var_os("VICTORY_METAL_PARALLEL_SUBMIT").is_none() {
            assert_eq!(workers(), 0);
            assert!(global().is_none());
        }
        let pool = Pool::new(0);
        assert_eq!(pool.workers(), 0);
        assert!(pool.threads.lock().unwrap().is_empty());
        let ran = AtomicUsize::new(0);
        assert!(!pool.broadcast(4, &|| { ran.fetch_add(1, Ordering::Relaxed); }));
        assert_eq!(ran.load(Ordering::Relaxed), 0);
        let plan = World::new(4).plan(4);
        let out = resolve_sharded(&pool, &plan, CHUNK, |_| Outcome::Answer(()));
        assert!(out.iter().all(|outcome| *outcome == Outcome::Fallback));
    }

    /// `out/summary.txt` `mut_missing_epoch_recheck_on_publish_hold` (I4,
    /// 21 states): the worker resolves, then a section begins retiring and
    /// its slot is nulled before the publish. The guard rejects on
    /// `section_retires` and the slot resolves serially, as the serial pass would.
    #[test]
    fn tlc_parallel_publish_rejects_section_retired_after_snapshot() {
        let world = World::new(MIN_BATCH);
        let plan = world.plan(MIN_BATCH);
        let pool = started(2);
        let outcomes = resolve_sharded(&pool, &plan, 4, |slot| world.worker(slot));
        assert!(outcomes.iter().all(|outcome| matches!(outcome, Outcome::Answer(_))));
        let mut answers = Answers::new(slots(&plan), outcomes, 5);
        world.retire(3);
        let published = publish(&world, &plan, &mut answers, 5);
        assert_eq!(published, serial_only(&world, &plan));
        assert_eq!(published[3], (None, false));
        // Every answer read the old count: all rejected, none silently dropped.
        assert_eq!(answers.tally.guard_rejects, MIN_BATCH as u64);
        assert_eq!(answers.tally.parallel_slots, 0);
    }

    /// Same trace without the retirement: every answer is accepted and
    /// equals the serial one (`Reach_GuardAccepts`).
    #[test]
    fn tlc_parallel_publish_accepts_unchanged() {
        let world = World::new(MIN_BATCH * 3);
        let plan = world.plan(MIN_BATCH * 3);
        let pool = started(3);
        let outcomes = resolve_sharded(&pool, &plan, 5, |slot| world.worker(slot));
        let mut answers = Answers::new(slots(&plan), outcomes, 9);
        assert_eq!(publish(&world, &plan, &mut answers, 9), serial_only(&world, &plan));
        assert_eq!(answers.tally.parallel_slots, plan.len() as u64);
        assert_eq!(answers.tally.guard_rejects, 0);
    }

    /// A remap of one range after the worker resolved moves its pool
    /// memory: that answer alone is rejected (`StaleMemory`).
    #[test]
    fn tlc_parallel_publish_rejects_remapped_range() {
        let world = World::new(MIN_BATCH);
        let plan = world.plan(MIN_BATCH);
        let pool = started(2);
        let outcomes = resolve_sharded(&pool, &plan, 4, |slot| world.worker(slot));
        let mut answers = Answers::new(slots(&plan), outcomes, 1);
        world.memory.lock().unwrap()[6] += 1;
        assert_eq!(publish(&world, &plan, &mut answers, 1), serial_only(&world, &plan));
        assert_eq!(answers.tally.guard_rejects, 1);
        assert_eq!(answers.tally.parallel_slots, plan.len() as u64 - 1);
    }

    /// A record rewritten after the snapshot (another key now): rejected.
    #[test]
    fn tlc_parallel_publish_rejects_changed_key() {
        let world = World::new(1);
        let plan = world.plan(1);
        let answer = world.serial(&plan[0]).unwrap();
        assert!(accept(&answer, plan[0].key, 0, |va, _| world.memory_of(va)));
        assert!(!accept(&answer, [plan[0].key[0], 2], 0, |va, _| world.memory_of(va)));
        assert!(!accept(&answer, plan[0].key, 1, |va, _| world.memory_of(va)));
    }

    /// `out/summary.txt` `mut_missing_epoch_recheck_on_publish` (Release,
    /// I1/I4) and `Reach_WindowRevalidate`: `heap_epoch` moved between the
    /// snapshot and the publish: no worker answer is taken, every planned
    /// slot resolves again, and a slot planned twice or not at all is serial.
    #[test]
    fn tlc_parallel_publish_epoch_moved_rechecks_kept_slots() {
        let world = World::new(MIN_BATCH);
        let plan = world.plan(MIN_BATCH);
        let pool = started(2);
        let outcomes = resolve_sharded(&pool, &plan, 3, |slot| world.worker(slot));
        let mut answers = Answers::new(slots(&plan), outcomes, 4);
        // RetireNull in the window: it moves heap_epoch (and nulls slot 2).
        world.retired.lock().unwrap()[2] = true;
        let published = publish(&world, &plan, &mut answers, 5);
        assert_eq!(published, serial_only(&world, &plan));
        assert_eq!(answers.tally.parallel_slots, 0);
        assert_eq!(answers.tally.guard_rejects, plan.len() as u64);
        // Taken once: a second request of the slot (or a kept one) is serial.
        assert!(answers.take((7, 0), 4, |_| true).is_none());
    }

    /// `out/summary.txt` `mut_worker_skips_index` (I4): an accepted answer
    /// is written with its index, so a later retirement finds and nulls it.
    #[test]
    fn tlc_parallel_publish_writes_through_pure_write_indexes() {
        let world = World::new(MIN_BATCH);
        let plan = world.plan(MIN_BATCH);
        let pool = started(2);
        let outcomes = resolve_sharded(&pool, &plan, 4, |slot| world.worker(slot));
        let mut answers = Answers::new(slots(&plan), outcomes, 1);
        let mut heap = publish(&world, &plan, &mut answers, 1);
        assert!(heap.iter().all(|&(entry, indexed)| entry.is_some() && indexed));
        // retire_title_backing: every indexed slot of the section is nulled.
        world.retire(0);
        for (entry, indexed) in heap.iter_mut().take(1) {
            if *indexed { *entry = None; }
        }
        assert_eq!(heap[0].0, None);
    }

    /// `out/summary.txt` `mut_worker_publish_under_views` (I2) and
    /// `Reach_JoinWithViewsBusy`: the caller holds heaps across the join
    /// while another thread holds VIEWS exclusive. Workers fall back
    /// without waiting for either, and the join returns.
    #[test]
    fn tlc_worker_views_busy_falls_back() {
        let world = World::new(MIN_BATCH * 2);
        let plan = world.plan(MIN_BATCH * 2);
        let pool = started(4);
        let heaps = Mutex::new(());
        let _held = heaps.lock().unwrap();
        let took_heaps = AtomicUsize::new(0);
        let views = world.views.write().unwrap();
        let outcomes = resolve_sharded(&pool, &plan, 4, |slot| {
            if heaps.try_lock().is_ok() { took_heaps.fetch_add(1, Ordering::Relaxed); }
            world.worker(slot)
        });
        drop(views);
        assert_eq!(took_heaps.load(Ordering::Relaxed), 0);
        assert!(outcomes.iter().all(|outcome| *outcome == Outcome::Fallback));
        let mut answers = Answers::new(slots(&plan), outcomes, 1);
        assert_eq!(answers.tally.fallback_slots, plan.len() as u64);
        assert_eq!(publish(&world, &plan, &mut answers, 1), serial_only(&world, &plan));
    }

    /// Disjoint shards: under load from 4 workers and the caller, every
    /// planned slot is resolved exactly once and the published heap is
    /// bit-identical to the serial pass's, for many plan and chunk sizes.
    #[test]
    fn tlc_disjoint_shards_bit_exact_stress() {
        let pool = started(4);
        for round in 0..200usize {
            let len = MIN_BATCH + (round * 37) % 700;
            let world = World::new(len);
            let plan = world.plan(len);
            let calls: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            let outcomes = resolve_sharded(&pool, &plan, 1 + round % 64, |slot| {
                calls[slot.index as usize].fetch_add(1, Ordering::Relaxed);
                world.worker(slot)
            });
            assert!(calls.iter().all(|calls| calls.load(Ordering::Relaxed) == 1), "round {round}");
            let mut answers = Answers::new(slots(&plan), outcomes, 3);
            assert_eq!(publish(&world, &plan, &mut answers, 3), serial_only(&world, &plan), "round {round}");
            assert_eq!(answers.tally.parallel_slots, len as u64);
        }
    }

    /// A worker's panic loses only its chunk (serial); the pool goes on.
    #[test]
    fn worker_panic_falls_back_chunk() {
        let pool = started(2);
        let plan = World::new(64).plan(64);
        let out = resolve_sharded(&pool, &plan, 8, |slot| {
            if slot.index == 9 { panic!("model panic"); }
            Outcome::Answer(slot.index)
        });
        for (slot, outcome) in plan.iter().zip(&out) {
            if (8..16).contains(&slot.index) {
                assert_eq!(*outcome, Outcome::Fallback);
            } else {
                assert_eq!(*outcome, Outcome::Answer(slot.index));
            }
        }
        let out = resolve_sharded(&pool, &plan, 8, |slot| Outcome::Answer(slot.index));
        assert!(out.iter().zip(&plan).all(|(outcome, slot)| *outcome == Outcome::Answer(slot.index)));
    }

    /// Astra Max P1: a worker spawned but still in its thread start (the
    /// title's TLS and DLL attach callbacks, here a gate) is not ready, so
    /// a round never waits for it: the caller resolves every chunk alone
    /// and returns. Once the worker is in its loop, later rounds seat it.
    #[test]
    fn round_never_waits_for_a_starting_worker() {
        let (open, gate) = std::sync::mpsc::channel::<()>();
        let gate = Mutex::new(gate);
        let pool = Pool::with_start(2, move || { let _ = gate.lock().unwrap().recv(); });
        // Dropped before the pool, so a failed assertion cannot leave its join stuck at the gate.
        let open = open;
        assert_eq!(pool.workers(), 2);
        assert_eq!(pool.ready(), 0);
        let caller = std::thread::current().id();
        let plan = World::new(MIN_BATCH * 4).plan(MIN_BATCH * 4);
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let on = std::thread::current().id();
                let out = resolve_sharded(&pool, &plan, CHUNK, |slot| {
                    Outcome::Answer((slot.index, std::thread::current().id() == on))
                });
                let _ = done.send(out);
            });
            // Bounded: a round that waited for the gated workers would never send.
            let out = finished.recv_timeout(Duration::from_secs(10)).expect("round waited for a starting worker");
            assert!(out.iter().zip(&plan).all(|(outcome, slot)| *outcome == Outcome::Answer((slot.index, true))));
        });
        assert_eq!(pool.ready(), 0);
        open.send(()).unwrap();
        open.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while pool.ready() < 2 {
            assert!(std::time::Instant::now() < deadline, "workers never became ready");
            std::thread::yield_now();
        }
        // A seated worker always runs the job: one helper seat means one worker thread.
        let ran_on = Mutex::new(Vec::new());
        assert!(pool.broadcast(1, &|| ran_on.lock().unwrap().push(std::thread::current().id())));
        let ran_on = ran_on.into_inner().unwrap();
        assert_eq!(ran_on.len(), 2);
        assert!(ran_on.contains(&caller) && ran_on.iter().any(|id| *id != caller));
    }

    /// Astra Max P1 (W12-70c): a worker that turns ready just after a
    /// 1-seat round is posted records that round as seen and parks beside
    /// the eligible worker. The wake must still reach the eligible one, so
    /// the round finishes instead of leaving its caller waiting (under heaps).
    #[test]
    fn late_ready_worker_cannot_steal_a_round_wakeup() {
        fn until(what: &str, done: impl Fn() -> bool) {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !done() {
                assert!(std::time::Instant::now() < deadline, "{what}");
                std::thread::yield_now();
            }
        }
        for _ in 0..25 {
            // Declared before the pool so they outlive the join in `Pool::drop`: a
            // worker can still claim the posted seat if an assertion fails first.
            let ran = Arc::new(AtomicUsize::new(0));
            let job = { let ran = ran.clone(); move || { ran.fetch_add(1, Ordering::Relaxed); } };
            let (open, gate) = std::sync::mpsc::channel::<()>();
            let gate = Mutex::new(gate);
            let started = AtomicUsize::new(0);
            // The first worker starts at once; the second waits at the gate.
            let pool = Pool::with_start(2, move || {
                if started.fetch_add(1, Ordering::AcqRel) > 0 { let _ = gate.lock().unwrap().recv(); }
            });
            // Dropped before the pool, so a failed assertion cannot leave its join stuck at the gate.
            let open = open;
            until("the first worker never became ready", || pool.ready() == 1);
            // Let the eligible worker park on `start`.
            std::thread::sleep(Duration::from_millis(20));
            assert_eq!(pool.post(1, JobPtr(&job as *const Job)), Some(1));
            // The second worker turns ready after the post: it sees the round as old news and parks too.
            open.send(()).unwrap();
            until("the second worker never became ready", || pool.ready() == 2);
            std::thread::sleep(Duration::from_millis(20));
            pool.wake();
            until("lost wakeup: the eligible worker never ran the 1-seat round", || pool.shared.lock().remaining == 0);
            assert_eq!(ran.load(Ordering::Relaxed), 1);
            let mut state = pool.shared.lock();
            state.job = None;
            state.seats = 0;
        }
    }

    /// One chunk wakes no worker; `n` chunks seat at most `n - 1`.
    #[test]
    fn seats_follow_chunks() {
        let pool = started(4);
        let ran = AtomicUsize::new(0);
        assert!(pool.broadcast(0, &|| { ran.fetch_add(1, Ordering::Relaxed); }));
        assert_eq!(ran.load(Ordering::Relaxed), 1);
        ran.store(0, Ordering::Relaxed);
        assert!(pool.broadcast(2, &|| { ran.fetch_add(1, Ordering::Relaxed); }));
        assert_eq!(ran.load(Ordering::Relaxed), 3);
        ran.store(0, Ordering::Relaxed);
        assert!(pool.broadcast(64, &|| { ran.fetch_add(1, Ordering::Relaxed); }));
        assert_eq!(ran.load(Ordering::Relaxed), 5);
    }

    /// A second caller during a round stays serial instead of waiting.
    #[test]
    fn busy_pool_refuses_second_round() {
        let pool = started(2);
        let (inside, release) = (std::sync::Barrier::new(2), std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let first = AtomicUsize::new(0);
                pool.broadcast(1, &|| {
                    if first.fetch_add(1, Ordering::AcqRel) == 0 {
                        inside.wait();
                        release.wait();
                    }
                });
            });
            inside.wait();
            assert!(!pool.broadcast(1, &|| unreachable!()));
            release.wait();
        });
    }

    /// Drop joins idle workers promptly; a closed pool runs no round.
    #[test]
    fn shutdown_does_not_hang() {
        let pool = started(4);
        assert!(pool.broadcast(4, &|| {}));
        pool.close();
        assert!(!pool.broadcast(1, &|| unreachable!()));
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(pool);
            let _ = done.send(());
        });
        assert!(wait.recv_timeout(Duration::from_secs(10)).is_ok());
    }

    #[test]
    fn small_plan_counts_serial() {
        let mut answers = Answers::<Prepared>::small();
        assert_eq!(answers.tally.serial_small, 1);
        assert!(answers.take((1, 1), 0, |_| true).is_none());
        assert_eq!(answers.tally.guard_rejects, 0);
    }
}
