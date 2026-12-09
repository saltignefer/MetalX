//! `VICTORY_METAL_ENCODE_THREAD`: `VM_EncodePasses` calls replayed on a
//! thread of their own (design E1, `submit-parallel/DESIGN.md`).
//!
//! A [`crate::PassBatch`] of a thread that [`attach_current_thread`] called
//! hands each full or drained run of ops, with the arena its chains,
//! payloads, labels and pass infos live in, to one FIFO. The encode thread
//! makes the calls in that order, one at a time, so the order of batches
//! within a command buffer and across buffers is the order they were queued.
//!
//! The submitting thread waits for the batches of a buffer ([`BatchState`])
//! before anything that needs them encoded: every direct entry point of the
//! buffer (`pass::check_direct`: direct passes, events, `handle`, `commit`,
//! `wait`), the batch's `flush`, `finish_last` and its drop. A batch thus
//! never outlives its `PassBatch`, nor anything the batch borrows.
//!
//! The queue holds at most `capacity` batches: a full queue blocks the
//! submitter (back-pressure). [`close`] refuses new batches (their owners
//! encode them in place) and lets the thread drain what is queued;
//! [`abandon`] (device lost) makes it settle the rest as failed without
//! calling into Metal, so no wait outlasts the loss.

use super::pass::{BatchState, ByteArena, EncodeOp, EncodePasses, EncodePassesParams, Settled};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Batches the queue holds before the submitter blocks.
pub const DEFAULT_CAPACITY: usize = 8;

/// One `VM_EncodePasses` call: the ops, and the arena they point into.
pub(crate) struct Job {
    pub(crate) encode: EncodePasses,
    pub(crate) cmdbuf: u64,
    pub(crate) ops: Vec<EncodeOp>,
    pub(crate) arena: ByteArena,
    pub(crate) state: Arc<BatchState>,
}

struct Inner {
    jobs: VecDeque<(u64, Job)>,
    /// The last ticket handed out.
    issued: u64,
    /// A batch is being encoded.
    busy: bool,
    closed: bool,
}

/// Totals since the last [`take_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub batches: u64,
    /// Time the encode thread spent replaying batches.
    pub busy_us: u64,
    /// Waits of other threads for the encode thread (a batch not encoded
    /// yet, or a full queue), and their time.
    pub waits: u64,
    pub wait_us: u64,
    /// Of `waits`: submissions blocked on a full queue.
    pub full_waits: u64,
    /// Most batches queued or being encoded at once.
    pub depth_max: u64,
}

#[derive(Default)]
struct Counters {
    batches: AtomicU64,
    busy_ns: AtomicU64,
    waits: AtomicU64,
    wait_ns: AtomicU64,
    full_waits: AtomicU64,
    depth_max: AtomicU64,
}

fn ns_since(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

pub struct EncodeQueue {
    inner: Mutex<Inner>,
    /// The encode thread waits for work here.
    work: Condvar,
    /// Submitters wait for room here.
    room: Condvar,
    /// Waiters for an encoded ticket wait here.
    settled: Condvar,
    /// Every ticket up to this one is encoded (or settled as abandoned).
    done: AtomicU64,
    abandoned: AtomicBool,
    capacity: usize,
    /// Cleared op vectors and arenas handed back to submitters.
    spare: Mutex<Vec<(Vec<EncodeOp>, ByteArena)>>,
    counters: Counters,
}

impl EncodeQueue {
    /// Starts the encode thread; `on_start` runs first on it.
    pub fn spawn(capacity: usize, on_start: Option<fn()>) -> std::io::Result<Arc<Self>> {
        let queue = Arc::new(Self {
            inner: Mutex::new(Inner { jobs: VecDeque::new(), issued: 0, busy: false, closed: false }),
            work: Condvar::new(),
            room: Condvar::new(),
            settled: Condvar::new(),
            done: AtomicU64::new(0),
            abandoned: AtomicBool::new(false),
            capacity: capacity.max(1),
            spare: Mutex::new(Vec::new()),
            counters: Counters::default(),
        });
        let worker = Arc::clone(&queue);
        std::thread::Builder::new().name("metal-encode".into()).spawn(move || {
            if let Some(on_start) = on_start {
                on_start();
            }
            worker.run();
        })?;
        Ok(queue)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run(&self) {
        loop {
            let (ticket, job) = {
                let mut inner = self.lock();
                loop {
                    if let Some(next) = inner.jobs.pop_front() {
                        inner.busy = true;
                        break next;
                    }
                    if inner.closed {
                        return;
                    }
                    inner = self.work.wait(inner).unwrap_or_else(|e| e.into_inner());
                }
            };
            self.room.notify_one();
            let start = Instant::now();
            self.replay(job);
            self.counters.busy_ns.fetch_add(ns_since(start), Ordering::Relaxed);
            let mut inner = self.lock();
            inner.busy = false;
            // The outcome went into the batch state first: a waiter that
            // sees the ticket done reads it.
            self.done.store(ticket, Ordering::Release);
            drop(inner);
            self.settled.notify_all();
        }
    }

    fn replay(&self, mut job: Job) {
        let count = job.ops.len() as u32;
        let settled = if self.abandoned.load(Ordering::Acquire) {
            Settled { failed: count, invalid: true, last_done: false }
        } else {
            let mut params = EncodePassesParams {
                cmdbuf: job.cmdbuf,
                ops: job.ops.as_mut_ptr() as u64,
                count,
                ..Default::default()
            };
            let encode = job.encode;
            // A panic in the call must not leave its waiters hanging.
            let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: the submitter keeps the command buffer and every
                // object the ops name alive until this ticket is done; the
                // chains, payloads, labels and pass infos are in `job.arena`.
                unsafe { super::pass::timed_encode_passes(encode, &mut params) };
            }));
            if called.is_ok() {
                super::pass::settle(&job.ops, &params, true)
            } else {
                Settled { failed: count, invalid: true, last_done: false }
            }
        };
        job.state.record(settled);
        job.ops.clear();
        job.arena.clear();
        let mut spare = self.spare.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < self.capacity + 2 {
            spare.push((job.ops, job.arena));
        }
    }

    /// An empty op vector and arena for the next batch.
    pub(crate) fn spare(&self) -> (Vec<EncodeOp>, ByteArena) {
        self.spare.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default()
    }

    /// Queues `job` and returns its ticket; blocks while the queue is full.
    /// A closed queue gives the job back.
    pub(crate) fn submit(&self, job: Job) -> Result<u64, Job> {
        let mut inner = self.lock();
        let mut blocked = None;
        while !inner.closed && inner.jobs.len() >= self.capacity {
            blocked.get_or_insert_with(Instant::now);
            inner = self.room.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        if inner.closed {
            return Err(job);
        }
        inner.issued += 1;
        let ticket = inner.issued;
        inner.jobs.push_back((ticket, job));
        let depth = inner.jobs.len() as u64 + u64::from(inner.busy);
        drop(inner);
        self.work.notify_one();
        let counters = &self.counters;
        counters.batches.fetch_add(1, Ordering::Relaxed);
        counters.depth_max.fetch_max(depth, Ordering::Relaxed);
        if let Some(start) = blocked {
            counters.full_waits.fetch_add(1, Ordering::Relaxed);
            counters.waits.fetch_add(1, Ordering::Relaxed);
            counters.wait_ns.fetch_add(ns_since(start), Ordering::Relaxed);
        }
        Ok(ticket)
    }

    /// Whether every batch up to `ticket` is encoded.
    pub fn encoded(&self, ticket: u64) -> bool {
        self.done.load(Ordering::Acquire) >= ticket
    }

    /// Returns once every batch up to `ticket` is encoded.
    pub fn wait(&self, ticket: u64) {
        if self.encoded(ticket) {
            return;
        }
        let start = Instant::now();
        let mut inner = self.lock();
        while !self.encoded(ticket) {
            inner = self.settled.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        drop(inner);
        self.counters.waits.fetch_add(1, Ordering::Relaxed);
        self.counters.wait_ns.fetch_add(ns_since(start), Ordering::Relaxed);
    }

    /// Refuses new batches; the thread ends once it has encoded the queued ones.
    pub fn close(&self) {
        self.lock().closed = true;
        self.work.notify_all();
        self.room.notify_all();
    }

    /// The device is lost: batches not started yet are settled as failed
    /// without calling into Metal.
    pub fn abandon(&self) {
        self.abandoned.store(true, Ordering::Release);
    }

    pub fn take_stats(&self) -> Stats {
        let c = &self.counters;
        let take = |slot: &AtomicU64| slot.swap(0, Ordering::Relaxed);
        Stats {
            batches: take(&c.batches),
            busy_us: take(&c.busy_ns) / 1000,
            waits: take(&c.waits),
            wait_us: take(&c.wait_ns) / 1000,
            full_waits: take(&c.full_waits),
            depth_max: take(&c.depth_max),
        }
    }
}

static ACTIVE: OnceLock<Arc<EncodeQueue>> = OnceLock::new();

thread_local! {
    static ATTACHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Starts the process's encode thread once (`on_start` runs first on it).
/// False when it could not be started.
pub fn start(on_start: Option<fn()>) -> bool {
    if ACTIVE.get().is_some() {
        return true;
    }
    match EncodeQueue::spawn(DEFAULT_CAPACITY, on_start) {
        Ok(queue) => {
            if ACTIVE.set(Arc::clone(&queue)).is_err() {
                queue.close();
            }
            true
        }
        Err(_error) => {
            #[cfg(windows)]
            tracing::warn!(error = %_error, "Metal encode thread could not start");
            false
        }
    }
}

/// Pass batches made on this thread from now on use the encode thread.
pub fn attach_current_thread() {
    ATTACHED.with(|attached| attached.set(ACTIVE.get().is_some()));
}

/// The encode thread for a batch made on this thread, if it is attached.
pub(crate) fn active() -> Option<Arc<EncodeQueue>> {
    if ATTACHED.with(std::cell::Cell::get) { ACTIVE.get().cloned() } else { None }
}

/// [`EncodeQueue::close`] on the process's encode thread.
pub fn close() {
    if let Some(queue) = ACTIVE.get() {
        queue.close();
    }
}

/// [`EncodeQueue::abandon`] on the process's encode thread.
pub fn abandon() {
    if let Some(queue) = ACTIVE.get() {
        queue.abandon();
    }
}

/// The process's encode-thread totals since the last call (zero without one).
pub fn take_stats() -> Stats {
    ACTIVE.get().map(|queue| queue.take_stats()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::{BatchTarget, MAX_BATCH_OPS, OP_DONE, OP_PENDING, OpKind, OpQueue};
    use std::collections::{HashMap, HashSet};
    use std::time::Duration;

    /// (command buffer, event values) per call, in call order.
    static CALLS: Mutex<Vec<(u64, Vec<u64>)>> = Mutex::new(Vec::new());
    /// Command buffers whose calls block until removed.
    static BLOCKED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    static UNBLOCKED: Condvar = Condvar::new();

    /// `VM_EncodePasses` without Metal: records the event values. (Refused
    /// ops are tested in `pass::tests`, the one test that counts them.)
    unsafe extern "C" fn fake(params: *mut EncodePassesParams) -> u32 {
        // SAFETY: the queue passes live params and ops.
        let params = unsafe { &mut *params };
        let mut blocked = BLOCKED.lock().unwrap();
        while blocked.as_ref().is_some_and(|set| set.contains(&params.cmdbuf)) {
            blocked = UNBLOCKED.wait(blocked).unwrap();
        }
        drop(blocked);
        // SAFETY: as above.
        let ops = unsafe { core::slice::from_raw_parts_mut(params.ops as *mut EncodeOp, params.count as usize) };
        let mut values = Vec::new();
        for op in ops.iter_mut() {
            assert_eq!(op.status, OP_PENDING);
            values.push(op.cmd_head);
            op.status = OP_DONE;
            params.done += 1;
        }
        CALLS.lock().unwrap().push((params.cmdbuf, values));
        params.done
    }

    fn block(cmdbuf: u64) {
        BLOCKED.lock().unwrap().get_or_insert_with(HashSet::new).insert(cmdbuf);
    }

    fn unblock(cmdbuf: u64) {
        BLOCKED.lock().unwrap().get_or_insert_with(HashSet::new).remove(&cmdbuf);
        UNBLOCKED.notify_all();
    }

    /// The values `cmdbuf`'s calls saw, call by call.
    fn calls_of(cmdbuf: u64) -> Vec<Vec<u64>> {
        CALLS.lock().unwrap().iter().filter(|(cb, _)| *cb == cmdbuf).map(|(_, values)| values.clone()).collect()
    }

    struct Target {
        cmdbuf: u64,
        state: Arc<BatchState>,
    }

    impl Target {
        fn new(cmdbuf: u64) -> Self {
            Self { cmdbuf, state: Arc::default() }
        }
    }

    impl BatchTarget for Target {
        fn raw_handle(&self) -> u64 {
            self.cmdbuf
        }

        fn batch_state(&self) -> &Arc<BatchState> {
            &self.state
        }

        fn queue_encoder(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>) {
            ([0; crate::intra_fence::SLOTS], None)
        }
    }

    fn job(target: &Target, values: impl IntoIterator<Item = u64>) -> Job {
        let ops = values.into_iter().map(|value| EncodeOp {
            kind: OpKind::SignalEvent as u16, info: 0xE0, cmd_head: value, ..Default::default()
        }).collect();
        Job { encode: fake, cmdbuf: target.cmdbuf, ops, arena: ByteArena::default(), state: Arc::clone(&target.state) }
    }

    fn eventually(what: &str, mut check: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !check() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn batches_replay_in_queue_order_and_their_outcome_reaches_the_owner() {
        let queue = EncodeQueue::spawn(4, None).unwrap();
        let target = Target::new(0xC1);
        let mut batch = OpQueue::with_thread(&target, Some(fake), Some(Arc::clone(&queue)));
        for value in 0..600 {
            batch.push_event(OpKind::SignalEvent, 0xE0, value);
        }
        // Two full batches went to the thread; the rest is still queued here
        // and the flush encodes it in place, after them.
        assert_eq!(target.state.pending.load(Ordering::Relaxed), 600 - 2 * MAX_BATCH_OPS as u32);
        assert_eq!(batch.flush(), 0);
        assert_eq!(target.state.pending.load(Ordering::Relaxed), 0);
        let calls = calls_of(0xC1);
        assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), [256, 256, 88]);
        assert_eq!(calls.concat(), (0..600).collect::<Vec<_>>(), "replayed in queue order");

        // The last op's status of a handed-off batch comes back.
        for value in 0..MAX_BATCH_OPS as u64 {
            batch.push_event(OpKind::SignalEvent, 0xE0, value);
        }
        assert_eq!(target.state.pending.load(Ordering::Relaxed), 0, "the full batch went to the thread");
        assert!(batch.finish_last());
        assert_eq!(batch.flush(), 0);
        drop(batch);
        let stats = queue.take_stats();
        assert_eq!(stats.batches, 3, "only full or drained batches are handed off");
        assert!(stats.depth_max >= 1);
        queue.close();
    }

    #[test]
    fn direct_entry_points_and_the_batch_drop_wait_for_the_encode_thread() {
        let queue = EncodeQueue::spawn(4, None).unwrap();
        let target = Target::new(0xC2);
        block(0xC2);
        let mut batch = OpQueue::with_thread(&target, Some(fake), Some(Arc::clone(&queue)));
        batch.push_event(OpKind::SignalEvent, 0xE0, 1);
        batch.encode_queued();
        assert_eq!(target.state.pending.load(Ordering::Relaxed), 0, "handed off");
        let ticket = target.state.ticket.load(Ordering::Acquire);
        assert!(!queue.encoded(ticket));
        let direct = std::thread::scope(|scope| {
            let direct = scope.spawn(|| {
                crate::pass::check_direct(&target.state, "test direct encode");
                queue.encoded(ticket)
            });
            std::thread::sleep(Duration::from_millis(30));
            assert!(!direct.is_finished(), "a direct encode waits for the batch");
            unblock(0xC2);
            direct.join().unwrap()
        });
        assert!(direct, "the batch was encoded before the direct encode went on");

        block(0xC2);
        batch.push_event(OpKind::SignalEvent, 0xE0, 2);
        batch.encode_queued();
        let ticket = target.state.ticket.load(Ordering::Acquire);
        let thread = Arc::clone(&queue);
        std::thread::scope(|scope| {
            let dropped = scope.spawn(move || {
                drop(batch);
                thread.encoded(ticket)
            });
            std::thread::sleep(Duration::from_millis(30));
            assert!(!dropped.is_finished(), "the drop waits for the batch it borrowed for");
            unblock(0xC2);
            assert!(dropped.join().unwrap());
        });
        assert_eq!(calls_of(0xC2), [vec![1], vec![2]]);
        assert!(queue.take_stats().waits >= 2);
        queue.close();
    }

    #[test]
    fn a_full_queue_blocks_the_submitter_until_the_thread_takes_a_batch() {
        let queue = EncodeQueue::spawn(1, None).unwrap();
        let target = Target::new(0xC3);
        block(0xC3);
        let first = queue.submit(job(&target, [1])).ok().unwrap();
        eventually("the thread takes the first batch", || queue.lock().busy);
        let second = queue.submit(job(&target, [2])).ok().unwrap();
        let third = std::thread::scope(|scope| {
            let third = scope.spawn(|| queue.submit(job(&target, [3])).ok().unwrap());
            std::thread::sleep(Duration::from_millis(30));
            assert!(!third.is_finished(), "a third batch waits for room");
            assert_eq!(queue.lock().jobs.len(), 1);
            unblock(0xC3);
            third.join().unwrap()
        });
        assert_eq!((first, second, third), (1, 2, 3));
        queue.wait(third);
        assert_eq!(calls_of(0xC3), [vec![1], vec![2], vec![3]]);
        let stats = queue.take_stats();
        assert_eq!((stats.batches, stats.full_waits), (3, 1));
        assert!(stats.depth_max >= 2);
        queue.close();
    }

    #[test]
    fn a_closed_queue_drains_what_it_holds_and_gives_new_batches_back() {
        let queue = EncodeQueue::spawn(8, None).unwrap();
        let target = Target::new(0xC4);
        block(0xC4);
        let tickets: Vec<u64> = (0..4).map(|i| queue.submit(job(&target, [i])).ok().unwrap()).collect();
        queue.close();
        let refused = queue.submit(job(&target, [9])).err().expect("closed");
        assert_eq!(refused.ops.len(), 1);
        unblock(0xC4);
        queue.wait(*tickets.last().unwrap());
        assert_eq!(calls_of(0xC4).concat(), [0, 1, 2, 3]);

        // A batch whose thread closed encodes in place, after the earlier ones.
        let mut batch = OpQueue::with_thread(&target, Some(fake), Some(Arc::clone(&queue)));
        batch.push_event(OpKind::SignalEvent, 0xE0, 5);
        assert_eq!(batch.flush(), 0);
        assert_eq!(calls_of(0xC4).concat(), [0, 1, 2, 3, 5]);
    }

    #[test]
    fn device_loss_settles_the_rest_without_encoding_and_ends_the_waits() {
        let queue = EncodeQueue::spawn(8, None).unwrap();
        let targets: HashMap<u64, Target> = [0xC5, 0xC6].into_iter().map(|cb| (cb, Target::new(cb))).collect();
        block(0xC5);
        let first = queue.submit(job(&targets[&0xC5], [1])).ok().unwrap();
        eventually("the thread takes the first batch", || queue.lock().busy);
        let rest: Vec<u64> = (2..6).map(|i| queue.submit(job(&targets[&0xC6], [i])).ok().unwrap()).collect();
        queue.abandon();
        unblock(0xC5);
        queue.wait(*rest.last().unwrap());
        assert!(queue.encoded(first));
        assert_eq!(calls_of(0xC5), [vec![1]], "the call in progress finishes");
        assert!(calls_of(0xC6).is_empty(), "nothing after the loss reaches Metal");
        let lost = &targets[&0xC6].state;
        assert!(lost.invalid.load(Ordering::Acquire), "its buffer is never committed");
        assert_eq!(lost.failures.load(Ordering::Acquire), 4);
        assert!(!targets[&0xC5].state.invalid.load(Ordering::Acquire));
        queue.close();
    }
}
