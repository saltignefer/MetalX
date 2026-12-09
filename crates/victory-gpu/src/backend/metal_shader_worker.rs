//! Low-priority CPU work before a pipeline is handed to the Metal workers.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use super::metal_compile_stats::{JobKind, STATS};

type Ticket = Arc<OnceLock<bool>>;

/// The most workers either pool takes, from the defaults or an override.
pub(crate) const MAX_WORKERS: usize = 16;

/// Cores left to the title, its submit thread and the host when the shader
/// pool is sized from the machine.
const CORES_LEFT: usize = 4;

/// The CPUs the defaults are sized from (8 when the host does not say).
pub(super) fn host_cpus() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get())
}

/// `VICTORY_SHADER_WORKERS` if it parses, else every core past
/// [`CORES_LEFT`], 4 to 12 (12 on a 16-core host).
pub(super) fn shader_worker_count(var: Option<&str>, cpus: usize) -> usize {
    match var.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.clamp(1, MAX_WORKERS),
        None => cpus.saturating_sub(CORES_LEFT).clamp(4, 12),
    }
}

/// `VICTORY_PSO_WORKERS` (or `VICTORY_METAL_PSO_WORKERS`) if it parses,
/// else half the cores, 4 to 8.
pub(super) fn pso_worker_count(var: Option<&str>, cpus: usize) -> usize {
    match var.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.clamp(1, MAX_WORKERS),
        None => (cpus / 2).clamp(4, 8),
    }
}

struct Job {
    completed: Ticket,
    needs: Vec<Ticket>,
    run: Box<dyn FnOnce() -> bool + Send>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Lane {
    Compute,
    Graphics,
    StartupGraphics,
}

/// A ticket by address. A waiting job holds its needs, so an address stays
/// unique while it is a key.
fn ticket_id(ticket: &Ticket) -> usize {
    Arc::as_ptr(ticket) as usize
}

#[derive(Default)]
struct State {
    closed: bool,
    seen: HashMap<[u8; 32], Ticket>,
    compute: VecDeque<Job>,
    /// Graphics jobs whose needs are all complete, by enqueue order: the
    /// first is the one a scan of every graphics job in order would find.
    graphics_ready: BTreeMap<u64, Job>,
    /// Graphics jobs with needs still open, and how many are open.
    graphics_waiting: HashMap<u64, (Job, usize)>,
    /// The waiting graphics jobs of each open ticket ([`ticket_id`]).
    waiters: HashMap<usize, Vec<u64>>,
    next_graphics: u64,
    startup_shaders: usize,
    /// Workers started; set before any of them takes a job.
    workers: usize,
    running_compute: usize,
    /// Whether graphics jobs come at all (not with `VICTORY_METAL=compute`):
    /// only then does compute leave a worker to them.
    graphics: bool,
}

impl State {
    fn graphics_len(&self) -> usize {
        self.graphics_ready.len() + self.graphics_waiting.len()
    }

    /// Compute jobs that may run at once: all workers but one when graphics
    /// jobs come, so a burst of slow compute conversions never holds back
    /// graphics startup; every worker when none come.
    fn compute_limit(&self) -> usize {
        if self.graphics && self.workers >= 2 { self.workers - 1 } else { self.workers.max(1) }
    }

    fn push_graphics(&mut self, job: Job) {
        let id = self.next_graphics;
        self.next_graphics += 1;
        let mut open = 0;
        for ticket in &job.needs {
            if ticket.get().is_none() {
                open += 1;
                self.waiters.entry(ticket_id(ticket)).or_default().push(id);
            }
        }
        if open == 0 {
            self.graphics_ready.insert(id, job);
        } else {
            self.graphics_waiting.insert(id, (job, open));
        }
    }

    /// Compute first while under [`Self::compute_limit`], else the oldest
    /// ready graphics job. `true` with a compute job.
    fn next_job(&mut self) -> Option<(Job, bool)> {
        if self.running_compute < self.compute_limit()
            && let Some(job) = self.compute.pop_front()
        {
            self.running_compute += 1;
            return Some((job, true));
        }
        self.graphics_ready.pop_first().map(|(_, job)| (job, false))
    }

    /// After `ticket` is set: its waiting jobs with no other open need are ready.
    fn complete(&mut self, ticket: &Ticket) {
        let Some(ids) = self.waiters.remove(&ticket_id(ticket)) else {
            return;
        };
        for id in ids {
            let Some((_, open)) = self.graphics_waiting.get_mut(&id) else {
                continue;
            };
            *open -= 1;
            if *open == 0 {
                let (job, _) = self.graphics_waiting.remove(&id).unwrap();
                self.graphics_ready.insert(id, job);
            }
        }
    }

    fn discard(&mut self) -> usize {
        let queued = self.compute.len() + self.graphics_len();
        self.compute.clear();
        self.graphics_ready.clear();
        self.graphics_waiting.clear();
        self.waiters.clear();
        queued
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
}

pub(super) struct ShaderWorkers {
    shared: Arc<Shared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    limit: usize,
}

impl ShaderWorkers {
    /// A pool for compute and graphics jobs.
    pub(super) fn new(limit: usize) -> Self {
        Self::for_lanes(limit, true)
    }

    /// A pool that gets graphics jobs only if `graphics`; without them every
    /// worker may take compute.
    pub(super) fn for_lanes(limit: usize, graphics: bool) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State { graphics, ..State::default() }),
                work: Condvar::new(),
            }),
            workers: Mutex::default(),
            limit,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.limit != 0
    }

    /// A shader conversion can feed several prewarms. A dependent CPU job
    /// runs after its shaders complete, without occupying a worker while waiting.
    pub(super) fn enqueue(
        &self,
        key: Option<[u8; 32]>,
        lane: Lane,
        needs: Vec<Ticket>,
        run: impl FnOnce() -> bool + Send + 'static,
    ) -> Option<Ticket> {
        if !self.enabled() {
            return None;
        }
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return None;
        }
        if let Some(ticket) = key.and_then(|key| state.seen.get(&key)) {
            return Some(ticket.clone());
        }
        if lane == Lane::StartupGraphics && state.startup_shaders >= 64 {
            return None;
        }
        if lane != Lane::Compute && state.graphics_len() >= 4096 {
            STATS.drop_full();
            return None;
        }

        let mut workers = self.workers.lock().unwrap();
        if workers.is_empty() {
            for index in 0..self.limit {
                let shared = self.shared.clone();
                match std::thread::Builder::new()
                    .name(format!("metal-shader-{index}"))
                    .spawn(move || { victory_metal::thread_qos::own_thread_start(); shared.worker() })
                {
                    Ok(worker) => workers.push(worker),
                    Err(error) => tracing::warn!(%error, "Metal shader worker could not start"),
                }
            }
            if workers.is_empty() {
                return None;
            }
            // (the workers wait for this lock before their first job)
            state.workers = workers.len();
        }

        let completed = Ticket::default();
        if let Some(key) = key {
            state.seen.insert(key, completed.clone());
        }
        let job = Job {
            completed: completed.clone(),
            needs,
            run: Box::new(run),
        };
        match lane {
            Lane::Compute => state.compute.push_back(job),
            Lane::Graphics => state.push_graphics(job),
            Lane::StartupGraphics => {
                state.startup_shaders += 1;
                state.push_graphics(job);
            }
        }
        STATS.enqueue(JobKind::Shader);
        self.shared.work.notify_one();
        Some(completed)
    }

    pub(super) fn close(&self) {
        let mut state = self.shared.state.lock().unwrap();
        state.closed = true;
        let queued = state.discard();
        STATS.discard_queued(JobKind::Shader, queued);
        self.shared.work.notify_all();
    }

    pub(super) fn join(&self) {
        for worker in self.take_workers() {
            let _ = worker.join();
        }
    }

    /// The worker threads, for a caller that joins them itself (or not).
    pub(super) fn take_workers(&self) -> Vec<JoinHandle<()>> {
        std::mem::take(&mut *self.workers.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Shared {
    fn worker(&self) {
        super::metal_pso_worker::lower_worker_priority();
        loop {
            let mut state = self.state.lock().unwrap();
            let ((job, compute), active) = loop {
                if state.closed {
                    return;
                }
                if let Some(next) = state.next_job() {
                    // Mark in_flight before removing from queued so pending
                    // never dips below the true outstanding count during handoff.
                    let active = STATS.begin_worker(JobKind::Shader);
                    STATS.dequeue(JobKind::Shader, 1);
                    break (next, active);
                }
                state = self.work.wait(state).unwrap();
            };
            drop(state);

            let ok = job.needs.iter().all(|ticket| ticket.get() == Some(&true))
                && catch_unwind(AssertUnwindSafe(job.run)).unwrap_or_else(|_| {
                    tracing::warn!("Metal shader prewarm job panicked");
                    false
                });
            // `active` retires the job on an unwind too: a panic never leaves
            // it counted busy, in flight or outstanding.
            active.finish(ok);
            let mut state = self.state.lock().unwrap();
            if compute {
                state.running_compute -= 1;
            }
            let _ = job.completed.set(ok);
            state.complete(&job.completed);
            self.work.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn deduplicates_shader_jobs_and_runs_dependencies_after_conversion() {
        let pool = ShaderWorkers::new(2);
        let (release, released) = channel();
        let shader = pool
            .enqueue(Some([0; 32]), Lane::Graphics, vec![], move || {
                released.recv_timeout(Duration::from_secs(5)).unwrap();
                true
            })
            .unwrap();
        let duplicate = pool
            .enqueue(Some([0; 32]), Lane::Graphics, vec![], || {
                panic!("duplicate")
            })
            .unwrap();
        assert!(Arc::ptr_eq(&shader, &duplicate));

        let (completed, order) = channel();
        let graphics = completed.clone();
        pool.enqueue(None, Lane::Graphics, vec![duplicate], move || {
            graphics.send("graphics").unwrap();
            true
        })
        .unwrap();
        pool.enqueue(Some([2; 32]), Lane::Compute, vec![], move || {
            completed.send("compute").unwrap();
            true
        })
        .unwrap();
        assert_eq!(
            order.recv_timeout(Duration::from_secs(5)).unwrap(),
            "compute"
        );
        assert!(order.try_recv().is_err());
        release.send(()).unwrap();
        assert_eq!(
            order.recv_timeout(Duration::from_secs(5)).unwrap(),
            "graphics"
        );
        pool.close();
        pool.join();
    }

    #[test]
    fn startup_budget_counts_unique_graphics_shaders_and_leaves_compute_available() {
        let pool = ShaderWorkers::new(1);
        for n in 0..64 {
            assert!(
                pool.enqueue(Some([n; 32]), Lane::StartupGraphics, vec![], || true)
                    .is_some()
            );
        }
        assert!(
            pool.enqueue(Some([0; 32]), Lane::StartupGraphics, vec![], || panic!(
                "duplicate"
            ))
            .is_some()
        );
        assert!(
            pool.enqueue(Some([64; 32]), Lane::StartupGraphics, vec![], || true)
                .is_none()
        );
        assert!(
            pool.enqueue(Some([64; 32]), Lane::Compute, vec![], || true)
                .is_some()
        );
        pool.close();
        pool.join();
    }

    #[test]
    fn worker_counts_follow_the_host_and_keep_overrides() {
        // 16-core M3 Max: 12 shader workers (4 cores left), 8 PSO workers.
        assert_eq!(shader_worker_count(None, 16), 12);
        assert_eq!(pso_worker_count(None, 16), 8);
        // Small hosts keep the old 4, large ones stop at 12 and 8.
        for cpus in [1, 2, 4, 8] {
            assert_eq!(shader_worker_count(None, cpus), 4, "{cpus} cpus");
            assert_eq!(pso_worker_count(None, cpus), 4, "{cpus} cpus");
        }
        assert_eq!(shader_worker_count(None, 10), 6);
        assert_eq!(pso_worker_count(None, 12), 6);
        assert_eq!(shader_worker_count(None, 64), 12);
        assert_eq!(pso_worker_count(None, 64), 8);
        // An override wins, clamped to 1..=MAX_WORKERS; junk falls back.
        assert_eq!(shader_worker_count(Some("2"), 16), 2);
        assert_eq!(shader_worker_count(Some(" 14 "), 16), 14);
        assert_eq!(shader_worker_count(Some("0"), 16), 1);
        assert_eq!(shader_worker_count(Some("99"), 16), MAX_WORKERS);
        assert_eq!(shader_worker_count(Some("many"), 16), 12);
        assert_eq!(pso_worker_count(Some("1"), 16), 1);
        assert_eq!(pso_worker_count(Some("16"), 4), 16);
        assert_eq!(pso_worker_count(Some("40"), 16), MAX_WORKERS);
        assert_eq!(pso_worker_count(Some(""), 16), 8);
        assert!(host_cpus() >= 1);
    }

    #[test]
    fn compute_saturation_leaves_a_worker_for_graphics() {
        let pool = ShaderWorkers::new(2);
        let (started, compute_started) = channel();
        let mut releases = Vec::new();
        for n in 0..3u8 {
            let (release, released) = channel::<()>();
            releases.push(release);
            let started = started.clone();
            pool.enqueue(Some([10 + n; 32]), Lane::Compute, vec![], move || {
                started.send(n).unwrap();
                released.recv_timeout(Duration::from_secs(5)).unwrap();
                true
            })
            .unwrap();
        }
        assert_eq!(compute_started.recv_timeout(Duration::from_secs(5)).unwrap(), 0);
        // One compute job runs; the second worker stays for graphics.
        let (graphics_done, graphics_ran) = channel();
        pool.enqueue(None, Lane::Graphics, vec![], move || {
            graphics_done.send(()).unwrap();
            true
        })
        .unwrap();
        graphics_ran.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(compute_started.try_recv().is_err(), "second compute job took the graphics worker");
        // Compute still drains, one at a time, in order.
        for (n, release) in releases.into_iter().enumerate() {
            if n > 0 {
                assert_eq!(compute_started.recv_timeout(Duration::from_secs(5)).unwrap(), n as u8);
            }
            release.send(()).unwrap();
        }
        pool.close();
        pool.join();
    }

    #[test]
    fn a_compute_only_pool_runs_compute_on_every_worker() {
        // `VICTORY_METAL=compute`: no graphics job ever comes, so no worker
        // waits for one.
        let pool = ShaderWorkers::for_lanes(2, false);
        let (started, compute_started) = channel();
        let mut releases = Vec::new();
        for n in 0..2u8 {
            let (release, released) = channel::<()>();
            releases.push(release);
            let started = started.clone();
            pool.enqueue(Some([40 + n; 32]), Lane::Compute, vec![], move || {
                started.send(n).unwrap();
                released.recv_timeout(Duration::from_secs(5)).unwrap();
                true
            })
            .unwrap();
        }
        // Both start before either is released: two run at once.
        let mut ran: Vec<_> =
            (0..2).map(|_| compute_started.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
        ran.sort_unstable();
        assert_eq!(ran, [0, 1]);
        for release in releases {
            release.send(()).unwrap();
        }
        pool.close();
        pool.join();
    }

    #[test]
    fn one_worker_still_runs_compute_before_graphics() {
        let pool = ShaderWorkers::new(1);
        let (release, released) = channel::<()>();
        pool.enqueue(None, Lane::Graphics, vec![], move || {
            released.recv_timeout(Duration::from_secs(5)).unwrap();
            true
        })
        .unwrap();
        let (completed, order) = channel();
        let graphics = completed.clone();
        pool.enqueue(None, Lane::Graphics, vec![], move || graphics.send("graphics").is_ok()).unwrap();
        pool.enqueue(None, Lane::Compute, vec![], move || completed.send("compute").is_ok()).unwrap();
        release.send(()).unwrap();
        assert_eq!(order.recv_timeout(Duration::from_secs(5)).unwrap(), "compute");
        assert_eq!(order.recv_timeout(Duration::from_secs(5)).unwrap(), "graphics");
        pool.close();
        pool.join();
    }

    #[test]
    fn ready_graphics_jobs_run_in_enqueue_order() {
        let pool = ShaderWorkers::new(1);
        let (release, released) = channel::<()>();
        let blocker = pool
            .enqueue(Some([20; 32]), Lane::Graphics, vec![], move || {
                released.recv_timeout(Duration::from_secs(5)).unwrap();
                true
            })
            .unwrap();
        let (completed, order) = channel();
        // Enqueued first, ready last: still runs first, as a scan in
        // enqueue order would have picked it.
        let waiting = completed.clone();
        pool.enqueue(None, Lane::Graphics, vec![blocker.clone(), blocker.clone()], move || {
            waiting.send("waiting").is_ok()
        })
        .unwrap();
        let ready = completed.clone();
        pool.enqueue(None, Lane::Graphics, vec![], move || ready.send("ready").is_ok()).unwrap();
        let done = Ticket::default();
        let _ = done.set(true);
        pool.enqueue(None, Lane::Graphics, vec![done], move || completed.send("done-need").is_ok()).unwrap();
        // A duplicate key returns the first ticket without queueing again.
        let duplicate = pool
            .enqueue(Some([20; 32]), Lane::StartupGraphics, vec![], || panic!("duplicate"))
            .unwrap();
        assert!(Arc::ptr_eq(&blocker, &duplicate));
        release.send(()).unwrap();
        let ran: Vec<_> = (0..3).map(|_| order.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
        assert_eq!(ran, ["waiting", "ready", "done-need"]);
        assert_eq!(blocker.get(), Some(&true));
        pool.close();
        pool.join();
    }

    #[test]
    fn a_failed_need_completes_its_dependents_without_running_them() {
        let pool = ShaderWorkers::new(2);
        let failed = pool.enqueue(Some([30; 32]), Lane::Graphics, vec![], || false).unwrap();
        let dependent = pool
            .enqueue(None, Lane::Graphics, vec![failed.clone()], || panic!("ran after a failed need"))
            .unwrap();
        for _ in 0..500 {
            if dependent.get().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(failed.get(), Some(&false));
        assert_eq!(dependent.get(), Some(&false));
        pool.close();
        pool.join();
    }

    #[test]
    fn graphics_capacity_counts_waiting_jobs_and_close_drops_them() {
        let never = Ticket::default();
        // A ticket no worker sets: every job waits.
        let mut state = State { workers: 1, graphics: true, ..State::default() };
        for _ in 0..3 {
            state.push_graphics(Job { completed: Ticket::default(), needs: vec![never.clone()], run: Box::new(|| true) });
        }
        assert_eq!((state.graphics_waiting.len(), state.graphics_ready.len(), state.graphics_len()), (3, 0, 3));
        assert!(state.next_job().is_none());
        let _ = never.set(true);
        state.complete(&never);
        assert_eq!((state.graphics_waiting.len(), state.graphics_ready.len()), (0, 3));
        assert!(state.waiters.is_empty());
        let firsts: Vec<_> = state.graphics_ready.keys().copied().collect();
        assert_eq!(firsts, [0, 1, 2]);
        let blocked = Ticket::default();
        state.push_graphics(Job { completed: Ticket::default(), needs: vec![blocked], run: Box::new(|| true) });
        assert_eq!(state.discard(), 4);
        assert!(state.waiters.is_empty() && state.graphics_len() == 0);
    }

    #[test]
    fn a_shader_job_that_panics_leaves_no_worker_busy() {
        use super::super::metal_compile_stats::CompileStats;
        let stats = CompileStats::new();
        // The worker loop's handoff: enqueued, then started and dequeued.
        let start = || {
            stats.enqueue(JobKind::Shader);
            let active = stats.begin_worker(JobKind::Shader);
            stats.dequeue(JobKind::Shader, 1);
            active
        };
        let active = start();
        assert_eq!(stats.retire_counts(JobKind::Shader), (1, 1, 1, 0));
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _active = active;
            panic!("shader job");
        }));
        assert!(unwound.is_err());
        // The unwound job retires whole, as a failure.
        assert_eq!(stats.retire_counts(JobKind::Shader), (0, 0, 0, 1));
        // A finished job retires once: no second decrement.
        let (first, second) = (start(), start());
        first.finish(true);
        assert_eq!(stats.retire_counts(JobKind::Shader), (1, 1, 1, 1));
        second.finish(false);
        assert_eq!(stats.retire_counts(JobKind::Shader), (0, 0, 0, 2));
    }
}
