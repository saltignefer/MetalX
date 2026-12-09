//! Compilation counters shared by the shader and PSO workers.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub(super) static STATS: CompileStats = CompileStats::new();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CompileProgressSnapshot {
    pub(crate) queued: u64,
    /// Queued plus in-flight jobs, read with every other job count below.
    pub(crate) outstanding: u64,
    pub(crate) in_flight: u64,
    pub(crate) completed: u64,
    pub(crate) cache_hits: u64,
    pub(crate) failed: u64,
    pub(crate) queue_full_drops: u64,
    pub(crate) dxil_us: u64,
    pub(crate) msc_us: u64,
    pub(crate) pso_us: u64,
    pub(crate) archive_lookup_us: u64,
    /// `dxil_us` split: translations made, and ones read from the disk cache.
    pub(crate) dxil_cold_us: u64,
    pub(crate) dxil_hit_us: u64,
    pub(crate) active_shader_workers: u64,
    pub(crate) active_pso_workers: u64,
    /// Queued compute PSOs and successfully resolved compute PSOs.
    pub(crate) compute_queued: u64,
    pub(crate) compute_done: u64,
    pub(crate) last_activity_ms: u64,
    pub(crate) dxil_cache_hits: u64,
    pub(crate) dxil_cache_misses: u64,
}

impl fmt::Display for CompileProgressSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "queued={} in_flight={} completed={} cache_hits={} failed={} queue_full_drops={} \
             dxil_us={} msc_us={} pso_us={} archive_lookup_us={} dxil_cold_us={} dxil_hit_us={} \
             active_shader_workers={} active_pso_workers={} compute_queued={} compute_done={} last_activity_ms={} \
             dxil_cache_hits={} dxil_cache_misses={}",
            self.queued,
            self.in_flight,
            self.completed,
            self.cache_hits,
            self.failed,
            self.queue_full_drops,
            self.dxil_us,
            self.msc_us,
            self.pso_us,
            self.archive_lookup_us,
            self.dxil_cold_us,
            self.dxil_hit_us,
            self.active_shader_workers,
            self.active_pso_workers,
            self.compute_queued,
            self.compute_done,
            self.last_activity_ms,
            self.dxil_cache_hits,
            self.dxil_cache_misses,
        )
    }
}

/// A job running on a worker ([`CompileStats::begin_worker`]): retired once,
/// on drop, whether it ends in [`Self::finish`] or unwinds. An unwind counts
/// as a failure, so `in_flight` and `outstanding` drain with the worker.
#[must_use]
pub(super) struct ActiveWorker<'a> {
    stats: &'a CompileStats,
    kind: JobKind,
    success: bool,
}

impl ActiveWorker<'_> {
    /// The job ended: its result is counted, then the worker is idle.
    pub(super) fn finish(mut self, success: bool) {
        self.success = success;
    }
}

impl Drop for ActiveWorker<'_> {
    fn drop(&mut self) {
        self.stats.retire(self.kind, self.success, true);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum JobKind {
    Shader,
    GraphicsPso,
    ComputePso,
}

/// Job counts that change together: one lock covers every change and every
/// read, so a reader never sees a job half retired (gone from `outstanding`
/// but not yet in `failed`, or a worker idle before its job is counted).
#[derive(Clone, Copy, Default)]
struct JobProgress {
    queued: u64,
    in_flight: u64,
    /// Every queued + in-flight job: added on `enqueue` (or `begin_inline`
    /// without a worker), removed only on `finish` or `discard_queued`, so
    /// worker handoffs and child enqueues never dip it.
    outstanding: u64,
    completed: u64,
    failed: u64,
    active_shader_workers: u64,
    active_pso_workers: u64,
    compute_queued: u64,
    compute_done: u64,
}

impl JobProgress {
    const ZERO: Self = Self {
        queued: 0,
        in_flight: 0,
        outstanding: 0,
        completed: 0,
        failed: 0,
        active_shader_workers: 0,
        active_pso_workers: 0,
        compute_queued: 0,
        compute_done: 0,
    };

    fn active_workers(&mut self, kind: JobKind) -> &mut u64 {
        match kind {
            JobKind::Shader => &mut self.active_shader_workers,
            JobKind::GraphicsPso | JobKind::ComputePso => &mut self.active_pso_workers,
        }
    }
}

pub(super) struct CompileStats {
    start: OnceLock<Instant>,
    last_summary_ms: AtomicU64,
    jobs: Mutex<JobProgress>,
    cache_hits: AtomicU64,
    queue_full_drops: AtomicU64,
    dxil_us: AtomicU64,
    dxil_cold_us: AtomicU64,
    dxil_hit_us: AtomicU64,
    #[cfg(windows)]
    image_bindings_us: AtomicU64,
    pub(super) msc_us: AtomicU64,
    pub(super) pso_us: AtomicU64,
    pub(super) archive_lookup_us: AtomicU64,
    lookahead_submitted: AtomicU64,
    lookahead_observed: AtomicU64,
    last_activity_ms: AtomicU64,
}

impl CompileStats {
    pub(super) const fn new() -> Self {
        Self {
            start: OnceLock::new(),
            last_summary_ms: AtomicU64::new(0),
            jobs: Mutex::new(JobProgress::ZERO),
            cache_hits: AtomicU64::new(0),
            queue_full_drops: AtomicU64::new(0),
            dxil_us: AtomicU64::new(0),
            dxil_cold_us: AtomicU64::new(0),
            dxil_hit_us: AtomicU64::new(0),
            #[cfg(windows)]
            image_bindings_us: AtomicU64::new(0),
            msc_us: AtomicU64::new(0),
            pso_us: AtomicU64::new(0),
            archive_lookup_us: AtomicU64::new(0),
            lookahead_submitted: AtomicU64::new(0),
            lookahead_observed: AtomicU64::new(0),
            last_activity_ms: AtomicU64::new(0),
        }
    }

    pub(super) fn start(&self) {
        self.start.get_or_init(Instant::now);
    }

    #[cfg(windows)]
    pub(super) fn now_ms(&self) -> u64 {
        self.start.get().map_or(0, |start| start.elapsed().as_millis() as u64)
    }

    fn activity(&self) {
        if let Some(start) = self.start.get() {
            self.last_activity_ms
                .fetch_max(start.elapsed().as_millis() as u64, Relaxed);
        }
    }

    /// Job counts never panic on a poisoned lock: a worker that unwound
    /// mid-update still left whole numbers behind.
    fn jobs(&self) -> MutexGuard<'_, JobProgress> {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn enqueue(&self, kind: JobKind) {
        {
            let mut jobs = self.jobs();
            jobs.outstanding += 1;
            jobs.queued += 1;
            if kind == JobKind::ComputePso {
                jobs.compute_queued += 1;
            }
        }
        self.activity();
    }

    pub(super) fn dequeue(&self, kind: JobKind, count: usize) {
        let mut jobs = self.jobs();
        jobs.queued = jobs.queued.saturating_sub(count as u64);
        if kind == JobKind::ComputePso {
            jobs.compute_queued = jobs.compute_queued.saturating_sub(count as u64);
        }
    }

    /// Removes `count` unstarted queued jobs (on shutdown/close) from both
    /// `queued` and `outstanding`, in one step.
    pub(super) fn discard_queued(&self, kind: JobKind, count: usize) {
        let mut jobs = self.jobs();
        let count = count as u64;
        jobs.queued = jobs.queued.saturating_sub(count);
        if kind == JobKind::ComputePso {
            jobs.compute_queued = jobs.compute_queued.saturating_sub(count);
        }
        jobs.outstanding = jobs.outstanding.saturating_sub(count);
    }

    #[cfg(test)]
    pub(super) fn outstanding(&self) -> u64 {
        self.jobs().outstanding
    }

    /// A job run inline, with no worker: counted in `outstanding` here, as
    /// it was never enqueued.
    pub(super) fn begin_inline(&self) {
        {
            let mut jobs = self.jobs();
            jobs.outstanding += 1;
            jobs.in_flight += 1;
        }
        self.activity();
    }

    /// A dequeued job starting on a worker: busy in the active-worker gauge
    /// until the returned guard drops, also when the job unwinds, so a
    /// panic never leaves a worker counted busy (which holds the splash
    /// gate for good).
    pub(super) fn begin_worker(&self, kind: JobKind) -> ActiveWorker<'_> {
        {
            let mut jobs = self.jobs();
            jobs.in_flight += 1;
            *jobs.active_workers(kind) += 1;
        }
        self.activity();
        ActiveWorker { stats: self, kind, success: false }
    }

    /// `(active workers, in_flight, outstanding, failed)` for `kind`, from
    /// one read.
    #[cfg(test)]
    pub(super) fn retire_counts(&self, kind: JobKind) -> (u64, u64, u64, u64) {
        let mut jobs = *self.jobs();
        (*jobs.active_workers(kind), jobs.in_flight, jobs.outstanding, jobs.failed)
    }

    /// An inline job ended ([`Self::begin_inline`]).
    pub(super) fn finish(&self, kind: JobKind, success: bool) {
        self.retire(kind, success, false);
    }

    /// Retires a job and, for a worker's job, frees the worker, all under
    /// one lock: no reader sees the job gone without its result counted.
    fn retire(&self, kind: JobKind, success: bool, worker: bool) {
        {
            let mut jobs = self.jobs();
            jobs.in_flight = jobs.in_flight.saturating_sub(1);
            jobs.outstanding = jobs.outstanding.saturating_sub(1);
            if success {
                jobs.completed += 1;
                if kind == JobKind::ComputePso {
                    jobs.compute_done += 1;
                }
            } else {
                jobs.failed += 1;
            }
            if worker {
                let active = jobs.active_workers(kind);
                *active = active.saturating_sub(1);
            }
        }
        self.activity();
        self.maybe_log();
    }

    pub(super) fn drop_full(&self) {
        self.queue_full_drops.fetch_add(1, Relaxed);
        self.activity();
    }

    pub(super) fn cache_hit(&self) {
        self.cache_hits.fetch_add(1, Relaxed);
        self.activity();
    }

    pub(super) fn lookahead_submitted(&self) {
        self.lookahead_submitted.fetch_add(1, Relaxed);
        self.activity();
    }

    pub(super) fn lookahead_observed(&self) {
        self.lookahead_observed.fetch_add(1, Relaxed);
    }

    pub(super) fn lookahead_counts(&self) -> (u64, u64) {
        (
            self.lookahead_submitted.load(Relaxed),
            self.lookahead_observed.load(Relaxed),
        )
    }

    pub(crate) fn time(counter: &AtomicU64, elapsed: Duration) {
        counter.fetch_add(elapsed.as_micros() as u64, Relaxed);
    }

    /// A translation's time, in `dxil_us` and in its cold or cache-hit part.
    fn dxil(&self, elapsed: Duration, hit: bool) {
        Self::time(&self.dxil_us, elapsed);
        Self::time(if hit { &self.dxil_hit_us } else { &self.dxil_cold_us }, elapsed);
    }

    fn maybe_log(&self) {
        let previous = self.last_summary_ms.load(Relaxed);
        let now = self.last_activity_ms.load(Relaxed);
        if now.saturating_sub(previous) >= 30_000
            && self
                .last_summary_ms
                .compare_exchange(previous, now, Relaxed, Relaxed)
                .is_ok()
        {
            tracing::info!("Metal compile stats {}", self.snapshot());
            let (lookahead_submitted, lookahead_observed) = self.lookahead_counts();
            if lookahead_submitted > 0 {
                tracing::info!(
                    lookahead_submitted,
                    lookahead_observed,
                    built_unobserved = lookahead_submitted.saturating_sub(lookahead_observed),
                    "Metal PSO lookahead stats"
                );
            }
            #[cfg(windows)]
            log_rectangle_cache();
        }
    }

    #[cfg(windows)]
    pub(super) fn log_shutdown(&self) {
        tracing::info!("Metal compile stats {} (shutdown)", self.snapshot());
        let (lookahead_submitted, lookahead_observed) = self.lookahead_counts();
        if lookahead_submitted > 0 || super::metal_pso_worker::lookahead_enabled() {
            tracing::info!(
                lookahead_submitted,
                lookahead_observed,
                built_unobserved = lookahead_submitted.saturating_sub(lookahead_observed),
                "Metal PSO lookahead stats (shutdown)"
            );
        }
        log_rectangle_cache();
    }

    fn snapshot(&self) -> CompileProgressSnapshot {
        #[cfg(windows)]
        let (dxil_cache_hits, dxil_cache_misses) = crate::shader_cache::counts();
        #[cfg(not(windows))]
        let (dxil_cache_hits, dxil_cache_misses) = (0, 0);
        let jobs = *self.jobs();
        CompileProgressSnapshot {
            queued: jobs.queued,
            outstanding: jobs.outstanding,
            in_flight: jobs.in_flight,
            completed: jobs.completed,
            cache_hits: self.cache_hits.load(Relaxed),
            failed: jobs.failed,
            queue_full_drops: self.queue_full_drops.load(Relaxed),
            dxil_us: self.dxil_us.load(Relaxed),
            msc_us: self.msc_us.load(Relaxed),
            pso_us: self.pso_us.load(Relaxed),
            archive_lookup_us: self.archive_lookup_us.load(Relaxed),
            dxil_cold_us: self.dxil_cold_us.load(Relaxed),
            dxil_hit_us: self.dxil_hit_us.load(Relaxed),
            active_shader_workers: jobs.active_shader_workers,
            active_pso_workers: jobs.active_pso_workers,
            compute_queued: jobs.compute_queued,
            compute_done: jobs.compute_done,
            last_activity_ms: self.last_activity_ms.load(Relaxed),
            dxil_cache_hits,
            dxil_cache_misses,
        }
    }
}

#[cfg(windows)]
fn log_rectangle_cache() {
    use crate::rectangle_cache::{MESH, OBJECT, PIXEL};

    let (object_hits, object_misses) = OBJECT.counts();
    let (mesh_hits, mesh_misses) = MESH.counts();
    let (pixel_hits, pixel_misses) = PIXEL.counts();
    let (paired_hits, paired_misses) = crate::paired_shader_cache::STATS.counts();
    let (dxil_cache_hits, dxil_cache_misses) = crate::shader_cache::counts();
    tracing::info!(
        dxil_cache_hits, dxil_cache_misses, image_bindings_us = STATS.image_bindings_us.load(Relaxed),
        object_hits,
        object_misses,
        mesh_hits,
        mesh_misses,
        pixel_hits,
        pixel_misses,
        paired_hits,
        paired_misses,
        // [compacted, kept, fell_back] (VICTORY_METAL_MESH_COMPACT_ALWAYS)
        mesh_compact = ?crate::pipeline::mesh_compact::COUNTS.get(),
        msc_compile_geometry_calls = victory_metal::msc::geometry_compile_calls(),
        "Metal rectangle cache stats",
    );
}

#[cfg(windows)]
pub(crate) fn record_dxil_time(elapsed: Duration, hit: bool) {
    STATS.dxil(elapsed, hit);
    STATS.activity();
    STATS.maybe_log();
}

#[cfg(windows)]
pub(crate) fn record_image_bindings_time(elapsed: Duration) {
    CompileStats::time(&STATS.image_bindings_us, elapsed);
}

/// The job counts come from one locked read, held only for a copy; the
/// timing and cache counters are sampled apart.
#[allow(dead_code)]
pub(crate) fn compile_progress() -> CompileProgressSnapshot {
    STATS.snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_appends_dxil_disk_cache_counts() {
        let snapshot = CompileProgressSnapshot {
            cache_hits: 7,
            last_activity_ms: 41,
            dxil_cache_hits: 3,
            dxil_cache_misses: 5,
            ..Default::default()
        };
        let log = snapshot.to_string();
        assert!(log.contains("completed=0 cache_hits=7 failed=0"));
        assert!(log.ends_with("last_activity_ms=41 dxil_cache_hits=3 dxil_cache_misses=5"));
        #[cfg(not(windows))]
        assert!(
            CompileStats::new()
                .snapshot()
                .to_string()
                .ends_with("dxil_cache_hits=0 dxil_cache_misses=0")
        );
    }

    #[test]
    fn progress_counts_work_across_both_stages_and_drains_gauges() {
        let stats = CompileStats::new();
        stats.start();
        let initial = stats.snapshot();
        stats.enqueue(JobKind::Shader);
        stats.enqueue(JobKind::ComputePso);
        stats.enqueue(JobKind::GraphicsPso);
        stats.drop_full();
        stats.dequeue(JobKind::Shader, 1);
        let shader = stats.begin_worker(JobKind::Shader);
        stats.dequeue(JobKind::ComputePso, 1);
        let compute = stats.begin_worker(JobKind::ComputePso);
        let active = stats.snapshot();
        assert_eq!(
            (active.queued, active.in_flight, active.compute_queued),
            (1, 2, 0)
        );
        assert_eq!(
            (active.active_shader_workers, active.active_pso_workers),
            (1, 1)
        );
        compute.finish(true);
        shader.finish(false);
        stats.dequeue(JobKind::GraphicsPso, 1);
        stats.cache_hit();
        stats.dxil(Duration::from_micros(11), false);
        stats.dxil(Duration::from_micros(7), true);
        let done = stats.snapshot();
        assert_eq!(
            (
                done.queued,
                done.in_flight,
                done.active_shader_workers,
                done.active_pso_workers
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(
            (
                done.completed,
                done.compute_done,
                done.failed,
                done.queue_full_drops,
                done.cache_hits
            ),
            (1, 1, 1, 1, 1)
        );
        assert!(
            done.last_activity_ms >= active.last_activity_ms
                && active.last_activity_ms >= initial.last_activity_ms
        );
        assert!(
            done.to_string()
                .contains("dxil_us=18 msc_us=0 pso_us=0 archive_lookup_us=0 dxil_cold_us=11 dxil_hit_us=7")
        );
    }

    #[test]
    fn outstanding_stays_coherent_across_worker_handoff_and_child_enqueue() {
        let stats = CompileStats::new();
        // 1 paused graphics PSO + 1 runnable shader.
        stats.enqueue(JobKind::GraphicsPso);
        stats.enqueue(JobKind::Shader);
        assert_eq!(stats.outstanding(), 2);
        // Worker handoff (begin + dequeue) never dips below 2.
        let shader = stats.begin_worker(JobKind::Shader);
        assert_eq!(stats.outstanding(), 2);
        stats.dequeue(JobKind::Shader, 1);
        assert_eq!(stats.outstanding(), 2);
        // Shader enqueues compute PSO before finishing: outstanding is 3 -> 2,
        // never dipping to 1 (the paused graphics PSO count).
        stats.enqueue(JobKind::ComputePso);
        assert_eq!(stats.outstanding(), 3);
        shader.finish(true);
        assert_eq!(stats.outstanding(), 2);
        // Inline (non-worker) compile also increments and decrements cleanly.
        stats.begin_inline();
        assert_eq!(stats.outstanding(), 3);
        stats.finish(JobKind::ComputePso, true);
        assert_eq!(stats.outstanding(), 2);
        // Shutdown discard removes queued jobs from outstanding too.
        stats.discard_queued(JobKind::ComputePso, 1);
        stats.discard_queued(JobKind::GraphicsPso, 1);
        assert_eq!(stats.outstanding(), 0);
    }

    #[test]
    fn concurrent_jobs_never_show_a_half_retired_job() {
        use std::sync::atomic::AtomicBool;
        const WORKERS: u64 = 4;
        const JOBS: u64 = 5_000;
        let stats = CompileStats::new();
        let running = AtomicBool::new(true);
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let (mut reads, mut last_done, mut last_seen) = (0u64, 0, 0);
                while running.load(Relaxed) || reads == 0 {
                    let s = stats.snapshot();
                    let (done, active) = (s.completed + s.failed, s.active_shader_workers + s.active_pso_workers);
                    assert!(active <= s.in_flight && s.in_flight <= s.outstanding, "{s}");
                    assert!(s.queued <= s.outstanding && s.compute_done <= s.completed, "{s}");
                    // A retired job leaves `outstanding` and enters `done`
                    // together: neither count ever drops a job between them.
                    assert!(done >= last_done && done + s.outstanding >= last_seen, "{s}");
                    (last_done, last_seen, reads) = (done, done + s.outstanding, reads + 1);
                }
                reads
            });
            let workers: Vec<_> = (0..WORKERS)
                .map(|worker| {
                    let stats = &stats;
                    scope.spawn(move || {
                        for job in 0..JOBS {
                            let kind = [JobKind::Shader, JobKind::GraphicsPso, JobKind::ComputePso][(job % 3) as usize];
                            if (job + worker) % 7 == 0 {
                                stats.begin_inline();
                                stats.finish(kind, job % 2 == 0);
                                continue;
                            }
                            stats.enqueue(kind);
                            let active = stats.begin_worker(kind);
                            stats.dequeue(kind, 1);
                            match job % 4 {
                                0 => drop(active),
                                1 => active.finish(false),
                                _ => active.finish(true),
                            }
                        }
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap();
            }
            running.store(false, Relaxed);
            assert!(reader.join().unwrap() > 0);
        });
        let s = stats.snapshot();
        assert_eq!((s.queued, s.in_flight, s.outstanding, s.compute_queued), (0, 0, 0, 0));
        assert_eq!((s.active_shader_workers, s.active_pso_workers), (0, 0));
        assert_eq!(s.completed + s.failed, WORKERS * JOBS);
    }

    #[test]
    fn lookahead_counters_track_submitted_observed_and_unobserved() {
        let stats = CompileStats::new();
        assert_eq!(stats.lookahead_counts(), (0, 0));
        stats.lookahead_submitted();
        stats.lookahead_submitted();
        stats.lookahead_submitted();
        stats.lookahead_observed();
        let (submitted, observed) = stats.lookahead_counts();
        assert_eq!((submitted, observed), (3, 1));
        assert_eq!(submitted.saturating_sub(observed), 2);
    }
}
