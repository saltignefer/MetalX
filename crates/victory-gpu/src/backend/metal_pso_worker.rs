//! Compile title pipelines on a worker pool, with frame-budgeted waits for draws.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::hash::Hash;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::metal_compile_stats::{ActiveWorker, CompileProgressSnapshot, JobKind, STATS, compile_progress};
use super::metal_submit_plan::{PlanHash, op_plan_fast};
use super::metal_shader_worker::ShaderWorkers;

const MAX_QUEUED: usize = 1024;
const MAX_LOOKAHEAD: usize = 512;
const MAX_COMPUTE_PREWARM: usize = 4096;
const MAX_GRAPHICS_PREWARM: usize = 4096;

/// Parses `VICTORY_METAL_PSO_THROTTLE` (default OFF).
pub(crate) fn parse_throttle(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return false;
    };
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

/// Cached `VICTORY_METAL_PSO_THROTTLE` switch (default OFF).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn throttle_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_throttle(std::env::var("VICTORY_METAL_PSO_THROTTLE").ok().as_deref());
        if on {
            tracing::info!("VICTORY_METAL_PSO_THROTTLE=1: post-splash PSO prewarm throttling and utility QoS enabled");
        }
        on
    })
}

/// Parses `VICTORY_METAL_PSO_LOOKAHEAD` (default OFF).
pub(crate) fn parse_lookahead(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return false;
    };
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

/// Cached `VICTORY_METAL_PSO_LOOKAHEAD` switch (default OFF).
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn lookahead_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_lookahead(std::env::var("VICTORY_METAL_PSO_LOOKAHEAD").ok().as_deref());
        if on {
            tracing::info!("VICTORY_METAL_PSO_LOOKAHEAD=1: bind-time zero-wait graphics PSO lookahead enabled");
        }
        on
    })
}
pub(super) const ARCHIVE_SHARDS: usize = 8;
/// The scheduler slot of a graphics archive shard. A job's slot is only a
/// dispatch preference: a worker takes jobs of shards no worker is in the
/// archive phase of ([`archive_phase`]). Nothing is held while a job
/// translates or converts its shaders.
pub(super) fn graphics_archive_slot(shard: usize, mesh: bool) -> Option<usize> {
    // Mesh workers prepare libraries concurrently. Only the native archive
    // lookup and collection hold the mutex of the selected mesh shard.
    (!mesh).then_some(ARCHIVE_SHARDS + shard)
}

/// What a PSO worker is doing, for the compiler timeout.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// A job that does not report its phases: all of it counts as the
    /// Metal compiler's.
    Compile,
    /// Translating title shaders to DXIL (our own CPU work).
    Translate,
    /// Converting DXIL with the Metal shader converter (in process).
    Msc,
    /// Waiting for another worker's archive phase of the same shard.
    ShardWait,
    /// Creating the pipeline in Metal (archive lookup, compile, collection).
    Pso,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Compile => "compile",
            Self::Translate => "translate",
            Self::Msc => "msc",
            Self::ShardWait => "shard_wait",
            Self::Pso => "pso",
        }
    }

    /// Whether a timeout in this phase means the Metal compiler service
    /// has not replied. Our own translation or a wait for another worker's
    /// shard does not block the frame's graphics pipelines.
    fn is_service(self) -> bool {
        matches!(self, Self::Compile | Self::Pso)
    }
}

/// Effective QoS state of one PSO worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum WorkerQos {
    /// Initial thread QoS (never lowered to `QOS_CLASS_UTILITY`).
    Default = 0,
    /// Lowered to `QOS_CLASS_UTILITY` (`0x11`) for post-splash background prewarm.
    Utility = 1,
    /// Boosted to `QOS_CLASS_USER_INITIATED` (`0x19`) when a live waiter promotes
    /// an in-flight prewarm job on a utility worker.
    UserInitiated = 2,
}

impl WorkerQos {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Utility,
            2 => Self::UserInitiated,
            _ => Self::Default,
        }
    }
}

/// The job a PSO worker runs, as the compiler timeout reports it.
struct Note {
    label: String,
    phase: Phase,
    started: Option<Instant>,
    /// When the job entered `phase`.
    phase_started: Option<Instant>,
    /// Live-promotion flag for the job running on this worker.
    promoted: Option<Arc<AtomicBool>>,
}

impl Note {
    const IDLE: Self = Self {
        label: String::new(),
        phase: Phase::Compile,
        started: None,
        phase_started: None,
        promoted: None,
    };
}

thread_local! {
    static CURRENT: std::cell::RefCell<Option<(Arc<Shared>, usize)>> = const { std::cell::RefCell::new(None) };
}

fn on_current_worker<R>(f: impl FnOnce(&Arc<Shared>, usize) -> R) -> Option<R> {
    CURRENT.with(|current| current.borrow().as_ref().map(|(shared, index)| f(shared, *index)))
}

/// Report the phase of the job this PSO worker runs. Entering
/// [`Phase::Pso`] restarts the worker's compiler timeout, so time spent
/// translating never counts against the Metal compiler. No-op off a worker.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn set_phase(phase: Phase) {
    on_current_worker(|shared, index| shared.set_phase(index, phase));
}

/// Add to the label the compiler timeout reports for this worker's job
/// (shader hashes). No-op off a worker.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn describe_job(describe: impl FnOnce() -> String) {
    on_current_worker(|shared, index| {
        let mut note = shared.notes[index].lock().unwrap_or_else(|e| e.into_inner());
        let more = describe();
        if note.label.is_empty() {
            note.label = more;
        } else {
            note.label = format!("{} {more}", note.label);
        }
    });
}

/// The archive phase of scheduler slot `slot` on this worker: while it is
/// alive the scheduler dispatches no other job of the slot. The caller
/// takes the archive shard's own mutex after this and reports
/// [`Phase::Pso`] once it holds it. Off a worker, or nested in another
/// archive phase on the same worker, it marks nothing.
#[cfg_attr(not(windows), allow(dead_code))]
#[must_use]
pub(super) struct ArchivePhase(Option<(Arc<Shared>, usize)>);

thread_local! {
    static ARCHIVE_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn archive_phase(slot: usize) -> ArchivePhase {
    let entered = on_current_worker(|shared, index| {
        if ARCHIVE_HELD.get() {
            return None;
        }
        ARCHIVE_HELD.set(true);
        shared.state.lock().unwrap_or_else(|e| e.into_inner()).active_shards[slot] += 1;
        shared.set_phase(index, Phase::ShardWait);
        Some((Arc::clone(shared), slot))
    });
    ArchivePhase(entered.flatten())
}

impl Drop for ArchivePhase {
    fn drop(&mut self) {
        if let Some((shared, slot)) = self.0.take() {
            ARCHIVE_HELD.set(false);
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active_shards[slot] -= 1;
            drop(state);
            // A queued job of this slot may now be taken.
            shared.work.notify_all();
        }
    }
}

const MAX_SERVICE_FAILURES: u8 = 3;
const COMPILER_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a blocking request waits for a job that is translating shaders
/// (our own CPU work, [`Phase::Translate`]): past it the request gives up for
/// this frame and later requests do not wait for that job at all, so a runaway
/// translation (which the translator's own budget stops, `victory_shader::budget`)
/// never holds a dispatch for the 60 s compiler timeout.
const TRANSLATE_WAIT: Duration = Duration::from_secs(10);
/// How often a blocking wait looks at the phase of the job it waits for.
const TRANSLATE_POLL: Duration = Duration::from_millis(100);
const FIRST_WAIT: Duration = Duration::from_millis(250);
const BURST_WAIT: Duration = Duration::from_millis(10);

pub(super) enum Prepared<T> {
    #[cfg(test)]
    Hit(T),
    Compile(Option<usize>, Box<dyn FnOnce() -> Result<T, String> + Send>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unavailable {
    Refused,
    Pending,
    CompilerService,
    QueueFull,
    TimedOut,
}

impl Unavailable {
    #[cfg(windows)]
    pub(crate) fn drop_reason(self) -> &'static str {
        match self {
            Self::Refused => "Metal PSO compile refused",
            Self::Pending => "Metal PSO compile deferred",
            Self::CompilerService => "Metal PSO compiler service unavailable",
            Self::QueueFull => "Metal PSO compile queue full",
            Self::TimedOut => "Metal PSO compile timed out",
        }
    }
}

pub(super) fn compiler_service_error(error: &str) -> bool {
    let error = error.to_ascii_lowercase();
    error.contains("mtlcompilerservice")
        || error.contains("compiler encountered an internal error")
        || error.contains("xpc_error_connection_interrupted")
        || error.contains("xpc_error_connection_invalid")
        || error.contains("compiler timed out")
        || error.contains("compilation timed out")
}

pub(crate) type Outcome<T> = Result<Arc<T>, Unavailable>;

fn head_map_wait(value: Option<&OsStr>, timeout: Duration) -> Option<Duration> {
    if value.is_some_and(|value| value == "0") {
        return None;
    }
    let timeout = value
        .and_then(OsStr::to_str)
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|&ms| ms > 1)
        .map_or(timeout, Duration::from_millis);
    Some(timeout)
}

pub(super) const HEAD_MAP_SHADER: &str = "61e54e90adccaf6a";

/// The compute pipeline key of a shader hash (`derive`, a pure function of
/// it), remembered per thread with [`op_plan_fast`] in a direct-mapped
/// table: an entry is its hash's only when the whole hash matches.
pub(super) fn memo_pso_key(hash: &str, derive: impl FnOnce(&str) -> [u8; 32]) -> [u8; 32] {
    if !op_plan_fast() {
        return derive(hash);
    }
    memo_pso_key_in(hash, derive)
}

const PSO_KEY_MEMO_SLOTS: usize = 1024;

thread_local! {
    static PSO_KEY_MEMO: std::cell::RefCell<Vec<Option<(Box<str>, [u8; 32])>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn memo_pso_key_in(hash: &str, derive: impl FnOnce(&str) -> [u8; 32]) -> [u8; 32] {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = PlanHash::with(true).build_hasher();
    hasher.write(hash.as_bytes());
    let slot = hasher.finish() as usize % PSO_KEY_MEMO_SLOTS;
    PSO_KEY_MEMO.with(|memo| {
        let mut memo = memo.borrow_mut();
        if memo.is_empty() {
            memo.resize(PSO_KEY_MEMO_SLOTS, None);
        }
        if let Some((known, key)) = &memo[slot] && **known == *hash {
            return *key;
        }
        let key = derive(hash);
        memo[slot] = Some((hash.into(), key));
        key
    })
}

fn head_map_key() -> &'static [u8; 32] {
    // The compute PSO key is the BLAKE3 of the logged shader hash. This
    // one-shot blend-shape map produces the skin surrounding eyes and teeth.
    static KEY: OnceLock<[u8; 32]> = OnceLock::new();
    KEY.get_or_init(|| *blake3::hash(HEAD_MAP_SHADER.as_bytes()).as_bytes())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Priority {
    HeadMap,
    Blocking,
    ScreenPass,
    Mesh,
    Graphics,
    Lookahead,
    ComputePrewarm,
    GraphicsPrewarm,
}

impl Priority {
    const ORDER: [Self; 7] = [
        Self::HeadMap,
        Self::Blocking,
        Self::ScreenPass,
        Self::Graphics,
        Self::Lookahead,
        Self::ComputePrewarm,
        Self::GraphicsPrewarm,
    ];

    /// Speculative priorities that return `Pending` immediately without blocking.
    fn no_wait(self) -> bool {
        matches!(self, Self::Lookahead | Self::ComputePrewarm | Self::GraphicsPrewarm)
    }

    /// True background prewarm queues eligible for post-splash throttling and
    /// dedicated `QOS_CLASS_UTILITY` workers. `Lookahead` and `HeadMap` are
    /// never downgraded to `QOS_CLASS_UTILITY`.
    fn is_background_prewarm(self) -> bool {
        matches!(self, Self::ComputePrewarm | Self::GraphicsPrewarm)
    }

    fn kind(self) -> JobKind {
        match self {
            Self::HeadMap | Self::Blocking | Self::ComputePrewarm => JobKind::ComputePso,
            Self::ScreenPass | Self::Mesh | Self::Graphics | Self::Lookahead | Self::GraphicsPrewarm => {
                JobKind::GraphicsPso
            }
        }
    }
}

struct Job {
    reply_id: usize,
    shard: Option<usize>,
    label: String,
    /// Taken from a prewarm queue ([`State::take_job`]); set on dispatch.
    prewarm: bool,
    /// Builds and publishes; `true` when it succeeded.
    run: Box<dyn FnOnce() -> bool + Send>,
}

/// How the compiler timeout names a job's key: a PSO key as its BLAKE3 hex.
fn key_label(key: &(impl std::fmt::Debug + 'static)) -> String {
    match (key as &dyn Any).downcast_ref::<[u8; 32]>() {
        Some(key) => format!("key={}", blake3::Hash::from_bytes(*key).to_hex()),
        None => format!("key={key:?}"),
    }
}

#[cfg(windows)]
thread_local! {
    pub(super) static ON_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct Completion<T> {
    outcome: Outcome<T>,
    service_failures: u8,
    frame: u64,
}

struct Reply<T> {
    completion: OnceLock<Completion<T>>,
    deferred: AtomicBool,
    blocking_deadline: OnceLock<Instant>,
    live: OnceLock<Priority>,
    /// Set when this key was enqueued via `Priority::Lookahead` and cleared once
    /// observed by a real draw (`request_observed`), for `built_unobserved` stats.
    from_lookahead: AtomicBool,
    /// Set once a blocking wait gave up on this job's translation
    /// ([`TRANSLATE_WAIT`]): later blocking requests return `TimedOut` at once
    /// until the job completes, whatever phase it has moved on to since.
    translate_timed_out: AtomicBool,
}

impl<T> Reply<T> {
    fn succeeded(&self) -> bool {
        self.completion
            .get()
            .is_some_and(|done| done.outcome.is_ok())
    }
}

struct Cached<T> {
    reply: Arc<Reply<T>>,
    observed: bool,
}

/// Hashed with [`PlanHash`]: its keys (compute keys, graphics variants,
/// guest pipeline addresses) are never persisted from this map.
pub(super) struct PipelineCache<K, T>(Mutex<HashMap<K, Cached<T>, PlanHash>>);

impl<K, T> Default for PipelineCache<K, T> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<K: Copy + Hash + Eq + std::fmt::Debug + Send + 'static, T: Send + Sync + 'static>
    PipelineCache<K, T>
{
    #[cfg(test)]
    pub(super) fn request(
        &self,
        key: K,
        compiler: &Compiler,
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) -> Outcome<T> {
        self.request_with_wait(key, compiler, Priority::Graphics, None::<fn()>, prepare)
    }

    /// Observe the first live request for a key, including a prewarmed key.
    pub(super) fn request_observed(
        &self,
        key: K,
        compiler: &Compiler,
        priority: Priority,
        observe: impl FnOnce(),
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) -> Outcome<T> {
        self.request_with_wait(key, compiler, priority, Some(observe), prepare)
    }

    /// A request that never waits: a value not built yet is queued as a
    /// background build (as [`Self::prewarm`]) and is `Pending` until it is.
    /// It is speculative, so it leaves the key unobserved: the first live
    /// [`Self::request_observed`] of the key still observes it. Without
    /// compile workers nothing is built here.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn request_nowait(
        &self,
        key: K,
        compiler: &Compiler,
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) -> Outcome<T> {
        if compiler.worker_limit == 0 {
            return Err(Unavailable::Pending);
        }
        self.request_with_wait(key, compiler, Priority::GraphicsPrewarm, None::<fn()>, prepare)
    }

    pub(super) fn request_blocking(
        &self,
        key: K,
        compiler: &Compiler,
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) -> Outcome<T> {
        self.request_with_wait(key, compiler, Priority::Blocking, None::<fn()>, prepare)
    }

    pub(super) fn prewarm(
        &self,
        key: K,
        compiler: &Compiler,
        compute: bool,
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) {
        if compiler.worker_limit != 0 {
            let priority = if compute {
                Priority::ComputePrewarm
            } else {
                Priority::GraphicsPrewarm
            };
            let _ = self.request_with_wait(key, compiler, priority, None::<fn()>, prepare);
        }
    }

    /// Zero-wait bind-time lookahead prefetch: schedules above `GraphicsPrewarm`
    /// and below live `Graphics`, leaves the key unobserved, and never blocks.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn prefetch_lookahead(
        &self,
        key: K,
        compiler: &Compiler,
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) {
        if compiler.worker_limit != 0 {
            let _ = self.request_with_wait(key, compiler, Priority::Lookahead, None::<fn()>, prepare);
        }
    }

    fn request_with_wait(
        &self,
        key: K,
        compiler: &Compiler,
        priority: Priority,
        mut observe: Option<impl FnOnce()>,
        prepare: impl FnOnce() -> Result<Prepared<T>, String>,
    ) -> Outcome<T> {
        let compute = priority.kind() == JobKind::ComputePso;
        let no_wait = priority.no_wait();
        let background_prewarm = priority.is_background_prewarm();
        let priority = if compute
            && compiler.head_map_wait.is_some()
            && (&key as &dyn Any).downcast_ref::<[u8; 32]>() == Some(head_map_key())
        {
            Priority::HeadMap
        } else {
            priority
        };
        let reply;
        let mut service_failures = 0;
        {
            let mut entries = self.0.lock().unwrap();
            let mut observed = observe.is_some();
            if let Some(entry) = entries.get_mut(&key) {
                if entry.observed {
                    observe = None;
                    observed = true;
                } else if observed {
                    entry.observed = true;
                    if entry.reply.from_lookahead.swap(false, Ordering::AcqRel) {
                        STATS.lookahead_observed();
                    }
                }
                if let Some(done) = entry.reply.completion.get() {
                    match done.outcome {
                        Err(Unavailable::QueueFull) => {}
                        Err(Unavailable::CompilerService)
                            if compiler.can_retry_service(done.frame, compute) => {}
                        _ => {
                            let outcome = done.outcome.clone();
                            drop(entries);
                            if let Some(observe) = observe {
                                observe();
                            }
                            return outcome;
                        }
                    }
                    service_failures = done.service_failures;
                } else {
                    let entry = Arc::clone(&entry.reply);
                    drop(entries);
                    if let Some(observe) = observe {
                        observe();
                    }
                    return if no_wait {
                        Err(Unavailable::Pending)
                    } else {
                        compiler.wait(&entry, priority)
                    };
                }
            }
            reply = Arc::new(Reply {
                completion: OnceLock::new(),
                deferred: AtomicBool::new(false),
                blocking_deadline: OnceLock::new(),
                from_lookahead: AtomicBool::new(false),
                translate_timed_out: AtomicBool::new(false),
                live: if no_wait { OnceLock::new() } else { OnceLock::from(priority) },
            });
            entries.insert(
                key,
                Cached {
                    reply: Arc::clone(&reply),
                    observed,
                },
            );
        }

        if let Some(observe) = observe {
            observe();
        }
        if !no_wait && let Some(timeout) = compiler.blocking_timeout(priority) {
            reply
                .blocking_deadline
                .get_or_init(|| Instant::now() + timeout);
        }
        match prepare() {
            #[cfg(test)]
            Ok(Prepared::Hit(value)) => {
                compiler
                    .shared
                    .complete(&reply, key, service_failures, Ok(value))
            }
            Err(error) => compiler
                .shared
                .complete(&reply, key, service_failures, Err(error)),
            Ok(Prepared::Compile(shard, build)) => {
                let mut state = compiler.shared.state.lock().unwrap();
                compiler.shared.check_timeouts(&mut state);
                let priority = reply.live.get().copied().unwrap_or(priority);
                let kind = priority.kind();
                let refusal = if state.closed {
                    Some(Unavailable::Refused)
                } else if !compute && state.frame.blocked {
                    Some(Unavailable::CompilerService)
                } else {
                    None
                };
                if let Some(reason) = refusal {
                    compiler
                        .shared
                        .publish(&state, &reply, Err(reason), service_failures);
                } else {
                    let needs_worker = compute || priority == Priority::Mesh
                        || compiler.blocking_timeout(priority).is_some();
                    let workers = if needs_worker || compiler.worker_limit != 0 {
                        let started = compiler.start_workers();
                        state.started_workers = started;
                        started
                    } else {
                        0
                    };
                    if workers == 0 && (needs_worker || priority.no_wait()) {
                        compiler.shared.publish(
                            &state,
                            &reply,
                            Err(Unavailable::CompilerService),
                            service_failures,
                        );
                    } else if workers == 0 {
                        drop(state);
                        STATS.begin_inline();
                        compiler.shared.build(&reply, key, service_failures, build);
                        STATS.finish(kind, reply.succeeded());
                    } else if state.full(priority) {
                        STATS.drop_full();
                        compiler.shared.publish(
                            &state,
                            &reply,
                            Err(Unavailable::QueueFull),
                            service_failures,
                        );
                    } else {
                        if priority == Priority::Lookahead {
                            reply.from_lookahead.store(true, Ordering::Release);
                            STATS.lookahead_submitted();
                        }
                        let result = Arc::clone(&reply);
                        let shared = Arc::clone(&compiler.shared);
                        state.queue(priority).push_back(Job {
                            reply_id: Arc::as_ptr(&reply) as usize,
                            shard,
                            label: key_label(&key),
                            prewarm: background_prewarm && reply.live.get().is_none(),
                            run: Box::new(move || {
                                shared.build(&result, key, service_failures, build);
                                result.succeeded()
                            }),
                        });
                        STATS.enqueue(kind);
                        compiler.shared.work.notify_all();
                    }
                }
            }
        }
        if no_wait {
            Err(Unavailable::Pending)
        } else {
            compiler.wait(&reply, priority)
        }
    }
}

struct Frame {
    number: u64,
    remaining: Duration,
    deferred: bool,
    blocked: bool,
}

impl Frame {
    fn new(number: u64, remaining: Duration) -> Self {
        Self {
            number,
            remaining,
            deferred: false,
            blocked: false,
        }
    }
}

struct RunningJob {
    reply_id: usize,
    /// Present while this running job holds an `active_prewarms` slot (and its
    /// optional archive shard). Cleared at most once, either on live promotion
    /// or when [`PrewarmRun`] drops.
    prewarm_shard: Option<Option<usize>>,
    /// True while this running job holds an `active_lookaheads` slot. Cleared
    /// at most once, either on live promotion or when [`LookaheadRun`] drops.
    lookahead: bool,
    /// Set when a live waiter joins this in-flight job; checked by the worker
    /// at phase boundaries ([`Shared::set_phase`]) to boost QoS out of `Utility`.
    promoted: Arc<AtomicBool>,
}

struct State {
    frame: Frame,
    head_map_jobs: VecDeque<Job>,
    blocking_jobs: VecDeque<Job>,
    screen_jobs: VecDeque<Job>,
    graphics_jobs: VecDeque<Job>,
    lookahead_jobs: VecDeque<Job>,
    compute_prewarm_jobs: VecDeque<Job>,
    graphics_prewarm_jobs: VecDeque<Job>,
    deadlines: Vec<Option<Instant>>,
    /// Number of worker threads actually spawned by `start_workers()`.
    started_workers: usize,
    /// Per worker: the job currently running on it.
    running: Vec<Option<RunningJob>>,
    /// Workers in the archive phase ([`archive_phase`]) of each slot.
    active_shards: [usize; 2 * ARCHIVE_SHARDS],
    /// Prewarm jobs running on workers ([`PrewarmRun`]).
    active_prewarms: usize,
    /// Lookahead jobs running on general workers ([`LookaheadRun`]).
    active_lookaheads: usize,
    /// Running prewarm jobs of each slot: at most one, so two prewarms of a
    /// shard never spend two prewarm workers waiting on one archive.
    active_prewarm_shards: [usize; 2 * ARCHIVE_SHARDS],
    closed: bool,
}

impl State {
    fn queue(&mut self, priority: Priority) -> &mut VecDeque<Job> {
        match priority {
            Priority::HeadMap => &mut self.head_map_jobs,
            Priority::Blocking => &mut self.blocking_jobs,
            Priority::ScreenPass | Priority::Mesh => &mut self.screen_jobs,
            Priority::Graphics => &mut self.graphics_jobs,
            Priority::Lookahead => &mut self.lookahead_jobs,
            Priority::ComputePrewarm => &mut self.compute_prewarm_jobs,
            Priority::GraphicsPrewarm => &mut self.graphics_prewarm_jobs,
        }
    }

    fn paused_graphics_jobs(&self) -> u64 {
        if !self.frame.blocked {
            return 0;
        }
        [
            &self.screen_jobs,
            &self.graphics_jobs,
            &self.lookahead_jobs,
            &self.graphics_prewarm_jobs,
        ]
        .iter()
        .map(|queue| queue.len() as u64)
        .sum()
    }

    fn full(&self, priority: Priority) -> bool {
        let live = self.blocking_jobs.len() + self.screen_jobs.len() + self.graphics_jobs.len();
        match priority {
            Priority::HeadMap => self.head_map_jobs.len() >= MAX_QUEUED,
            Priority::Blocking => live > MAX_QUEUED,
            Priority::ScreenPass | Priority::Graphics | Priority::Mesh => live >= MAX_QUEUED,
            Priority::Lookahead => self.lookahead_jobs.len() >= MAX_LOOKAHEAD,
            Priority::ComputePrewarm => self.compute_prewarm_jobs.len() >= MAX_COMPUTE_PREWARM,
            Priority::GraphicsPrewarm => self.graphics_prewarm_jobs.len() >= MAX_GRAPHICS_PREWARM,
        }
    }

    fn promote(&mut self, reply_id: usize, to: Priority) {
        if let Some(running) = self
            .running
            .iter_mut()
            .flatten()
            .find(|running| running.reply_id == reply_id)
        {
            running.promoted.store(true, Ordering::Release);
            if let Some(shard) = running.prewarm_shard.take() {
                self.active_prewarms -= 1;
                if let Some(shard) = shard {
                    self.active_prewarm_shards[shard] -= 1;
                }
            }
            if running.lookahead {
                running.lookahead = false;
                self.active_lookaheads -= 1;
            }
            return;
        }
        if to == Priority::HeadMap {
            // Already in the highest-priority queue, but may still be marked
            // speculative (prewarmed before its first live dispatch).
            if let Some(job) = self.head_map_jobs.iter_mut().find(|job| job.reply_id == reply_id) {
                job.prewarm = false;
            }
            return;
        }
        let sources: &[Priority] = match to {
            Priority::HeadMap => unreachable!(),
            Priority::Blocking => &[Priority::ComputePrewarm],
            _ => &[Priority::Lookahead, Priority::GraphicsPrewarm],
        };
        for &from in sources {
            let queue = self.queue(from);
            if let Some(index) = queue.iter().position(|job| job.reply_id == reply_id) {
                let mut job = queue.remove(index).unwrap();
                job.prewarm = false;
                self.queue(to).push_back(job);
                return;
            }
        }
    }

    /// How many speculative prewarm jobs may run at once: pre-splash (or with
    /// `VICTORY_METAL_PSO_THROTTLE=0`), with more than one started worker, one
    /// stays free for live work. Post-splash with `VICTORY_METAL_PSO_THROTTLE=1`,
    /// cap to `min(2, max(1, workers / 4))` so live draws and submit threads
    /// keep P-cores and >= 2 PSO workers free.
    fn prewarm_limit(&self, throttle: bool, post_splash: bool) -> usize {
        let workers = self.started_workers.max(1);
        if throttle && post_splash {
            usize::min(2, (workers / 4).max(1))
        } else if workers > 1 {
            workers - 1
        } else {
            1
        }
    }

    /// Number of dedicated `QOS_CLASS_UTILITY` prewarm workers when post-splash
    /// throttle is active: `min(prewarm_limit, workers - 2)` for `workers >= 3`,
    /// matching `prewarm_limit` so no extra utility worker sits idle on 4-7
    /// worker setups while leaving at least 2 live workers that never touch
    /// `QOS_CLASS_UTILITY`. Returns `0` for `workers <= 2` so shared live
    /// workers are never lowered to `Utility`.
    fn utility_worker_count(&self, throttle: bool, post_splash: bool) -> usize {
        let workers = self.started_workers.max(1);
        if throttle && post_splash && workers >= 3 {
            self.prewarm_limit(true, true).min(workers - 2)
        } else {
            0
        }
    }

    /// Maximum concurrent `Priority::Lookahead` jobs on general workers:
    /// reserves at least one general worker for live draws whenever
    /// `general_workers >= 2`.
    fn lookahead_limit(&self, throttle: bool, post_splash: bool) -> usize {
        let workers = self.started_workers.max(1);
        let general_workers = workers.saturating_sub(self.utility_worker_count(throttle, post_splash));
        general_workers.saturating_sub(1).max(1)
    }

    fn take_job(
        &mut self,
        worker_index: usize,
        throttle: bool,
        post_splash: bool,
    ) -> Option<(Job, ActiveWorker<'static>, bool, bool)> {
        // A job's shard is not reserved: it is held only by the archive
        // phase, after the job has translated and converted its shaders.
        let active = self.active_shards;
        let ready = |job: &Job| job.shard.is_none_or(|shard| active[shard] == 0);
        let prewarm_shards = self.active_prewarm_shards;
        let prewarm_ready =
            |job: &Job| ready(job) && job.shard.is_none_or(|shard| prewarm_shards[shard] == 0);
        let prewarm_room = self.active_prewarms < self.prewarm_limit(throttle, post_splash);
        let lookahead_room = self.active_lookaheads < self.lookahead_limit(throttle, post_splash);
        let utility_workers = self.utility_worker_count(throttle, post_splash);
        let is_utility_worker =
            utility_workers > 0 && worker_index >= self.started_workers.saturating_sub(utility_workers);
        let job_ready = |job: &Job| {
            if job.prewarm {
                prewarm_room && prewarm_ready(job)
            } else {
                ready(job)
            }
        };
        for priority in Priority::ORDER {
            if utility_workers > 0 {
                // Partition post-splash workers cleanly: dedicated utility workers
                // run only true background prewarm queues, while general live
                // workers run HeadMap/Blocking/ScreenPass/Mesh/Graphics/Lookahead
                // and never touch QOS_CLASS_UTILITY.
                if is_utility_worker != priority.is_background_prewarm() {
                    continue;
                }
            }
            if priority.is_background_prewarm() && !prewarm_room {
                continue;
            }
            if priority == Priority::Lookahead && !lookahead_room {
                continue;
            }
            if self.frame.blocked && priority.kind() == JobKind::GraphicsPso {
                continue;
            }
            if priority == Priority::GraphicsPrewarm
                && (!self.head_map_jobs.is_empty()
                    || !self.blocking_jobs.is_empty()
                    || !self.screen_jobs.is_empty()
                    || !self.graphics_jobs.is_empty()
                    || !self.lookahead_jobs.is_empty()
                    || !self.compute_prewarm_jobs.is_empty())
            {
                break;
            }
            let queue = self.queue(priority);
            if let Some(index) = queue.iter().position(job_ready) {
                let job = queue.remove(index).unwrap();
                if job.prewarm {
                    self.active_prewarms += 1;
                    if let Some(shard) = job.shard {
                        self.active_prewarm_shards[shard] += 1;
                    }
                }
                let is_lookahead = priority == Priority::Lookahead;
                if is_lookahead {
                    self.active_lookaheads += 1;
                }
                let want_utility = is_utility_worker && job.prewarm;
                // Mark in_flight before removing from queued so pending never
                // dips below the true outstanding count during worker handoff.
                let active = STATS.begin_worker(priority.kind());
                STATS.dequeue(priority.kind(), 1);
                return Some((job, active, want_utility, is_lookahead));
            }
        }
        None
    }
}

/// A prewarm job running on a worker: releases its [`State::active_prewarms`]
/// slot on drop (also on unwind) if live promotion has not already released it.
struct PrewarmRun<'a> {
    shared: &'a Shared,
    index: usize,
}

impl Drop for PrewarmRun<'_> {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let released = state.running[self.index]
            .as_mut()
            .and_then(|running| running.prewarm_shard.take());
        if let Some(shard) = released {
            state.active_prewarms -= 1;
            if let Some(shard) = shard {
                state.active_prewarm_shards[shard] -= 1;
            }
            drop(state);
            // A queued prewarm may now be taken.
            self.shared.work.notify_all();
        }
    }
}

/// A lookahead job running on a general worker: releases its
/// [`State::active_lookaheads`] slot on drop (also on unwind) if live promotion
/// has not already released it.
struct LookaheadRun<'a> {
    shared: &'a Shared,
    index: usize,
}

impl Drop for LookaheadRun<'_> {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let released = state.running[self.index]
            .as_mut()
            .is_some_and(|running| std::mem::replace(&mut running.lookahead, false));
        if released {
            state.active_lookaheads -= 1;
            drop(state);
            // A queued lookahead may now be taken.
            self.shared.work.notify_all();
        }
    }
}

struct Shared {
    state: Mutex<State>,
    work: Condvar,
    finished: Condvar,
    timeout: Duration,
    /// `VICTORY_METAL_PSO_THROTTLE=1` enabled for this compiler.
    throttle: bool,
    /// Set once the first 3D frame reaches the present path (or splash gate opens).
    post_splash: AtomicBool,
    /// Per-worker effective QoS state ([`WorkerQos`]).
    worker_qos: Vec<AtomicU8>,
    #[cfg(test)]
    qos_events: Mutex<Vec<(usize, WorkerQos)>>,
    /// Per worker; locked after `state`, never before it.
    notes: Vec<Mutex<Note>>,
}

impl Shared {
    fn build<T>(
        &self,
        reply: &Reply<T>,
        key: impl std::fmt::Debug,
        service_failures: u8,
        build: impl FnOnce() -> Result<T, String>,
    ) {
        match catch_unwind(AssertUnwindSafe(build)) {
            Ok(result) => self.complete(reply, key, service_failures, result),
            Err(_) => {
                tracing::warn!(?key, "Metal PSO compile job panicked");
                let state = self.state.lock().unwrap();
                self.publish(&state, reply, Err(Unavailable::Refused), service_failures);
            }
        }
    }

    fn complete<T>(
        &self,
        reply: &Reply<T>,
        key: impl std::fmt::Debug,
        mut service_failures: u8,
        result: Result<T, String>,
    ) {
        let error = match result {
            Ok(value) => {
                let state = self.state.lock().unwrap();
                self.publish(&state, reply, Ok(Arc::new(value)), 0);
                return;
            }
            Err(error) => error,
        };
        let service_error = compiler_service_error(&error);
        if service_error {
            service_failures += 1;
        }
        let failure = if service_error && service_failures < MAX_SERVICE_FAILURES {
            Unavailable::CompilerService
        } else {
            Unavailable::Refused
        };
        let mut state = self.state.lock().unwrap();
        if failure == Unavailable::CompilerService {
            state.frame.blocked = true;
        }
        self.publish(&state, reply, Err(failure), service_failures);
        drop(state);
        static FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = FAILURES.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n.is_power_of_two() {
            tracing::warn!(?key, ?failure, service_failures, %error, "Metal PSO compile failed");
        }
    }

    fn publish<T>(
        &self,
        state: &State,
        reply: &Reply<T>,
        outcome: Outcome<T>,
        service_failures: u8,
    ) {
        let _ = reply.completion.set(Completion {
            outcome,
            service_failures,
            frame: state.frame.number,
        });
        self.finished.notify_all();
    }

    /// A worker past its deadline: in the Metal compiler ([`Phase::is_service`])
    /// it blocks this frame's graphics pipelines; in our own translation, or
    /// waiting for another worker's shard, it is only reported.
    fn check_timeouts(&self, state: &mut State) {
        let now = Instant::now();
        for index in 0..state.deadlines.len() {
            if !state.deadlines[index].is_some_and(|deadline| deadline <= now) {
                continue;
            }
            state.deadlines[index] = None;
            let note = self.notes[index].lock().unwrap_or_else(|e| e.into_inner());
            let elapsed_ms = note.started.map_or(0, |started| now.duration_since(started).as_millis() as u64);
            if note.phase.is_service() {
                state.frame.blocked = true;
                tracing::warn!(
                    timeout = ?self.timeout, worker = index, job = %note.label,
                    phase = note.phase.name(), elapsed_ms,
                    "Metal PSO compiler has not replied"
                );
                self.finished.notify_all();
            } else {
                tracing::warn!(
                    timeout = ?self.timeout, worker = index, job = %note.label,
                    phase = note.phase.name(), elapsed_ms,
                    "Metal PSO job has not finished; not the compiler service, graphics stay unblocked"
                );
            }
        }
    }

    fn worker_qos_of(&self, index: usize) -> WorkerQos {
        WorkerQos::from_u8(self.worker_qos[index].load(Ordering::Acquire))
    }

    fn set_worker_qos(&self, index: usize, target: WorkerQos) {
        let prev = WorkerQos::from_u8(self.worker_qos[index].swap(target as u8, Ordering::AcqRel));
        if prev == target {
            return;
        }
        match target {
            WorkerQos::Utility => victory_metal::thread_qos::apply_utility_qos(),
            WorkerQos::UserInitiated => victory_metal::thread_qos::apply_user_initiated_qos(),
            WorkerQos::Default => {}
        }
        #[cfg(test)]
        self.qos_events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((index, target));
    }

    fn set_phase(&self, index: usize, phase: Phase) {
        if phase == Phase::Pso {
            // The compiler timeout covers the Metal compile alone.
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.closed {
                state.deadlines[index] = Some(Instant::now() + self.timeout);
            }
        }
        let promoted = {
            let mut note = self.notes[index].lock().unwrap_or_else(|e| e.into_inner());
            if note.phase != phase || note.phase_started.is_none() {
                note.phase_started = Some(Instant::now());
            }
            note.phase = phase;
            note.promoted.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire))
        };
        if promoted && self.worker_qos_of(index) == WorkerQos::Utility {
            self.set_worker_qos(index, WorkerQos::UserInitiated);
        }
    }

    /// Whether the job of `reply_id` runs on a worker that has been translating
    /// ([`Phase::Translate`]) for `limit` or longer.
    fn translating_past(&self, state: &State, reply_id: usize, limit: Duration) -> bool {
        let Some(index) = state
            .running
            .iter()
            .position(|running| running.as_ref().is_some_and(|job| job.reply_id == reply_id))
        else {
            return false;
        };
        let note = self.notes[index].lock().unwrap_or_else(|e| e.into_inner());
        note.phase == Phase::Translate && note.phase_started.is_some_and(|since| since.elapsed() >= limit)
    }

    fn worker(self: &Arc<Self>, index: usize) {
        lower_worker_priority();
        #[cfg(windows)]
        ON_WORKER.set(true);
        CURRENT.with(|current| *current.borrow_mut() = Some((Arc::clone(self), index)));
        loop {
            let mut state = self.state.lock().unwrap();
            let job = loop {
                if state.closed {
                    CURRENT.with(|current| current.borrow_mut().take());
                    return;
                }
                self.check_timeouts(&mut state);
                let post_splash = self.post_splash.load(Ordering::Acquire);
                if let Some((job, active, want_utility, is_lookahead)) =
                    state.take_job(index, self.throttle, post_splash)
                {
                    let now = Instant::now();
                    let promoted = Arc::new(AtomicBool::new(false));
                    state.deadlines[index] = Some(now + self.timeout);
                    state.running[index] = Some(RunningJob {
                        reply_id: job.reply_id,
                        prewarm_shard: job.prewarm.then_some(job.shard),
                        lookahead: is_lookahead,
                        promoted: Arc::clone(&promoted),
                    });
                    *self.notes[index].lock().unwrap() = Note {
                        label: job.label,
                        phase: Phase::Compile,
                        started: Some(now),
                        phase_started: Some(now),
                        promoted: Some(Arc::clone(&promoted)),
                    };
                    let prewarm = job.prewarm.then(|| PrewarmRun { shared: self, index });
                    let lookahead = is_lookahead.then(|| LookaheadRun { shared: self, index });
                    break (job.run, active, prewarm, lookahead, want_utility, promoted);
                }
                state = self.work.wait(state).unwrap();
            };
            drop(state);

            // `active` retires the job on an unwind too, so a panic past the
            // build's own catch (a poisoned lock in publish) never leaves it
            // counted busy, in flight or outstanding.
            let (job, active, prewarm, lookahead, want_utility, promoted) = job;
            if want_utility {
                if promoted.load(Ordering::Acquire) {
                    if self.worker_qos_of(index) == WorkerQos::Utility {
                        self.set_worker_qos(index, WorkerQos::UserInitiated);
                    }
                } else if self.worker_qos_of(index) != WorkerQos::Utility {
                    self.set_worker_qos(index, WorkerQos::Utility);
                }
            }
            active.finish(job());
            drop(prewarm);
            drop(lookahead);

            let mut state = self.state.lock().unwrap();
            self.check_timeouts(&mut state);
            state.deadlines[index] = None;
            state.running[index] = None;
            *self.notes[index].lock().unwrap() = Note::IDLE;
            self.work.notify_all();
        }
    }
}

pub(super) fn lower_worker_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: the pseudo-handle belongs to this worker.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
}

#[cfg(windows)]
pub(super) fn allow_concurrent_compilation(device: &victory_metal::Device) {
    use victory_metal::sys;
    if !sys::symbol(b"MTLDevice_setShouldMaximizeConcurrentCompilation\0").is_null() {
        // SAFETY: the device is live and this Wine bridge exports the setter.
        unsafe { sys::MTLDevice_setShouldMaximizeConcurrentCompilation(device.handle(), true) };
    }
}

pub(super) struct Compiler {
    shared: Arc<Shared>,
    worker_limit: usize,
    workers: OnceLock<Mutex<Vec<std::thread::JoinHandle<()>>>>,
    archive_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    pub(super) shaders: ShaderWorkers,
    frame_budget: Duration,
    head_map_wait: Option<Duration>,
    /// Whether draws wait for their graphics pipelines like blocking jobs:
    /// always in a run ([`Self::from_env`]); worker-pool tests leave it off.
    wait_for_graphics: bool,
}

impl Compiler {
    /// A compiler for other modules' tests.
    #[cfg(test)]
    pub(super) fn for_tests(worker_limit: usize) -> Self {
        Self::new(worker_limit, Duration::ZERO)
    }

    #[cfg(test)]
    fn new(worker_limit: usize, frame_budget: Duration) -> Self {
        Self::with_timeout(worker_limit, frame_budget, COMPILER_TIMEOUT)
    }

    #[cfg(test)]
    fn with_timeout(worker_limit: usize, frame_budget: Duration, timeout: Duration) -> Self {
        Self::with_options(worker_limit, frame_budget, timeout, false)
    }

    fn with_options(
        worker_limit: usize,
        frame_budget: Duration,
        timeout: Duration,
        throttle: bool,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    frame: Frame::new(0, frame_budget),
                    head_map_jobs: VecDeque::new(),
                    blocking_jobs: VecDeque::new(),
                    screen_jobs: VecDeque::new(),
                    graphics_jobs: VecDeque::new(),
                    lookahead_jobs: VecDeque::new(),
                    compute_prewarm_jobs: VecDeque::new(),
                    graphics_prewarm_jobs: VecDeque::new(),
                    deadlines: vec![None; worker_limit.max(1)],
                    started_workers: 0,
                    running: (0..worker_limit.max(1)).map(|_| None).collect(),
                    active_shards: [0; 2 * ARCHIVE_SHARDS],
                    active_prewarms: 0,
                    active_lookaheads: 0,
                    active_prewarm_shards: [0; 2 * ARCHIVE_SHARDS],
                    closed: false,
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
                timeout,
                throttle,
                post_splash: AtomicBool::new(false),
                worker_qos: (0..worker_limit.max(1))
                    .map(|_| AtomicU8::new(WorkerQos::Default as u8))
                    .collect(),
                #[cfg(test)]
                qos_events: Mutex::new(Vec::new()),
                notes: (0..worker_limit.max(1)).map(|_| Mutex::new(Note::IDLE)).collect(),
            }),
            workers: OnceLock::new(),
            archive_workers: Mutex::default(),
            shaders: ShaderWorkers::new(0),
            worker_limit,
            frame_budget,
            head_map_wait: head_map_wait(None, timeout),
            wait_for_graphics: false,
        }
    }

    /// Marks the splash screen as released (or bypassed on first 3D frame) so
    /// post-splash throttling and dedicated utility prewarm workers engage when
    /// `VICTORY_METAL_PSO_THROTTLE=1`.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn mark_post_splash(&self) {
        if !self.shared.post_splash.load(Ordering::Acquire)
            && !self.shared.post_splash.swap(true, Ordering::AcqRel)
        {
            self.shared.work.notify_all();
        }
    }

    #[cfg(test)]
    pub(super) fn is_post_splash(&self) -> bool {
        self.shared.post_splash.load(Ordering::Acquire)
    }

    #[cfg(windows)]
    pub(super) fn from_env() -> Self {
        use super::metal_shader_worker::{host_cpus, pso_worker_count, shader_worker_count};
        let cpus = host_cpus();
        let workers = pso_worker_count(
            std::env::var("VICTORY_PSO_WORKERS")
                .or_else(|_| std::env::var("VICTORY_METAL_PSO_WORKERS"))
                .ok()
                .as_deref(),
            cpus,
        );
        let budget_ms = std::env::var("VICTORY_METAL_PSO_BUDGET_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1000);
        let shader_workers = shader_worker_count(std::env::var("VICTORY_SHADER_WORKERS").ok().as_deref(), cpus);
        tracing::info!(cpus, pso_workers = workers, shader_workers, "Metal compile workers");
        let mut compiler = Self::with_options(
            workers,
            Duration::from_millis(budget_ms),
            COMPILER_TIMEOUT,
            throttle_enabled(),
        );
        compiler.wait_for_graphics = true;
        // Compute-only mode never queues graphics, so no worker is kept for it.
        compiler.shaders = ShaderWorkers::for_lanes(shader_workers, super::metal::mode().renders());
        compiler.head_map_wait = head_map_wait(
            std::env::var_os("VICTORY_HEAD_MAP_WAIT").as_deref(),
            compiler.shared.timeout,
        );
        compiler
    }

    #[cfg(windows)]
    pub(super) fn async_enabled(&self) -> bool {
        self.worker_limit != 0
    }

    #[cfg(windows)]
    pub(super) fn configure_device(&self, device: &victory_metal::Device) {
        if self.worker_limit > 1 {
            allow_concurrent_compilation(device);
        }
    }

    // Called with the scheduler locked so shutdown cannot race a new worker.
    fn start_workers(&self) -> usize {
        let workers = self.workers.get_or_init(|| {
            // Keep timed compiles on a worker even with async graphics disabled.
            let handles = (0..self.worker_limit.max(1))
                .filter_map(|index| {
                    let shared = Arc::clone(&self.shared);
                    std::thread::Builder::new()
                        .name(format!("metal-pso-{index}"))
                        .spawn(move || { victory_metal::thread_qos::own_thread_start(); shared.worker(index) })
                        .inspect_err(|error| tracing::warn!(%error, "Metal PSO worker could not start"))
                        .ok()
                })
                .collect();
            Mutex::new(handles)
        });
        workers.lock().unwrap().len()
    }

    pub(super) fn preload_archives<A>(
        &mut self,
        archives: impl Iterator<Item = A> + Clone + Send + 'static,
        open: impl Fn(A) + Send + Sync + 'static,
    ) {
        const LOADERS: usize = 2;
        let open = Arc::new(open);
        for index in 0..LOADERS {
            let open = open.clone();
            let shared = self.shared.clone();
            let archives = archives.clone().skip(index).step_by(LOADERS);
            let worker = std::thread::Builder::new()
                .name(format!("metal-archive-{index}"))
                .spawn(move || {
                    victory_metal::thread_qos::own_thread_start();
                    lower_worker_priority();
                    for archive in archives {
                        if shared.state.lock().unwrap().closed {
                            break;
                        }
                        open(archive);
                    }
                });
            match worker {
                Ok(worker) => self.archive_workers.get_mut().unwrap().push(worker),
                Err(error) => tracing::warn!(%error, "Metal archive preload worker could not start"),
            }
        }
    }

    pub(super) fn begin_frame(&self, number: u64) {
        let mut state = self.shared.state.lock().unwrap();
        if number > state.frame.number {
            state.frame = Frame::new(number, self.frame_budget);
            self.shared.work.notify_all();
            self.shared.finished.notify_all();
        }
    }

    /// Queued graphics PSO jobs paused until the next title frame (a
    /// compiler-service error or timeout blocked graphics for this frame;
    /// 0 when graphics are not blocked), and the job counts, read under the
    /// compiler state lock so `begin_frame()` cannot unpause jobs between
    /// the two. Read-only.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn paused_and_progress(&self) -> (u64, CompileProgressSnapshot) {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.paused_graphics_jobs(), compile_progress())
    }

    #[cfg(test)]
    pub(super) fn paused_graphics_jobs(&self) -> u64 {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner()).paused_graphics_jobs()
    }

    pub(super) fn close(&self) {
        self.shaders.close();
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        for priority in Priority::ORDER {
            let queue = state.queue(priority);
            STATS.discard_queued(priority.kind(), queue.len());
            queue.clear();
        }
        self.shared.work.notify_all();
        self.shared.finished.notify_all();
    }

    /// [`Self::join_workers`] until `deadline` (shutdown): a worker still
    /// running then is left to the process exit and reported, so no step
    /// waits on it. Translations stop at their next budget check once
    /// `victory_shader::budget::cancel_translations` was called, so a worker
    /// left here is one in a Metal call. The number left.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn join_workers_until(&self, deadline: Instant) -> usize {
        let mut handles = self.shaders.take_workers();
        if let Some(workers) = self.workers.get() {
            handles.extend(std::mem::take(&mut *workers.lock().unwrap_or_else(|e| e.into_inner())));
        }
        handles.extend(std::mem::take(&mut *self.archive_workers.lock().unwrap_or_else(|e| e.into_inner())));
        loop {
            let (done, running): (Vec<_>, Vec<_>) = handles.into_iter().partition(|h| h.is_finished());
            for worker in done {
                let _ = worker.join();
            }
            handles = running;
            if handles.is_empty() || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        if !handles.is_empty() {
            let names: Vec<&str> = handles.iter().map(|h| h.thread().name().unwrap_or("?")).collect();
            tracing::warn!(left = handles.len(), ?names, "Metal compile workers still running at shutdown; left to the process exit");
        }
        handles.len()
    }

    pub(super) fn join_workers(&self) {
        self.shaders.join();
        if let Some(workers) = self.workers.get() {
            let workers = std::mem::take(&mut *workers.lock().unwrap());
            for worker in workers {
                let _ = worker.join();
            }
        }
        for worker in std::mem::take(&mut *self.archive_workers.lock().unwrap()) {
            let _ = worker.join();
        }
    }

    fn can_retry_service(&self, failed_frame: u64, compute: bool) -> bool {
        let mut state = self.shared.state.lock().unwrap();
        self.shared.check_timeouts(&mut state);
        state.frame.number > failed_frame && (compute || !state.frame.blocked)
    }

    fn blocking_timeout(&self, priority: Priority) -> Option<Duration> {
        match priority {
            Priority::HeadMap => self.head_map_wait,
            Priority::Blocking => Some(self.shared.timeout),
            Priority::ScreenPass | Priority::Mesh | Priority::Graphics if self.wait_for_graphics => Some(self.shared.timeout),
            _ => None,
        }
    }

    fn wait<T>(&self, reply: &Reply<T>, priority: Priority) -> Outcome<T> {
        if let Some(done) = reply.completion.get() {
            return done.outcome.clone();
        }

        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return Err(Unavailable::Refused);
        }
        if reply.live.set(priority).is_ok() {
            state.promote(std::ptr::from_ref(reply) as usize, priority);
            self.shared.work.notify_all();
        }
        if let Some(timeout) = self.blocking_timeout(priority) {
            // (a wait already gave up on this job's translation: the job may be
            // in Msc by now, but no request waits out the rest of its deadline)
            if reply.translate_timed_out.load(Ordering::Acquire) {
                return Err(Unavailable::TimedOut);
            }
            let graphics = priority.kind() == JobKind::GraphicsPso;
            let deadline = *reply
                .blocking_deadline
                .get_or_init(|| Instant::now() + timeout);
            if graphics {
                self.shared.check_timeouts(&mut state);
            }
            // In slices, so a job that has been translating for TRANSLATE_WAIT ends the wait.
            let reply_id = std::ptr::from_ref(reply) as usize;
            let mut translating = false;
            loop {
                // (a concurrent wait on this reply may have given up meanwhile)
                if reply.completion.get().is_none() && reply.translate_timed_out.load(Ordering::Acquire) {
                    return Err(Unavailable::TimedOut);
                }
                if self.shared.translating_past(&state, reply_id, TRANSLATE_WAIT) {
                    translating = true;
                    break;
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                let (next, _) = self
                    .shared
                    .finished
                    .wait_timeout_while(state, left.min(TRANSLATE_POLL), |state| {
                        !state.closed
                            && !(graphics && state.frame.blocked)
                            && reply.completion.get().is_none()
                            && !reply.translate_timed_out.load(Ordering::Acquire)
                    })
                    .unwrap();
                state = next;
                if state.closed || (graphics && state.frame.blocked) || reply.completion.get().is_some() {
                    break;
                }
            }
            if let Some(done) = reply.completion.get() {
                return done.outcome.clone();
            }
            if translating {
                reply.translate_timed_out.store(true, Ordering::Release);
                // Wake concurrent waits on this reply (`state` is held) so they return now.
                self.shared.finished.notify_all();
                static SLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = SLOW.fetch_add(1, Ordering::Relaxed);
                if n < 16 || n.is_power_of_two() {
                    tracing::warn!(
                        wait_ms = TRANSLATE_WAIT.as_millis() as u64,
                        "Metal PSO request stops waiting for a job still translating its shaders"
                    );
                }
                return Err(Unavailable::TimedOut);
            }
            self.shared.check_timeouts(&mut state);
            if state.closed {
                return Err(Unavailable::Refused);
            }
            if graphics && state.frame.blocked && Instant::now() < deadline {
                return Err(Unavailable::CompilerService);
            }
            if priority == Priority::HeadMap && !reply.deferred.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    frame = state.frame.number,
                    budget_ms = timeout.as_millis() as u64,
                    "head blend-shape map PSO still pending at its dispatch deadline"
                );
            }
            return Err(Unavailable::TimedOut);
        }
        if self.worker_limit == 0 && priority != Priority::Mesh {
            let _state = self
                .shared
                .finished
                .wait_while(state, |state| {
                    !state.closed && reply.completion.get().is_none()
                })
                .unwrap();
            return reply
                .completion
                .get()
                .map_or(Err(Unavailable::Refused), |done| done.outcome.clone());
        }
        if let Some(done) = reply.completion.get() {
            return done.outcome.clone();
        }
        self.shared.check_timeouts(&mut state);
        if state.frame.blocked {
            return Err(Unavailable::CompilerService);
        }

        // A long first wait helps one-off loading passes. Shorten later waits
        // after a slow compile so the caller can feed the other workers.
        let per_pipeline = if state.frame.deferred {
            BURST_WAIT
        } else {
            FIRST_WAIT
        };
        let allowance = state.frame.remaining.min(per_pipeline);
        // Claim the only wait for this compile attempt, including a zero-budget
        // first draw. Concurrent and later draws poll the published completion.
        if reply.deferred.swap(true, Ordering::Relaxed) || allowance.is_zero() {
            return Err(Unavailable::Pending);
        }

        let frame = state.frame.number;
        state.frame.remaining -= allowance;
        let start = Instant::now();
        let (mut state, _) = self
            .shared
            .finished
            .wait_timeout_while(state, allowance, |state| {
                reply.completion.get().is_none()
                    && state.frame.number == frame
                    && !state.frame.blocked
                    && !state.closed
            })
            .unwrap();
        if state.frame.number == frame {
            let waited = start.elapsed();
            state.frame.remaining += allowance.saturating_sub(waited);
            state.frame.deferred |= waited >= BURST_WAIT || reply.completion.get().is_none();
        }
        if let Some(done) = reply.completion.get() {
            return done.outcome.clone();
        }
        if state.closed {
            return Err(Unavailable::Refused);
        }
        if state.frame.blocked {
            return Err(Unavailable::CompilerService);
        }
        Err(Unavailable::Pending)
    }
}

impl Drop for Compiler {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::thread;

    fn completed<T: Send + Sync + 'static>(
        cache: &PipelineCache<usize, T>,
        compiler: &Compiler,
        key: usize,
    ) -> Arc<T> {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match cache.request(key, compiler, || panic!("duplicate compile for {key}")) {
                Ok(value) => return value,
                Err(Unavailable::Pending) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(error) => panic!("pipeline {key} did not complete: {error:?}"),
            }
        }
    }

    #[test]
    fn head_map_prewarm_runs_ahead_of_queued_live_and_prewarm_work() {
        let compiler = Compiler::new(1, Duration::ZERO);
        assert_eq!(
            compiler.blocking_timeout(Priority::HeadMap),
            Some(compiler.shared.timeout)
        );
        let cache = PipelineCache::default();
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let (report, order) = mpsc::channel();
        let head = *blake3::hash(b"61e54e90adccaf6a").as_bytes();
        cache.prewarm([0; 32], &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(0)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        let prepare = |name| -> Result<Prepared<i32>, String> {
            let report = report.clone();
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    report.send(name).unwrap();
                    Ok(1)
                }),
            ))
        };
        cache.prewarm([1; 32], &compiler, true, || prepare("prewarm"));
        cache.prewarm([3; 32], &compiler, false, || prepare("graphics prewarm"));
        thread::scope(|scope| {
            let live =
                scope.spawn(|| cache.request_blocking([2; 32], &compiler, || prepare("live")));
            let deadline = Instant::now() + Duration::from_secs(5);
            while compiler
                .shared
                .state
                .lock()
                .unwrap()
                .blocking_jobs
                .is_empty()
            {
                assert!(Instant::now() < deadline, "live compute was not queued");
                thread::yield_now();
            }
            cache.prewarm(head, &compiler, true, || prepare("head map"));
            assert_eq!(compiler.shared.state.lock().unwrap().head_map_jobs.len(), 1);
            let reply = cache.0.lock().unwrap()[&head].reply.clone();
            let began = Instant::now();
            let head_dispatch = scope.spawn(|| {
                cache.request_blocking(head, &compiler, || panic!("duplicate head map"))
            });
            while reply.blocking_deadline.get().is_none() {
                assert!(Instant::now() < deadline, "head map wait did not start");
                thread::yield_now();
            }
            let dispatch_deadline = *reply.blocking_deadline.get().unwrap();
            assert!(dispatch_deadline >= began + compiler.shared.timeout);
            assert!(dispatch_deadline <= Instant::now() + compiler.shared.timeout);
            release.send(()).unwrap();
            assert_eq!(*head_dispatch.join().unwrap().unwrap(), 1);
            assert_eq!(*live.join().unwrap().unwrap(), 1);
        });
        for expected in ["head map", "live", "prewarm", "graphics prewarm"] {
            assert_eq!(
                order.recv_timeout(Duration::from_secs(5)).unwrap(),
                expected
            );
        }
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn head_map_dispatch_expires_and_later_consumes_the_same_job() {
        let mut compiler = Compiler::new(1, Duration::ZERO);
        let timeout = Duration::from_millis(250);
        compiler.head_map_wait = head_map_wait(Some(OsStr::new("250")), compiler.shared.timeout);
        assert_eq!(compiler.blocking_timeout(Priority::HeadMap), Some(timeout));
        let cache = PipelineCache::default();
        let head = *blake3::hash(b"61e54e90adccaf6a").as_bytes();
        let (release, released) = mpsc::channel();
        let start = Instant::now();
        assert_eq!(
            cache.request_blocking(head, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    released.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(17)
                })
            ))),
            Err(Unavailable::TimedOut),
        );
        assert!(start.elapsed() >= timeout);
        assert!(start.elapsed() < Duration::from_secs(2));
        let reply = cache.0.lock().unwrap()[&head].reply.clone();
        assert!(*reply.blocking_deadline.get().unwrap() >= start + timeout);
        assert!(*reply.blocking_deadline.get().unwrap() <= Instant::now());
        assert_eq!(
            cache.request_blocking(head, &compiler, || panic!("duplicate head map")),
            Err(Unavailable::TimedOut),
        );
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match cache.request_blocking(head, &compiler, || panic!("duplicate head map")) {
                Ok(value) => {
                    assert_eq!(*value, 17);
                    break;
                }
                Err(Unavailable::TimedOut) if Instant::now() < deadline => thread::yield_now(),
                result => panic!("head map did not complete: {result:?}"),
            }
        }
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn head_map_wait_kill_switch_restores_normal_compute_policy() {
        let timeout = Duration::from_secs(42);
        let mut compiler = Compiler::with_timeout(1, Duration::ZERO, timeout);
        assert_eq!(compiler.blocking_timeout(Priority::HeadMap), Some(timeout));
        assert_eq!(
            head_map_wait(Some(OsStr::new("1")), timeout),
            Some(timeout)
        );
        compiler.head_map_wait = head_map_wait(Some(OsStr::new("0")), compiler.shared.timeout);
        assert_eq!(compiler.head_map_wait, None);
        let cache = PipelineCache::default();
        let head = *blake3::hash(b"61e54e90adccaf6a").as_bytes();
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel();
        cache.prewarm([0; 32], &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(0)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        cache.prewarm(head, &compiler, true, || {
            Ok(Prepared::Compile(None, Box::new(|| Ok(1))))
        });
        let state = compiler.shared.state.lock().unwrap();
        assert!(state.head_map_jobs.is_empty());
        assert_eq!(state.compute_prewarm_jobs.len(), 1);
        drop(state);
        let reply = cache.0.lock().unwrap()[&head].reply.clone();
        thread::scope(|scope| {
            let began = Instant::now();
            let live = scope
                .spawn(|| cache.request_blocking(head, &compiler, || panic!("duplicate head map")));
            let deadline = began + Duration::from_secs(5);
            while reply.blocking_deadline.get().is_none() {
                assert!(Instant::now() < deadline, "live wait did not start");
                thread::yield_now();
            }
            assert!(*reply.blocking_deadline.get().unwrap() >= began + compiler.shared.timeout);
            release.send(()).unwrap();
            assert_eq!(*live.join().unwrap().unwrap(), 1);
        });
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn observes_each_live_variant_once_even_if_prewarmed_or_pending() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::default();
        let (release, compiling) = mpsc::channel();
        cache.prewarm(1, &compiler, false, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    compiling.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(17)
                }),
            ))
        });
        cache.prewarm(2, &compiler, false, || Ok(Prepared::Hit(23)));
        let observed = AtomicUsize::new(0);
        let observe = || {
            observed.fetch_add(1, Ordering::Relaxed);
        };
        let unexpected = || panic!("duplicate job");
        for _ in 0..2 {
            assert_eq!(
                cache.request_observed(1, &compiler, Priority::Graphics, observe, unexpected),
                Err(Unavailable::Pending),
            );
            assert_eq!(observed.load(Ordering::Relaxed), 1);
        }
        assert_eq!(*cache.request_observed(2, &compiler, Priority::Graphics, observe, unexpected).unwrap(), 23);
        assert_eq!(observed.load(Ordering::Relaxed), 2);
        let prepare = || {
            assert_eq!(observed.load(Ordering::Relaxed), 3);
            Ok(Prepared::Hit(25))
        };
        assert_eq!(*cache.request_observed(3, &compiler, Priority::Graphics, observe, prepare).unwrap(), 25);
        release.send(()).unwrap();
        assert_eq!(*completed(&cache, &compiler, 1), 17);
        assert_eq!(*cache.request_observed(1, &compiler, Priority::Graphics, observe, unexpected).unwrap(), 17);
        assert_eq!(observed.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn a_speculative_request_leaves_the_live_observation() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::default();
        assert_eq!(
            cache.request_nowait(1, &compiler, || Ok(Prepared::Hit(17))).unwrap_err(),
            Unavailable::Pending,
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match cache.request_nowait(1, &compiler, || panic!("duplicate job")) {
                Ok(v) => {
                    assert_eq!(*v, 17);
                    break;
                }
                Err(Unavailable::Pending) if Instant::now() < deadline => thread::yield_now(),
                other => panic!("unexpected nowait outcome: {other:?}"),
            }
        }
        let observed = AtomicUsize::new(0);
        let observe = || {
            observed.fetch_add(1, Ordering::Relaxed);
        };
        for _ in 0..2 {
            let value = cache.request_observed(1, &compiler, Priority::Graphics, observe, || panic!("duplicate job"));
            assert_eq!(*value.unwrap(), 17);
            assert_eq!(observed.load(Ordering::Relaxed), 1);
        }
        assert_eq!(*cache.request_nowait(1, &compiler, || panic!("duplicate job")).unwrap(), 17);
        assert_eq!(observed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn concurrent_requests_compile_one_pipeline() {
        let compiler = Compiler::new(4, Duration::ZERO);
        let cache = PipelineCache::default();
        let (release, compiling) = mpsc::channel();
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::clone(&calls);
        assert_eq!(
            cache.request(1, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    started.fetch_add(1, Ordering::Relaxed);
                    compiling.recv().unwrap();
                    Ok(17)
                })
            ))),
            Err(Unavailable::Pending)
        );

        let clients = Barrier::new(9);
        thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    clients.wait();
                    assert_eq!(
                        cache.request(1, &compiler, || panic!("duplicate job")),
                        Err(Unavailable::Pending)
                    );
                    clients.wait();
                });
            }
            clients.wait();
            clients.wait();
            release.send(()).unwrap();
        });
        let pipeline = completed(&cache, &compiler, 1);
        assert_eq!(*pipeline, 17);
        assert!(Arc::ptr_eq(&pipeline, &completed(&cache, &compiler, 1)));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_burst_finishes_faster_with_four_workers() {
        fn burst(workers: usize) -> (Duration, usize) {
            let compiler = Compiler::new(workers, Duration::ZERO);
            let cache = PipelineCache::default();
            let active = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            for key in 0..8 {
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let _ = cache.request(key, &compiler, || {
                    Ok(Prepared::Compile(
                        None,
                        Box::new(move || {
                            peak.fetch_max(
                                active.fetch_add(1, Ordering::Relaxed) + 1,
                                Ordering::Relaxed,
                            );
                            thread::sleep(Duration::from_millis(50));
                            active.fetch_sub(1, Ordering::Relaxed);
                            Ok(key)
                        }),
                    ))
                });
            }
            for key in 0..8 {
                assert_eq!(*completed(&cache, &compiler, key), key);
            }
            (start.elapsed(), peak.load(Ordering::Relaxed))
        }

        let (serial, serial_peak) = burst(1);
        let (parallel, parallel_peak) = burst(4);
        assert_eq!(serial_peak, 1);
        assert_eq!(parallel_peak, 4);
        assert!(
            parallel < serial,
            "parallel {parallel:?}, serial {serial:?}"
        );
    }

    #[test]
    fn graphics_shader_runs_while_archives_open_in_parallel() {
        use super::super::metal_shader_worker::Lane;

        let mut compiler = Compiler::new(1, Duration::ZERO);
        compiler.shaders = ShaderWorkers::new(1);
        let watchdog = Duration::from_secs(5);
        let (release_first, first) = mpsc::channel::<()>();
        let (release_second, second) = mpsc::channel::<()>();
        let gates = [Mutex::new(first), Mutex::new(second)];
        let (opened, opening) = mpsc::channel();
        compiler.preload_archives(0..2usize, move |shard| {
            opened.send(shard).unwrap();
            gates[shard].lock().unwrap().recv_timeout(watchdog).unwrap();
        });
        let first = opening.recv_timeout(watchdog).unwrap();
        let second = opening.recv_timeout(watchdog).unwrap();
        assert_ne!(first, second);

        let (ran, shader) = mpsc::channel();
        compiler.shaders
            .enqueue(None, Lane::Graphics, vec![], move || ran.send(()).is_ok())
            .unwrap();
        shader.recv_timeout(watchdog).unwrap();
        release_first.send(()).unwrap();
        release_second.send(()).unwrap();
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn mesh_preparation_can_overlap_even_for_the_same_archive_shard() {
        // Two prewarms run at once only with a third worker kept for live work.
        let compiler = Compiler::new(3, Duration::ZERO);
        let cache = PipelineCache::default();
        let (begun, received) = std::sync::mpsc::channel();
        let (resume, held) = std::sync::mpsc::channel();
        let first = begun.clone();
        cache.prewarm(1, &compiler, false, || Ok(Prepared::Compile(graphics_archive_slot(0, true), Box::new(move || {
            first.send(1).unwrap();
            held.recv().unwrap();
            Ok(1)
        }))));
        cache.prewarm(2, &compiler, false, || Ok(Prepared::Compile(graphics_archive_slot(0, true), Box::new(move || {
            begun.send(2).unwrap();
            Ok(2)
        }))));
        let mut starts = [received.recv_timeout(Duration::from_secs(5)).unwrap(), received.recv_timeout(Duration::from_secs(5)).unwrap()];
        starts.sort();
        assert_eq!(starts, [1, 2]);
        resume.send(()).unwrap();
        assert_eq!(*completed(&cache, &compiler, 1), 1);
    }

    #[test]
    fn ready_mesh_prewarm_is_reused_with_no_frame_budget() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::default();
        cache.prewarm(1, &compiler, false, || Ok(Prepared::Compile(None, Box::new(|| Ok(47)))));
        completed(&cache, &compiler, 1);
        let mesh = cache.request_observed(1, &compiler, Priority::Mesh, || {}, || panic!("duplicate mesh compile"));
        assert_eq!(*mesh.unwrap(), 47);
    }

    #[test]
    fn quality_draw_waits_for_its_pipeline_even_when_the_frame_budget_is_spent() {
        let mut compiler = Compiler::new(1, Duration::ZERO);
        compiler.wait_for_graphics = true;
        for priority in [Priority::Mesh, Priority::Graphics, Priority::ScreenPass] {
            let cache = PipelineCache::default();
            let (started, running) = mpsc::channel();
            let (release, gate) = mpsc::channel();
            thread::scope(|scope| {
                let draw = scope.spawn(|| cache.request_observed(1, &compiler, priority, || {}, || {
                    Ok(Prepared::Compile(None, Box::new(move || {
                        started.send(()).unwrap();
                        gate.recv_timeout(Duration::from_secs(5)).map_err(|e| e.to_string())?;
                        Ok(47)
                    })))
                }));
                running.recv_timeout(Duration::from_secs(5)).unwrap();
                release.send(()).unwrap();
                assert_eq!(*draw.join().unwrap().unwrap(), 47);
            });
        }
    }

    #[test]
    fn quality_draw_can_time_out_without_async_graphics() {
        let mut compiler = Compiler::with_timeout(0, Duration::ZERO, Duration::from_millis(50));
        compiler.wait_for_graphics = true;
        let cache = PipelineCache::default();
        let (release, gate) = mpsc::channel();
        assert_eq!(
            cache.request(1, &compiler, || Ok(Prepared::Compile(None, Box::new(move || {
                gate.recv_timeout(Duration::from_secs(5)).map_err(|error| error.to_string())?;
                Ok(47)
            })))),
            Err(Unavailable::TimedOut),
        );
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match cache.request(1, &compiler, || panic!("duplicate compile")) {
                Ok(value) => {
                    assert_eq!(*value, 47);
                    break;
                }
                Err(Unavailable::TimedOut) if Instant::now() < deadline => thread::yield_now(),
                outcome => panic!("late quality compile did not complete: {outcome:?}"),
            }
        }
    }

    #[test]
    fn quality_draw_leaves_a_blocked_queue_and_recovers_on_the_next_frame() {
        let mut compiler = Compiler::new(1, Duration::ZERO);
        compiler.wait_for_graphics = true;
        let compute = PipelineCache::<_, u32>::default();
        let graphics = PipelineCache::default();
        let watchdog = Duration::from_secs(5);
        let (started, running) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let (finished, outcome) = mpsc::channel();
        thread::scope(|scope| {
            let compiler = &compiler;
            let compute = &compute;
            let graphics = &graphics;
            scope.spawn(move || {
                assert_eq!(compute.request_blocking(1, compiler, || {
                    Ok(Prepared::Compile(None, Box::new(move || {
                        started.send(()).unwrap();
                        gate.recv_timeout(watchdog).unwrap();
                        Err("MTLCompilerService interrupted".into())
                    })))
                }), Err(Unavailable::CompilerService));
            });
            running.recv_timeout(watchdog).unwrap();
            scope.spawn(move || {
                finished.send(graphics.request(2, compiler, || {
                    Ok(Prepared::Compile(None, Box::new(|| Ok(47))))
                })).unwrap();
            });
            let (state, _) = compiler.shared.work.wait_timeout_while(
                compiler.shared.state.lock().unwrap(),
                watchdog,
                |state| state.graphics_jobs.is_empty(),
            ).unwrap();
            assert!(!state.graphics_jobs.is_empty());
            drop(state);
            release.send(()).unwrap();
            assert_eq!(outcome.recv_timeout(watchdog).unwrap(), Err(Unavailable::CompilerService));
        });
        compiler.begin_frame(1);
        assert_eq!(*graphics.request(2, &compiler, || panic!("duplicate compile")).unwrap(), 47);
    }

    #[test]
    fn slow_mesh_defers_at_the_frame_budget_and_finishes_on_a_worker() {
        for workers in [1, 0] {
            for budget in [Duration::from_millis(20), Duration::ZERO] {
                let compiler = Compiler::new(workers, budget);
                let cache = PipelineCache::default();
                let (release, gate) = mpsc::channel();
                let start = Instant::now();
                let mesh = cache.request_observed(1, &compiler, Priority::Mesh, || {}, || {
                    Ok(Prepared::Compile(None, Box::new(move || {
                        gate.recv_timeout(Duration::from_secs(2)).map_err(|e| e.to_string())?;
                        Ok(47)
                    })))
                });
                assert_eq!(mesh, Err(Unavailable::Pending));
                assert!(start.elapsed() < FIRST_WAIT);
                let remaining = compiler.shared.state.lock().unwrap().frame.remaining;
                assert_eq!(remaining, Duration::ZERO);
                release.send(()).unwrap();
                assert_eq!(*completed(&cache, &compiler, 1), 47);
            }
        }
    }

    #[test]
    fn deferred_graphics_polls_across_frames_and_observes_completion() {
        let budget = FIRST_WAIT;
        let compiler = Compiler::new(1, budget);
        let cache = PipelineCache::default();
        let (release, gate) = mpsc::channel();
        cache.prewarm(1, &compiler, false, || {
            Ok(Prepared::Compile(None, Box::new(move || {
                gate.recv_timeout(Duration::from_secs(5)).map_err(|e| e.to_string())?;
                Ok(17)
            })))
        });
        let draw = || cache.request(1, &compiler, || panic!("duplicate graphics compile"));
        assert_eq!(draw(), Err(Unavailable::Pending));
        let remaining = compiler.shared.state.lock().unwrap().frame.remaining;
        assert_eq!(remaining, Duration::ZERO);
        let retries = Instant::now();
        for frame in 1..=3 {
            compiler.begin_frame(frame);
            assert_eq!(draw(), Err(Unavailable::Pending));
            assert_eq!(draw(), Err(Unavailable::Pending));
            let remaining = compiler.shared.state.lock().unwrap().frame.remaining;
            assert_eq!(remaining, budget);
        }
        assert!(retries.elapsed() < FIRST_WAIT);
        release.send(()).unwrap();
        // Synchronize with publication before issuing another draw in this frame.
        cache.request_blocking(1, &compiler, || panic!("duplicate graphics compile")).unwrap();
        assert_eq!(*draw().unwrap(), 17);
    }

    #[test]
    fn budget_is_shared_by_a_frame_and_deferred_results_are_reused() {
        let budget = Duration::from_millis(40);
        let compiler = Compiler::new(3, budget);
        let cache = PipelineCache::default();
        let (release, compiling) = mpsc::channel();
        let start = Instant::now();
        assert_eq!(
            cache.request(1, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    compiling.recv().unwrap();
                    Ok(10)
                })
            ))),
            Err(Unavailable::Pending)
        );
        assert!(start.elapsed() >= budget);

        let (release_second, compiling_second) = mpsc::channel();
        assert_eq!(
            cache.request(2, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    compiling_second.recv().unwrap();
                    Ok(20)
                })
            ))),
            Err(Unavailable::Pending)
        );
        compiler.begin_frame(1);
        assert_eq!(
            *cache
                .request(3, &compiler, || Ok(Prepared::Compile(
                    None,
                    Box::new(|| Ok(30))
                )))
                .unwrap(),
            30
        );
        release.send(()).unwrap();
        release_second.send(()).unwrap();
        assert_eq!(*completed(&cache, &compiler, 1), 10);
        assert_eq!(*completed(&cache, &compiler, 2), 20);
    }

    #[test]
    fn paused_graphics_jobs_count_only_while_graphics_are_blocked() {
        let compiler = Compiler::new(0, Duration::from_secs(1));
        let job = || Job { reply_id: 0, shard: None, label: String::new(), prewarm: false, run: Box::new(|| true) };
        {
            let mut state = compiler.shared.state.lock().unwrap();
            for priority in Priority::ORDER {
                state.queue(priority).push_back(job());
            }
            state.screen_jobs.push_back(job());
        }
        // Not blocked: nothing is paused.
        assert_eq!(compiler.paused_graphics_jobs(), 0);
        compiler.shared.state.lock().unwrap().frame.blocked = true;
        // Screen (2), graphics, lookahead and graphics prewarm; compute jobs still run.
        assert_eq!(compiler.paused_graphics_jobs(), 5);
        // A new title frame resumes them.
        compiler.begin_frame(1);
        assert_eq!(compiler.paused_graphics_jobs(), 0);
        let mut state = compiler.shared.state.lock().unwrap();
        for priority in Priority::ORDER {
            state.queue(priority).clear();
        }
    }

    #[test]
    fn a_compiler_service_failure_blocks_this_frame_and_can_retry() {
        let compiler = Compiler::new(1, Duration::from_secs(1));
        let cache = PipelineCache::default();
        let failing = || {
            Ok(Prepared::Compile(
                None,
                Box::new(|| Err("MTLCompilerService: connection interrupted".into())),
            ))
        };
        assert_eq!(
            cache.request(1, &compiler, failing),
            Err(Unavailable::CompilerService)
        );
        assert_eq!(
            cache.request(1, &compiler, || panic!("retried this frame")),
            Err(Unavailable::CompilerService)
        );
        assert_eq!(
            cache.request(2, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(|| panic!("compiled while blocked"))
            ))),
            Err(Unavailable::CompilerService)
        );
        assert_eq!(
            *cache
                .request(3, &compiler, || Ok(Prepared::Hit(30)))
                .unwrap(),
            30
        );

        compiler.begin_frame(1);
        for key in [1, 2] {
            assert_eq!(
                *cache
                    .request(key, &compiler, || Ok(Prepared::Compile(
                        None,
                        Box::new(move || Ok(key * 10))
                    )))
                    .unwrap(),
                key * 10
            );
        }
        assert!(!compiler_service_error(
            "Fragment input mismatches vertex shader output type"
        ));
    }

    #[test]
    fn compute_waits_past_the_first_wait_and_frame_budget() {
        let compiler = Compiler::new(2, Duration::from_millis(20));
        let graphics = PipelineCache::default();
        let (release, compiling) = mpsc::channel();
        assert_eq!(
            graphics.request(1, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    compiling.recv().unwrap();
                    Ok(10)
                })
            ))),
            Err(Unavailable::Pending)
        );
        let compute = PipelineCache::default();
        thread::scope(|scope| {
            let (started, running) = mpsc::channel();
            let compute = &compute;
            let compiler = &compiler;
            let first = scope.spawn(move || {
                compute.request_blocking(1, compiler, || {
                    Ok(Prepared::Compile(
                        None,
                        Box::new(move || {
                            started.send(()).unwrap();
                            thread::sleep(FIRST_WAIT + Duration::from_millis(25));
                            Ok(20)
                        }),
                    ))
                })
            });
            running.recv_timeout(Duration::from_secs(5)).unwrap();
            let second =
                compute.request_blocking(1, compiler, || panic!("duplicate compute compile"));
            assert_eq!(*second.unwrap(), 20);
            assert_eq!(*first.join().unwrap().unwrap(), 20);
        });
        release.send(()).unwrap();
        assert_eq!(*completed(&graphics, &compiler, 1), 10);
    }

    #[test]
    fn queued_compute_runs_before_queued_graphics() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let graphics = PipelineCache::default();
        let compute = PipelineCache::default();
        let watchdog = Duration::from_secs(5);
        thread::scope(|scope| {
            let (release, hold_worker) = mpsc::channel();
            let (started, running) = mpsc::channel();
            assert_eq!(
                graphics.request(MAX_QUEUED, &compiler, || Ok(Prepared::Compile(
                    None,
                    Box::new(move || {
                        started.send(()).unwrap();
                        hold_worker.recv_timeout(watchdog).unwrap();
                        Ok(MAX_QUEUED)
                    })
                ))),
                Err(Unavailable::Pending)
            );
            running.recv_timeout(watchdog).unwrap();

            let (started, order) = mpsc::channel();
            for key in 0..MAX_QUEUED {
                let started = started.clone();
                assert_eq!(
                    graphics.request(key, &compiler, || Ok(Prepared::Compile(
                        None,
                        Box::new(move || {
                            started.send(key).unwrap();
                            Ok(key)
                        })
                    ))),
                    Err(Unavailable::Pending)
                );
            }

            let compute = &compute;
            let compiler = &compiler;
            let request = scope.spawn(move || {
                compute.request_blocking(1, compiler, || {
                    Ok(Prepared::Compile(
                        None,
                        Box::new(move || {
                            started.send(MAX_QUEUED).unwrap();
                            Ok(42)
                        }),
                    ))
                })
            });
            let state = compiler.shared.state.lock().unwrap();
            let (state, _) = compiler
                .shared
                .work
                .wait_timeout_while(state, watchdog, |state| state.blocking_jobs.is_empty())
                .unwrap();
            let compute_queued = !state.blocking_jobs.is_empty();
            drop(state);
            assert!(compute_queued);
            assert_eq!(
                compute.request_blocking(2, compiler, || Ok(Prepared::Compile(
                    None,
                    Box::new(|| Ok(43))
                ))),
                Err(Unavailable::QueueFull)
            );

            release.send(()).unwrap();
            for expected in [MAX_QUEUED, 0, 1] {
                assert_eq!(order.recv_timeout(watchdog).unwrap(), expected);
            }
            assert_eq!(*request.join().unwrap().unwrap(), 42);
            assert_eq!(
                *completed(&graphics, compiler, MAX_QUEUED - 1),
                MAX_QUEUED - 1
            );
            assert_eq!(
                *compute
                    .request_blocking(2, compiler, || Ok(Prepared::Compile(
                        None,
                        Box::new(|| Ok(43))
                    )))
                    .unwrap(),
                43
            );
        });
    }

    #[test]
    fn blocking_compute_times_out_while_its_worker_is_stalled() {
        for workers in [0, 1] {
            let compiler =
                Compiler::with_timeout(workers, Duration::ZERO, Duration::from_millis(50));
            let cache = PipelineCache::default();
            let watchdog = Duration::from_secs(5);
            thread::scope(|scope| {
                let (started, running) = mpsc::channel();
                let (release, hold_worker) = mpsc::channel();
                let (finished, outcome) = mpsc::channel();
                let cache = &cache;
                let compiler = &compiler;
                scope.spawn(move || {
                    let result = cache.request_blocking(1, compiler, || {
                        Ok(Prepared::Compile(
                            None,
                            Box::new(move || {
                                started.send(()).unwrap();
                                hold_worker.recv().unwrap();
                                Ok(42)
                            }),
                        ))
                    });
                    finished.send(result).unwrap();
                });
                running.recv_timeout(watchdog).unwrap();
                assert_eq!(
                    outcome.recv_timeout(watchdog).unwrap(),
                    Err(Unavailable::TimedOut)
                );
                assert_eq!(
                    cache.request_blocking(1, compiler, || panic!("duplicate compile")),
                    Err(Unavailable::TimedOut)
                );
                release.send(()).unwrap();
                let deadline = Instant::now() + watchdog;
                loop {
                    match cache.request_blocking(1, compiler, || panic!("duplicate compile")) {
                        Ok(value) => {
                            assert_eq!(*value, 42);
                            break;
                        }
                        Err(Unavailable::TimedOut) if Instant::now() < deadline => {
                            thread::sleep(Duration::from_millis(1));
                        }
                        outcome => panic!("late compile did not complete: {outcome:?}"),
                    }
                }
            });
        }
    }

    #[test]
    fn blocking_compute_retries_service_failures_once_per_frame() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::<_, u32>::default();
        for (frame, expected) in [
            (0, Unavailable::CompilerService),
            (1, Unavailable::CompilerService),
            (2, Unavailable::Refused),
        ] {
            compiler.begin_frame(frame);
            assert_eq!(
                cache.request_blocking(1, &compiler, || Ok(Prepared::Compile(
                    None,
                    Box::new(|| { Err("MTLCompilerService: connection interrupted".into()) })
                ))),
                Err(expected)
            );
            for _ in 0..3 {
                compiler.begin_frame(frame);
                assert_eq!(
                    cache.request_blocking(1, &compiler, || panic!("retried this frame")),
                    Err(expected)
                );
            }
        }
        compiler.begin_frame(3);
        assert_eq!(
            cache.request_blocking(1, &compiler, || panic!("retried refused key")),
            Err(Unavailable::Refused)
        );
    }

    #[test]
    fn three_compiler_service_failures_refuse_the_key_in_worker_and_sync_modes() {
        for workers in [0, 1] {
            let compiler = Compiler::new(workers, Duration::from_secs(1));
            let cache = PipelineCache::default();
            for (frame, expected) in [
                Unavailable::CompilerService,
                Unavailable::CompilerService,
                Unavailable::Refused,
            ]
            .into_iter()
            .enumerate()
            {
                compiler.begin_frame(frame as u64);
                assert_eq!(
                    cache.request(1, &compiler, || Ok(Prepared::Compile(
                        None,
                        Box::new(|| { Err("compiler encountered an internal error".into()) })
                    ))),
                    Err(expected)
                );
            }
            for frame in 2..5 {
                compiler.begin_frame(frame);
                assert_eq!(
                    cache.request(1, &compiler, || panic!(
                        "permanently refused key was retried"
                    )),
                    Err(Unavailable::Refused)
                );
                assert_eq!(
                    *cache
                        .request(frame as usize, &compiler, || Ok(Prepared::Compile(
                            None,
                            Box::new(|| Ok(42))
                        )))
                        .unwrap(),
                    42
                );
            }
        }
    }

    #[test]
    fn a_graphics_compiler_failure_does_not_park_compute_work() {
        let compiler = Compiler::new(1, Duration::from_secs(1));
        let graphics = PipelineCache::<_, u32>::default();
        assert_eq!(
            graphics.request(1, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(|| { Err("MTLCompilerService: connection interrupted".into()) })
            ))),
            Err(Unavailable::CompilerService)
        );
        let compute = PipelineCache::default();
        assert_eq!(
            *compute
                .request_blocking(1, &compiler, || Ok(Prepared::Compile(
                    None,
                    Box::new(|| Ok(42))
                )))
                .unwrap(),
            42
        );
    }

    #[test]
    fn a_panicking_job_refuses_its_key_and_the_worker_keeps_running() {
        let compiler = Compiler::new(1, Duration::from_secs(1));
        let cache = PipelineCache::default();
        assert_eq!(
            cache.request(1, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(|| panic!("test compile panic"))
            ))),
            Err(Unavailable::Refused)
        );
        assert_eq!(
            *cache
                .request_blocking(2, &compiler, || Ok(Prepared::Compile(
                    None,
                    Box::new(|| Ok(42))
                )))
                .unwrap(),
            42
        );
    }

    #[test]
    fn blocking_and_screen_jobs_run_before_graphics_and_prewarm() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let graphics = PipelineCache::default();
        let compute = PipelineCache::default();
        let (release, released) = mpsc::channel();
        let (started, starting) = mpsc::channel();
        assert_eq!(
            graphics.request(0, &compiler, || Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(0)
                })
            ))),
            Err(Unavailable::Pending)
        );
        starting.recv_timeout(Duration::from_secs(5)).unwrap();

        let (report, order) = mpsc::channel();
        let prepare = |name| {
            let report = report.clone();
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    let _ = report.send(name);
                    Ok(1)
                }),
            ))
        };
        graphics.prewarm(5_002, &compiler, false, || prepare("screen pass"));
        for key in 1..=5_000 {
            graphics.prewarm(key, &compiler, false, || prepare("graphics prewarm"));
        }
        let reply = graphics.0.lock().unwrap()[&5_000].reply.clone();
        assert_eq!(
            reply.completion.get().unwrap().outcome,
            Err(Unavailable::QueueFull)
        );
        compute.prewarm(1, &compiler, true, || prepare("compute prewarm"));
        compute.prewarm(2, &compiler, true, || prepare("promoted compute"));
        assert_eq!(
            graphics.request(5_001, &compiler, || prepare("live graphics")),
            Err(Unavailable::Pending)
        );

        assert_eq!(
            graphics.request_observed(5_002, &compiler, Priority::ScreenPass, || {}, || panic!("duplicate screen PSO job")),
            Err(Unavailable::Pending),
        );

        thread::scope(|scope| {
            let blocking = scope.spawn(|| {
                compute.request_blocking(2, &compiler, || panic!("duplicate compute job"))
            });
            let promoted = compute.0.lock().unwrap()[&2].reply.clone();
            let deadline = Instant::now() + Duration::from_secs(5);
            while promoted.blocking_deadline.get().is_none() {
                assert!(Instant::now() < deadline, "live wait did not start");
                thread::yield_now();
            }
            release.send(()).unwrap();
            assert_eq!(*blocking.join().unwrap().unwrap(), 1);
        });

        let expected = [
            "promoted compute",
            "screen pass",
            "live graphics",
            "compute prewarm",
            "graphics prewarm",
        ];
        for expected in expected {
            assert_eq!(
                order.recv_timeout(Duration::from_secs(5)).unwrap(),
                expected
            );
        }
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn live_wait_starts_its_timeout_when_compute_prewarm_is_already_running() {
        let timeout = Duration::from_millis(25);
        let compiler = Compiler::with_timeout(1, Duration::ZERO, timeout);
        let compute = PipelineCache::default();
        let (release, released) = mpsc::channel();
        let (started, starting) = mpsc::channel();
        compute.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(12)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        let reply = compute.0.lock().unwrap()[&1].reply.clone();
        assert!(reply.blocking_deadline.get().is_none());
        thread::sleep(timeout);
        let attached = Instant::now();
        assert_eq!(
            compute.request_blocking(1, &compiler, || panic!("duplicate compute job")),
            Err(Unavailable::TimedOut)
        );
        assert!(*reply.blocking_deadline.get().unwrap() >= attached + timeout);
        release.send(()).unwrap();
        compiler.close();
        compiler.join_workers();
        assert_eq!(
            *reply
                .completion
                .get()
                .unwrap()
                .outcome
                .as_ref()
                .unwrap()
                .as_ref(),
            12
        );
    }

    /// The 60 s launch hang: a prewarm translating for minutes held its
    /// archive shard and parked every live pipeline of the shard.
    #[test]
    fn a_slow_translation_does_not_hold_its_archive_shard() {
        let compiler = Compiler::new(2, Duration::ZERO);
        let cache = PipelineCache::default();
        let slot = ARCHIVE_SHARDS + 3;
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        cache.prewarm(1, &compiler, false, || {
            Ok(Prepared::Compile(
                Some(slot),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(20)).unwrap();
                    let _archive = archive_phase(slot);
                    set_phase(Phase::Pso);
                    Ok(1)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(compiler.shared.state.lock().unwrap().active_shards[slot], 0);
        let _ = cache.request(2, &compiler, || {
            Ok(Prepared::Compile(
                Some(slot),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    let _archive = archive_phase(slot);
                    set_phase(Phase::Pso);
                    Ok(2)
                }),
            ))
        });
        assert_eq!(*completed(&cache, &compiler, 2), 2);
        release.send(()).unwrap();
        assert_eq!(*completed(&cache, &compiler, 1), 1);
        assert_eq!(compiler.shared.state.lock().unwrap().active_shards, [0; 2 * ARCHIVE_SHARDS]);
        compiler.close();
        compiler.join_workers();
    }

    /// b538852f58c99307 (CS_ScreenProbes_ActivateProbes) translating for
    /// minutes held its blocking dispatch for the whole 60 s compiler timeout
    /// on every boot without its translation cached: a blocking request waits
    /// for a translating job TRANSLATE_WAIT at most, later ones not at all, and
    /// the job's result still lands when it is done.
    #[test]
    fn a_blocking_request_stops_waiting_for_a_long_translation() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::default();
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    set_phase(Phase::Translate);
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(60)).unwrap();
                    Ok(1)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        // (as if it had been translating for TRANSLATE_WAIT already)
        compiler.shared.notes[0].lock().unwrap().phase_started = Instant::now().checked_sub(TRANSLATE_WAIT);
        let t0 = Instant::now();
        let outcome = cache.request_blocking(1, &compiler, || panic!("the prewarm is the build"));
        assert_eq!(outcome.err(), Some(Unavailable::TimedOut));
        let outcome = cache.request_blocking(1, &compiler, || panic!("the prewarm is the build"));
        assert_eq!(outcome.err(), Some(Unavailable::TimedOut));
        assert!(t0.elapsed() < Duration::from_secs(5), "waited {:?}", t0.elapsed());
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let value = loop {
            match cache.request_blocking(1, &compiler, || panic!("the prewarm is the build")) {
                Ok(value) => break value,
                Err(_) => assert!(Instant::now() < deadline, "the translation's result did not land"),
            }
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(*value, 1);
        compiler.close();
        compiler.join_workers();
    }

    /// A wait that gave up on a translating job is latched on the reply: once
    /// the job moved on to Msc (no longer `translating_past`), a second
    /// blocking request still returns `TimedOut` at once instead of waiting
    /// out the rest of the first request's 60 s deadline.
    #[test]
    fn a_translate_timeout_is_latched_after_the_job_leaves_translate() {
        let compiler = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::default();
        let (started, starting) = mpsc::channel();
        let (to_msc, msc) = mpsc::channel::<()>();
        let (in_msc, entered_msc) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    set_phase(Phase::Translate);
                    started.send(()).unwrap();
                    msc.recv_timeout(Duration::from_secs(60)).unwrap();
                    set_phase(Phase::Msc);
                    in_msc.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(60)).unwrap();
                    Ok(1)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        compiler.shared.notes[0].lock().unwrap().phase_started = Instant::now().checked_sub(TRANSLATE_WAIT);
        let outcome = cache.request_blocking(1, &compiler, || panic!("the prewarm is the build"));
        assert_eq!(outcome.err(), Some(Unavailable::TimedOut));
        to_msc.send(()).unwrap();
        entered_msc.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(compiler.shared.notes[0].lock().unwrap().phase, Phase::Msc);
        let t0 = Instant::now();
        let outcome = cache.request_blocking(1, &compiler, || panic!("the prewarm is the build"));
        assert_eq!(outcome.err(), Some(Unavailable::TimedOut));
        assert!(t0.elapsed() < Duration::from_secs(1), "waited {:?}", t0.elapsed());
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let value = loop {
            match cache.request_blocking(1, &compiler, || panic!("the prewarm is the build")) {
                Ok(value) => break value,
                Err(_) => assert!(Instant::now() < deadline, "the job's result did not land"),
            }
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(*value, 1);
        compiler.close();
        compiler.join_workers();
    }

    /// A job still translating (or stuck in a Metal call) at shutdown never
    /// holds the join step past its deadline: idle workers are joined, a busy
    /// one is left to the process exit and counted.
    #[test]
    fn shutdown_joins_idle_workers_and_leaves_a_busy_one() {
        let idle = Compiler::new(2, Duration::ZERO);
        let cache = PipelineCache::default();
        cache.prewarm(1, &idle, true, || Ok(Prepared::Compile(None, Box::new(|| Ok(1)))));
        assert_eq!(*completed(&cache, &idle, 1), 1);
        idle.close();
        assert_eq!(idle.join_workers_until(Instant::now() + Duration::from_secs(5)), 0);

        let busy = Compiler::new(1, Duration::ZERO);
        let cache = PipelineCache::default();
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        cache.prewarm(1, &busy, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    set_phase(Phase::Translate);
                    started.send(()).unwrap();
                    let _ = released.recv_timeout(Duration::from_secs(20));
                    Ok(1)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        busy.close();
        let t0 = Instant::now();
        assert_eq!(busy.join_workers_until(Instant::now() + Duration::from_millis(100)), 1);
        assert!(t0.elapsed() < Duration::from_secs(5), "waited {:?}", t0.elapsed());
        release.send(()).unwrap();
    }

    #[test]
    fn the_archive_phase_defers_jobs_of_its_shard_only() {
        let compiler = Compiler::new(3, Duration::ZERO);
        let cache = PipelineCache::default();
        let slot = 5;
        let (held, holding) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                Some(slot),
                Box::new(move || {
                    let _archive = archive_phase(slot);
                    set_phase(Phase::Pso);
                    held.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(20)).unwrap();
                    Ok(1)
                }),
            ))
        });
        holding.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(compiler.shared.state.lock().unwrap().active_shards[slot], 1);
        let (ran, running) = mpsc::channel();
        let same = ran.clone();
        cache.prewarm(2, &compiler, true, || {
            Ok(Prepared::Compile(Some(slot), Box::new(move || {
                same.send(2).unwrap();
                Ok(2)
            })))
        });
        cache.prewarm(3, &compiler, true, || {
            Ok(Prepared::Compile(Some(slot + 1), Box::new(move || {
                ran.send(3).unwrap();
                Ok(3)
            })))
        });
        assert_eq!(running.recv_timeout(Duration::from_secs(5)).unwrap(), 3);
        assert!(running.recv_timeout(Duration::from_millis(100)).is_err());
        release.send(()).unwrap();
        assert_eq!(running.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
        assert_eq!(compiler.shared.state.lock().unwrap().active_shards[slot], 0);
        compiler.close();
        compiler.join_workers();
    }

    /// Our own translation past the timeout is reported with its job and
    /// phase but leaves graphics unblocked; the Metal phase restarts the
    /// timeout and, past it, blocks the frame's graphics as before.
    #[test]
    fn only_the_metal_phase_past_its_timeout_blocks_graphics() {
        let timeout = Duration::from_millis(50);
        let compiler = Compiler::with_timeout(1, Duration::ZERO, timeout);
        let cache = PipelineCache::default();
        let (enter, phases) = mpsc::channel::<Option<Phase>>();
        let (entered, entering) = mpsc::channel();
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    describe_job(|| "compute=3e25bd90f7b8c2ab".into());
                    while let Some(phase) = phases.recv_timeout(Duration::from_secs(20)).unwrap() {
                        set_phase(phase);
                        entered.send(()).unwrap();
                    }
                    Ok(1)
                }),
            ))
        });
        enter.send(Some(Phase::Translate)).unwrap();
        entering.recv_timeout(Duration::from_secs(5)).unwrap();
        thread::sleep(2 * timeout);
        {
            let mut state = compiler.shared.state.lock().unwrap();
            compiler.shared.check_timeouts(&mut state);
            assert!(!state.frame.blocked);
            assert!(state.deadlines[0].is_none());
            let note = compiler.shared.notes[0].lock().unwrap();
            assert_eq!(note.phase, Phase::Translate);
            assert_eq!(note.label, "key=1 compute=3e25bd90f7b8c2ab");
        }
        enter.send(Some(Phase::Pso)).unwrap();
        entering.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(compiler.shared.state.lock().unwrap().deadlines[0].is_some());
        thread::sleep(2 * timeout);
        {
            let mut state = compiler.shared.state.lock().unwrap();
            compiler.shared.check_timeouts(&mut state);
            assert!(state.frame.blocked);
        }
        enter.send(None).unwrap();
        let reply = cache.0.lock().unwrap()[&1].reply.clone();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !reply.succeeded() {
            assert!(Instant::now() < deadline, "the job did not finish");
            thread::yield_now();
        }
        compiler.close();
        compiler.join_workers();
        assert_eq!(compiler.shared.notes[0].lock().unwrap().phase, Phase::Compile);
    }

    /// Closing while one job translates, one is in its archive phase and one
    /// waits for that archive: queued work is refused, the running jobs
    /// finish, the workers join, and no shard stays marked.
    #[test]
    fn closing_while_jobs_translate_or_wait_for_a_shard() {
        let compiler = Compiler::new(3, Duration::ZERO);
        let cache = PipelineCache::default();
        let slot = 2;
        let archive = Arc::new(Mutex::new(()));
        let (started, starting) = mpsc::channel();
        let (finished, finishing) = mpsc::channel();

        let (go_waiter, waiter_go) = mpsc::channel::<()>();
        let (waiter_archive, waiter_started, waiter_finished) = (Arc::clone(&archive), started.clone(), finished.clone());
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                Some(slot),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    waiter_started.send("waiter").unwrap();
                    waiter_go.recv_timeout(Duration::from_secs(20)).unwrap();
                    let _phase = archive_phase(slot);
                    let _archive = waiter_archive.lock().unwrap();
                    set_phase(Phase::Pso);
                    waiter_finished.send("waiter").unwrap();
                    Ok(1)
                }),
            ))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), "waiter");

        let (release_holder, holder_release) = mpsc::channel::<()>();
        let (holder_archive, holder_started, holder_finished) = (Arc::clone(&archive), started.clone(), finished.clone());
        cache.prewarm(2, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    let _phase = archive_phase(slot);
                    let _archive = holder_archive.lock().unwrap();
                    set_phase(Phase::Pso);
                    holder_started.send("holder").unwrap();
                    holder_release.recv_timeout(Duration::from_secs(20)).unwrap();
                    holder_finished.send("holder").unwrap();
                    Ok(2)
                }),
            ))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), "holder");
        go_waiter.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !compiler.shared.notes.iter().any(|note| note.lock().unwrap().phase == Phase::ShardWait) {
            assert!(Instant::now() < deadline, "the second job did not wait for the shard");
            thread::yield_now();
        }
        assert_eq!(compiler.shared.state.lock().unwrap().active_shards[slot], 2);

        // Two prewarms fill the prewarm workers; the third worker is live.
        let (release_translator, translator_release) = mpsc::channel::<()>();
        let (translator_started, translator_finished) = (started.clone(), finished.clone());
        let _ = cache.request(3, &compiler, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    set_phase(Phase::Translate);
                    translator_started.send("translator").unwrap();
                    translator_release.recv_timeout(Duration::from_secs(20)).unwrap();
                    translator_finished.send("translator").unwrap();
                    Ok(3)
                }),
            ))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), "translator");
        let queued = finished.clone();
        cache.prewarm(4, &compiler, true, || {
            Ok(Prepared::Compile(Some(slot), Box::new(move || {
                queued.send("unexpected").unwrap();
                Ok(4)
            })))
        });

        compiler.close();
        assert_eq!(
            cache.request_blocking(4, &compiler, || panic!("duplicate PSO")),
            Err(Unavailable::Refused)
        );
        release_translator.send(()).unwrap();
        release_holder.send(()).unwrap();
        compiler.join_workers();
        let mut stopped = finishing.try_iter().collect::<Vec<_>>();
        stopped.sort_unstable();
        assert_eq!(stopped, ["holder", "translator", "waiter"]);
        let state = compiler.shared.state.lock().unwrap();
        assert_eq!(state.active_shards, [0; 2 * ARCHIVE_SHARDS]);
        assert_eq!(state.active_prewarms, 0);
        assert_eq!(state.active_prewarm_shards, [0; 2 * ARCHIVE_SHARDS]);
    }

    /// Astra P1: two prewarms stuck behind one pixel variant (a shared
    /// `OnceLock`) or in a long translation must not take every worker, so
    /// an unrelated live pipeline never waits for its 60 s timeout.
    #[test]
    fn prewarms_leave_a_worker_for_live_pipelines() {
        let compiler = Compiler::new(2, Duration::ZERO);
        let cache = PipelineCache::default();
        let slot = ARCHIVE_SHARDS + 1;
        let variant = Arc::new(OnceLock::<usize>::new());
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();

        let (first_variant, first_started) = (Arc::clone(&variant), started.clone());
        cache.prewarm(1, &compiler, false, || {
            Ok(Prepared::Compile(
                Some(slot),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    first_started.send(1).unwrap();
                    let value = *first_variant.get_or_init(|| {
                        released.recv_timeout(Duration::from_secs(20)).unwrap();
                        7
                    });
                    Ok(value)
                }),
            ))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
        // A distinct PSO with the same pixel variant and shard.
        let (second_variant, second_started) = (Arc::clone(&variant), started.clone());
        cache.prewarm(2, &compiler, false, || {
            Ok(Prepared::Compile(
                Some(slot),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    second_started.send(2).unwrap();
                    Ok(*second_variant.get_or_init(|| unreachable!("the first prewarm owns the variant")))
                }),
            ))
        });
        // A distinct PSO of another shard, slow in its own translation.
        let (release_third, third_released) = mpsc::channel::<()>();
        let third_started = started.clone();
        cache.prewarm(3, &compiler, false, || {
            Ok(Prepared::Compile(
                Some(slot + 1),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    third_started.send(3).unwrap();
                    third_released.recv_timeout(Duration::from_secs(20)).unwrap();
                    Ok(3)
                }),
            ))
        });

        let live = Instant::now();
        let _ = cache.request(4, &compiler, || {
            Ok(Prepared::Compile(
                Some(slot + 2),
                Box::new(move || {
                    set_phase(Phase::Translate);
                    let _archive = archive_phase(slot + 2);
                    set_phase(Phase::Pso);
                    Ok(4)
                }),
            ))
        });
        assert_eq!(*completed(&cache, &compiler, 4), 4);
        assert!(live.elapsed() < Duration::from_secs(5), "live waited {:?}", live.elapsed());
        assert!(starting.recv_timeout(Duration::from_millis(100)).is_err(), "a second prewarm took the live worker");
        {
            let state = compiler.shared.state.lock().unwrap();
            assert_eq!(state.active_prewarms, 1);
            assert_eq!(state.active_prewarm_shards[slot], 1);
            assert!(!state.frame.blocked);
        }

        release.send(()).unwrap();
        release_third.send(()).unwrap();
        assert_eq!(*completed(&cache, &compiler, 1), 7);
        assert_eq!(*completed(&cache, &compiler, 2), 7);
        assert_eq!(*completed(&cache, &compiler, 3), 3);
        let mut later = starting.try_iter().collect::<Vec<_>>();
        later.sort_unstable();
        assert_eq!(later, [2, 3]);
        compiler.close();
        compiler.join_workers();
        let state = compiler.shared.state.lock().unwrap();
        assert_eq!(state.active_prewarms, 0);
        assert_eq!(state.active_prewarm_shards, [0; 2 * ARCHIVE_SHARDS]);
    }

    #[test]
    fn speculative_head_map_prewarm_leaves_a_worker_for_live_pipelines() {
        let compiler = Compiler::new(2, Duration::ZERO);
        let cache = PipelineCache::<[u8; 32], usize>::default();
        let ordinary = [1u8; 32];
        let live_key = [2u8; 32];
        let head_map = *head_map_key();
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();

        let ordinary_started = started.clone();
        cache.prewarm(ordinary, &compiler, true, || {
            Ok(Prepared::Compile(
                Some(0),
                Box::new(move || {
                    ordinary_started.send(1).unwrap();
                    released.recv_timeout(Duration::from_secs(20)).unwrap();
                    Ok(1)
                }),
            ))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), 1);

        // Speculative prewarm of the head-map shader lands in Priority::HeadMap
        // but must still count as speculative and leave worker #2 for live work.
        let hm_started = started.clone();
        cache.prewarm(head_map, &compiler, true, || {
            Ok(Prepared::Compile(
                Some(1),
                Box::new(move || {
                    hm_started.send(2).unwrap();
                    Ok(2)
                }),
            ))
        });
        assert!(
            starting.recv_timeout(Duration::from_millis(100)).is_err(),
            "speculative head-map prewarm took the reserved live worker"
        );

        // Unrelated live compute request completes immediately on worker #2.
        let t0 = Instant::now();
        let live = cache.request_blocking(live_key, &compiler, || {
            Ok(Prepared::Compile(Some(2), Box::new(|| Ok(3))))
        });
        assert_eq!(*live.unwrap(), 3);
        assert!(t0.elapsed() < Duration::from_secs(5));

        // Claiming the queued head-map job via a live request promotes it out
        // of speculative status so worker #2 runs it while the ordinary prewarm
        // is still blocked.
        let claimed = cache.request_blocking(head_map, &compiler, || {
            unreachable!("head-map job already queued")
        });
        assert_eq!(*claimed.unwrap(), 2);
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), 2);

        release.send(()).unwrap();
        let done = cache.request_blocking(ordinary, &compiler, || {
            unreachable!("ordinary prewarm already queued")
        });
        assert_eq!(*done.unwrap(), 1);
        compiler.close();
        compiler.join_workers();
    }

    /// With room for two prewarms, two of one shard still run one at a
    /// time (they would wait on one archive); another shard's runs.
    #[test]
    fn prewarms_of_one_shard_run_one_at_a_time() {
        let compiler = Compiler::new(3, Duration::ZERO);
        let cache = PipelineCache::default();
        let slot = 4;
        let (started, starting) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let first = started.clone();
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(Some(slot), Box::new(move || {
                first.send(1).unwrap();
                released.recv_timeout(Duration::from_secs(20)).unwrap();
                Ok(1)
            })))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
        let second = started.clone();
        cache.prewarm(2, &compiler, true, || {
            Ok(Prepared::Compile(Some(slot), Box::new(move || {
                second.send(2).unwrap();
                Ok(2)
            })))
        });
        cache.prewarm(3, &compiler, true, || {
            Ok(Prepared::Compile(Some(slot + 1), Box::new(move || {
                started.send(3).unwrap();
                Ok(3)
            })))
        });
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), 3);
        assert!(starting.recv_timeout(Duration::from_millis(100)).is_err());
        release.send(()).unwrap();
        assert_eq!(starting.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
        compiler.close();
        compiler.join_workers();
        let state = compiler.shared.state.lock().unwrap();
        assert_eq!(state.active_prewarms, 0);
        assert_eq!(state.active_prewarm_shards, [0; 2 * ARCHIVE_SHARDS]);
    }


    /// Astra P2: a mesh archive (no scheduler slot) still opening on another
    /// worker, or its mutex held by one, is a shard wait as `locked_archive`
    /// reports it: past the timeout it leaves graphics unblocked, and the
    /// Metal phase re-arms the timeout once the archive is held.
    #[test]
    fn a_slow_shard_wait_without_a_scheduler_slot_does_not_block_graphics() {
        let timeout = Duration::from_millis(50);
        let compiler = Compiler::with_timeout(1, Duration::ZERO, timeout);
        let cache = PipelineCache::default();
        let archive = Arc::new(Mutex::new(()));
        let held = archive.lock().unwrap();
        let (waiting, waits) = mpsc::channel();
        let job_archive = Arc::clone(&archive);
        cache.prewarm(1, &compiler, false, || {
            Ok(Prepared::Compile(
                graphics_archive_slot(0, true),
                Box::new(move || {
                    // `render_pso_with_archive`, then `locked_archive` for a mesh shard.
                    set_phase(Phase::Pso);
                    set_phase(Phase::ShardWait);
                    waiting.send(()).unwrap();
                    let _archive = job_archive.lock().unwrap();
                    set_phase(Phase::Pso);
                    Ok(1)
                }),
            ))
        });
        waits.recv_timeout(Duration::from_secs(5)).unwrap();
        thread::sleep(2 * timeout);
        {
            let mut state = compiler.shared.state.lock().unwrap();
            compiler.shared.check_timeouts(&mut state);
            assert!(!state.frame.blocked);
            assert!(state.deadlines[0].is_none());
            assert_eq!(state.active_shards, [0; 2 * ARCHIVE_SHARDS]);
            assert_eq!(compiler.shared.notes[0].lock().unwrap().phase, Phase::ShardWait);
        }
        drop(held);
        assert_eq!(*completed(&cache, &compiler, 1), 1);
        assert!(!compiler.shared.state.lock().unwrap().frame.blocked);
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn render_and_compute_with_the_same_shard_number_can_run_concurrently() {
        let compiler = Compiler::new(2, Duration::ZERO);
        let graphics = PipelineCache::default();
        let compute = PipelineCache::default();
        let (release, released) = mpsc::channel();
        let (started, starting) = mpsc::channel();
        assert_eq!(
            graphics.request(1, &compiler, || Ok(Prepared::Compile(
                Some(ARCHIVE_SHARDS + 3),
                Box::new(move || {
                    started.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(1)
                })
            ))),
            Err(Unavailable::Pending)
        );
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        let (compiled, done) = mpsc::channel();
        compute.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                Some(3),
                Box::new(move || {
                    compiled.send(()).unwrap();
                    Ok(2)
                }),
            ))
        });
        done.recv_timeout(Duration::from_secs(5)).unwrap();
        release.send(()).unwrap();
        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn closing_cancels_queued_work_and_joins_both_pools() {
        use super::super::metal_shader_worker::Lane;

        let mut compiler = Compiler::new(1, Duration::ZERO);
        compiler.shaders = ShaderWorkers::new(1);
        let cache = PipelineCache::default();
        let (started, starting) = mpsc::channel();
        let (release_shader, shader_release) = mpsc::channel();
        let (release_pso, pso_release) = mpsc::channel();
        let (finished, finishing) = mpsc::channel();
        let shader_started = started.clone();
        let shader_finished = finished.clone();
        compiler
            .shaders
            .enqueue(Some([1; 32]), Lane::Compute, vec![], move || {
                shader_started.send("shader").unwrap();
                shader_release.recv_timeout(Duration::from_secs(5)).unwrap();
                shader_finished.send("shader").unwrap();
                true
            })
            .unwrap();
        cache.prewarm(1, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    started.send("PSO").unwrap();
                    pso_release.recv_timeout(Duration::from_secs(5)).unwrap();
                    finished.send("PSO").unwrap();
                    Ok(1)
                }),
            ))
        });
        starting.recv_timeout(Duration::from_secs(5)).unwrap();
        starting.recv_timeout(Duration::from_secs(5)).unwrap();

        let (ran, running) = mpsc::channel();
        let ran_shader = ran.clone();
        let shader = compiler
            .shaders
            .enqueue(Some([2; 32]), Lane::Compute, vec![], move || {
                ran_shader.send("unexpected shader").unwrap();
                true
            })
            .unwrap();
        cache.prewarm(2, &compiler, true, || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    ran.send("unexpected PSO").unwrap();
                    Ok(2)
                }),
            ))
        });

        compiler.close();
        assert_eq!(
            cache.request_blocking(2, &compiler, || panic!("duplicate PSO")),
            Err(Unavailable::Refused)
        );
        assert!(
            compiler
                .shaders
                .enqueue(Some([3; 32]), Lane::Compute, vec![], || true)
                .is_none()
        );
        assert!(running.recv_timeout(Duration::from_secs(5)).is_err());
        release_shader.send(()).unwrap();
        release_pso.send(()).unwrap();
        compiler.join_workers();
        let mut stopped = finishing.try_iter().collect::<Vec<_>>();
        stopped.sort_unstable();
        assert_eq!(stopped, ["PSO", "shader"]);
        assert!(shader.get().is_none());
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires the victorymetal Wine bridge and a Metal device"]
    fn wine_metal_validates_all_worker_pipeline_kinds() {
        use victory_metal::render::{ColorDesc, MeshPipelineDesc};
        use victory_metal::{Device, sys};

        let device = Device::first().unwrap();
        let compiler = Compiler::new(4, Duration::from_secs(1));
        compiler.configure_device(&device);
        let library = device
            .library_msl(
                r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Position { float4 xyzw [[position]]; };
            vertex Position vertex_main(uint id [[vertex_id]]) {
                return { float4(id == 1, id == 2, 0, 1) };
            }
            fragment float4 pixel_main() { return float4(1, 0, 0, 1); }
            kernel void compute_main(device uint *out [[buffer(0)]]) { out[0] = 42; }

            using Triangle = mesh<Position, void, 3, 1, topology::triangle>;
            [[mesh]] void mesh_main(Triangle out) {
                out.set_vertex(0, Position{float4(0, 0, 0, 1)});
                out.set_vertex(1, Position{float4(1, 0, 0, 1)});
                out.set_vertex(2, Position{float4(0, 1, 0, 1)});
                out.set_index(0, 0);
                out.set_index(1, 1);
                out.set_index(2, 2);
                out.set_primitive_count(1);
            }
        "#,
            )
            .unwrap();
        let color = sys::WMTPixelFormat::WMTPixelFormatBGRA8Unorm;
        let mut mesh = MeshPipelineDesc {
            sample_count: 1,
            ..Default::default()
        };
        mesh.colors[0] = ColorDesc {
            pixel_format: color.0,
            write_mask: 0xf,
            ..Default::default()
        };
        let cache = PipelineCache::default();
        for key in 0..3 {
            let device = device.clone();
            let library = library.clone();
            let prepare = || -> Result<Prepared<_>, String> {
                Ok(Prepared::Compile(
                    None,
                    Box::new(move || {
                        let _pool = victory_metal::Pool::new();
                        let fragment = (&library, "pixel_main");
                        let handle = match key {
                            0 => device
                                .compute_pipeline_from_library(&library, "compute_main")
                                .map(|pso| pso.handle()),
                            1 => device
                                .render_pipeline(
                                    &library,
                                    "vertex_main",
                                    &library,
                                    "pixel_main",
                                    color,
                                    1,
                                )
                                .map(|pso| pso.handle()),
                            _ => device
                                .mesh_pipeline_desc(
                                    None,
                                    (&library, "mesh_main"),
                                    Some(fragment),
                                    &mesh,
                                )
                                .map(|pso| pso.handle()),
                        };
                        handle.map_err(|error| error.to_string())
                    }),
                ))
            };
            if key == 0 {
                assert_ne!(*cache.request_blocking(key, &compiler, prepare).unwrap(), 0);
            } else {
                let result = cache.request(key, &compiler, prepare);
                assert!(
                    result.is_ok() || result == Err(Unavailable::Pending),
                    "{result:?}"
                );
            }
        }
        for key in 0..3 {
            assert_ne!(*completed(&cache, &compiler, key), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires the victorymetal Wine bridge and a Metal device"]
    fn wine_metal_times_parallel_compute_pipeline_compilation() {
        use std::fmt::Write;
        use victory_metal::{Device, sys};

        const JOBS: usize = 24;
        const ROUNDS: usize = 5;
        let device = Device::first().unwrap();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        eprintln!(
            "GPU: {}, {ROUNDS} pairs, {JOBS} PSOs per sample",
            device.name()
        );
        for round in 0..ROUNDS {
            // Each sample uses different entry points and immediates. Exclude
            // MSL library creation from the timed PSO work.
            let mut source = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
            for key in 0..JOBS * 2 {
                writeln!(source, "kernel void pso_{key}(device uint *data [[buffer(0)]], uint tid [[thread_position_in_grid]]) {{ uint x = data[tid];").unwrap();
                for i in 0..250u32 {
                    let seed = (u32::try_from(round * JOBS * 2 + key).unwrap() + 1)
                        .wrapping_mul(0x9e3779b9)
                        .wrapping_add(nonce)
                        .wrapping_add(i);
                    writeln!(
                        source,
                        "x = rotate(x ^ {seed}u, {}u) ^ data[(x ^ tid) & 255u];",
                        i % 31 + 1
                    )
                    .unwrap();
                }
                source.push_str("data[tid] = x; }\n");
            }
            let library = device.library_msl(&source).unwrap();
            for (sample, workers) in if round % 2 == 0 { [0, 4] } else { [4, 0] }
                .into_iter()
                .enumerate()
            {
                let compiler = Compiler::new(workers, Duration::ZERO);
                // The same Metal device can be reused by consecutive samples.
                // SAFETY: the device and bridge are live.
                unsafe {
                    sys::MTLDevice_setShouldMaximizeConcurrentCompilation(
                        device.handle(),
                        workers > 1,
                    )
                };
                let cache = PipelineCache::default();
                let start = Instant::now();
                for key in sample * JOBS..(sample + 1) * JOBS {
                    let device = device.clone();
                    let library = library.clone();
                    let result = cache.request(key, &compiler, || {
                        Ok(Prepared::Compile(
                            None,
                            Box::new(move || {
                                device
                                    .compute_pipeline_from_library(&library, &format!("pso_{key}"))
                                    .map_err(|error| error.to_string())
                            }),
                        ))
                    });
                    assert!(
                        result.is_ok() || matches!(result, Err(Unavailable::Pending)),
                        "pipeline {key} refused"
                    );
                }
                for key in sample * JOBS..(sample + 1) * JOBS {
                    assert_ne!(completed(&cache, &compiler, key).handle(), 0);
                }
                eprintln!(
                    "round {}: workers={workers}, compiled={JOBS}, wall_ms={:.2}",
                    round + 1,
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }

    #[test]
    fn graphics_variant_lookups_hit_and_miss_alike_with_either_hasher() {
        use super::super::metal_graphics_variant::GraphicsVariant;
        let base = GraphicsVariant { strides: [0; 32], colors: [80, 0, 0, 0, 0, 0, 0, 0], depth: 252, stencil: 0, rects: false };
        let mut variants = vec![base, GraphicsVariant { rects: true, ..base }, GraphicsVariant { depth: 0, ..base }];
        for slot in 0..32 {
            let mut strides = [0; 32];
            strides[slot] = 16;
            variants.push(GraphicsVariant { strides, ..base });
            variants.push(GraphicsVariant { strides: [slot as u32 * 4 + 4; 32], ..base });
        }
        for slot in 0..8 {
            let mut colors = [0; 8];
            colors[slot] = 115;
            variants.push(GraphicsVariant { colors, ..base });
        }
        let compiler = Compiler::new(1, Duration::ZERO);
        let outcomes = [false, true].map(|fast| {
            let cache = PipelineCache::<GraphicsVariant, usize>(Mutex::new(HashMap::with_hasher(PlanHash::with(fast))));
            let prepared = AtomicUsize::new(0);
            let mut values = Vec::new();
            for round in 0..2 {
                for (index, &variant) in variants.iter().enumerate() {
                    let value = cache.request(variant, &compiler, || {
                        assert_eq!(round, 0, "{variant:?} missed after it was built (fast={fast})");
                        prepared.fetch_add(1, Ordering::Relaxed);
                        Ok(Prepared::Hit(index))
                    }).unwrap();
                    values.push(*value);
                }
            }
            assert_eq!(cache.0.lock().unwrap().len(), variants.len());
            (prepared.into_inner(), values)
        });
        assert_eq!(outcomes[0], outcomes[1]);
        assert_eq!(outcomes[0].0, variants.len());
    }

    #[test]
    fn memoized_compute_keys_are_the_blake3_archive_keys() {
        let blake3_key = |hash: &str| *blake3::hash(hash.as_bytes()).as_bytes();
        assert_eq!(memo_pso_key_in(HEAD_MAP_SHADER, blake3_key), *head_map_key());
        // Twice the slots: every slot holds, and loses, more than one hash.
        let hashes: Vec<String> = (0..2 * PSO_KEY_MEMO_SLOTS as u64)
            .map(|n| format!("{:016x}", n.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .chain(["".into(), "a".into(), "61e54e90adccaf6".into(), "61e54e90adccaf6a0".into()])
            .collect();
        for _ in 0..3 {
            for hash in &hashes {
                assert_eq!(memo_pso_key_in(hash, blake3_key), blake3_key(hash), "{hash:?}");
            }
        }
        // A hit derives nothing.
        let derived = std::cell::Cell::new(0);
        let key = |hash: &str| { derived.set(derived.get() + 1); blake3_key(hash) };
        assert_eq!(memo_pso_key_in("0123456789abcdef", key), blake3_key("0123456789abcdef"));
        assert_eq!(memo_pso_key_in("0123456789abcdef", key), blake3_key("0123456789abcdef"));
        assert_eq!(derived.get(), 1);
        // Off, the key is derived every time.
        if !op_plan_fast() {
            assert_eq!(memo_pso_key("0123456789abcdef", key), blake3_key("0123456789abcdef"));
            assert_eq!(derived.get(), 2);
        }
    }

    #[test]
    fn a_pso_job_that_panics_past_its_build_leaves_no_worker_busy() {
        use super::super::metal_compile_stats::CompileStats;
        let stats = CompileStats::new();
        // A lock poisoned by an earlier panic: publishing after the build
        // unwraps it and panics outside the build's own catch.
        let state = Mutex::new(());
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _held = state.lock().unwrap();
            panic!("poison the lock");
        }));
        // `State::take_job`'s handoff: enqueued, then started and dequeued.
        let start = |kind| {
            stats.enqueue(kind);
            let active = stats.begin_worker(kind);
            stats.dequeue(kind, 1);
            active
        };
        for (kind, failed) in [(JobKind::GraphicsPso, 1), (JobKind::ComputePso, 2)] {
            let active = start(kind);
            assert_eq!(stats.retire_counts(kind), (1, 1, 1, failed - 1));
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                let _active = active;
                let _state = state.lock().unwrap();
            }));
            assert!(unwound.is_err());
            // The unwound job retires whole, as a failure.
            assert_eq!(stats.retire_counts(kind), (0, 0, 0, failed));
        }
        // A finished job retires once: no second decrement.
        let (first, second) = (start(JobKind::GraphicsPso), start(JobKind::ComputePso));
        assert_eq!(stats.retire_counts(JobKind::GraphicsPso), (2, 2, 2, 2));
        first.finish(true);
        assert_eq!(stats.retire_counts(JobKind::GraphicsPso), (1, 1, 1, 2));
        second.finish(false);
        assert_eq!(stats.retire_counts(JobKind::GraphicsPso), (0, 0, 0, 3));
    }

    #[test]
    fn throttle_and_lookahead_switches_are_off_by_default() {
        assert!(!parse_throttle(None));
        assert!(!parse_lookahead(None));
        for off in ["", "0", "off", "OFF", "false", "2"] {
            assert!(!parse_throttle(Some(off)), "{off:?}");
            assert!(!parse_lookahead(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "true"] {
            assert!(parse_throttle(Some(on)), "{on:?}");
            assert!(parse_lookahead(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn prewarm_limit_throttles_only_post_splash_when_enabled() {
        let compiler = Compiler::with_options(8, Duration::ZERO, COMPILER_TIMEOUT, true);
        let mut state = compiler.shared.state.lock().unwrap();
        for workers in [1usize, 2, 3, 4, 5, 6, 7, 8, 12, 16] {
            state.started_workers = workers;
            let base = if workers > 1 { workers - 1 } else { 1 };
            // Throttle OFF: always `workers - 1` (or 1 when workers == 1), pre- and post-splash.
            assert_eq!(state.prewarm_limit(false, false), base, "off pre w={workers}");
            assert_eq!(state.prewarm_limit(false, true), base, "off post w={workers}");
            assert_eq!(state.utility_worker_count(false, true), 0, "off utility w={workers}");
            // Throttle ON but pre-splash: still `workers - 1` so splash-gate boot runs at full speed.
            assert_eq!(state.prewarm_limit(true, false), base, "on pre w={workers}");
            assert_eq!(state.utility_worker_count(true, false), 0, "on pre utility w={workers}");
            // Throttle ON and post-splash: `min(2, max(1, workers / 4))`.
            let expected_post = usize::min(2, (workers / 4).max(1));
            assert_eq!(state.prewarm_limit(true, true), expected_post, "on post w={workers}");
            let expected_utility = if workers >= 3 { expected_post.min(workers - 2) } else { 0 };
            assert_eq!(
                state.utility_worker_count(true, true),
                expected_utility,
                "on post utility w={workers}"
            );
        }
        drop(state);

        assert!(!compiler.is_post_splash());
        compiler.mark_post_splash();
        assert!(compiler.is_post_splash());
    }

    #[test]
    fn lookahead_priority_sorts_strictly_between_graphics_and_graphics_prewarm() {
        let pos = |p: Priority| Priority::ORDER.iter().position(|&item| item == p).unwrap();
        assert!(pos(Priority::Graphics) < pos(Priority::Lookahead));
        assert!(pos(Priority::Lookahead) < pos(Priority::GraphicsPrewarm));
        assert!(Priority::Lookahead.no_wait());
        assert!(!Priority::Lookahead.is_background_prewarm());
        assert!(Priority::Lookahead.kind() == JobKind::GraphicsPso);

        // Verify dispatch order directly through `State::take_job`: Graphics -> Lookahead -> GraphicsPrewarm.
        let compiler = Compiler::with_options(4, Duration::ZERO, COMPILER_TIMEOUT, false);
        let mut state = compiler.shared.state.lock().unwrap();
        state.started_workers = 4;
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let push_job = |state: &mut State, prio: Priority, id: usize, name: &'static str, prewarm: bool| {
            let order = Arc::clone(&order);
            state.queue(prio).push_back(Job {
                reply_id: id,
                shard: None,
                label: name.to_owned(),
                prewarm,
                run: Box::new(move || {
                    order.lock().unwrap().push(name);
                    true
                }),
            });
        };
        push_job(&mut state, Priority::GraphicsPrewarm, 1, "prewarm", true);
        push_job(&mut state, Priority::Lookahead, 2, "lookahead", false);
        push_job(&mut state, Priority::Graphics, 3, "graphics", false);

        for _ in 0..3 {
            let (job, active, want_utility, _is_lookahead) =
                state.take_job(0, false, false).expect("next job");
            assert!(!want_utility);
            active.finish((job.run)());
        }
        assert_eq!(*order.lock().unwrap(), vec!["graphics", "lookahead", "prewarm"]);

        // Verify live draw promotes a queued Lookahead job into Graphics with `prewarm = false`.
        push_job(&mut state, Priority::Lookahead, 42, "promoted", false);
        assert_eq!(state.lookahead_jobs.len(), 1);
        state.promote(42, Priority::Graphics);
        assert!(state.lookahead_jobs.is_empty());
        assert_eq!(state.graphics_jobs.len(), 1);
        assert!(!state.graphics_jobs[0].prewarm);
    }

    #[test]
    fn live_head_map_and_lookahead_jobs_never_run_at_utility_qos_after_prewarm() {
        let compiler = Compiler::with_options(4, Duration::ZERO, COMPILER_TIMEOUT, true);
        compiler.mark_post_splash();
        let compute_cache = PipelineCache::<[u8; 32], (usize, WorkerQos)>::default();
        let gfx_cache = PipelineCache::<usize, (usize, WorkerQos)>::default();

        let current_worker_info = || {
            on_current_worker(|shared, index| (index, shared.worker_qos_of(index)))
                .expect("must run on a PSO worker")
        };

        // 1. Run background prewarms post-splash: on 4 workers `prewarm_limit == 1`,
        //    so worker index 3 is the dedicated utility worker at `WorkerQos::Utility`
        //    and workers 0..3 remain general live workers.
        let (pw_done, pw_rx) = mpsc::channel();
        for id in 0u8..4 {
            let pw_done = pw_done.clone();
            compute_cache.prewarm([id + 10; 32], &compiler, true, move || {
                Ok(Prepared::Compile(
                    None,
                    Box::new(move || {
                        let info = current_worker_info();
                        pw_done.send(info).unwrap();
                        Ok(info)
                    }),
                ))
            });
        }
        for _ in 0..4 {
            let (worker, qos) = pw_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(worker, 3, "prewarm ran on normal worker {worker}");
            assert_eq!(qos, WorkerQos::Utility);
        }

        // 2. Run live Blocking, HeadMap (speculative + live), Graphics, ScreenPass, and Lookahead:
        //    NONE may ever run on a utility worker or at `WorkerQos::Utility`.
        let live_compute = compute_cache
            .request_blocking([1; 32], &compiler, || {
                Ok(Prepared::Compile(None, Box::new(move || Ok(current_worker_info()))))
            })
            .unwrap();
        assert!(live_compute.0 < 3);
        assert_eq!(live_compute.1, WorkerQos::Default);

        // Speculative HeadMap prewarm runs on a normal worker, never at Utility QoS.
        let head = *head_map_key();
        let (hm_done, hm_rx) = mpsc::channel();
        compute_cache.prewarm(head, &compiler, true, move || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    let info = current_worker_info();
                    hm_done.send(info).unwrap();
                    Ok(info)
                }),
            ))
        });
        let (hm_worker, hm_qos) = hm_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(hm_worker < 3, "HeadMap ran on utility worker {hm_worker}");
        assert_eq!(hm_qos, WorkerQos::Default);

        // Lookahead runs on a normal worker, never at Utility QoS and never consuming active_prewarms.
        let (la_done, la_rx) = mpsc::channel();
        gfx_cache.prefetch_lookahead(99, &compiler, move || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    let info = current_worker_info();
                    la_done.send(info).unwrap();
                    Ok(info)
                }),
            ))
        });
        let (la_worker, la_qos) = la_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(la_worker < 3, "Lookahead ran on utility worker {la_worker}");
        assert_eq!(la_qos, WorkerQos::Default);

        // Live ScreenPass and Graphics jobs run on normal workers at Default QoS.
        let mut live_gfx_compiler = Compiler::with_options(4, Duration::ZERO, COMPILER_TIMEOUT, true);
        live_gfx_compiler.wait_for_graphics = true;
        live_gfx_compiler.mark_post_splash();
        let gfx_live_cache = PipelineCache::<usize, (usize, WorkerQos)>::default();
        for (key, prio) in [(1, Priority::ScreenPass), (2, Priority::Graphics)] {
            let res = gfx_live_cache
                .request_observed(key, &live_gfx_compiler, prio, || {}, || {
                    Ok(Prepared::Compile(None, Box::new(move || Ok(current_worker_info()))))
                })
                .unwrap();
            assert!(res.0 < 3, "{prio:?} ran on utility worker {}", res.0);
            assert_eq!(res.1, WorkerQos::Default);
        }

        // Normal workers (0, 1, 2) must NEVER have touched Utility QoS.
        let events = compiler.shared.qos_events.lock().unwrap().clone();
        assert!(
            events.iter().all(|&(worker, _)| worker >= 3),
            "normal worker changed QoS: {events:?}"
        );

        // With `workers <= 2`, prewarm is throttled to 1 without lowering any shared live worker.
        let small = Compiler::with_options(2, Duration::ZERO, COMPILER_TIMEOUT, true);
        small.mark_post_splash();
        let small_cache = PipelineCache::<usize, WorkerQos>::default();
        let (small_done, small_rx) = mpsc::channel();
        small_cache.prewarm(1, &small, true, move || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    let (_, qos) = current_worker_info();
                    small_done.send(qos).unwrap();
                    Ok(qos)
                }),
            ))
        });
        assert_eq!(small_rx.recv_timeout(Duration::from_secs(5)).unwrap(), WorkerQos::Default);
        assert!(small.shared.qos_events.lock().unwrap().is_empty());

        compiler.close();
        compiler.join_workers();
        live_gfx_compiler.close();
        live_gfx_compiler.join_workers();
        small.close();
        small.join_workers();
    }

    #[test]
    fn promoting_in_flight_prewarm_boosts_qos_on_set_phase_and_releases_active_prewarms() {
        // 3 workers => workers 0, 1 normal; worker 2 is the single dedicated utility worker.
        let compiler = Compiler::with_options(3, Duration::ZERO, COMPILER_TIMEOUT, true);
        compiler.mark_post_splash();
        let cache = PipelineCache::<usize, (WorkerQos, WorkerQos)>::default();

        let (started_tx, started_rx) = mpsc::channel();
        let (proceed_tx, proceed_rx) = mpsc::channel();
        cache.prewarm(1, &compiler, true, move || {
            Ok(Prepared::Compile(
                Some(0),
                Box::new(move || {
                    let (worker, qos_before) =
                        on_current_worker(|s, i| (i, s.worker_qos_of(i))).unwrap();
                    assert_eq!(worker, 2, "prewarm must run on utility worker 2");
                    assert_eq!(qos_before, WorkerQos::Utility);
                    started_tx.send(()).unwrap();
                    proceed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    // Crossing a phase boundary after live promotion boosts QoS immediately.
                    set_phase(Phase::Pso);
                    let qos_after = on_current_worker(|s, i| s.worker_qos_of(i)).unwrap();
                    Ok((qos_before, qos_after))
                }),
            ))
        });

        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        {
            let state = compiler.shared.state.lock().unwrap();
            assert_eq!(state.active_prewarms, 1);
            assert_eq!(state.active_prewarm_shards[0], 1);
        }

        let (qos_before, qos_after) = thread::scope(|scope| {
            let live_waiter = scope.spawn(|| {
                cache
                    .request_blocking(1, &compiler, || panic!("duplicate compile"))
                    .unwrap()
            });
            // Promotion must release `active_prewarms` immediately while the job is still running.
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let state = compiler.shared.state.lock().unwrap();
                if state.active_prewarms == 0 && state.active_prewarm_shards[0] == 0 {
                    break;
                }
                drop(state);
                assert!(
                    Instant::now() < deadline,
                    "promoting in-flight prewarm did not release active_prewarms"
                );
                thread::yield_now();
            }
            proceed_tx.send(()).unwrap();
            *live_waiter.join().unwrap()
        });

        assert_eq!(qos_before, WorkerQos::Utility);
        assert_eq!(qos_after, WorkerQos::UserInitiated);

        // Next unpromoted prewarm on worker 2 must lower back to `WorkerQos::Utility`.
        let (next_tx, next_rx) = mpsc::channel();
        cache.prewarm(2, &compiler, true, move || {
            Ok(Prepared::Compile(
                None,
                Box::new(move || {
                    let info = on_current_worker(|s, i| (i, s.worker_qos_of(i))).unwrap();
                    next_tx.send(info).unwrap();
                    Ok((info.1, info.1))
                }),
            ))
        });
        let (next_worker, next_qos) = next_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(next_worker, 2);
        assert_eq!(next_qos, WorkerQos::Utility);
        compiler.close();
        compiler.join_workers();
        let events = compiler.shared.qos_events.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                (2, WorkerQos::Utility),
                (2, WorkerQos::UserInitiated),
                (2, WorkerQos::Utility),
            ]
        );
        let remaining_prewarms = compiler.shared.state.lock().unwrap().active_prewarms;
        assert_eq!(remaining_prewarms, 0);
    }

    #[test]
    fn lookahead_tracks_submitted_and_observed_counts() {
        let mut compiler = Compiler::with_options(2, Duration::ZERO, COMPILER_TIMEOUT, false);
        compiler.wait_for_graphics = true;
        let cache = PipelineCache::<usize, usize>::default();
        let (sub0, obs0) = STATS.lookahead_counts();

        let (done_tx, done_rx) = mpsc::channel();
        for key in [100usize, 101usize] {
            let done_tx = done_tx.clone();
            cache.prefetch_lookahead(key, &compiler, move || {
                Ok(Prepared::Compile(
                    None,
                    Box::new(move || {
                        done_tx.send(key).unwrap();
                        Ok(key)
                    }),
                ))
            });
        }
        for _ in 0..2 {
            done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        {
            let entries = cache.0.lock().unwrap();
            assert!(entries[&100].reply.from_lookahead.load(Ordering::Acquire));
            assert!(entries[&101].reply.from_lookahead.load(Ordering::Acquire));
            assert!(!entries[&100].observed);
            assert!(!entries[&101].observed);
        }
        let (sub1, _) = STATS.lookahead_counts();
        assert!(sub1 - sub0 >= 2);

        // Real draw observes key 100 twice: observed flag flips once and clears `from_lookahead`.
        let mut observed_calls = 0usize;
        for _ in 0..2 {
            let value = cache
                .request_observed(
                    100,
                    &compiler,
                    Priority::Graphics,
                    || observed_calls += 1,
                    || panic!("duplicate compile"),
                )
                .unwrap();
            assert_eq!(*value, 100);
        }
        assert_eq!(observed_calls, 1);
        {
            let entries = cache.0.lock().unwrap();
            assert!(!entries[&100].reply.from_lookahead.load(Ordering::Acquire));
            assert!(entries[&100].observed);
            // Key 101 remains built-unobserved.
            assert!(entries[&101].reply.from_lookahead.load(Ordering::Acquire));
            assert!(!entries[&101].observed);
        }
        let (_, obs2) = STATS.lookahead_counts();
        assert!(obs2 - obs0 >= 1);

        compiler.close();
        compiler.join_workers();
    }

    #[test]
    fn lookahead_never_counts_as_prewarm_and_reserves_general_worker_for_live_draws() {
        // 4 workers post-splash with throttle ON => 1 dedicated utility worker (index 3)
        // and 3 general workers (indices 0..3), so at most 2 concurrent Lookahead jobs
        // may run and at least 1 general worker remains free for live draws.
        let mut compiler = Compiler::with_options(4, Duration::ZERO, COMPILER_TIMEOUT, true);
        compiler.wait_for_graphics = true;
        compiler.mark_post_splash();
        let cache = PipelineCache::<usize, usize>::default();

        let (started_tx, started_rx) = mpsc::channel();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let (done_tx, done_rx) = mpsc::channel();

        for key in 1usize..=4 {
            let started_tx = started_tx.clone();
            let release = Arc::clone(&release);
            let done_tx = done_tx.clone();
            cache.prefetch_lookahead(key, &compiler, move || {
                Ok(Prepared::Compile(
                    None,
                    Box::new(move || {
                        let worker = on_current_worker(|_, index| index).unwrap();
                        started_tx.send((key, worker)).unwrap();
                        let (lock, cv) = &*release;
                        let mut go = lock.lock().unwrap();
                        while !*go {
                            go = cv.wait(go).unwrap();
                        }
                        done_tx.send(key).unwrap();
                        Ok(key)
                    }),
                ))
            });
        }

        // Exactly 2 lookahead jobs start concurrently (general_workers - 1 = 2).
        for _ in 0..2 {
            let (_key, worker) = started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(worker < 3, "Lookahead ran on utility worker {worker}");
        }
        assert!(
            started_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "third Lookahead job saturated the reserved general worker"
        );
        {
            let state = compiler.shared.state.lock().unwrap();
            assert_eq!(state.active_prewarms, 0, "Lookahead must not increment active_prewarms");
            assert_eq!(state.active_lookaheads, 2);
            assert_eq!(state.lookahead_jobs.len(), 2);
        }

        // A live Graphics draw completes immediately on the reserved free general worker
        // while the two Lookahead jobs are still blocked in-flight.
        let live_worker = cache
            .request_observed(
                999,
                &compiler,
                Priority::Graphics,
                || {},
                || {
                    Ok(Prepared::Compile(
                        None,
                        Box::new(|| Ok(on_current_worker(|_, index| index).unwrap())),
                    ))
                },
            )
            .unwrap();
        assert!(*live_worker < 3, "live draw ran on utility worker {}", *live_worker);

        // Unblock all lookahead jobs and confirm active counters return to 0.
        {
            let (lock, cv) = &*release;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        for _ in 0..4 {
            done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        compiler.close();
        compiler.join_workers();
        let state = compiler.shared.state.lock().unwrap();
        assert_eq!(state.active_prewarms, 0);
        assert_eq!(state.active_lookaheads, 0);
    }
}
