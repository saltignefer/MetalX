//! W12-312: Inter-CommandBuffer GPU bubble elimination (`VICTORY_METAL_CB_BUBBLE_CUT`)
//! and deterministic dual-queue compute/render overlap (`VICTORY_METAL_ASYNC_COMPUTE_QUEUE`)
//! synchronized via exact `MTLEvent` signal/wait edges.
//!
//! ## Part A: `VICTORY_METAL_CB_BUBBLE_CUT=0|shadow|1` (default ON; `0` turns it off)
//! Eliminates artificial inter-CB GPU idle bubbles (`cb_commits`, `cb_commit_age`,
//! `cb_commit_forced`, `cb_wait_boundary`, `cb_wait_cpu_writes`) without relaxing
//! fence, timestamp, present, or CPU-readback ordering:
//! 1. **Stale boundary wait elision (`cb_wait_elided > 0`):** Tracks each lane's
//!    GPU-completed `MemoryOrder` boundary (`completed_boundary`); skips encoding
//!    `queue_wait_for_event` when `boundary <= completed_boundary`.
//! 2. **Host-only CPU-write wait elision & narrowing:** When pending attached
//!    `CpuOp`s write only to CPU-only `TitleRange::Host` memory (unreachable by
//!    any GPU shader/encoder), elides the GPU `CPU_WRITES` wait (`cb_wait_elided`)
//!    or narrows it to the newest GPU-reachable flight serial.
//! 3. **Host-only `Held::MetalWrite` attachment without CB split:** Allows a
//!    `TitleRange::Host` write behind an already-committed flight (`serial <= latest`)
//!    to attach to that flight without force-splitting an open CB.
//! 4. **Unified coalescing & anti-bubble adaptive age:** Implies `CB_COALESCE_V2`
//!    held-signal parking, open-CB `MemoryWrite` matching, automatic
//!    `VICTORY_METAL_ASYNC_CB_KEEP=1` (when unset and async compute is active),
//!    and bounded adaptive open-CB age (`1 ms / 4 ms / 24 ms`, clamped to
//!    `100..=50_000 us`, never infinite).
//!
//! ## Part B: Deterministic Dependency-DAG Scheduler & Hazard Oracle
//! Splits independent compute-only batches onto the secondary `MTLCommandQueue`
//! (`QueueKind::AsyncCompute`) synchronized with the primary graphics queue
//! (`QueueKind::Graphics`) via exact `MTLEvent` signal/wait pairs:
//! - Shared read-only inputs execute concurrently with zero sync edges.
//! - ANY RAW, WAR, WAW, wildcard/unknown-memory, fence, GPU-reachable CPU write,
//!   private-state (MetalFX/RT/Ambient), or present hazard emits an exact
//!   `MTLEvent` edge so GPU execution is 100% hazard-free and visually identical.
//! - Deadlock freedom is guaranteed by monotonic CB commit rank: any cross-queue
//!   edge targets an already-committed CB (`commit_rank(producer) < commit_rank(consumer)`).
//! - `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow` runs the DAG scheduler + inline
//!   hazard oracle alongside serial execution and asserts `overlap_hazard_violations == 0`
//!   on every frame.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Early-kick open-CB age when `in_flight == 0` (1 ms — never starve an idle GPU).
pub(crate) const BUBBLE_EARLY_KICK_US: u64 = 1_000;
/// Keep-fed open-CB age when `in_flight == 1` (4 ms — coalesce adjacent micro-submissions).
pub(crate) const BUBBLE_KEEP_FED_US: u64 = 4_000;
/// Bounded busy open-CB age when `in_flight >= 2` (24 ms — eliminates artificial age splits).
pub(crate) const BUBBLE_BUSY_AGE_US: u64 = 24_000;
/// Hard lower bound for configured open-CB age (100 us).
pub(crate) const BUBBLE_MIN_AGE_US: u64 = 100;
/// Hard upper bound for configured open-CB age (50 ms — never infinite).
pub(crate) const BUBBLE_MAX_AGE_US: u64 = 50_000;

/// Sentinel resource ID representing unknown/bindless global memory (conservative full hazard).
pub(crate) const GLOBAL_MEMORY_RESOURCE: u64 = u64::MAX;

// ---------------------------------------------------------------------------
// Part A: VICTORY_METAL_CB_BUBBLE_CUT mode, decisions, and telemetry
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BubbleCutMode {
    Off,
    Shadow,
    On,
}

impl BubbleCutMode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("" | "1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

pub(crate) fn bubble_cut_mode() -> BubbleCutMode {
    static MODE: OnceLock<BubbleCutMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = BubbleCutMode::parse(std::env::var("VICTORY_METAL_CB_BUBBLE_CUT").ok().as_deref());
        if mode != BubbleCutMode::Off {
            tracing::info!(mode = mode.name(), "VICTORY_METAL_CB_BUBBLE_CUT");
        }
        mode
    })
}

#[inline]
pub(crate) fn bubble_cut_active() -> bool {
    bubble_cut_mode() == BubbleCutMode::On
}

/// Decision for a lane boundary `MTLEvent` wait at `MemoryOrder::begin_buffer`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BoundaryWaitAction {
    /// Encode `queue_wait_for_event(&self.event, boundary)`.
    Wait,
    /// Producer CB already completed on GPU (`boundary <= completed_boundary`): skip wait.
    Elide,
}

/// Pure decision function for stale boundary wait elision.
pub(crate) fn boundary_wait_decision(
    mode: BubbleCutMode,
    boundary: u64,
    completed_boundary: u64,
) -> (BoundaryWaitAction, bool) {
    let stale = boundary != 0 && boundary <= completed_boundary;
    match (mode, stale) {
        (BubbleCutMode::On, true) => (BoundaryWaitAction::Elide, true),
        (BubbleCutMode::Shadow, true) => (BoundaryWaitAction::Wait, true),
        _ => (BoundaryWaitAction::Wait, false),
    }
}

/// Runtime entry point for boundary wait elision + counter accounting.
pub(crate) fn should_elide_boundary_wait(boundary: u64, completed_boundary: u64) -> BoundaryWaitAction {
    let mode = bubble_cut_mode();
    let (action, stale) = boundary_wait_decision(mode, boundary, completed_boundary);
    if stale {
        match mode {
            BubbleCutMode::On => bubble_add(BubbleCount::WaitBoundaryElided, 1),
            BubbleCutMode::Shadow => bubble_add(BubbleCount::ShadowWaitBoundaryElided, 1),
            BubbleCutMode::Off => {}
        }
    }
    action
}

/// Decision for a `CPU_WRITES` `MTLSharedEvent` wait at `MemoryOrder::begin_buffer`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CpuWaitAction {
    /// Encode `queue_wait_for_event(&after.event, target)`.
    Wait(u64),
    /// Only CPU-only (`TitleRange::Host`) writes are pending: skip GPU wait entirely.
    Elide,
}

/// Pure GPU-reachability predicate for deferred `CpuOp`s (`Write` and `Copy`).
///
/// A `CpuOp::Copy` is GPU-reachable whenever EITHER `dst` OR `src` is not
/// `TitleRange::Host`: a GPU-to-Host readback copies from GPU-reachable `src`
/// to `Host` `dst`, so eliding the `CPU_WRITES` wait would let the next CB
/// overwrite `src` while the completion worker runs `memmove`.
pub(crate) fn cpu_op_is_gpu_reachable(
    op: &crate::queue::CpuOp,
    mut is_host: impl FnMut(u64, u64) -> bool,
) -> bool {
    use crate::queue::CpuOp;
    match *op {
        CpuOp::Write { address, bytes, .. } => {
            let len = if bytes == 4 { 4 } else { 8 };
            !is_host(address, len)
        }
        CpuOp::Copy { dst, src, len } => {
            let span = (len as u64).max(1);
            !is_host(dst as u64, span) || !is_host(src as u64, span)
        }
    }
}

/// Pure decision function for `CPU_WRITES` wait elision / narrowing.
/// Returns `(action, elided_or_would_elide, narrowed_or_would_narrow)`.
pub(crate) fn cpu_write_wait_decision(
    mode: BubbleCutMode,
    pending_serial: u64,
    reachable_serial: u64,
    completed_serial: u64,
) -> (CpuWaitAction, bool, bool) {
    let host_only = reachable_serial <= completed_serial;
    let narrower = !host_only && reachable_serial < pending_serial;
    match mode {
        BubbleCutMode::Off => (CpuWaitAction::Wait(pending_serial), false, false),
        BubbleCutMode::Shadow => (CpuWaitAction::Wait(pending_serial), host_only, narrower),
        BubbleCutMode::On => {
            if host_only {
                (CpuWaitAction::Elide, true, false)
            } else if narrower {
                (CpuWaitAction::Wait(reachable_serial), false, true)
            } else {
                (CpuWaitAction::Wait(pending_serial), false, false)
            }
        }
    }
}

/// Runtime entry point for `CPU_WRITES` wait elision / narrowing + telemetry.
pub(crate) fn cpu_write_wait_action(
    pending_serial: u64,
    reachable_serial: u64,
    completed_serial: u64,
) -> CpuWaitAction {
    let mode = bubble_cut_mode();
    let (action, host_only, narrowed) =
        cpu_write_wait_decision(mode, pending_serial, reachable_serial, completed_serial);
    match mode {
        BubbleCutMode::On => {
            if host_only {
                bubble_add(BubbleCount::WaitCpuHostElided, 1);
            } else if narrowed {
                bubble_add(BubbleCount::WaitCpuNarrowed, 1);
            }
        }
        BubbleCutMode::Shadow => {
            if host_only {
                bubble_add(BubbleCount::ShadowWaitCpuHostElided, 1);
            } else if narrowed {
                bubble_add(BubbleCount::ShadowWaitCpuNarrowed, 1);
            }
        }
        BubbleCutMode::Off => {}
    }
    action
}

/// Pure rule: whether a `Held::MetalWrite` targeting `TitleRange::Host` behind an
/// already-committed flight (`serial <= latest`) can skip forcing an open-CB split.
pub(crate) fn host_write_can_skip_split(
    mode: BubbleCutMode,
    serial: u64,
    latest: u64,
    gpu_reachable: bool,
) -> (bool, bool) {
    let eligible = serial <= latest && !gpu_reachable;
    match (mode, eligible) {
        (BubbleCutMode::On, true) => (true, true),
        (BubbleCutMode::Shadow, true) => (false, true),
        _ => (false, false),
    }
}

/// Runtime check + counter accounting for host-only write split elision.
pub(crate) fn check_host_write_skip_split(serial: u64, latest: u64, gpu_reachable: bool) -> bool {
    let mode = bubble_cut_mode();
    let (skip, eligible) = host_write_can_skip_split(mode, serial, latest, gpu_reachable);
    if eligible {
        match mode {
            BubbleCutMode::On => bubble_add(BubbleCount::ForcedHostWriteSaved, 1),
            BubbleCutMode::Shadow => bubble_add(BubbleCount::ShadowForcedHostWriteSaved, 1),
            BubbleCutMode::Off => {}
        }
    }
    skip
}

/// Bounded busy open-CB age limit for `VICTORY_METAL_CB_BUBBLE_CUT=1`.
pub(crate) fn bubble_busy_age_limit(explicit_age: Option<Duration>) -> Duration {
    let min = Duration::from_micros(BUBBLE_MIN_AGE_US);
    let max = Duration::from_micros(BUBBLE_MAX_AGE_US);
    explicit_age
        .unwrap_or_else(|| Duration::from_micros(BUBBLE_BUSY_AGE_US))
        .clamp(min, max)
}

/// Adaptive open-CB age limit under `VICTORY_METAL_CB_BUBBLE_CUT`.
pub(crate) fn bubble_adaptive_age_limit(
    mode: BubbleCutMode,
    in_flight: u64,
    explicit_age: Option<Duration>,
    base_age: Duration,
) -> Duration {
    if mode != BubbleCutMode::On {
        return base_age;
    }
    match in_flight {
        0 => Duration::from_micros(BUBBLE_EARLY_KICK_US),
        1 => Duration::from_micros(BUBBLE_KEEP_FED_US),
        _ => bubble_busy_age_limit(explicit_age),
    }
}

/// Evaluates adaptive open-CB age under `VICTORY_METAL_CB_BUBBLE_CUT` and updates telemetry.
pub(crate) fn evaluate_bubble_cut_age(
    mode: BubbleCutMode,
    in_flight: u64,
    age: Duration,
    explicit_age: Option<Duration>,
    base_age: Duration,
    count_telemetry: bool,
) -> Duration {
    let limit = bubble_adaptive_age_limit(mode, in_flight, explicit_age, base_age);
    if count_telemetry {
        match mode {
            BubbleCutMode::On => {
                if in_flight >= 1 && age >= base_age && age < limit {
                    bubble_add(BubbleCount::AgeSplitsSaved, 1);
                }
            }
            BubbleCutMode::Shadow => {
                let would = bubble_adaptive_age_limit(BubbleCutMode::On, in_flight, explicit_age, base_age);
                if in_flight >= 1 && age >= base_age && age < would {
                    bubble_add(BubbleCount::ShadowAgeSplitsSaved, 1);
                }
            }
            BubbleCutMode::Off => {}
        }
    }
    limit
}

#[derive(Clone, Copy)]
enum BubbleCount {
    WaitBoundaryElided,
    WaitCpuHostElided,
    WaitCpuNarrowed,
    ForcedHostWriteSaved,
    AgeSplitsSaved,
    ShadowWaitBoundaryElided,
    ShadowWaitCpuHostElided,
    ShadowWaitCpuNarrowed,
    ShadowForcedHostWriteSaved,
    ShadowAgeSplitsSaved,
}

const BUBBLE_COUNTS: usize = 10;
static BUBBLE_COUNTERS: [AtomicU64; BUBBLE_COUNTS] = [const { AtomicU64::new(0) }; BUBBLE_COUNTS];

fn bubble_add(count: BubbleCount, n: u64) {
    BUBBLE_COUNTERS[count as usize].fetch_add(n, Ordering::Relaxed);
}

/// Per-frame `[MetalCbBubbleCut]` telemetry line (counters reset); `None` while off.
pub(crate) fn take_bubble_cut_line(frame: u64) -> Option<String> {
    let mode = bubble_cut_mode();
    if mode == BubbleCutMode::Off {
        return None;
    }
    let [
        wb_elided,
        cw_host_elided,
        cw_narrowed,
        host_write_saved,
        age_saved,
        s_wb_elided,
        s_cw_host_elided,
        s_cw_narrowed,
        s_host_write_saved,
        s_age_saved,
    ] = std::array::from_fn::<u64, BUBBLE_COUNTS, _>(|i| BUBBLE_COUNTERS[i].swap(0, Ordering::Relaxed));
    Some(format!(
        "[MetalCbBubbleCut] frame={frame} mode={} wait_boundary_elided={wb_elided} \
         wait_cpu_host_elided={cw_host_elided} wait_cpu_narrowed={cw_narrowed} \
         forced_host_write_saved={host_write_saved} age_splits_saved={age_saved} \
         shadow_wait_boundary_elided={s_wb_elided} shadow_wait_cpu_host_elided={s_cw_host_elided} \
         shadow_wait_cpu_narrowed={s_cw_narrowed} shadow_forced_host_write_saved={s_host_write_saved} \
         shadow_age_splits_saved={s_age_saved}",
        mode.name(),
    ))
}

// ---------------------------------------------------------------------------
// Part B: Deterministic Dependency-DAG Scheduler & Hazard-Ordering Verifier
// ---------------------------------------------------------------------------

/// Hardware queue lane in the dual-queue Metal schedule.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum QueueKind {
    Graphics = 0,
    AsyncCompute = 1,
}

impl QueueKind {
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn other(self) -> Self {
        match self {
            Self::Graphics => Self::AsyncCompute,
            Self::AsyncCompute => Self::Graphics,
        }
    }
}

/// Semantic kind of a scheduled work node in a frame DAG.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum NodeKind {
    GraphicsPass,
    ComputeBatch,
    CopyBlit,
    RtBuild,
    /// Deferred CPU write barrier (`gpu_reachable == false` for `TitleRange::Host`).
    CpuWriteBarrier { gpu_reachable: bool },
    FenceSignal { fence_id: u64, value: u64 },
    FenceWait { fence_id: u64, value: u64 },
    /// No-GPU-op or metadata-only packet (e.g. `Discard`, `ResolveUnread`, `Write`, `Wait`, empty).
    /// Never classified as `ComputeBatch` and never offloaded across queues.
    Meta,
    Present,
}

/// Resource hazard classification for DAG edges and formal verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HazardKind {
    Raw,
    War,
    Waw,
    GlobalMemory,
    FenceOrder,
    CpuWriteOrder,
    PrivateState,
    PresentOrder,
}

/// Read/write resource footprint of a single work batch.
#[derive(Clone, Debug, Default)]
pub(crate) struct AccessSet {
    pub(crate) reads: Vec<u64>,
    pub(crate) writes: Vec<u64>,
    /// True if the batch reads arbitrary/untracked bindless memory.
    pub(crate) unknown_read: bool,
    /// True if the batch writes arbitrary/untracked bindless memory.
    pub(crate) unknown_write: bool,
}

impl AccessSet {
    pub(crate) fn new(reads: Vec<u64>, writes: Vec<u64>) -> Self {
        Self { reads, writes, unknown_read: false, unknown_write: false }
    }

    pub(crate) fn with_unknown(mut self, unknown_read: bool, unknown_write: bool) -> Self {
        self.unknown_read = unknown_read;
        self.unknown_write = unknown_write;
        self
    }

    pub(crate) fn is_pure_known(&self) -> bool {
        !self.unknown_read && !self.unknown_write
    }
}

/// One chronological work unit in the ground-truth serial frame stream.
#[derive(Clone, Debug)]
pub(crate) struct DagNode {
    /// Monotonic serial sequence index (`0..N`).
    pub(crate) seq: usize,
    pub(crate) kind: NodeKind,
    /// Original D3D12 queue lane (`Graphics` for direct/copy, `AsyncCompute` for compute queue).
    pub(crate) orig_queue: QueueKind,
    pub(crate) accesses: AccessSet,
    /// Number of Metal encoders in this batch.
    pub(crate) encoders: usize,
    /// Estimated GPU execution time (microseconds) for timeline simulation.
    pub(crate) est_gpu_us: f64,
    /// True when the batch touches renderer-private state (MetalFX, RT bridge, ambient helper).
    pub(crate) is_private: bool,
}

/// One exact dependency edge in the frame DAG.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DagEdge {
    pub(crate) producer: usize,
    pub(crate) consumer: usize,
    pub(crate) hazard: HazardKind,
    pub(crate) resource: Option<u64>,
}

/// Reason a command buffer was closed/committed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CbSplitReason {
    CrossQueueWait,
    CrossQueueProducerFlush,
    EncoderCap,
    CpuWriteBarrier,
    Present,
    EndOfFrame,
}

/// A single `MTLEvent` wait encoded at the start of a command buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EventWait {
    pub(crate) source_queue: QueueKind,
    pub(crate) value: u64,
}

/// A scheduled Metal command buffer emitted by [`DagScheduler`].
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct ScheduledCb {
    /// Strict commit rank (`0, 1, 2, ...`): guarantees acyclicity across both queues.
    pub(crate) commit_rank: usize,
    pub(crate) queue: QueueKind,
    pub(crate) nodes: Vec<usize>,
    pub(crate) encoders: usize,
    /// `MTLEvent` waits encoded at the start of this CB (same-queue chain + cross-queue sync).
    pub(crate) wait_events: Vec<EventWait>,
    /// `MTLEvent` value signaled at the end of this CB on `self.queue`'s event.
    pub(crate) signal_value: u64,
    pub(crate) est_gpu_us: f64,
    pub(crate) split_reason: CbSplitReason,
}

/// Scheduling configuration for [`DagScheduler`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SchedulerConfig {
    /// Enable dual-queue async compute routing + `MTLEvent` sync.
    pub(crate) dual_queue: bool,
    /// Allow compute-only batches originally on `Graphics` with proven-disjoint known resources
    /// to offload onto `AsyncCompute`.
    pub(crate) offload_direct_compute: bool,
    /// Enable Part A bubble-cut coalescing (skipping host-only CPU write splits).
    pub(crate) bubble_cut: bool,
    /// Max Metal encoders per CB before splitting.
    pub(crate) max_encoders_per_cb: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            dual_queue: true,
            offload_direct_compute: true,
            bubble_cut: true,
            max_encoders_per_cb: 448,
        }
    }
}

/// Output of [`DagScheduler::schedule`].
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct FrameSchedule {
    pub(crate) cbs: Vec<ScheduledCb>,
    pub(crate) edges: Vec<DagEdge>,
    pub(crate) node_queue: Vec<QueueKind>,
    pub(crate) node_cb: Vec<usize>,
    pub(crate) cross_queue_events: usize,
    pub(crate) host_only_barriers_elided: usize,
    pub(crate) compute_nodes_offloaded: usize,
}

/// Deterministic dependency-DAG builder and deadlock-free dual-queue CB scheduler.
pub(crate) struct DagScheduler;

impl DagScheduler {
    /// Builds the exact RAW/WAR/WAW/Fence/CpuWrite/Private/Present dependency edges
    /// for `nodes` in ground-truth serial order `0..nodes.len()`.
    pub(crate) fn build_edges(nodes: &[DagNode], bubble_cut: bool) -> (Vec<DagEdge>, usize) {
        let mut edges = Vec::new();
        let mut last_writer: HashMap<u64, usize> = HashMap::new();
        let mut last_readers: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut last_global_writer: Option<usize> = None;
        let mut last_global_readers: Vec<usize> = Vec::new();
        let mut last_fence_signal: HashMap<u64, (u64, usize)> = HashMap::new();
        let mut last_gpu_cpu_barrier: Option<usize> = None;
        let mut last_private: Option<usize> = None;
        let mut last_rt_build: Option<usize> = None;
        let mut unjoined_by_orig_queue: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut last_fence_wait_by_orig_queue: [Option<usize>; 2] = [None, None];
        let mut host_only_elided = 0usize;

        for (i, node) in nodes.iter().enumerate() {
            debug_assert_eq!(node.seq, i, "DagNode::seq must equal slice index");
            let oq = node.orig_queue.index();

            // Every node on `orig_queue` after an earlier `FenceWait` on the same
            // guest queue must execute after that `FenceWait` (even if offloaded).
            if let Some(fw) = last_fence_wait_by_orig_queue[oq] {
                edges.push(DagEdge {
                    producer: fw,
                    consumer: i,
                    hazard: HazardKind::FenceOrder,
                    resource: None,
                });
            }

            // 1. Original-queue fence/signal/barrier ordering:
            //    - FenceSignal / FenceWait / CpuWriteBarrier orders behind ALL prior unjoined
            //      nodes on the same guest queue (including offloaded compute nodes!).
            //    - FenceWait also orders behind the matching FenceSignal across queues.
            match node.kind {
                NodeKind::FenceSignal { fence_id, value } => {
                    for &prev in &unjoined_by_orig_queue[oq] {
                        edges.push(DagEdge {
                            producer: prev,
                            consumer: i,
                            hazard: HazardKind::FenceOrder,
                            resource: None,
                        });
                    }
                    unjoined_by_orig_queue[oq].clear();
                    unjoined_by_orig_queue[oq].push(i);
                    last_fence_signal.insert(fence_id, (value, i));
                }
                NodeKind::FenceWait { fence_id, value } => {
                    if let Some(&(sig_val, sig_node)) = last_fence_signal.get(&fence_id)
                        && sig_val >= value
                    {
                        edges.push(DagEdge {
                            producer: sig_node,
                            consumer: i,
                            hazard: HazardKind::FenceOrder,
                            resource: None,
                        });
                    }
                    for &prev in &unjoined_by_orig_queue[oq] {
                        edges.push(DagEdge {
                            producer: prev,
                            consumer: i,
                            hazard: HazardKind::FenceOrder,
                            resource: None,
                        });
                    }
                    unjoined_by_orig_queue[oq].clear();
                    unjoined_by_orig_queue[oq].push(i);
                    last_fence_wait_by_orig_queue[oq] = Some(i);
                }
                NodeKind::CpuWriteBarrier { gpu_reachable } => {
                    if let Some(cpu_bar) = last_gpu_cpu_barrier
                        && (gpu_reachable || !bubble_cut)
                    {
                        edges.push(DagEdge {
                            producer: cpu_bar,
                            consumer: i,
                            hazard: HazardKind::CpuWriteOrder,
                            resource: None,
                        });
                    }
                    for &prev in &unjoined_by_orig_queue[oq] {
                        edges.push(DagEdge {
                            producer: prev,
                            consumer: i,
                            hazard: HazardKind::FenceOrder,
                            resource: None,
                        });
                    }
                    if gpu_reachable || !bubble_cut {
                        unjoined_by_orig_queue[oq].clear();
                        unjoined_by_orig_queue[oq].push(i);
                        last_gpu_cpu_barrier = Some(i);
                    } else {
                        unjoined_by_orig_queue[oq].push(i);
                        host_only_elided += 1;
                    }
                }
                NodeKind::Present => {
                    // Present depends on all prior work that has not been shadowed by a later Present.
                    for p in 0..i {
                        if !matches!(nodes[p].kind, NodeKind::CpuWriteBarrier { gpu_reachable: false } if bubble_cut) {
                            edges.push(DagEdge {
                                producer: p,
                                consumer: i,
                                hazard: HazardKind::PresentOrder,
                                resource: None,
                            });
                        }
                    }
                    unjoined_by_orig_queue[oq].clear();
                    unjoined_by_orig_queue[oq].push(i);
                }
                _ => {
                    unjoined_by_orig_queue[oq].push(i);
                }
            }

            // 2. GPU-reachable CPU write barrier orders subsequent GPU work.
            if let Some(cpu_bar) = last_gpu_cpu_barrier
                && cpu_bar != i
                && !matches!(node.kind, NodeKind::CpuWriteBarrier { gpu_reachable: false } if bubble_cut)
            {
                edges.push(DagEdge {
                    producer: cpu_bar,
                    consumer: i,
                    hazard: HazardKind::CpuWriteOrder,
                    resource: None,
                });
            }

            // 3. Renderer-private state (MetalFX, RT bridge, ambient) is strictly serialized.
            if node.is_private || matches!(node.kind, NodeKind::RtBuild) {
                if let Some(prev_priv) = last_private {
                    edges.push(DagEdge {
                        producer: prev_priv,
                        consumer: i,
                        hazard: HazardKind::PrivateState,
                        resource: None,
                    });
                }
                last_private = Some(i);
            }
            if matches!(node.kind, NodeKind::RtBuild) {
                last_rt_build = Some(i);
            } else if let Some(rt) = last_rt_build
                && matches!(node.kind, NodeKind::ComputeBatch | NodeKind::GraphicsPass)
            {
                // Compute rayQuery or graphics RT readers must follow any earlier BLAS/TLAS build.
                edges.push(DagEdge {
                    producer: rt,
                    consumer: i,
                    hazard: HazardKind::PrivateState,
                    resource: None,
                });
            }

            // 4. Exact RAW / WAR / WAW resource hazard analysis.
            if node.accesses.unknown_read {
                if let Some(gw) = last_global_writer {
                    edges.push(DagEdge { producer: gw, consumer: i, hazard: HazardKind::GlobalMemory, resource: Some(GLOBAL_MEMORY_RESOURCE) });
                }
                for (&res, &w) in &last_writer {
                    edges.push(DagEdge { producer: w, consumer: i, hazard: HazardKind::Raw, resource: Some(res) });
                }
            } else {
                for &r in &node.accesses.reads {
                    if let Some(gw) = last_global_writer {
                        edges.push(DagEdge { producer: gw, consumer: i, hazard: HazardKind::GlobalMemory, resource: Some(r) });
                    }
                    if let Some(&w) = last_writer.get(&r) {
                        edges.push(DagEdge { producer: w, consumer: i, hazard: HazardKind::Raw, resource: Some(r) });
                    }
                }
            }

            if node.accesses.unknown_write {
                if let Some(gw) = last_global_writer {
                    edges.push(DagEdge { producer: gw, consumer: i, hazard: HazardKind::GlobalMemory, resource: Some(GLOBAL_MEMORY_RESOURCE) });
                }
                for &gr in &last_global_readers {
                    edges.push(DagEdge { producer: gr, consumer: i, hazard: HazardKind::GlobalMemory, resource: Some(GLOBAL_MEMORY_RESOURCE) });
                }
                for (&res, &w) in &last_writer {
                    edges.push(DagEdge { producer: w, consumer: i, hazard: HazardKind::Waw, resource: Some(res) });
                }
                for (&res, readers) in &last_readers {
                    for &r in readers {
                        edges.push(DagEdge { producer: r, consumer: i, hazard: HazardKind::War, resource: Some(res) });
                    }
                }
                last_global_writer = Some(i);
                last_global_readers.clear();
                last_writer.clear();
                last_readers.clear();
            } else {
                for &w_res in &node.accesses.writes {
                    if let Some(gw) = last_global_writer {
                        edges.push(DagEdge { producer: gw, consumer: i, hazard: HazardKind::GlobalMemory, resource: Some(w_res) });
                    }
                    for &gr in &last_global_readers {
                        if gr != i {
                            edges.push(DagEdge { producer: gr, consumer: i, hazard: HazardKind::GlobalMemory, resource: Some(w_res) });
                        }
                    }
                    if let Some(&prev_w) = last_writer.get(&w_res) {
                        edges.push(DagEdge { producer: prev_w, consumer: i, hazard: HazardKind::Waw, resource: Some(w_res) });
                    }
                    if let Some(readers) = last_readers.get(&w_res) {
                        for &r in readers {
                            if r != i {
                                edges.push(DagEdge { producer: r, consumer: i, hazard: HazardKind::War, resource: Some(w_res) });
                            }
                        }
                    }
                }
                // Update tracking state after recording all edges for node `i`.
                if node.accesses.unknown_read {
                    last_global_readers.push(i);
                } else {
                    for &r in &node.accesses.reads {
                        last_readers.entry(r).or_default().push(i);
                    }
                }
                for &w_res in &node.accesses.writes {
                    last_writer.insert(w_res, i);
                    last_readers.remove(&w_res);
                }
            }
        }

        // Deduplicate identical (producer, consumer) pairs deterministically (keeping first hazard reason).
        edges.sort_by_key(|e| (e.consumer, e.producer));
        edges.dedup_by_key(|e| (e.consumer, e.producer));
        (edges, host_only_elided)
    }

    /// Assigns queues and builds deadlock-free coalesced CBs with exact `MTLEvent` edges.
    pub(crate) fn schedule(nodes: &[DagNode], config: SchedulerConfig) -> FrameSchedule {
        let n = nodes.len();
        let (edges, host_only_barriers_elided) = Self::build_edges(nodes, config.bubble_cut);

        // Build adjacency list of incoming dependencies per node.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for edge in &edges {
            preds[edge.consumer].push(edge.producer);
        }

        // Open CB state per hardware queue.
        struct OpenCb {
            nodes: Vec<usize>,
            encoders: usize,
            est_gpu_us: f64,
            /// Other queue's event value waited for at this CB's start.
            waited_other: u64,
            /// Own queue's event value waited for at this CB's start.
            waited_self: u64,
        }

        let mut open: [Option<OpenCb>; 2] = [None, None];
        let mut committed_event: [u64; 2] = [0, 0];
        let mut waited_other_committed: [u64; 2] = [0, 0];
        let mut cbs: Vec<ScheduledCb> = Vec::new();
        let mut node_queue = vec![QueueKind::Graphics; n];
        let mut node_cb = vec![usize::MAX; n];
        let mut node_committed_event: Vec<Option<(QueueKind, u64)>> = vec![None; n];
        let mut cross_queue_events = 0usize;
        let mut compute_nodes_offloaded = 0usize;

        let commit_lane = |lane: QueueKind,
                           reason: CbSplitReason,
                           open: &mut [Option<OpenCb>; 2],
                           committed_event: &mut [u64; 2],
                           waited_other_committed: &mut [u64; 2],
                           cbs: &mut Vec<ScheduledCb>,
                           node_cb: &mut [usize],
                           node_committed_event: &mut [Option<(QueueKind, u64)>],
                           cross_queue_events: &mut usize| {
            let Some(cb) = open[lane.index()].take() else { return };
            let rank = cbs.len();
            committed_event[lane.index()] += 1;
            let sig = committed_event[lane.index()];
            let mut wait_events = Vec::new();
            if cb.waited_self != 0 {
                wait_events.push(EventWait { source_queue: lane, value: cb.waited_self });
            }
            if cb.waited_other != 0 {
                wait_events.push(EventWait { source_queue: lane.other(), value: cb.waited_other });
                waited_other_committed[lane.index()] = waited_other_committed[lane.index()].max(cb.waited_other);
                *cross_queue_events += 1;
            }
            for &nid in &cb.nodes {
                node_cb[nid] = rank;
                node_committed_event[nid] = Some((lane, sig));
            }
            cbs.push(ScheduledCb {
                commit_rank: rank,
                queue: lane,
                nodes: cb.nodes,
                encoders: cb.encoders,
                wait_events,
                signal_value: sig,
                est_gpu_us: cb.est_gpu_us,
                split_reason: reason,
            });
        };

        for (i, node) in nodes.iter().enumerate() {
            // Determine target hardware queue for node `i`.
            let target_queue = if !config.dual_queue {
                QueueKind::Graphics
            } else {
                match node.kind {
                    NodeKind::ComputeBatch if !node.is_private => {
                        if node.orig_queue == QueueKind::AsyncCompute {
                            QueueKind::AsyncCompute
                        } else if config.offload_direct_compute && node.accesses.is_pure_known() {
                            // Only offload direct-queue compute if it does NOT have a tight
                            // dependency on the currently open Graphics CB (which would force
                            // splitting Graphics for zero overlap gain) — UNLESS the Graphics CB
                            // already has meaningful work or this compute batch is independent!
                            let depends_on_open_gfx = open[QueueKind::Graphics.index()]
                                .as_ref()
                                .is_some_and(|gfx| preds[i].iter().any(|p| gfx.nodes.contains(p)));
                            if !depends_on_open_gfx {
                                compute_nodes_offloaded += 1;
                                QueueKind::AsyncCompute
                            } else {
                                QueueKind::Graphics
                            }
                        } else {
                            QueueKind::Graphics
                        }
                    }
                    NodeKind::FenceSignal { .. }
                    | NodeKind::FenceWait { .. }
                    | NodeKind::CpuWriteBarrier { gpu_reachable: false }
                        if node.orig_queue == QueueKind::AsyncCompute =>
                    {
                        QueueKind::AsyncCompute
                    }
                    NodeKind::Meta => node.orig_queue,
                    _ => QueueKind::Graphics,
                }
            };
            node_queue[i] = target_queue;

            // Step 1: If any predecessor lives in the OTHER queue's currently OPEN CB,
            // commit that other queue's CB NOW so its MTLEvent signal value exists before
            // `target_queue` waits on it (guarantees strict commit-rank acyclicity!).
            let other = target_queue.other();
            let pred_in_open_other = open[other.index()]
                .as_ref()
                .is_some_and(|o| preds[i].iter().any(|p| o.nodes.contains(p)));
            if pred_in_open_other {
                commit_lane(
                    other,
                    CbSplitReason::CrossQueueProducerFlush,
                    &mut open,
                    &mut committed_event,
                    &mut waited_other_committed,
                    &mut cbs,
                    &mut node_cb,
                    &mut node_committed_event,
                    &mut cross_queue_events,
                );
            }

            // Step 2: Compute the exact MTLEvent value on `other` that node `i` must wait for.
            let mut required_other_wait = 0u64;
            for &p in &preds[i] {
                if let Some((q, ev)) = node_committed_event[p]
                    && q == other
                {
                    required_other_wait = required_other_wait.max(ev);
                }
            }

            // Step 3: Check if `target_queue`'s currently open CB must be committed first:
            //   - A new cross-queue wait higher than what the open CB already waited for
            //     (waits can only be encoded at a CB's start!).
            //   - Encoder cap reached.
            //   - GPU-reachable CPU write barrier (or any CPU write barrier when bubble_cut is off).
            let already_covered_by_open = open[target_queue.index()]
                .as_ref()
                .map_or(waited_other_committed[target_queue.index()], |o| {
                    o.waited_other.max(waited_other_committed[target_queue.index()])
                });
            let needs_new_cross_wait = required_other_wait > already_covered_by_open;
            let hits_encoder_cap = open[target_queue.index()]
                .as_ref()
                .is_some_and(|o| o.encoders > 0 && o.encoders + node.encoders > config.max_encoders_per_cb);
            let cpu_barrier_split = match node.kind {
                NodeKind::CpuWriteBarrier { gpu_reachable } => gpu_reachable || !config.bubble_cut,
                _ => false,
            };

            if open[target_queue.index()].is_some() {
                if needs_new_cross_wait {
                    commit_lane(
                        target_queue,
                        CbSplitReason::CrossQueueWait,
                        &mut open,
                        &mut committed_event,
                        &mut waited_other_committed,
                        &mut cbs,
                        &mut node_cb,
                        &mut node_committed_event,
                        &mut cross_queue_events,
                    );
                } else if hits_encoder_cap {
                    commit_lane(
                        target_queue,
                        CbSplitReason::EncoderCap,
                        &mut open,
                        &mut committed_event,
                        &mut waited_other_committed,
                        &mut cbs,
                        &mut node_cb,
                        &mut node_committed_event,
                        &mut cross_queue_events,
                    );
                } else if cpu_barrier_split {
                    commit_lane(
                        target_queue,
                        CbSplitReason::CpuWriteBarrier,
                        &mut open,
                        &mut committed_event,
                        &mut waited_other_committed,
                        &mut cbs,
                        &mut node_cb,
                        &mut node_committed_event,
                        &mut cross_queue_events,
                    );
                }
            }

            // Step 4: Append node `i` to `target_queue`'s open CB (opening one if needed).
            let lane_slot = &mut open[target_queue.index()];
            if lane_slot.is_none() {
                let wait_other = if required_other_wait > waited_other_committed[target_queue.index()] {
                    required_other_wait
                } else {
                    0
                };
                *lane_slot = Some(OpenCb {
                    nodes: Vec::new(),
                    encoders: 0,
                    est_gpu_us: 0.0,
                    waited_other: wait_other,
                    waited_self: committed_event[target_queue.index()],
                });
            }
            let cur = lane_slot.as_mut().unwrap();
            cur.nodes.push(i);
            cur.encoders += node.encoders;
            cur.est_gpu_us += node.est_gpu_us;

            // Step 5: Present flushes its CB immediately (strict frame presentation boundary).
            if matches!(node.kind, NodeKind::Present) {
                commit_lane(
                    target_queue,
                    CbSplitReason::Present,
                    &mut open,
                    &mut committed_event,
                    &mut waited_other_committed,
                    &mut cbs,
                    &mut node_cb,
                    &mut node_committed_event,
                    &mut cross_queue_events,
                );
            }
        }

        // Flush any remaining open CBs at end of frame (compute first, then graphics).
        for lane in [QueueKind::AsyncCompute, QueueKind::Graphics] {
            commit_lane(
                lane,
                CbSplitReason::EndOfFrame,
                &mut open,
                &mut committed_event,
                &mut waited_other_committed,
                &mut cbs,
                &mut node_cb,
                &mut node_committed_event,
                &mut cross_queue_events,
            );
        }

        FrameSchedule {
            cbs,
            edges,
            node_queue,
            node_cb,
            cross_queue_events,
            host_only_barriers_elided,
            compute_nodes_offloaded,
        }
    }
}

// ---------------------------------------------------------------------------
// Ground-Truth Serial Equivalence & Exhaustive Hazard-Ordering Verifier
// ---------------------------------------------------------------------------

/// Detailed verification report produced by [`verify_schedule`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct VerifyReport {
    pub(crate) hazard_violations: usize,
    pub(crate) deadlocks: usize,
    pub(crate) fence_ordering_violations: usize,
    pub(crate) missing_or_dup_nodes: usize,
    pub(crate) invalid_event_waits: usize,
    pub(crate) pairs_checked: usize,
    pub(crate) first_violation: Option<String>,
}

impl VerifyReport {
    #[cfg(test)]
    pub(crate) fn is_pass(&self) -> bool {
        self.hazard_violations == 0
            && self.deadlocks == 0
            && self.fence_ordering_violations == 0
            && self.missing_or_dup_nodes == 0
            && self.invalid_event_waits == 0
    }
}

/// Checks whether two nodes `(a, b)` with `a.seq < b.seq` have ANY semantic hazard
/// that must be preserved by the dual-queue CB schedule.
fn pair_hazard(a: &DagNode, b: &DagNode, bubble_cut: bool) -> Option<HazardKind> {
    // Present must follow all prior GPU/fence/reachable work.
    if matches!(b.kind, NodeKind::Present)
        && !matches!(a.kind, NodeKind::CpuWriteBarrier { gpu_reachable: false } if bubble_cut)
    {
        return Some(HazardKind::PresentOrder);
    }
    // Private state (MetalFX, RT bridge, ambient) is strictly serialized.
    if (a.is_private || matches!(a.kind, NodeKind::RtBuild))
        && (b.is_private || matches!(b.kind, NodeKind::RtBuild))
    {
        return Some(HazardKind::PrivateState);
    }
    if matches!(a.kind, NodeKind::RtBuild)
        && matches!(b.kind, NodeKind::ComputeBatch | NodeKind::GraphicsPass)
    {
        return Some(HazardKind::PrivateState);
    }
    // GPU-reachable CPU write barriers order all subsequent GPU work.
    if let NodeKind::CpuWriteBarrier { gpu_reachable } = a.kind
        && (gpu_reachable || !bubble_cut)
        && !matches!(b.kind, NodeKind::CpuWriteBarrier { gpu_reachable: false } if bubble_cut)
    {
        return Some(HazardKind::CpuWriteOrder);
    }
    // Same guest queue fence ordering.
    if a.orig_queue == b.orig_queue
        && (matches!(b.kind, NodeKind::FenceSignal { .. } | NodeKind::FenceWait { .. } | NodeKind::CpuWriteBarrier { .. })
            || matches!(a.kind, NodeKind::FenceWait { .. }))
    {
        return Some(HazardKind::FenceOrder);
    }
    // Cross-queue fence signal -> fence wait ordering.
    if let (
        NodeKind::FenceSignal { fence_id: sf, value: sv },
        NodeKind::FenceWait { fence_id: wf, value: wv },
    ) = (a.kind, b.kind)
        && sf == wf
        && sv >= wv
    {
        return Some(HazardKind::FenceOrder);
    }
    // Wildcard memory hazards.
    if a.accesses.unknown_write && (b.accesses.unknown_read || b.accesses.unknown_write || !b.accesses.reads.is_empty() || !b.accesses.writes.is_empty()) {
        return Some(HazardKind::GlobalMemory);
    }
    if b.accesses.unknown_write && (a.accesses.unknown_read || a.accesses.unknown_write || !a.accesses.reads.is_empty() || !a.accesses.writes.is_empty()) {
        return Some(HazardKind::GlobalMemory);
    }
    if a.accesses.unknown_read && !b.accesses.writes.is_empty() {
        return Some(HazardKind::GlobalMemory);
    }
    if b.accesses.unknown_read && !a.accesses.writes.is_empty() {
        return Some(HazardKind::GlobalMemory);
    }
    // Exact RAW / WAW / WAR hazards.
    for &w in &a.accesses.writes {
        if b.accesses.reads.contains(&w) {
            return Some(HazardKind::Raw);
        }
        if b.accesses.writes.contains(&w) {
            return Some(HazardKind::Waw);
        }
    }
    for &r in &a.accesses.reads {
        if b.accesses.writes.contains(&r) {
            return Some(HazardKind::War);
        }
    }
    None
}

/// Exhaustively verifies a [`FrameSchedule`] against the ground-truth serial oracle:
/// 1. Completeness (every node scheduled exactly once).
/// 2. Deadlock freedom (Kahn's topological sort over the full CB + `MTLEvent` graph).
/// 3. Exact happens-before reachability for EVERY conflicting pair `(i, j)` with `i < j`.
pub(crate) fn verify_schedule(
    nodes: &[DagNode],
    schedule: &FrameSchedule,
    bubble_cut: bool,
) -> VerifyReport {
    let mut report = VerifyReport::default();
    let n = nodes.len();
    let m = schedule.cbs.len();

    // 1. Verify every node `0..n` appears in exactly one CB, and track intra-CB position.
    let mut node_loc: Vec<Option<(usize, usize)>> = vec![None; n];
    for (cb_idx, cb) in schedule.cbs.iter().enumerate() {
        for (pos, &nid) in cb.nodes.iter().enumerate() {
            if nid >= n || node_loc[nid].is_some() {
                report.missing_or_dup_nodes += 1;
                if report.first_violation.is_none() {
                    report.first_violation = Some(format!("duplicate or out-of-range node {nid} in CB {cb_idx}"));
                }
            } else {
                node_loc[nid] = Some((cb_idx, pos));
            }
        }
    }
    for (nid, loc) in node_loc.iter().enumerate() {
        if loc.is_none() {
            report.missing_or_dup_nodes += 1;
            if report.first_violation.is_none() {
                report.first_violation = Some(format!("missing node {nid}"));
            }
        }
    }

    // 2. Build CB execution graph: same-queue FIFO order + MTLEvent signal->wait edges.
    let mut signal_to_cb: HashMap<(QueueKind, u64), usize> = HashMap::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut indeg: Vec<usize> = vec![0; m];
    let mut last_on_lane: [Option<usize>; 2] = [None, None];

    for (cb_idx, cb) in schedule.cbs.iter().enumerate() {
        signal_to_cb.insert((cb.queue, cb.signal_value), cb_idx);
        if let Some(prev_cb) = last_on_lane[cb.queue.index()] {
            adj[prev_cb].push(cb_idx);
            indeg[cb_idx] += 1;
        }
        last_on_lane[cb.queue.index()] = Some(cb_idx);
    }

    for (cb_idx, cb) in schedule.cbs.iter().enumerate() {
        for wait in &cb.wait_events {
            match signal_to_cb.get(&(wait.source_queue, wait.value)) {
                Some(&prod_cb) => {
                    if prod_cb == cb_idx || schedule.cbs[prod_cb].commit_rank >= cb.commit_rank {
                        report.invalid_event_waits += 1;
                        if report.first_violation.is_none() {
                            report.first_violation = Some(format!(
                                "CB {cb_idx} waits on uncommitted/later CB {prod_cb} ({:?} val={})",
                                wait.source_queue, wait.value
                            ));
                        }
                    }
                    adj[prod_cb].push(cb_idx);
                    indeg[cb_idx] += 1;
                }
                None => {
                    report.invalid_event_waits += 1;
                    if report.first_violation.is_none() {
                        report.first_violation = Some(format!(
                            "CB {cb_idx} waits on nonexistent event ({:?}, {})",
                            wait.source_queue, wait.value
                        ));
                    }
                }
            }
        }
    }

    // 3. Kahn's topological sort to prove 0 deadlocks (strict DAG).
    let mut q = VecDeque::new();
    let mut indeg_work = indeg.clone();
    for (cb_idx, &d) in indeg_work.iter().enumerate() {
        if d == 0 {
            q.push_back(cb_idx);
        }
    }
    let mut topo = Vec::with_capacity(m);
    while let Some(u) = q.pop_front() {
        topo.push(u);
        for &v in &adj[u] {
            indeg_work[v] -= 1;
            if indeg_work[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if topo.len() != m {
        report.deadlocks = m - topo.len();
        if report.first_violation.is_none() {
            report.first_violation = Some(format!("cycle detected across {} CBs", report.deadlocks));
        }
        return report;
    }

    // 4. Compute exact transitive reachability bitsets over CBs (O(m * (m + E) / 64)).
    let words = m.div_ceil(64).max(1);
    let mut reach: Vec<Vec<u64>> = vec![vec![0u64; words]; m];
    for &u in topo.iter().rev() {
        for &v in &adj[u] {
            reach[u][v / 64] |= 1u64 << (v % 64);
            for w in 0..words {
                let bits = reach[v][w];
                reach[u][w] |= bits;
            }
        }
    }
    let cb_reaches = |a_cb: usize, b_cb: usize| -> bool {
        (reach[a_cb][b_cb / 64] & (1u64 << (b_cb % 64))) != 0
    };

    // 5. Exhaustive pairwise check against the ground-truth serial oracle.
    for i in 0..n {
        let Some((cb_i, pos_i)) = node_loc[i] else { continue };
        for j in (i + 1)..n {
            let Some((cb_j, pos_j)) = node_loc[j] else { continue };
            let Some(hazard) = pair_hazard(&nodes[i], &nodes[j], bubble_cut) else {
                continue;
            };
            report.pairs_checked += 1;
            let ordered = if cb_i == cb_j {
                pos_i < pos_j
            } else {
                cb_reaches(cb_i, cb_j)
            };
            if !ordered {
                if hazard == HazardKind::FenceOrder {
                    report.fence_ordering_violations += 1;
                } else {
                    report.hazard_violations += 1;
                }
                if report.first_violation.is_none() {
                    report.first_violation = Some(format!(
                        "unordered {:?} hazard between node {i} (CB {cb_i}) and node {j} (CB {cb_j})",
                        hazard
                    ));
                }
            }
        }
    }

    report
}

// ---------------------------------------------------------------------------
// Deterministic Timeline & Bit-Exact Execution Simulator (for Benchmarks)
// ---------------------------------------------------------------------------

/// Hardware timing model parameters calibrated to live M3 Max Metal telemetry
/// (`3.7-4.6 ms` across `14-29` CBs -> `~165 us` inter-CB bubble per commit).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuSimParams {
    /// Inter-CB submission/event bubble overhead per CB commit (microseconds).
    pub(crate) inter_cb_bubble_us: f64,
    /// Cross-queue `MTLEvent` handoff latency when switching engines (microseconds).
    pub(crate) cross_event_handoff_us: f64,
}

impl Default for GpuSimParams {
    fn default() -> Self {
        Self {
            inter_cb_bubble_us: 165.0,
            cross_event_handoff_us: 12.0,
        }
    }
}

/// Simulated GPU execution metrics for a [`FrameSchedule`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct SimMetrics {
    pub(crate) cb_commits: usize,
    pub(crate) cross_queue_events: usize,
    pub(crate) total_gpu_exec_ms: f64,
    pub(crate) total_bubble_ms: f64,
    pub(crate) wall_gpu_ms: f64,
    /// Hardware concurrency factor: `total_gpu_exec_ms / pure_exec_wall_ms` (`> 1.0` = overlap!).
    pub(crate) overlap_factor: f64,
    /// End-to-end effective overlap including bubbles: `total_gpu_exec_ms / wall_gpu_ms`.
    pub(crate) effective_overlap: f64,
}

/// Simulates dual-queue GPU execution of `schedule`, returning makespan, bubble time,
/// and true compute/render overlap factor.
pub(crate) fn simulate_gpu_timeline(schedule: &FrameSchedule, params: GpuSimParams) -> SimMetrics {
    let mut signal_end_us: HashMap<(QueueKind, u64), f64> = HashMap::new();
    let mut signal_end_pure_us: HashMap<(QueueKind, u64), f64> = HashMap::new();
    let mut lane_free_us = [0.0f64; 2];
    let mut lane_free_pure_us = [0.0f64; 2];
    let mut total_exec_us = 0.0f64;
    let mut total_bubble_us = 0.0f64;

    for cb in &schedule.cbs {
        let mut ready_us = lane_free_us[cb.queue.index()];
        let mut ready_pure_us = lane_free_pure_us[cb.queue.index()];
        let mut had_wait = false;

        for wait in &cb.wait_events {
            if let Some(&t) = signal_end_us.get(&(wait.source_queue, wait.value)) {
                let extra = if wait.source_queue == cb.queue { 0.0 } else { params.cross_event_handoff_us };
                ready_us = ready_us.max(t + extra);
                had_wait = true;
            }
            if let Some(&t_pure) = signal_end_pure_us.get(&(wait.source_queue, wait.value)) {
                ready_pure_us = ready_pure_us.max(t_pure);
            }
        }

        let bubble = if cb.commit_rank == 0 && !had_wait { 0.0 } else { params.inter_cb_bubble_us };
        let start_us = ready_us + bubble;
        let end_us = start_us + cb.est_gpu_us;
        let end_pure_us = ready_pure_us + cb.est_gpu_us;

        lane_free_us[cb.queue.index()] = end_us;
        lane_free_pure_us[cb.queue.index()] = end_pure_us;
        signal_end_us.insert((cb.queue, cb.signal_value), end_us);
        signal_end_pure_us.insert((cb.queue, cb.signal_value), end_pure_us);

        total_exec_us += cb.est_gpu_us;
        total_bubble_us += bubble;
    }

    let wall_us = lane_free_us[0].max(lane_free_us[1]).max(1e-6);
    let wall_pure_us = lane_free_pure_us[0].max(lane_free_pure_us[1]).max(1e-6);

    SimMetrics {
        cb_commits: schedule.cbs.len(),
        cross_queue_events: schedule.cross_queue_events,
        total_gpu_exec_ms: total_exec_us / 1000.0,
        total_bubble_ms: total_bubble_us / 1000.0,
        wall_gpu_ms: wall_us / 1000.0,
        overlap_factor: total_exec_us / wall_pure_us,
        effective_overlap: total_exec_us / wall_us,
    }
}

/// Deterministic state-machine oracle: executes `nodes` in a given node order and
/// returns the final hash state of every resource (`HashMap<u64, u64>`).
/// Used to prove **bit-exact** equivalence between serial execution and adversarial
/// dual-queue topological interleavings of `schedule`.
#[cfg(test)]
pub(crate) fn execute_deterministic_state(nodes: &[DagNode], order: &[usize]) -> HashMap<u64, u64> {
    let mut mem: HashMap<u64, u64> = HashMap::new();
    let mut global_state = 0x9e37_79b9_7f4a_7c15u64;
    let mix = |a: u64, b: u64| -> u64 {
        (a ^ b.wrapping_mul(0xbf58_476d_1ce4_e5b9)).rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb)
    };

    for &nid in order {
        let node = &nodes[nid];
        let mut acc = mix(node.seq as u64 + 1, 0x517c_c1b7_2722_0a95);
        if node.accesses.unknown_read {
            let mut keys: Vec<u64> = mem.keys().copied().collect();
            keys.sort_unstable();
            for k in keys {
                acc = mix(acc, mem[&k]);
            }
            acc = mix(acc, global_state);
        } else {
            for &r in &node.accesses.reads {
                let v = mem.get(&r).copied().unwrap_or(r ^ 0x1234_5678);
                acc = mix(acc, v);
            }
            acc = mix(acc, global_state);
        }
        if node.accesses.unknown_write {
            global_state = mix(global_state, acc);
            let mut keys: Vec<u64> = mem.keys().copied().collect();
            keys.sort_unstable();
            for k in keys {
                let v = mix(mem[&k], acc);
                mem.insert(k, v);
            }
        } else {
            for &w in &node.accesses.writes {
                let prev = mem.get(&w).copied().unwrap_or(0);
                mem.insert(w, mix(prev, acc ^ w));
            }
        }
    }
    mem.insert(GLOBAL_MEMORY_RESOURCE, global_state);
    mem
}

/// Generates an adversarial valid topological execution order of `schedule` where
/// ready `AsyncCompute` CBs are prioritized ahead of ready `Graphics` CBs (maximum
/// legal out-of-order interleaving!).
#[cfg(test)]
pub(crate) fn adversarial_interleaved_node_order(schedule: &FrameSchedule) -> Vec<usize> {
    let m = schedule.cbs.len();
    let mut signal_to_cb: HashMap<(QueueKind, u64), usize> = HashMap::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut indeg: Vec<usize> = vec![0; m];
    let mut last_on_lane: [Option<usize>; 2] = [None, None];

    for (cb_idx, cb) in schedule.cbs.iter().enumerate() {
        signal_to_cb.insert((cb.queue, cb.signal_value), cb_idx);
        if let Some(prev) = last_on_lane[cb.queue.index()] {
            adj[prev].push(cb_idx);
            indeg[cb_idx] += 1;
        }
        last_on_lane[cb.queue.index()] = Some(cb_idx);
    }
    for (cb_idx, cb) in schedule.cbs.iter().enumerate() {
        for wait in &cb.wait_events {
            if let Some(&prod) = signal_to_cb.get(&(wait.source_queue, wait.value)) {
                adj[prod].push(cb_idx);
                indeg[cb_idx] += 1;
            }
        }
    }

    let mut ready_compute = VecDeque::new();
    let mut ready_gfx = VecDeque::new();
    for (cb_idx, &d) in indeg.iter().enumerate() {
        if d == 0 {
            if schedule.cbs[cb_idx].queue == QueueKind::AsyncCompute {
                ready_compute.push_back(cb_idx);
            } else {
                ready_gfx.push_back(cb_idx);
            }
        }
    }

    let mut order = Vec::new();
    while let Some(u) = ready_compute.pop_back().or_else(|| ready_gfx.pop_back()) {
        order.extend_from_slice(&schedule.cbs[u].nodes);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                if schedule.cbs[v].queue == QueueKind::AsyncCompute {
                    ready_compute.push_back(v);
                } else {
                    ready_gfx.push_back(v);
                }
            }
        }
    }
    order
}

// ---------------------------------------------------------------------------
// Live Runtime Frame DAG Shadow Oracle & Telemetry
// ---------------------------------------------------------------------------

/// Accumulates one frame's live submissions and runs the DAG scheduler + hazard oracle
/// at `Present` in `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow` (verifying both the DAG
/// schedule and the actual live lane routing recorded for each submission).
#[derive(Default)]
pub(crate) struct FrameOverlapOracle {
    nodes: Vec<DagNode>,
    live_lanes: Vec<QueueKind>,
    total_violations: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    total_frames: u64,
}

impl FrameOverlapOracle {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn record_node(&mut self, node: DagNode) {
        self.record_node_with_lane(node, QueueKind::Graphics);
    }

    pub(crate) fn record_node_with_lane(&mut self, mut node: DagNode, actual_lane: QueueKind) {
        node.seq = self.nodes.len();
        self.nodes.push(node);
        self.live_lanes.push(actual_lane);
    }

    /// Runs the DAG scheduler + verifier on both the DAG schedule and the recorded
    /// actual live lane routing, clears the buffer, and returns
    /// `(schedule, verify_report, sim_serial, sim_opt)`.
    pub(crate) fn finish_frame(
        &mut self,
        config: SchedulerConfig,
    ) -> (FrameSchedule, VerifyReport, SimMetrics, SimMetrics) {
        let nodes = std::mem::take(&mut self.nodes);
        let live_lanes = std::mem::take(&mut self.live_lanes);
        let serial_cfg = SchedulerConfig {
            dual_queue: false,
            offload_direct_compute: false,
            bubble_cut: false,
            max_encoders_per_cb: config.max_encoders_per_cb,
        };
        let serial_sched = DagScheduler::schedule(&nodes, serial_cfg);
        let opt_sched = DagScheduler::schedule(&nodes, config);
        let mut report = verify_schedule(&nodes, &opt_sched, config.bubble_cut);
        let live_report = verify_live_routing(&nodes, &live_lanes, config.bubble_cut);
        report.hazard_violations += live_report.hazard_violations;
        report.deadlocks += live_report.deadlocks;
        report.fence_ordering_violations += live_report.fence_ordering_violations;
        report.missing_or_dup_nodes += live_report.missing_or_dup_nodes;
        report.invalid_event_waits += live_report.invalid_event_waits;
        if report.first_violation.is_none() {
            report.first_violation = live_report.first_violation;
        }
        let params = GpuSimParams::default();
        let sim_serial = simulate_gpu_timeline(&serial_sched, params);
        let sim_opt = simulate_gpu_timeline(&opt_sched, params);
        self.total_frames += 1;
        self.total_violations += (report.hazard_violations
            + report.deadlocks
            + report.fence_ordering_violations
            + report.invalid_event_waits) as u64;
        (opt_sched, report, sim_serial, sim_opt)
    }

    pub(crate) fn total_violations(&self) -> u64 {
        self.total_violations
    }

    #[cfg(test)]
    pub(crate) fn total_frames(&self) -> u64 {
        self.total_frames
    }
}

/// Verifies the actual live lane assignment recorded for each node (no fabricated
/// cross-queue joins: same-lane FIFO only, so any unsynchronized cross-lane hazard
/// is reported immediately as a violation).
pub(crate) fn verify_live_routing(
    nodes: &[DagNode],
    live_lanes: &[QueueKind],
    bubble_cut: bool,
) -> VerifyReport {
    let mut cbs: Vec<ScheduledCb> = Vec::new();
    let mut signal_val = [0u64; 2];
    let mut node_cb = vec![usize::MAX; nodes.len()];
    let mut node_queue = vec![QueueKind::Graphics; nodes.len()];

    for (i, node) in nodes.iter().enumerate() {
        let lane = live_lanes.get(i).copied().unwrap_or(QueueKind::Graphics);
        node_queue[i] = lane;
        let can_merge = cbs.last().is_some_and(|cb| cb.queue == lane);
        if can_merge {
            let cb_idx = cbs.len() - 1;
            let cb = &mut cbs[cb_idx];
            cb.nodes.push(i);
            cb.encoders += node.encoders;
            cb.est_gpu_us += node.est_gpu_us;
            node_cb[i] = cb_idx;
        } else {
            let prev = signal_val[lane.index()];
            let wait_events = if prev != 0 {
                vec![EventWait { source_queue: lane, value: prev }]
            } else {
                Vec::new()
            };
            signal_val[lane.index()] += 1;
            let cb_idx = cbs.len();
            cbs.push(ScheduledCb {
                commit_rank: cb_idx,
                queue: lane,
                nodes: vec![i],
                encoders: node.encoders,
                wait_events,
                signal_value: signal_val[lane.index()],
                est_gpu_us: node.est_gpu_us,
                split_reason: CbSplitReason::EndOfFrame,
            });
            node_cb[i] = cb_idx;
        }
    }

    let live_sched = FrameSchedule {
        cbs,
        edges: Vec::new(),
        node_queue,
        node_cb,
        cross_queue_events: 0,
        host_only_barriers_elided: 0,
        compute_nodes_offloaded: 0,
    };
    verify_schedule(nodes, &live_sched, bubble_cut)
}

static LIVE_ORACLE: OnceLock<Mutex<FrameOverlapOracle>> = OnceLock::new();

fn live_oracle() -> &'static Mutex<FrameOverlapOracle> {
    LIVE_ORACLE.get_or_init(|| Mutex::new(FrameOverlapOracle::default()))
}

/// Live runtime helper: records a submission node and its actual live lane into
/// the current frame's DAG oracle when `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow`.
pub(crate) fn record_live_node(node: DagNode, actual_lane: QueueKind) {
    let mut oracle = live_oracle().lock().unwrap_or_else(|e| e.into_inner());
    // Cap per-frame node count to avoid unbounded growth if Present hasn't fired yet (e.g. boot).
    if oracle.nodes.len() < 4096 {
        oracle.record_node_with_lane(node, actual_lane);
    }
}

/// Finishes the current frame in the live overlap oracle and formats the `[MetalCbOverlap]`
/// telemetry line (invoked only in `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow`).
pub(crate) fn finish_live_frame(frame: u64, mode_name: &str, bubble_cut: bool) -> String {
    let config = SchedulerConfig {
        dual_queue: true,
        offload_direct_compute: true,
        bubble_cut,
        max_encoders_per_cb: 448,
    };
    let (sched, report, sim_serial, sim_opt, total_violations) = {
        let mut oracle = live_oracle().lock().unwrap_or_else(|e| e.into_inner());
        let (sched, report, s0, s1) = oracle.finish_frame(config);
        (sched, report, s0, s1, oracle.total_violations())
    };
    let violations = report.hazard_violations
        + report.deadlocks
        + report.fence_ordering_violations
        + report.invalid_event_waits;
    if violations != 0 {
        tracing::error!(
            frame,
            violations,
            first = ?report.first_violation,
            "MetalCbOverlap hazard oracle detected ordering violation"
        );
    }
    format!(
        "[MetalCbOverlap] frame={frame} mode={mode_name} serial_cbs={} opt_cbs={} \
         cross_events={} offloaded_compute={} host_barriers_elided={} \
         sim_overlap={:.3}x sim_bubble_ms={:.3}->{:.3} \
         overlap_hazard_violations={violations} total_hazard_violations={total_violations}",
        sim_serial.cb_commits,
        sim_opt.cb_commits,
        sched.cross_queue_events,
        sched.compute_nodes_offloaded,
        sched.host_only_barriers_elided,
        sim_opt.overlap_factor,
        sim_serial.total_bubble_ms,
        sim_opt.total_bubble_ms,
    )
}

/// Host-compilable summary of a single `MetalOp` for unified, fail-closed
/// resource-identity DAG extraction.
///
/// Every resource ID placed in `unified_reads` / `unified_writes` / `rtv_resources`
/// / `dsv_resource` MUST live in the same unified resource-ID namespace. Any op that
/// touches heap slots without resource-pointer resolution, root descriptors (`top.set_u64`),
/// raw memory stores, indirect args, VBs/IBs, or untrackable copies MUST mark the
/// corresponding fail-closed flag so `classify_ops_to_node` sets `unknown_read` /
/// `unknown_write`.
#[derive(Clone, Debug)]
pub(crate) enum OpSummary {
    Compute {
        has_root_descriptors: bool,
        has_raw_memory_stores: bool,
        has_indirect_args: bool,
        has_unresolved_heap_slots: bool,
        unified_reads: Vec<u64>,
        unified_writes: Vec<u64>,
        is_private: bool,
    },
    Draw {
        rtv_resources: Vec<u64>,
        dsv_resource: Option<u64>,
        has_vb_or_ib_or_indirect: bool,
        has_heap_or_root_access: bool,
        writes_uav_or_raw: bool,
        unified_reads: Vec<u64>,
        unified_writes: Vec<u64>,
    },
    Rt,
    PrivateGraphics,
    Clear {
        target_resource: u64,
    },
    Resolve {
        dst_resource: u64,
    },
    CopyBlit,
    WriteBuffer {
        address: u64,
    },
    Barrier,
    /// Non-GPU memory/sync meta ops (`Write`, `Wait`, `CopyMemory`): never `ComputeBatch`.
    MetaMemoryOp {
        reads_unknown: bool,
        writes_unknown: bool,
        address: Option<u64>,
    },
    /// Pure no-GPU-op metadata (`Discard`, `ResolveUnread`): never `ComputeBatch`.
    MetaEmpty,
}

/// Classifies a slice of [`OpSummary`] entries into a conservatively sound,
/// unified-identity [`DagNode`].
pub(crate) fn classify_ops_to_node(orig_queue: QueueKind, ops: &[OpSummary]) -> DagNode {
    let mut has_graphics = false;
    let mut has_compute = false;
    let mut has_copy = false;
    let mut has_rt = false;
    let mut is_private = false;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut unknown_read = false;
    let mut unknown_write = false;
    let mut gpu_ops = 0usize;

    for op in ops {
        match op {
            OpSummary::Compute {
                has_root_descriptors,
                has_raw_memory_stores,
                has_indirect_args,
                has_unresolved_heap_slots,
                unified_reads,
                unified_writes,
                is_private: priv_op,
            } => {
                has_compute = true;
                gpu_ops += 1;
                if *priv_op {
                    is_private = true;
                }
                if *has_root_descriptors || *has_raw_memory_stores || *has_unresolved_heap_slots {
                    unknown_read = true;
                    unknown_write = true;
                }
                if *has_indirect_args {
                    unknown_read = true;
                }
                reads.extend_from_slice(unified_reads);
                writes.extend_from_slice(unified_writes);
            }
            OpSummary::Draw {
                rtv_resources,
                dsv_resource,
                has_vb_or_ib_or_indirect,
                has_heap_or_root_access,
                writes_uav_or_raw,
                unified_reads,
                unified_writes,
            } => {
                has_graphics = true;
                gpu_ops += 1;
                writes.extend_from_slice(rtv_resources);
                if let Some(dsv) = *dsv_resource {
                    reads.push(dsv);
                    writes.push(dsv);
                }
                if *has_vb_or_ib_or_indirect || *has_heap_or_root_access {
                    unknown_read = true;
                }
                if *writes_uav_or_raw {
                    unknown_write = true;
                }
                reads.extend_from_slice(unified_reads);
                writes.extend_from_slice(unified_writes);
            }
            OpSummary::Rt => {
                has_rt = true;
                gpu_ops += 1;
                is_private = true;
                unknown_read = true;
                unknown_write = true;
            }
            OpSummary::PrivateGraphics => {
                has_graphics = true;
                gpu_ops += 1;
                is_private = true;
                unknown_read = true;
                unknown_write = true;
            }
            OpSummary::Clear { target_resource } => {
                has_graphics = true;
                gpu_ops += 1;
                writes.push(*target_resource);
            }
            OpSummary::Resolve { dst_resource } => {
                has_graphics = true;
                gpu_ops += 1;
                writes.push(*dst_resource);
                unknown_read = true;
            }
            OpSummary::CopyBlit => {
                has_copy = true;
                gpu_ops += 1;
                unknown_read = true;
                unknown_write = true;
            }
            OpSummary::WriteBuffer { address } => {
                has_copy = true;
                gpu_ops += 1;
                writes.push(*address);
                unknown_write = true;
            }
            OpSummary::Barrier => {
                unknown_read = true;
                unknown_write = true;
            }
            OpSummary::MetaMemoryOp { reads_unknown, writes_unknown, address } => {
                if *reads_unknown {
                    unknown_read = true;
                }
                if *writes_unknown {
                    unknown_write = true;
                    if let Some(addr) = *address {
                        writes.push(addr);
                    }
                }
            }
            OpSummary::MetaEmpty => {}
        }
    }

    reads.sort_unstable();
    reads.dedup();
    writes.sort_unstable();
    writes.dedup();

    let kind = if has_rt {
        NodeKind::RtBuild
    } else if has_graphics {
        NodeKind::GraphicsPass
    } else if has_compute && !has_copy {
        NodeKind::ComputeBatch
    } else if has_copy {
        NodeKind::CopyBlit
    } else {
        NodeKind::Meta
    };

    DagNode {
        seq: 0,
        kind,
        orig_queue,
        accesses: AccessSet::new(reads, writes).with_unknown(unknown_read, unknown_write),
        encoders: gpu_ops,
        est_gpu_us: (gpu_ops as f64) * 180.0,
        is_private,
    }
}

#[cfg(windows)]
pub(crate) mod live {
    use super::*;
    use super::super::metal_async_queue::{AsyncQueueMode, Lane};
    use super::super::metal_render::{MetalDrawCall, MetalOp};

    #[inline]
    fn lane_to_queue(lane: Lane) -> QueueKind {
        match lane {
            Lane::Direct => QueueKind::Graphics,
            Lane::Compute => QueueKind::AsyncCompute,
        }
    }

    fn summarize_op(op: &MetalOp) -> OpSummary {
        match op {
            MetalOp::Compute(cmd) => OpSummary::Compute {
                has_root_descriptors: !cmd.top.is_empty()
                    || !cmd.guest_roots.is_empty()
                    || !cmd.tables.is_empty()
                    || !cmd.const_windows.is_empty(),
                has_raw_memory_stores: cmd.shader.has_raw_memory_stores(),
                has_indirect_args: matches!(cmd.grid, super::super::metal::ComputeGrid::Indirect(_)),
                has_unresolved_heap_slots: cmd.heap.is_some() || !cmd.deferred_slots.is_empty(),
                unified_reads: Vec::new(),
                unified_writes: Vec::new(),
                is_private: op.private().is_some(),
            },
            MetalOp::Draw(draw) => {
                let rtv_resources = draw.targets.iter().flatten().map(|t| t.resource as u64).collect();
                let dsv_resource = draw.depth.as_ref().map(|d| d.resource as u64);
                let has_vb_or_ib_or_indirect = !draw.vertex_buffers.is_empty()
                    || !draw.staged_vbs.is_empty()
                    || draw.geometry_vertices.is_some()
                    || matches!(
                        draw.call,
                        MetalDrawCall::DrawIndexed { .. }
                            | MetalDrawCall::DrawIndirect { .. }
                            | MetalDrawCall::DrawIndexedIndirect { .. }
                            | MetalDrawCall::DrawExpandedIndirect { .. }
                            | MetalDrawCall::DrawMeshIndirect { .. }
                    );
                let has_heap_or_root_access = draw.heap.is_some()
                    || !draw.deferred_slots.is_empty()
                    || !draw.primary_top.is_empty()
                    || !draw.pixel_top.is_empty()
                    || !draw.primary_tables.is_empty()
                    || !draw.pixel_tables.is_empty()
                    || !draw.primary_guest_roots.is_empty()
                    || !draw.pixel_guest_roots.is_empty()
                    || !draw.primary_windows.is_empty()
                    || !draw.pixel_windows.is_empty();
                let writes_uav_or_raw = draw.pso.primary_translation.image_stores
                    || draw.pso.pixel_translation.as_ref().is_some_and(|s| s.image_stores)
                    || draw.pso.primary_shader.has_raw_memory_stores()
                    || draw.pso.pixel_shader.as_ref().is_some_and(|s| s.has_raw_memory_stores());
                OpSummary::Draw {
                    rtv_resources,
                    dsv_resource,
                    has_vb_or_ib_or_indirect,
                    has_heap_or_root_access,
                    writes_uav_or_raw,
                    unified_reads: Vec::new(),
                    unified_writes: Vec::new(),
                }
            }
            MetalOp::Rt(_) => OpSummary::Rt,
            MetalOp::Upscale(_) | MetalOp::SkinFill(_) => OpSummary::PrivateGraphics,
            MetalOp::ClearRtv { target, .. }
            | MetalOp::ClearDsv { target, .. }
            | MetalOp::ClearRects { target, .. } => OpSummary::Clear {
                target_resource: target.resource as u64,
            },
            MetalOp::Resolve { dst_resource, .. } => OpSummary::Resolve {
                dst_resource: *dst_resource as u64,
            },
            MetalOp::CopyTexture { .. }
            | MetalOp::CopyBufferToTexture { .. }
            | MetalOp::CopyTextureToBuffer { .. }
            | MetalOp::CopyBuffer { .. } => OpSummary::CopyBlit,
            MetalOp::WriteBuffer { address, .. } => OpSummary::WriteBuffer { address: *address },
            MetalOp::UavBarrier(_) | MetalOp::DepthToNative { .. } => OpSummary::Barrier,
            MetalOp::Write { address, .. } => OpSummary::MetaMemoryOp {
                reads_unknown: false,
                writes_unknown: true,
                address: Some(*address),
            },
            MetalOp::Wait(_) => OpSummary::MetaMemoryOp {
                reads_unknown: true,
                writes_unknown: false,
                address: None,
            },
            MetalOp::CopyMemory { dst, .. } => OpSummary::MetaMemoryOp {
                reads_unknown: true,
                writes_unknown: true,
                address: Some(*dst as u64),
            },
            MetalOp::Discard { .. } | MetalOp::ResolveUnread { .. } => OpSummary::MetaEmpty,
        }
    }

    /// Classifies a live submission's `MetalOp` slice into a conservatively sound [`DagNode`].
    pub(crate) fn extract_node(orig_lane: Lane, ops: &[&MetalOp]) -> DagNode {
        let summaries: Vec<OpSummary> = ops.iter().map(|&op| summarize_op(op)).collect();
        classify_ops_to_node(lane_to_queue(orig_lane), &summaries)
    }

    /// Observes a live submission in the frame DAG shadow oracle.
    /// Runs ONLY in `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow` (zero per-frame cost in `Off` and `On`).
    pub(crate) fn observe_submission(actual_lane: Lane, ops: &[&MetalOp]) {
        if super::super::metal_async_queue::mode() != AsyncQueueMode::Shadow {
            return;
        }
        let orig_lane = super::super::metal_async_queue::shadow_guest_lane();
        let node = extract_node(orig_lane, ops);
        super::record_live_node(node, lane_to_queue(actual_lane));
    }
}

// ---------------------------------------------------------------------------
// Realistic GTA VI 28-CB / 256-Encoder Frame Generator & Randomized DAG Fuzzer
// ---------------------------------------------------------------------------

/// Generates a realistic GTA VI 28-CB / 256-encoder frame dependency DAG matching the
/// measured Wave 12.10a3 / 12.10b profile:
/// - Mix of G-buffer / shadow / lighting graphics passes, dependent compute passes,
///   independent async compute passes (particles, GI probes, skinning, culling, audio/physics),
///   host-only CPU write barriers (`cb_wait_cpu_writes=7`), GPU-reachable CPU write barriers,
///   cross-queue fences, and final `Present`.
#[cfg(test)]
pub(crate) fn build_gtavi_28cb_256enc_frame() -> Vec<DagNode> {
    let mut nodes = Vec::new();
    let mut push = |kind: NodeKind,
                    orig_queue: QueueKind,
                    reads: Vec<u64>,
                    writes: Vec<u64>,
                    encoders: usize,
                    est_gpu_us: f64,
                    is_private: bool| {
        let seq = nodes.len();
        nodes.push(DagNode {
            seq,
            kind,
            orig_queue,
            accesses: AccessSet::new(reads, writes),
            encoders,
            est_gpu_us,
            is_private,
        });
    };

    // Resource IDs:
    // 1..=8:  Scene vertex/mesh buffers & static textures (read-only shared inputs!)
    // 10..=15: Shadow cascade depth maps
    // 20..=26: G-buffer MRTs + HiZ depth
    // 30..=35: Async compute buffers (culling, skinning, particles, clouds, GI probes, SSR)
    // 40..=44: Lighting / HDR / PostFX / Backbuffer
    // 50..=52: RT TLAS / BLAS

    // Stage 1: Early frame culling & skinning (Async compute, reading static scene 1..4)
    push(NodeKind::ComputeBatch, QueueKind::AsyncCompute, vec![1, 2], vec![30], 14, 1800.0, false);
    push(NodeKind::ComputeBatch, QueueKind::AsyncCompute, vec![2, 3], vec![31], 12, 1600.0, false);
    push(NodeKind::FenceSignal { fence_id: 1, value: 1 }, QueueKind::AsyncCompute, vec![], vec![], 0, 0.0, false);

    // Stage 2: Shadow map cascades on Graphics (independent of particles/clouds!)
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![1, 3], vec![10, 11], 22, 3600.0, false);
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![1, 4], vec![12, 13], 20, 3400.0, false);

    // Stage 3: Independent weather/volumetric/particle simulation on AsyncCompute (overlaps shadows!)
    push(NodeKind::ComputeBatch, QueueKind::AsyncCompute, vec![4, 5], vec![32], 16, 2800.0, false);
    push(NodeKind::ComputeBatch, QueueKind::AsyncCompute, vec![5, 6], vec![33], 14, 2400.0, false);
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::AsyncCompute, vec![], vec![], 0, 0.0, false);

    // Stage 4: Main G-buffer pass (waits for culling/skinning fence 1, writes G-buffer 20..24)
    push(NodeKind::FenceWait { fence_id: 1, value: 1 }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![30, 31, 1], vec![20, 21, 22], 28, 6200.0, false);
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![30, 2], vec![23, 24], 24, 5100.0, false);

    // Stage 5: Independent direct-queue compute offload (terrain/foliage LOD + GI probe update)
    // Reads static 6, 7, writes disjoint 34, 35 -> offloads to AsyncCompute!
    push(NodeKind::ComputeBatch, QueueKind::Graphics, vec![6, 7], vec![34], 12, 2200.0, false);
    push(NodeKind::ComputeBatch, QueueKind::Graphics, vec![7, 8], vec![35], 10, 1900.0, false);
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);

    // Stage 6: HiZ depth pyramid + RT TLAS build (depends on G-buffer 24)
    push(NodeKind::ComputeBatch, QueueKind::Graphics, vec![24], vec![25], 8, 950.0, false);
    push(NodeKind::RtBuild, QueueKind::Graphics, vec![30, 31], vec![50], 6, 1200.0, true);
    push(NodeKind::FenceSignal { fence_id: 2, value: 1 }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);

    // Stage 7: Async compute reflections / AO / GI reading G-buffer + HiZ + RT TLAS (waits fence 2)
    push(NodeKind::FenceWait { fence_id: 2, value: 1 }, QueueKind::AsyncCompute, vec![], vec![], 0, 0.0, false);
    push(NodeKind::ComputeBatch, QueueKind::AsyncCompute, vec![20, 21, 24, 25, 50], vec![36], 14, 3100.0, false);
    push(NodeKind::ComputeBatch, QueueKind::AsyncCompute, vec![22, 25, 34, 35], vec![37], 12, 2600.0, false);
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::AsyncCompute, vec![], vec![], 0, 0.0, false);
    push(NodeKind::FenceSignal { fence_id: 3, value: 1 }, QueueKind::AsyncCompute, vec![], vec![], 0, 0.0, false);

    // Stage 8: Direct graphics decals + transparency prep (reads G-buffer 20..24 + shadows 10..13, writes 40)
    // Runs IN PARALLEL with Stage 7 async compute AO/GI!
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![10, 11, 12, 13, 20, 21, 22], vec![40], 18, 4200.0, false);
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);

    // Stage 9: Deferred lighting + compositing (waits on async AO/GI fence 3 + clouds/particles 32,33)
    push(NodeKind::FenceWait { fence_id: 3, value: 1 }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![20, 23, 24, 32, 33, 36, 37, 40], vec![41], 14, 3800.0, false);

    // Stage 10: GPU-reachable CPU write barrier (e.g. dynamic HUD constant upload) + PostFX + UI + Present
    push(NodeKind::CpuWriteBarrier { gpu_reachable: true }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);
    push(NodeKind::ComputeBatch, QueueKind::Graphics, vec![41], vec![42], 6, 900.0, false);
    push(NodeKind::GraphicsPass, QueueKind::Graphics, vec![42], vec![43], 6, 850.0, true); // MetalFX / tone-map
    push(NodeKind::CpuWriteBarrier { gpu_reachable: false }, QueueKind::Graphics, vec![], vec![], 0, 0.0, false);
    push(NodeKind::Present, QueueKind::Graphics, vec![43], vec![], 0, 150.0, false);

    let total_encoders: usize = nodes.iter().map(|n| n.encoders).sum();
    debug_assert_eq!(total_encoders, 256, "expected 256 encoders in GTA VI frame model");
    nodes
}

/// Deterministic xorshift64* PRNG for reproducible 1,000+ randomized DAG verification.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct SplitMix64(u64);

#[cfg(test)]
impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper.max(1)
    }
}

/// Generates a randomized frame DAG with graphics, compute, copy, RT builds,
/// unknown/bindless accesses, host & GPU-reachable CPU write barriers, fences, and Present.
#[cfg(test)]
pub(crate) fn generate_random_dag(seed: u64, node_count: usize) -> Vec<DagNode> {
    let mut rng = SplitMix64::new(seed);
    let mut nodes = Vec::with_capacity(node_count + 1);
    let mut fence_vals = [0u64; 4];
    let num_resources = 16usize;

    for seq in 0..node_count {
        let roll = rng.range(100);
        let orig_queue = if rng.range(100) < 42 {
            QueueKind::AsyncCompute
        } else {
            QueueKind::Graphics
        };
        let (kind, is_private, has_res) = if roll < 34 {
            (NodeKind::GraphicsPass, rng.range(10) == 0, true)
        } else if roll < 72 {
            (NodeKind::ComputeBatch, rng.range(15) == 0, true)
        } else if roll < 80 {
            (NodeKind::CopyBlit, false, true)
        } else if roll < 84 {
            (NodeKind::RtBuild, true, true)
        } else if roll < 90 {
            (NodeKind::CpuWriteBarrier { gpu_reachable: rng.range(3) == 0 }, false, false)
        } else if roll < 95 {
            let fid = rng.range(4);
            fence_vals[fid] += 1;
            (NodeKind::FenceSignal { fence_id: fid as u64 + 1, value: fence_vals[fid] }, false, false)
        } else {
            let fid = rng.range(4);
            let target = fence_vals[fid];
            if target > 0 {
                (NodeKind::FenceWait { fence_id: fid as u64 + 1, value: target }, false, false)
            } else {
                (NodeKind::ComputeBatch, false, true)
            }
        };

        let mut accesses = AccessSet::default();
        if has_res {
            let n_reads = 1 + rng.range(3);
            let n_writes = 1 + rng.range(2);
            let mut rset = std::collections::HashSet::new();
            let mut wset = std::collections::HashSet::new();
            for _ in 0..n_reads {
                rset.insert(1 + rng.range(num_resources) as u64);
            }
            for _ in 0..n_writes {
                wset.insert(1 + rng.range(num_resources) as u64);
            }
            accesses.reads = rset.into_iter().collect();
            accesses.reads.sort_unstable();
            accesses.writes = wset.into_iter().collect();
            accesses.writes.sort_unstable();
            // Inject occasional unknown/bindless reads or writes to stress wildcard hazards.
            accesses.unknown_read = rng.range(12) == 0;
            accesses.unknown_write = rng.range(16) == 0;
        }

        let encoders = if has_res { 1 + rng.range(12) } else { 0 };
        let est_gpu_us = if has_res { 150.0 + (rng.range(1200) as f64) } else { 0.0 };

        nodes.push(DagNode {
            seq,
            kind,
            orig_queue,
            accesses,
            encoders,
            est_gpu_us,
            is_private,
        });
    }

    nodes.push(DagNode {
        seq: node_count,
        kind: NodeKind::Present,
        orig_queue: QueueKind::Graphics,
        accesses: AccessSet::new(vec![1], vec![]),
        encoders: 0,
        est_gpu_us: 100.0,
        is_private: false,
    });

    nodes
}

/// Simulates the legacy 28-CB uncoalesced single-queue baseline on a frame DAG
/// (every submission / age / boundary / host-write / fence signal splits its own CB).
#[cfg(test)]
pub(crate) fn simulate_legacy_serial_28cb(nodes: &[DagNode], params: GpuSimParams) -> SimMetrics {
    let mut cbs = Vec::new();
    let mut signal_val = 0u64;
    let mut acc_nodes = Vec::new();
    let mut acc_enc = 0usize;
    let mut acc_us = 0.0f64;

    let flush = |cbs: &mut Vec<ScheduledCb>,
                 signal_val: &mut u64,
                 acc_nodes: &mut Vec<usize>,
                 acc_enc: &mut usize,
                 acc_us: &mut f64,
                 reason: CbSplitReason| {
        if acc_nodes.is_empty() {
            return;
        }
        let rank = cbs.len();
        let wait_events = if *signal_val > 0 {
            vec![EventWait { source_queue: QueueKind::Graphics, value: *signal_val }]
        } else {
            Vec::new()
        };
        *signal_val += 1;
        cbs.push(ScheduledCb {
            commit_rank: rank,
            queue: QueueKind::Graphics,
            nodes: std::mem::take(acc_nodes),
            encoders: std::mem::take(acc_enc),
            wait_events,
            signal_value: *signal_val,
            est_gpu_us: std::mem::take(acc_us),
            split_reason: reason,
        });
    };

    // Baseline chops every submission / age / fence / cpu-write into its own serial CB
    // (~28 CBs for the 256-encoder GTA VI frame).
    for node in nodes {
        acc_nodes.push(node.seq);
        acc_enc += node.encoders;
        acc_us += node.est_gpu_us;
        let splits_in_baseline = !matches!(node.kind, NodeKind::FenceWait { .. });
        if splits_in_baseline {
            flush(
                &mut cbs,
                &mut signal_val,
                &mut acc_nodes,
                &mut acc_enc,
                &mut acc_us,
                if matches!(node.kind, NodeKind::Present) {
                    CbSplitReason::Present
                } else {
                    CbSplitReason::CpuWriteBarrier
                },
            );
        }
    }
    flush(
        &mut cbs,
        &mut signal_val,
        &mut acc_nodes,
        &mut acc_enc,
        &mut acc_us,
        CbSplitReason::EndOfFrame,
    );

    let sched = FrameSchedule {
        cbs,
        edges: Vec::new(),
        node_queue: vec![QueueKind::Graphics; nodes.len()],
        node_cb: vec![0; nodes.len()],
        cross_queue_events: 0,
        host_only_barriers_elided: 0,
        compute_nodes_offloaded: 0,
    };
    simulate_gpu_timeline(&sched, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bubble_cut_mode_defaults_on_and_parses_strictly() {
        for off in [Some("0"), Some("off"), Some("false"), Some("2"), Some("shdow")] {
            assert_eq!(BubbleCutMode::parse(off), BubbleCutMode::Off, "{off:?}");
        }
        assert_eq!(BubbleCutMode::parse(Some("shadow")), BubbleCutMode::Shadow);
        assert_eq!(BubbleCutMode::parse(Some(" Shadow ")), BubbleCutMode::Shadow);
        for on in [None, Some(""), Some(" "), Some("1"), Some("on"), Some("TRUE")] {
            assert_eq!(BubbleCutMode::parse(on), BubbleCutMode::On, "{on:?}");
        }
    }

    #[test]
    fn boundary_wait_elision_respects_mode_and_completion() {
        // Stale boundary (already completed on GPU).
        assert_eq!(boundary_wait_decision(BubbleCutMode::Off, 5, 5), (BoundaryWaitAction::Wait, false));
        assert_eq!(boundary_wait_decision(BubbleCutMode::Shadow, 5, 6), (BoundaryWaitAction::Wait, true));
        assert_eq!(boundary_wait_decision(BubbleCutMode::On, 5, 5), (BoundaryWaitAction::Elide, true));
        assert_eq!(boundary_wait_decision(BubbleCutMode::On, 5, 8), (BoundaryWaitAction::Elide, true));
        // Uncompleted boundary: MUST NEVER elide!
        assert_eq!(boundary_wait_decision(BubbleCutMode::On, 6, 5), (BoundaryWaitAction::Wait, false));
        assert_eq!(boundary_wait_decision(BubbleCutMode::On, 1, 0), (BoundaryWaitAction::Wait, false));
    }

    #[test]
    fn cpu_write_wait_elides_host_only_and_narrows_to_reachable() {
        // Only host-only writes pending (reachable <= completed): elide when On!
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::On, 10, 4, 5),
            (CpuWaitAction::Elide, true, false)
        );
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::Shadow, 10, 4, 5),
            (CpuWaitAction::Wait(10), true, false)
        );
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::Off, 10, 4, 5),
            (CpuWaitAction::Wait(10), false, false)
        );
        // GPU-reachable write at serial 7, later host-only write at serial 10: narrow to 7!
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::On, 10, 7, 5),
            (CpuWaitAction::Wait(7), false, true)
        );
        // GPU-reachable write at serial 10 itself: wait on 10!
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::On, 10, 10, 5),
            (CpuWaitAction::Wait(10), false, false)
        );
    }

    #[test]
    fn host_write_skip_split_only_when_committed_and_host_only() {
        assert_eq!(host_write_can_skip_split(BubbleCutMode::On, 5, 5, false), (true, true));
        assert_eq!(host_write_can_skip_split(BubbleCutMode::On, 4, 5, false), (true, true));
        // Own work still in open CB (serial > latest): MUST split!
        assert_eq!(host_write_can_skip_split(BubbleCutMode::On, 6, 5, false), (false, false));
        // GPU-reachable write: MUST split!
        assert_eq!(host_write_can_skip_split(BubbleCutMode::On, 5, 5, true), (false, false));
        // Shadow never skips, only reports eligibility.
        assert_eq!(host_write_can_skip_split(BubbleCutMode::Shadow, 5, 5, false), (false, true));
    }

    #[test]
    fn bubble_adaptive_age_is_strictly_bounded() {
        let base = Duration::from_millis(2);
        assert_eq!(bubble_adaptive_age_limit(BubbleCutMode::Off, 3, None, base), base);
        assert_eq!(bubble_adaptive_age_limit(BubbleCutMode::Shadow, 3, None, base), base);
        assert_eq!(bubble_adaptive_age_limit(BubbleCutMode::On, 0, None, base), Duration::from_millis(1));
        assert_eq!(bubble_adaptive_age_limit(BubbleCutMode::On, 1, None, base), Duration::from_millis(4));
        assert_eq!(bubble_adaptive_age_limit(BubbleCutMode::On, 2, None, base), Duration::from_millis(24));
        assert_eq!(
            bubble_adaptive_age_limit(BubbleCutMode::On, 4, Some(Duration::from_secs(99)), base),
            Duration::from_micros(BUBBLE_MAX_AGE_US)
        );
        assert_eq!(
            bubble_adaptive_age_limit(BubbleCutMode::On, 4, Some(Duration::from_micros(1)), base),
            Duration::from_micros(BUBBLE_MIN_AGE_US)
        );
    }

    #[test]
    fn shared_readonly_inputs_overlap_without_spurious_event_wait() {
        // Node 0: Graphics writes RT 20 reading static 1.
        // Node 1: AsyncCompute writes UAV 30 reading static 1 (shared read-only!).
        // Node 2: Graphics reads RT 20 + UAV 30, writes backbuffer 40.
        let nodes = vec![
            DagNode {
                seq: 0,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![1], vec![20]),
                encoders: 10,
                est_gpu_us: 3000.0,
                is_private: false,
            },
            DagNode {
                seq: 1,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![1], vec![30]),
                encoders: 8,
                est_gpu_us: 3000.0,
                is_private: false,
            },
            DagNode {
                seq: 2,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![20, 30], vec![40]),
                encoders: 6,
                est_gpu_us: 1000.0,
                is_private: false,
            },
        ];
        let sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
        let report = verify_schedule(&nodes, &sched, true);
        assert!(report.is_pass(), "verify failed: {report:?}");

        // Node 1 on AsyncCompute must have ZERO wait on Graphics (overlaps Node 0!).
        let cb_compute = &sched.cbs[sched.node_cb[1]];
        assert_eq!(cb_compute.queue, QueueKind::AsyncCompute);
        assert!(cb_compute.wait_events.is_empty(), "shared read-only input must not emit wait: {cb_compute:?}");

        // Node 2 on Graphics MUST wait on AsyncCompute's signal for UAV 30 (RAW hazard).
        let cb_join = &sched.cbs[sched.node_cb[2]];
        assert_eq!(cb_join.queue, QueueKind::Graphics);
        assert!(
            cb_join.wait_events.iter().any(|w| w.source_queue == QueueKind::AsyncCompute && w.value == cb_compute.signal_value),
            "expected RAW MTLEvent wait on AsyncCompute CB: {cb_join:?}"
        );

        let sim = simulate_gpu_timeline(&sched, GpuSimParams::default());
        assert!(sim.overlap_factor > 1.5, "expected strong overlap, got {:.3}x", sim.overlap_factor);
    }

    #[test]
    fn raw_war_waw_hazards_always_emit_exact_mtl_event_edges() {
        // 0: Graphics writes R10, reads R20
        // 1: AsyncCompute reads R10 (RAW), writes R20 (WAR), writes R10 (WAW)
        // 2: Graphics reads R20 (RAW)
        let nodes = vec![
            DagNode {
                seq: 0,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![20], vec![10]),
                encoders: 4,
                est_gpu_us: 1000.0,
                is_private: false,
            },
            DagNode {
                seq: 1,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![10], vec![10, 20]),
                encoders: 4,
                est_gpu_us: 1000.0,
                is_private: false,
            },
            DagNode {
                seq: 2,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![20], vec![30]),
                encoders: 4,
                est_gpu_us: 1000.0,
                is_private: false,
            },
        ];
        let sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
        let report = verify_schedule(&nodes, &sched, true);
        assert!(report.is_pass(), "verify failed: {report:?}");
        assert_eq!(sched.cross_queue_events, 2, "expected exact Gfx->Comp and Comp->Gfx events");

        // Verify bit-exact state under serial vs adversarial interleaving.
        let serial_state = execute_deterministic_state(&nodes, &[0, 1, 2]);
        let adv_order = adversarial_interleaved_node_order(&sched);
        let adv_state = execute_deterministic_state(&nodes, &adv_order);
        assert_eq!(serial_state, adv_state, "bit-exact state mismatch");
    }

    #[test]
    fn verifier_catches_injected_missing_event_mutation() {
        let nodes = vec![
            DagNode {
                seq: 0,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![1], vec![10]),
                encoders: 4,
                est_gpu_us: 1000.0,
                is_private: false,
            },
            DagNode {
                seq: 1,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![10], vec![20]),
                encoders: 4,
                est_gpu_us: 1000.0,
                is_private: false,
            },
        ];
        let mut sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
        assert!(verify_schedule(&nodes, &sched, true).is_pass());
        // Mutation: drop the MTLEvent wait from the compute CB -> verifier MUST catch the RAW hazard!
        sched.cbs[sched.node_cb[1]].wait_events.clear();
        let bad = verify_schedule(&nodes, &sched, true);
        assert!(!bad.is_pass(), "mutated schedule without MTLEvent wait must fail verification");
        assert_eq!(bad.hazard_violations, 1);
    }

    /// Exhaustive formal/property verifier across 1,200 randomized frame DAGs
    /// (exceeding the >= 1,000 randomized DAG requirement): verifies 0 hazard violations,
    /// 0 deadlocks, 0 fence ordering violations, and 100% bit-exact state equivalence
    /// against the ground-truth serial oracle under adversarial dual-queue interleavings!
    #[test]
    fn verify_1000_randomized_dags_zero_hazard_violations() {
        let mut total_hazards = 0usize;
        let mut total_deadlocks = 0usize;
        let mut total_fence_violations = 0usize;
        let mut total_pairs = 0usize;
        let mut total_cbs = 0usize;
        let mut dags_with_overlap = 0usize;

        let num_dags = 1_200usize;
        for seed in 0..num_dags {
            let node_count = 16 + (seed % 48);
            let nodes = generate_random_dag(0x3120_0000 + seed as u64, node_count);
            for bubble_cut in [false, true] {
                let config = SchedulerConfig {
                    dual_queue: true,
                    offload_direct_compute: true,
                    bubble_cut,
                    max_encoders_per_cb: 64 + (seed % 128),
                };
                let sched = DagScheduler::schedule(&nodes, config);
                let report = verify_schedule(&nodes, &sched, bubble_cut);
                assert!(
                    report.is_pass(),
                    "DAG seed={seed} bubble_cut={bubble_cut} failed: {report:?}"
                );
                total_hazards += report.hazard_violations;
                total_deadlocks += report.deadlocks;
                total_fence_violations += report.fence_ordering_violations;
                total_pairs += report.pairs_checked;
                total_cbs += sched.cbs.len();

                // Bit-exact state verification under adversarial out-of-order interleaving!
                let serial_order: Vec<usize> = (0..nodes.len()).collect();
                let serial_mem = execute_deterministic_state(&nodes, &serial_order);
                let adv_order = adversarial_interleaved_node_order(&sched);
                assert_eq!(adv_order.len(), nodes.len(), "adversarial order length mismatch");
                let adv_mem = execute_deterministic_state(&nodes, &adv_order);
                assert_eq!(
                    serial_mem, adv_mem,
                    "bit-exact execution state diverged for seed={seed} bubble_cut={bubble_cut}"
                );

                if bubble_cut {
                    let sim = simulate_gpu_timeline(&sched, GpuSimParams::default());
                    if sim.overlap_factor > 1.001 {
                        dags_with_overlap += 1;
                    }
                }
            }
        }

        assert_eq!(total_hazards, 0);
        assert_eq!(total_deadlocks, 0);
        assert_eq!(total_fence_violations, 0);
        assert!(dags_with_overlap > num_dags / 2, "expected majority of randomized DAGs to achieve overlap > 1.0x");
        eprintln!(
            "VERIFY PASS: {num_dags} randomized DAGs ({} schedules, {total_pairs} hazard pairs, {total_cbs} CBs): \
             0 hazard violations, 0 deadlocks, 0 fence ordering violations, {dags_with_overlap}/{num_dags} DAGs achieved overlap > 1.0x",
            num_dags * 2
        );
    }

    /// Standalone GTA VI 28-CB / 256-encoder replay benchmark & verifier:
    /// run with `cargo test -p victory-gpu metal_cb_overlap_bench -- --nocapture`.
    #[test]
    fn metal_cb_overlap_bench() {
        let nodes = build_gtavi_28cb_256enc_frame();
        let params = GpuSimParams::default();

        // 1. Legacy 28-CB serial baseline (matching live Wave 12.10a3/12.10b telemetry).
        let legacy = simulate_legacy_serial_28cb(&nodes, params);

        // 2. Part A only (single-queue bubble cut: coalesced CBs + host-only write elision).
        let part_a_cfg = SchedulerConfig {
            dual_queue: false,
            offload_direct_compute: false,
            bubble_cut: true,
            max_encoders_per_cb: 448,
        };
        let sched_a = DagScheduler::schedule(&nodes, part_a_cfg);
        let verify_a = verify_schedule(&nodes, &sched_a, true);
        assert!(verify_a.is_pass(), "Part A verification failed: {verify_a:?}");
        let sim_a = simulate_gpu_timeline(&sched_a, params);

        // 3. Part A + Part B (bubble cut + dual-queue AsyncCompute with exact MTLEvent sync).
        let full_cfg = SchedulerConfig {
            dual_queue: true,
            offload_direct_compute: true,
            bubble_cut: true,
            max_encoders_per_cb: 448,
        };
        let sched_ab = DagScheduler::schedule(&nodes, full_cfg);
        let verify_ab = verify_schedule(&nodes, &sched_ab, true);
        assert!(verify_ab.is_pass(), "Part A+B verification failed: {verify_ab:?}");
        let sim_ab = simulate_gpu_timeline(&sched_ab, params);

        // Bit-exact execution equivalence check on the GTA VI frame DAG.
        let serial_order: Vec<usize> = (0..nodes.len()).collect();
        let serial_mem = execute_deterministic_state(&nodes, &serial_order);
        let adv_mem = execute_deterministic_state(&nodes, &adversarial_interleaved_node_order(&sched_ab));
        assert_eq!(serial_mem, adv_mem, "GTA VI frame bit-exact state mismatch");

        // Assert significant CB split reduction, bubble reduction, and true overlap > 1.000x!
        assert!(
            legacy.cb_commits >= 28,
            "expected >= 28 baseline CB commits, got {}",
            legacy.cb_commits
        );
        assert!(
            sim_a.cb_commits < legacy.cb_commits / 4,
            "expected sharp single-queue CB reduction: {} -> {}",
            legacy.cb_commits,
            sim_a.cb_commits
        );
        assert!(
            sim_ab.cb_commits < legacy.cb_commits / 2,
            "expected dual-queue CB reduction: {} -> {}",
            legacy.cb_commits,
            sim_ab.cb_commits
        );
        assert!(
            sim_ab.total_bubble_ms < legacy.total_bubble_ms * 0.5,
            "expected >50% bubble reduction: {:.3}ms -> {:.3}ms",
            legacy.total_bubble_ms,
            sim_ab.total_bubble_ms
        );
        assert!(
            sim_ab.overlap_factor > 1.25,
            "expected meaningful GPU compute/render overlap > 1.25x, got {:.3}x",
            sim_ab.overlap_factor
        );

        let bubble_saved_ms = legacy.total_bubble_ms - sim_ab.total_bubble_ms;
        let wall_saved_ms = legacy.wall_gpu_ms - sim_ab.wall_gpu_ms;
        eprintln!("=== W12-312 GTA VI 28-CB / 256-Encoder Replay Benchmark ===");
        eprintln!(
            "Baseline (serial 1-queue): cbs={} bubble={:.3}ms exec={:.3}ms wall={:.3}ms overlap={:.3}x",
            legacy.cb_commits, legacy.total_bubble_ms, legacy.total_gpu_exec_ms, legacy.wall_gpu_ms, legacy.overlap_factor
        );
        eprintln!(
            "Part A   (CB_BUBBLE_CUT):  cbs={} bubble={:.3}ms exec={:.3}ms wall={:.3}ms overlap={:.3}x (host_barriers_elided={})",
            sim_a.cb_commits, sim_a.total_bubble_ms, sim_a.total_gpu_exec_ms, sim_a.wall_gpu_ms, sim_a.overlap_factor,
            sched_a.host_only_barriers_elided
        );
        eprintln!(
            "Part A+B (Dual-Queue DAG): cbs={} bubble={:.3}ms exec={:.3}ms wall={:.3}ms overlap={:.3}x (effective={:.3}x, cross_events={}, offloaded_cs={})",
            sim_ab.cb_commits, sim_ab.total_bubble_ms, sim_ab.total_gpu_exec_ms, sim_ab.wall_gpu_ms,
            sim_ab.overlap_factor, sim_ab.effective_overlap, sched_ab.cross_queue_events, sched_ab.compute_nodes_offloaded
        );
        eprintln!(
            "Savings: CBs {} -> {} ({:.1}% cut), bubble -{:.3}ms, total GPU wall -{:.3}ms ({:.1}% faster)",
            legacy.cb_commits,
            sim_ab.cb_commits,
            (1.0 - (sim_ab.cb_commits as f64 / legacy.cb_commits as f64)) * 100.0,
            bubble_saved_ms,
            wall_saved_ms,
            (wall_saved_ms / legacy.wall_gpu_ms) * 100.0,
        );
        eprintln!(
            "VERIFY PASS: 0 hazard violations, 0 deadlocks, 0 fence ordering violations (pairs_checked={}, bit_exact=true)",
            verify_ab.pairs_checked
        );
    }

    #[test]
    fn frame_overlap_oracle_shadow_mode_reports_zero_violations() {
        let mut oracle = FrameOverlapOracle::default();
        for node in build_gtavi_28cb_256enc_frame() {
            oracle.record_node(node);
        }
        let (sched, report, _s0, s1) = oracle.finish_frame(SchedulerConfig::default());
        assert!(report.is_pass());
        assert_eq!(oracle.total_violations(), 0);
        assert_eq!(oracle.total_frames(), 1);
        assert!(s1.overlap_factor > 1.25);
        assert!(sched.cross_queue_events > 0);
        assert_eq!(s1.cross_queue_events, sched.cross_queue_events);
        assert!(!sched.edges.is_empty());
        assert_eq!(sched.node_queue.len(), sched.node_cb.len());
    }

    // --- P1 #1: CpuOp::Copy GPU-reachability (src OR dst non-Host) ---

    #[test]
    fn cpu_op_copy_src_reachable_does_not_elide_cpu_writes_wait() {
        use crate::queue::{CpuOp, Written};

        const HOST_BASE: u64 = 0x1000_0000;
        const GPU_BASE: u64 = 0x2000_0000;
        let is_host = |addr: u64, _len: u64| addr >= HOST_BASE && addr < GPU_BASE;

        // GPU-to-Host readback: src is GPU-reachable, dst is Host -> MUST be reachable=true!
        let gpu_to_host = CpuOp::Copy {
            src: GPU_BASE as usize,
            dst: HOST_BASE as usize,
            len: 64,
        };
        assert!(
            cpu_op_is_gpu_reachable(&gpu_to_host, is_host),
            "GPU-to-Host Copy must remain GPU-reachable so CB S+1 cannot overwrite src during memmove"
        );
        // Feeding reachable_serial == pending_serial (10) MUST NOT elide CPU_WRITES wait!
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::On, 10, 10, 5),
            (CpuWaitAction::Wait(10), false, false)
        );

        // Host-to-GPU copy: dst is GPU-reachable, src is Host -> MUST be reachable=true!
        let host_to_gpu = CpuOp::Copy {
            src: HOST_BASE as usize,
            dst: GPU_BASE as usize,
            len: 64,
        };
        assert!(cpu_op_is_gpu_reachable(&host_to_gpu, is_host));

        // Host-to-Host copy: both src and dst are Host -> safe to elide!
        let host_to_host = CpuOp::Copy {
            src: (HOST_BASE + 0x100) as usize,
            dst: (HOST_BASE + 0x200) as usize,
            len: 64,
        };
        assert!(!cpu_op_is_gpu_reachable(&host_to_host, is_host));
        assert_eq!(
            cpu_write_wait_decision(BubbleCutMode::On, 10, 4, 5),
            (CpuWaitAction::Elide, true, false)
        );

        // Host-only Write: safe to elide!
        let host_write = CpuOp::Write {
            address: HOST_BASE + 0x300,
            what: Written::Value(42),
            bytes: 4,
        };
        assert!(!cpu_op_is_gpu_reachable(&host_write, is_host));

        // GPU-reachable Write: must NOT elide!
        let gpu_write = CpuOp::Write {
            address: GPU_BASE + 0x300,
            what: Written::GpuTimestamp,
            bytes: 8,
        };
        assert!(cpu_op_is_gpu_reachable(&gpu_write, is_host));
    }

    // --- P0 & P1 #3: Unified fail-closed identity + Fable P0 counterexample ---

    #[test]
    fn fable_p0_counterexample_uav_compute_then_draw_is_fail_closed_and_never_offloaded() {
        // Exact Fable P0 counterexample:
        //   [Write ts] [Compute writing T via UAV slot] [Write ts] [Draw reading/rendering T]
        const TEX_T: u64 = 0xDEAD_BEEF;
        let p0 = classify_ops_to_node(
            QueueKind::Graphics,
            &[OpSummary::MetaMemoryOp { reads_unknown: false, writes_unknown: true, address: Some(0x9000) }],
        );
        let p1 = classify_ops_to_node(
            QueueKind::Graphics,
            &[OpSummary::Compute {
                has_root_descriptors: false,
                has_raw_memory_stores: false,
                has_indirect_args: false,
                has_unresolved_heap_slots: true, // UAV slot without unified resource-pointer resolution
                unified_reads: Vec::new(),
                unified_writes: Vec::new(),
                is_private: false,
            }],
        );
        let p2 = classify_ops_to_node(
            QueueKind::Graphics,
            &[OpSummary::MetaMemoryOp { reads_unknown: false, writes_unknown: true, address: Some(0x9008) }],
        );
        let p3 = classify_ops_to_node(
            QueueKind::Graphics,
            &[OpSummary::Draw {
                rtv_resources: vec![TEX_T],
                dsv_resource: None,
                has_vb_or_ib_or_indirect: true,
                has_heap_or_root_access: true,
                writes_uav_or_raw: false,
                unified_reads: Vec::new(),
                unified_writes: Vec::new(),
            }],
        );

        // 1. `[Write ts]` MUST be Meta (never ComputeBatch) and have 0 GPU encoders.
        assert_eq!(p0.kind, NodeKind::Meta);
        assert_eq!(p0.encoders, 0);
        assert_eq!(p2.kind, NodeKind::Meta);
        assert_eq!(p2.encoders, 0);

        // 2. Compute with unresolved UAV heap slot MUST fail closed (`unknown_write && unknown_read`).
        assert_eq!(p1.kind, NodeKind::ComputeBatch);
        assert!(!p1.accesses.is_pure_known());
        assert!(p1.accesses.unknown_read && p1.accesses.unknown_write);

        // 3. Draw with VB/IB/heap reads MUST report unknown_read + explicit RTV write T.
        assert_eq!(p3.kind, NodeKind::GraphicsPass);
        assert!(p3.accesses.unknown_read);
        assert!(p3.accesses.writes.contains(&TEX_T));

        // 4. Pairwise oracle MUST detect a hazard between Compute (p1) and Draw (p3).
        let mut nodes = vec![p0, p1, p2, p3];
        for (seq, n) in nodes.iter_mut().enumerate() {
            n.seq = seq;
        }
        assert_eq!(
            pair_hazard(&nodes[1], &nodes[3], true),
            Some(HazardKind::GlobalMemory),
            "Compute writing T via unresolved UAV slot MUST conflict with subsequent Draw on T"
        );

        // 5. DagScheduler MUST NEVER offload any of these 4 packets onto AsyncCompute!
        let sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
        assert_eq!(sched.compute_nodes_offloaded, 0);
        assert_eq!(sched.cross_queue_events, 0);
        assert!(sched.node_queue.iter().all(|&q| q == QueueKind::Graphics));
        assert!(verify_schedule(&nodes, &sched, true).is_pass());

        // 6. Shadow oracle with fixed actual live routing (all on Graphics): 0 violations.
        let mut ok_oracle = FrameOverlapOracle::default();
        for node in nodes.clone() {
            ok_oracle.record_node_with_lane(node, QueueKind::Graphics);
        }
        let (_s, ok_report, _, _) = ok_oracle.finish_frame(SchedulerConfig::default());
        assert!(ok_report.is_pass(), "fixed live routing must have 0 violations: {ok_report:?}");
        assert_eq!(ok_oracle.total_violations(), 0);

        // 7. Shadow oracle MUST catch the old buggy live routing (hijacking Compute to AsyncCompute without join)!
        let mut buggy_oracle = FrameOverlapOracle::default();
        buggy_oracle.record_node_with_lane(nodes[0].clone(), QueueKind::Graphics);
        buggy_oracle.record_node_with_lane(nodes[1].clone(), QueueKind::AsyncCompute);
        buggy_oracle.record_node_with_lane(nodes[2].clone(), QueueKind::Graphics);
        buggy_oracle.record_node_with_lane(nodes[3].clone(), QueueKind::Graphics);
        let (_s, buggy_report, _, _) = buggy_oracle.finish_frame(SchedulerConfig::default());
        assert!(
            !buggy_report.is_pass() && buggy_report.hazard_violations > 0,
            "shadow oracle must catch unsynchronized direct-queue Compute offload hazard: {buggy_report:?}"
        );
        assert!(buggy_oracle.total_violations() > 0);
    }

    #[test]
    fn empty_and_metadata_packets_classify_as_meta_never_compute_batch() {
        let empty = classify_ops_to_node(QueueKind::Graphics, &[]);
        assert_eq!(empty.kind, NodeKind::Meta);
        assert_eq!(empty.encoders, 0);

        let discard = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::MetaEmpty, OpSummary::MetaEmpty]);
        assert_eq!(discard.kind, NodeKind::Meta);
        assert_eq!(discard.encoders, 0);

        let barrier_only = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::Barrier]);
        assert_eq!(barrier_only.kind, NodeKind::Meta);
        assert!(barrier_only.accesses.unknown_read && barrier_only.accesses.unknown_write);

        let mut nodes = vec![empty, discard, barrier_only];
        for (i, n) in nodes.iter_mut().enumerate() {
            n.seq = i;
        }
        let sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
        assert_eq!(sched.compute_nodes_offloaded, 0);
        assert!(sched.node_queue.iter().all(|&q| q == QueueKind::Graphics));
    }

    #[test]
    fn compute_root_descriptors_raw_stores_and_indirect_fail_closed() {
        let cases = [
            // root descriptors (`top.set_u64` / guest_roots / tables / const_windows)
            OpSummary::Compute {
                has_root_descriptors: true,
                has_raw_memory_stores: false,
                has_indirect_args: false,
                has_unresolved_heap_slots: false,
                unified_reads: vec![1],
                unified_writes: vec![2],
                is_private: false,
            },
            // raw memory stores (`shader.has_raw_memory_stores()`)
            OpSummary::Compute {
                has_root_descriptors: false,
                has_raw_memory_stores: true,
                has_indirect_args: false,
                has_unresolved_heap_slots: false,
                unified_reads: vec![1],
                unified_writes: vec![2],
                is_private: false,
            },
            // indirect dispatch arguments
            OpSummary::Compute {
                has_root_descriptors: false,
                has_raw_memory_stores: false,
                has_indirect_args: true,
                has_unresolved_heap_slots: false,
                unified_reads: vec![1],
                unified_writes: vec![2],
                is_private: false,
            },
            // unresolved heap slots
            OpSummary::Compute {
                has_root_descriptors: false,
                has_raw_memory_stores: false,
                has_indirect_args: false,
                has_unresolved_heap_slots: true,
                unified_reads: vec![1],
                unified_writes: vec![2],
                is_private: false,
            },
        ];
        for (idx, op) in cases.into_iter().enumerate() {
            let node = classify_ops_to_node(QueueKind::Graphics, &[op]);
            assert_eq!(node.kind, NodeKind::ComputeBatch);
            assert!(!node.accesses.is_pure_known(), "case {idx} must fail closed as unknown");
        }

        // Only compute with exact unified IDs and none of those triggers is pure-known.
        let pure = classify_ops_to_node(
            QueueKind::Graphics,
            &[OpSummary::Compute {
                has_root_descriptors: false,
                has_raw_memory_stores: false,
                has_indirect_args: false,
                has_unresolved_heap_slots: false,
                unified_reads: vec![10],
                unified_writes: vec![20],
                is_private: false,
            }],
        );
        assert!(pure.accesses.is_pure_known());
        assert_eq!(pure.accesses.reads, vec![10]);
        assert_eq!(pure.accesses.writes, vec![20]);

        // Exercise remaining OpSummary variants for completeness.
        let rt = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::Rt]);
        assert_eq!(rt.kind, NodeKind::RtBuild);
        assert!(rt.is_private);
        let priv_gfx = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::PrivateGraphics]);
        assert_eq!(priv_gfx.kind, NodeKind::GraphicsPass);
        assert!(priv_gfx.is_private);
        let clr = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::Clear { target_resource: 7 }]);
        assert_eq!(clr.kind, NodeKind::GraphicsPass);
        assert_eq!(clr.accesses.writes, vec![7]);
        let rsv = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::Resolve { dst_resource: 8 }]);
        assert_eq!(rsv.kind, NodeKind::GraphicsPass);
        assert!(rsv.accesses.unknown_read && rsv.accesses.writes == vec![8]);
        let cp = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::CopyBlit]);
        assert_eq!(cp.kind, NodeKind::CopyBlit);
        let wb = classify_ops_to_node(QueueKind::Graphics, &[OpSummary::WriteBuffer { address: 0x100 }]);
        assert_eq!(wb.kind, NodeKind::CopyBlit);
        assert!(wb.accesses.unknown_write && wb.accesses.writes == vec![0x100]);
    }

    // --- P1 #2: 4 targeted DagScheduler mutant-killer unit tests ---

    #[test]
    fn dag_mutant_intra_lane_ordering_chain_cannot_be_dropped() {
        // Force multiple CBs on BOTH Graphics and AsyncCompute via EncoderCap so
        // every subsequent CB on the same lane MUST carry an explicit same-lane EventWait.
        let nodes = vec![
            DagNode {
                seq: 0,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![1], vec![10]),
                encoders: 5,
                est_gpu_us: 500.0,
                is_private: false,
            },
            DagNode {
                seq: 1,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![10], vec![11]),
                encoders: 5,
                est_gpu_us: 500.0,
                is_private: false,
            },
            DagNode {
                seq: 2,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![2], vec![20]),
                encoders: 5,
                est_gpu_us: 500.0,
                is_private: false,
            },
            DagNode {
                seq: 3,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![20], vec![21]),
                encoders: 5,
                est_gpu_us: 500.0,
                is_private: false,
            },
        ];
        let cfg = SchedulerConfig {
            dual_queue: true,
            offload_direct_compute: true,
            bubble_cut: true,
            max_encoders_per_cb: 6, // splits 5 + 5 > 6 on each lane
        };
        let sched = DagScheduler::schedule(&nodes, cfg);
        assert!(verify_schedule(&nodes, &sched, true).is_pass());

        let gfx_cbs: Vec<&ScheduledCb> = sched.cbs.iter().filter(|cb| cb.queue == QueueKind::Graphics).collect();
        let comp_cbs: Vec<&ScheduledCb> = sched.cbs.iter().filter(|cb| cb.queue == QueueKind::AsyncCompute).collect();
        assert_eq!(gfx_cbs.len(), 2, "expected 2 Graphics CBs: {gfx_cbs:?}");
        assert_eq!(comp_cbs.len(), 2, "expected 2 AsyncCompute CBs: {comp_cbs:?}");

        assert_eq!(gfx_cbs[0].split_reason, CbSplitReason::EncoderCap);
        assert_eq!(gfx_cbs[0].encoders, 5);
        assert!(gfx_cbs[0].wait_events.is_empty());
        assert!(
            gfx_cbs[1].wait_events.contains(&EventWait {
                source_queue: QueueKind::Graphics,
                value: gfx_cbs[0].signal_value,
            }),
            "second Graphics CB must explicitly wait on prior Graphics CB signal: {:?}",
            gfx_cbs[1].wait_events
        );

        assert_eq!(comp_cbs[0].split_reason, CbSplitReason::EncoderCap);
        assert_eq!(comp_cbs[0].encoders, 5);
        assert!(comp_cbs[0].wait_events.is_empty());
        assert!(
            comp_cbs[1].wait_events.contains(&EventWait {
                source_queue: QueueKind::AsyncCompute,
                value: comp_cbs[0].signal_value,
            }),
            "second AsyncCompute CB must explicitly wait on prior AsyncCompute CB signal: {:?}",
            comp_cbs[1].wait_events
        );
    }

    #[test]
    fn dag_mutant_non_pure_compute_never_offloaded() {
        // Direct-queue ComputeBatch with unknown_read, unknown_write, or both MUST NOT offload,
        // even when no Graphics CB is open (`depends_on_open_gfx == false`).
        for (u_read, u_write) in [(true, false), (false, true), (true, true)] {
            let nodes = vec![DagNode {
                seq: 0,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![1], vec![2]).with_unknown(u_read, u_write),
                encoders: 4,
                est_gpu_us: 800.0,
                is_private: false,
            }];
            let sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
            assert_eq!(
                sched.node_queue[0], QueueKind::Graphics,
                "non-pure compute (unknown_read={u_read}, unknown_write={u_write}) must stay on Graphics"
            );
            assert_eq!(sched.cbs[sched.node_cb[0]].queue, QueueKind::Graphics);
            assert_eq!(sched.compute_nodes_offloaded, 0);
        }

        // Contrast: pure-known direct-queue ComputeBatch with no open Graphics dep DOES offload.
        let pure_nodes = vec![DagNode {
            seq: 0,
            kind: NodeKind::ComputeBatch,
            orig_queue: QueueKind::Graphics,
            accesses: AccessSet::new(vec![1], vec![2]),
            encoders: 4,
            est_gpu_us: 800.0,
            is_private: false,
        }];
        let pure_sched = DagScheduler::schedule(&pure_nodes, SchedulerConfig::default());
        assert_eq!(pure_sched.node_queue[0], QueueKind::AsyncCompute);
        assert_eq!(pure_sched.compute_nodes_offloaded, 1);
    }

    #[test]
    fn dag_mutant_depends_on_open_gfx_cannot_be_ignored() {
        // Node 0: GraphicsPass writes R10 (stays open on Graphics).
        // Node 1: Pure direct-queue ComputeBatch reading R10 -> depends on open Graphics CB!
        //   Must stay on Graphics (no pointless CrossQueueProducerFlush split!).
        // Node 2: GraphicsPass reading R20.
        let dep_nodes = vec![
            DagNode {
                seq: 0,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![1], vec![10]),
                encoders: 6,
                est_gpu_us: 1000.0,
                is_private: false,
            },
            DagNode {
                seq: 1,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![10], vec![20]),
                encoders: 4,
                est_gpu_us: 800.0,
                is_private: false,
            },
            DagNode {
                seq: 2,
                kind: NodeKind::GraphicsPass,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![20], vec![30]),
                encoders: 5,
                est_gpu_us: 900.0,
                is_private: false,
            },
        ];
        let dep_sched = DagScheduler::schedule(&dep_nodes, SchedulerConfig::default());
        assert!(verify_schedule(&dep_nodes, &dep_sched, true).is_pass());
        assert_eq!(
            dep_sched.node_queue[1], QueueKind::Graphics,
            "direct compute depending on open Graphics CB must not offload"
        );
        assert_eq!(dep_sched.compute_nodes_offloaded, 0);
        assert_eq!(dep_sched.cross_queue_events, 0);
        assert_eq!(dep_sched.cbs.len(), 1, "all 3 dependent nodes should coalesce into 1 Graphics CB");
        assert_eq!(dep_sched.cbs[0].encoders, 15);
        assert_eq!(dep_sched.cbs[0].split_reason, CbSplitReason::EndOfFrame);

        // Contrast: independent direct-queue ComputeBatch (reads R2, not R10) DOES offload!
        let indep_nodes = vec![
            dep_nodes[0].clone(),
            DagNode {
                seq: 1,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![2], vec![20]),
                encoders: 4,
                est_gpu_us: 800.0,
                is_private: false,
            },
        ];
        let indep_sched = DagScheduler::schedule(&indep_nodes, SchedulerConfig::default());
        assert!(verify_schedule(&indep_nodes, &indep_sched, true).is_pass());
        assert_eq!(indep_sched.node_queue[1], QueueKind::AsyncCompute);
        assert_eq!(indep_sched.compute_nodes_offloaded, 1);
    }

    #[test]
    fn dag_mutant_private_ops_serialize_cleanly() {
        // Private ops with completely disjoint resources MUST stay on Graphics and
        // emit PrivateState dependency edges in chronological order, and RtBuild MUST
        // order subsequent AsyncCompute batches via an exact MTLEvent.
        let nodes = vec![
            DagNode {
                seq: 0,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![1], vec![2]),
                encoders: 3,
                est_gpu_us: 400.0,
                is_private: true,
            },
            DagNode {
                seq: 1,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![3], vec![4]),
                encoders: 3,
                est_gpu_us: 400.0,
                is_private: true,
            },
            DagNode {
                seq: 2,
                kind: NodeKind::RtBuild,
                orig_queue: QueueKind::Graphics,
                accesses: AccessSet::new(vec![5], vec![6]),
                encoders: 2,
                est_gpu_us: 600.0,
                is_private: true,
            },
            DagNode {
                seq: 3,
                kind: NodeKind::ComputeBatch,
                orig_queue: QueueKind::AsyncCompute,
                accesses: AccessSet::new(vec![7], vec![8]),
                encoders: 4,
                est_gpu_us: 700.0,
                is_private: false,
            },
        ];
        let sched = DagScheduler::schedule(&nodes, SchedulerConfig::default());
        assert!(verify_schedule(&nodes, &sched, true).is_pass());

        // Private compute ops must NEVER route to AsyncCompute.
        assert_eq!(sched.node_queue[0], QueueKind::Graphics);
        assert_eq!(sched.node_queue[1], QueueKind::Graphics);
        assert_eq!(sched.node_queue[2], QueueKind::Graphics);
        assert_eq!(sched.node_queue[3], QueueKind::AsyncCompute);
        assert_eq!(sched.compute_nodes_offloaded, 0);

        // Explicit PrivateState edges must link 0->1, 1->2, and 2->3 (RtBuild -> ComputeBatch).
        for (prod, cons) in [(0, 1), (1, 2), (2, 3)] {
            assert!(
                sched.edges.iter().any(|e| {
                    e.producer == prod
                        && e.consumer == cons
                        && e.hazard == HazardKind::PrivateState
                        && e.resource.is_none()
                }),
                "missing PrivateState edge {prod}->{cons} in {:?}",
                sched.edges
            );
        }

        // Subsequent non-private AsyncCompute node 3 must wait on Graphics CB containing RtBuild.
        let rt_cb = &sched.cbs[sched.node_cb[2]];
        let comp_cb = &sched.cbs[sched.node_cb[3]];
        assert_eq!(rt_cb.split_reason, CbSplitReason::CrossQueueProducerFlush);
        assert!(comp_cb.wait_events.contains(&EventWait {
            source_queue: QueueKind::Graphics,
            value: rt_cb.signal_value,
        }));
        let sim = simulate_gpu_timeline(&sched, GpuSimParams::default());
        assert_eq!(sim.cross_queue_events, 1);
    }
}
