//! W12-270 `VICTORY_METAL_E5_PARALLEL_COMPUTE` (off by default; `0`/`off`,
//! `shadow`, `1`/`on` [default 2 workers], `2`/`3`/`4` [explicit worker count
//! capped at 4]): Design 1 Fork-Join parallel compute pre-encode over
//! `OrdinalMemo` + `SlotFactsTable`.
//!
//! Architecture:
//! 1. **Strictly OFF by default:** when `0`/unset, zero worker threads are
//!    spawned, zero locks/allocs are taken, and behavior is 100% identical.
//! 2. **Persistent low-latency worker pool:** `1..=3` helper threads
//!    (`metal-e5-prep-1..=3`) + the calling thread (`metal-submit`) as worker 0
//!    (`2..=4` total workers). Helpers spin briefly (`SPIN_ITERS`) then park on
//!    a `Condvar` with a `SeqCst` parked counter (provably zero lost wakeups,
//!    0% idle CPU between frames, < 5 us wakeup latency). Clean shutdown via
//!    `metal_shutdown::requested()` and `Drop`.
//! 3. **Minimum threshold gate:** batches with `< MIN_DISPATCHES_FOR_PARALLEL`
//!    dispatches stay 100% inline on `metal-submit` (zero fork/join overhead).
//! 4. **Strict read-only / lock-free worker phase:** workers write exclusively
//!    to disjoint ordinal sub-slices `slots[start..end]` and NEVER acquire
//!    `HeapsGuard`, `VIEWS`, `FLIGHTS`, `NATIVE`, `title_memory`, or `chunks`
//!    locks (provably deadlock-free!). Any cold/torn/slow/fallback slot writes
//!    `PreEncodeSlot::NeedsSerialFallback`.
//! 5. **Deterministic serial join phase on `metal-submit`:** after the
//!    generation barrier completes (`remaining == 0` with `Acquire`), the
//!    caller walks ordinals `0..N` in exact deterministic order, resolving any
//!    `NeedsSerialFallback` or stale `provenance_epoch` entry through the
//!    lazy single-lock batched fallback (zero `heaps.lock()` when fallbacks
//!    only miss `VIEWS`; at most one `heaps.lock()` shared across all
//!    slot-miss fallbacks in the encoder, dropped strictly before
//!    `lf::dispatch_done()` and `finish_planned_on_submit`) and feeding
//!    `OrdinalMemo` / `HazardWave` in exact `0..N` order for 100% bit-exact
//!    barrier parity with `E5=0`.
//!
//! `[vm-e5-parallel] mode=.. workers=.. batches_forked=.. batches_inline=..
//! dispatches_parallel=.. dispatches_fallback=.. fallback_locks_saved=..
//! mismatches=..`
//! is logged every [`LOG_EVERY`] batches.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::UnsafeCell;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::metal_ccs_hazards::DispatchAccess;
use super::metal_lockfree_facts::SlotFactsTable;

/// Maximum total workers (including caller as worker 0).
pub(crate) const MAX_WORKERS: usize = 4;

/// Maximum total workers for `VICTORY_METAL_E5_COMPUTE_V2` (capped at 8).
pub(crate) const V2_MAX_WORKERS: usize = 8;

/// Default total workers when `1`/`on`/`true` or `shadow` is set.
pub(crate) const DEFAULT_WORKERS: usize = 2;

/// Default total workers when `VICTORY_METAL_E5_COMPUTE_V2=1`/`on` is set alone.
pub(crate) const V2_DEFAULT_WORKERS: usize = 4;

/// Minimum number of dispatches in a compute batch/encoder to fork helpers.
/// Smaller batches stay 100% inline on `metal-submit`.
pub(crate) const MIN_DISPATCHES_FOR_PARALLEL: usize = 16;

/// Minimum number of dispatches in V2 (per-encoder or submission-coalesced) to fork helpers.
pub(crate) const V2_MIN_DISPATCHES_FOR_PARALLEL: usize = 4;

/// Brief spin iterations on helpers before parking on the `Condvar` (~40-80 us).
const SPIN_ITERS: u32 = 4096;

/// Periodic wakeup interval while parked so `metal_shutdown::requested()` is
/// observed promptly even without an explicit `notify_shutdown()` call.
const PARK_POLL_MS: u64 = 50;

/// Lines of `[vm-e5-parallel]`, one per this many batches.
pub(crate) const LOG_EVERY: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    /// Active parallel mode with `2..=MAX_WORKERS` total workers (caller + helpers).
    On(usize),
}

impl Mode {
    /// Total worker count (including caller as worker 0).
    #[inline]
    pub(crate) const fn workers(self) -> usize {
        match self {
            Self::Off => 1,
            Self::Shadow => DEFAULT_WORKERS,
            Self::On(w) => w,
        }
    }

    /// Number of persistent helper threads (`0..=MAX_WORKERS - 1`).
    #[cfg(test)]
    #[inline]
    pub(crate) const fn helper_count(self) -> usize {
        self.workers().saturating_sub(1)
    }
}

/// Parses `VICTORY_METAL_E5_PARALLEL_COMPUTE`.
///
/// - unset, `0`, `off`, `false`: `Mode::Off`
/// - `shadow`: `Mode::Shadow` (2 workers; compares against serial, uses serial)
/// - `1`, `on`, `true`: `Mode::On(2)`
/// - `2`, `3`, `4` (or higher, capped at `MAX_WORKERS`): `Mode::On(n.min(4))`
pub(crate) fn parse(value: Option<&str>) -> Mode {
    let Some(raw) = value else {
        return Mode::Off;
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "" | "0" | "off" | "false" => Mode::Off,
        "shadow" => Mode::Shadow,
        "1" | "on" | "true" => Mode::On(DEFAULT_WORKERS),
        other => match other.parse::<usize>() {
            Ok(0) => Mode::Off,
            Ok(1) => Mode::On(DEFAULT_WORKERS),
            Ok(n) => Mode::On(n.min(MAX_WORKERS)),
            Err(_) => Mode::Off,
        },
    }
}

const MODE_UNREAD: u8 = u8::MAX;
const CODE_OFF: u8 = 0;
const CODE_SHADOW: u8 = 1;
// Codes 2..=MAX_WORKERS encode Mode::On(code as usize).
static MODE: AtomicU8 = AtomicU8::new(MODE_UNREAD);

#[inline]
fn decode_mode(code: u8) -> Mode {
    match code {
        CODE_OFF => Mode::Off,
        CODE_SHADOW => Mode::Shadow,
        w => Mode::On((w as usize).clamp(2, MAX_WORKERS)),
    }
}

#[inline]
fn encode_mode(m: Mode) -> u8 {
    match m {
        Mode::Off => CODE_OFF,
        Mode::Shadow => CODE_SHADOW,
        Mode::On(w) => w.clamp(2, MAX_WORKERS) as u8,
    }
}

/// Read once per process; then one relaxed byte load.
#[inline]
pub(crate) fn mode() -> Mode {
    let code = MODE.load(Ordering::Relaxed);
    if code != MODE_UNREAD {
        decode_mode(code)
    } else {
        mode_init()
    }
}

#[cold]
#[inline(never)]
fn mode_init() -> Mode {
    let parsed = parse(std::env::var("VICTORY_METAL_E5_PARALLEL_COMPUTE").ok().as_deref());
    let code = encode_mode(parsed);
    if MODE.compare_exchange(MODE_UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        && parsed != Mode::Off
    {
        tracing::info!(
            ?parsed,
            workers = parsed.workers(),
            min_dispatches = MIN_DISPATCHES_FOR_PARALLEL,
            "[vm-e5-parallel] fork-join parallel compute pre-encode enabled (VICTORY_METAL_E5_PARALLEL_COMPUTE)"
        );
    }
    parsed
}

/// Whether the switch is `shadow` or `On(w)`.
#[inline]
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// Total worker count configured for this process (`1` when off, `2..=4` when active).
#[inline]
pub(crate) fn workers() -> usize {
    mode().workers()
}

// ---------------------------------------------------------------------------
// W12-311: `VICTORY_METAL_E5_COMPUTE_V2` (off by default; `0`/`off`, `shadow`,
// `1`/`on` [default 4 workers or inherits `E5_PARALLEL_COMPUTE`], `2..=8`)
// ---------------------------------------------------------------------------

/// Parses `VICTORY_METAL_E5_COMPUTE_V2`.
///
/// - unset, `0`, `off`, `false`: `Mode::Off`
/// - `shadow`: `Mode::Shadow` (verifies V2 coalesced + slow-record + rules path bit-for-bit against serial)
/// - `1`, `on`, `true`: `Mode::On(V2_DEFAULT_WORKERS)`
/// - `2..=8` (or higher, capped at `V2_MAX_WORKERS`): `Mode::On(n.min(V2_MAX_WORKERS))`
pub(crate) fn parse_v2(value: Option<&str>) -> Mode {
    let Some(raw) = value else {
        return Mode::Off;
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "" | "0" | "off" | "false" => Mode::Off,
        "shadow" => Mode::Shadow,
        "1" | "on" | "true" => Mode::On(V2_DEFAULT_WORKERS),
        other => match other.parse::<usize>() {
            Ok(0) => Mode::Off,
            Ok(1) => Mode::On(V2_DEFAULT_WORKERS),
            Ok(n) => Mode::On(n.min(V2_MAX_WORKERS)),
            Err(_) => Mode::Off,
        },
    }
}

static V2_MODE: AtomicU8 = AtomicU8::new(MODE_UNREAD);

#[inline]
fn decode_v2_mode(code: u8) -> Mode {
    match code {
        CODE_OFF => Mode::Off,
        CODE_SHADOW => Mode::Shadow,
        w => Mode::On((w as usize).clamp(2, V2_MAX_WORKERS)),
    }
}

#[inline]
fn encode_v2_mode(m: Mode) -> u8 {
    match m {
        Mode::Off => CODE_OFF,
        Mode::Shadow => CODE_SHADOW,
        Mode::On(w) => w.clamp(2, V2_MAX_WORKERS) as u8,
    }
}

/// Read once per process; then one relaxed byte load.
#[inline]
pub(crate) fn v2_mode() -> Mode {
    let code = V2_MODE.load(Ordering::Relaxed);
    if code != MODE_UNREAD {
        decode_v2_mode(code)
    } else {
        v2_mode_init()
    }
}

#[cold]
#[inline(never)]
fn v2_mode_init() -> Mode {
    let parsed = parse_v2(std::env::var("VICTORY_METAL_E5_COMPUTE_V2").ok().as_deref());
    let code = encode_v2_mode(parsed);
    if V2_MODE.compare_exchange(MODE_UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        && parsed != Mode::Off
    {
        tracing::info!(
            ?parsed,
            workers = v2_effective_workers(parsed, mode()),
            min_dispatches = V2_MIN_DISPATCHES_FOR_PARALLEL,
            "[vm-e5-parallel-v2] coalesced lock-free compute pre-encode V2 enabled (VICTORY_METAL_E5_COMPUTE_V2)"
        );
    }
    parsed
}

/// Effective worker count when V2 is active (respects explicit V2 worker count
/// or inherits `VICTORY_METAL_E5_PARALLEL_COMPUTE` if larger, capped at `V2_MAX_WORKERS`).
#[inline]
pub(crate) const fn v2_effective_workers(v2: Mode, v1: Mode) -> usize {
    match v2 {
        Mode::Off => v1.workers(),
        Mode::Shadow => {
            let w = v1.workers();
            if w > V2_DEFAULT_WORKERS { w } else { V2_DEFAULT_WORKERS }
        }
        Mode::On(w) => {
            let w1 = v1.workers();
            let chosen = if w >= w1 { w } else { w1 };
            if chosen > V2_MAX_WORKERS { V2_MAX_WORKERS } else { chosen }
        }
    }
}

/// Whether `VICTORY_METAL_E5_COMPUTE_V2` is `shadow` or `On(w)`.
#[inline]
pub(crate) fn v2_enabled() -> bool {
    v2_mode() != Mode::Off
}

/// Effective V2 worker count for the process.
#[inline]
pub(crate) fn v2_workers() -> usize {
    v2_effective_workers(v2_mode(), mode())
}

/// Post-collect qualification kind recorded by V2 lock-free workers so
/// `finish_planned_on_submit_v2` runs the exact serial qualification on `metal-submit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum V2RuleKind {
    #[default]
    Standard,
    Rules {
        live_cw: bool,
        cw_counted: bool,
        heap_resolve_count: bool,
        admitted: bool,
        v2_refused: bool,
    },
    HeapResolveV2,
}

/// Per-dispatch metadata accompanying a V2 pre-encoded `DispatchAccess`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct V2SlotMeta {
    /// Whether this dispatch was pre-encoded with `rt_resolve = true`.
    pub(crate) rt_resolve: bool,
    /// Which post-collect rule qualification to apply on `metal-submit`.
    pub(crate) rule: V2RuleKind,
    /// Constant-window rescue telemetry counters captured during lock-free probe.
    pub(crate) rescue_windows: u32,
    pub(crate) rescue_windows_agreed: u32,
    pub(crate) rescue_no_exact: bool,
    pub(crate) rescue_bindings: bool,
}

/// Submission-level coalesced compute pre-encode slot (W12-311 V2).
///
/// Retains `access: DispatchAccess` IN PLACE across submissions so Fork-Join
/// workers reuse pre-allocated `accesses`/`textures` `Vec` capacities via
/// [`DispatchAccess::reset_in_place`] with ZERO cross-thread `malloc`/`free`
/// arena contention on steady-state frames.
#[derive(Default)]
pub(super) struct SubmissionPreSlot {
    /// Original op index in `ops[..]` (for O(1) lookup by encoder).
    pub(crate) op_index: usize,
    pub(crate) meta: V2SlotMeta,
    pub(crate) epoch: u64,
    pub(crate) ready: bool,
    pub(crate) access: DispatchAccess,
}

/// Reusable scratch buffer holding submission-level coalesced compute pre-encodes.
#[derive(Default)]
pub(super) struct SubmissionComputePreEncode {
    /// Maps `op_index -> index into entries` (`u32::MAX` if not pre-encoded).
    op_to_entry: Vec<u32>,
    /// Persistent pool of slots whose `DispatchAccess` capacities stay warm across frames.
    entries: Vec<SubmissionPreSlot>,
    /// Indices of `entries` whose `DispatchAccess` was moved into `AccessMemo`
    /// and should be reclaimed on `memo.drain` to keep capacities warm across frames.
    taken_slots: Vec<u32>,
    active_len: usize,
    forked: bool,
    active: bool,
}

impl SubmissionComputePreEncode {
    /// Marks the submission inactive while retaining `entries` and their warm
    /// `DispatchAccess` capacities for the next frame (shrinking only past 8192).
    pub(crate) fn clear(&mut self) {
        self.active_len = 0;
        self.op_to_entry.clear();
        self.taken_slots.clear();
        self.forked = false;
        self.active = false;
        if self.entries.len() > 8192 {
            self.entries.truncate(8192);
            self.entries.shrink_to(8192);
        }
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Whether any op in `op_indices` is present in this submission's coalesced table.
    #[inline]
    pub(crate) fn has_any(&self, op_indices: &[usize]) -> bool {
        self.active
            && op_indices
                .iter()
                .any(|&op_idx| self.op_to_entry.get(op_idx).copied().is_some_and(|idx| idx != u32::MAX))
    }

    #[inline]
    pub(crate) fn was_forked(&self) -> bool {
        self.forked
    }

    /// Prepares the submission table for `ops_len` ops and `items` of `(op_index, rt_resolve)`.
    /// Reuses existing `entries` IN PLACE so worker writes hit warm `Vec` capacity.
    pub(crate) fn prepare(&mut self, ops_len: usize, items: &[(usize, bool)]) {
        self.op_to_entry.clear();
        self.taken_slots.clear();
        self.forked = false;
        self.active = false;
        self.active_len = items.len();
        if items.is_empty() {
            return;
        }
        self.op_to_entry.resize(ops_len, u32::MAX);
        if self.entries.len() < items.len() {
            self.entries.resize_with(items.len(), SubmissionPreSlot::default);
        }
        for (idx, &(op_index, rt_resolve)) in items.iter().enumerate() {
            self.op_to_entry[op_index] = idx as u32;
            let entry = &mut self.entries[idx];
            entry.op_index = op_index;
            entry.meta = V2SlotMeta { rt_resolve, ..V2SlotMeta::default() };
            entry.epoch = 0;
            entry.ready = false;
        }
        self.active = true;
    }

    #[inline]
    pub(crate) fn entries_mut(&mut self) -> &mut [SubmissionPreSlot] {
        &mut self.entries[..self.active_len]
    }

    #[inline]
    pub(crate) fn set_forked(&mut self, forked: bool) {
        self.forked = forked;
    }

    /// Borrows the pre-encoded slot for `op_index` IN PLACE (zero allocation / zero move).
    #[inline]
    pub(crate) fn borrow_op(&mut self, op_index: usize, expected_rt_resolve: bool) -> Option<&mut SubmissionPreSlot> {
        let idx = *self.op_to_entry.get(op_index)?;
        if idx == u32::MAX {
            return None;
        }
        self.op_to_entry[op_index] = u32::MAX;
        let entry = &mut self.entries[idx as usize];
        if entry.meta.rt_resolve != expected_rt_resolve {
            entry.ready = false;
            return None;
        }
        Some(entry)
    }

    /// Takes the pre-encoded slot for `op_index` (if present and `rt_resolve` matches)
    /// and records its slot index so [`Self::reclaim_access`] can return the warm
    /// `DispatchAccess` buffer when `AccessMemo` drains.
    #[inline]
    pub(crate) fn take_op(&mut self, op_index: usize, expected_rt_resolve: bool) -> Option<(PreEncodeSlot, V2SlotMeta)> {
        let idx = *self.op_to_entry.get(op_index)?;
        if idx == u32::MAX {
            return None;
        }
        let (slot, meta, took) = {
            let entry = self.borrow_op(op_index, expected_rt_resolve)?;
            if entry.ready {
                entry.ready = false;
                (
                    PreEncodeSlot::Ready {
                        epoch: entry.epoch,
                        access: std::mem::take(&mut entry.access),
                    },
                    entry.meta,
                    true,
                )
            } else {
                (PreEncodeSlot::NeedsSerialFallback, entry.meta, false)
            }
        };
        if took {
            self.taken_slots.push(idx);
        }
        Some((slot, meta))
    }

    /// Returns a drained `DispatchAccess` back to an emptied `SubmissionPreSlot`
    /// so the next submission's workers reuse its warm `Vec` capacity via
    /// [`DispatchAccess::reset_in_place`]. Returns `Some(access)` if no slot needs it.
    #[inline]
    pub(crate) fn reclaim_access(&mut self, access: DispatchAccess) -> Option<DispatchAccess> {
        if !access.has_capacity() {
            return Some(access);
        }
        if let Some(idx) = self.taken_slots.pop()
            && let Some(entry) = self.entries.get_mut(idx as usize)
        {
            entry.access = access;
            return None;
        }
        Some(access)
    }
}

impl Drop for SubmissionComputePreEncode {
    fn drop(&mut self) {
        self.entries.clear();
        self.op_to_entry.clear();
        self.taken_slots.clear();
    }
}

/// Disjoint, contiguous, balanced partition of `0..len` across `0..workers`.
///
/// Invariants:
/// - For all `w1 < w2 < workers`: `chunk_range(len, w1, workers).end == chunk_range(len, w2, workers).start` (adjacent)
/// - `chunk_range(len, 0, workers).start == 0`
/// - `chunk_range(len, workers - 1, workers).end == len`
/// - Every worker receives `floor(len / workers)` or `ceil(len / workers)` elements.
#[inline]
pub(crate) fn chunk_range(len: usize, worker_id: usize, workers: usize) -> Range<usize> {
    debug_assert!(workers >= 1 && worker_id < workers);
    let base = len / workers;
    let rem = len % workers;
    let start = worker_id * base + worker_id.min(rem);
    let size = base + usize::from(worker_id < rem);
    start..start + size
}

/// One dispatch's lock-free pre-encode output slot, indexed by dispatch ordinal `0..N`.
#[derive(Default)]
pub(super) enum PreEncodeSlot {
    #[default]
    Empty,
    Ready {
        /// `provenance_epoch()` read before lock-free collection started.
        epoch: u64,
        access: DispatchAccess,
    },
    /// Hit a cold/torn/slow/unregistered slot; caller must run serial locked fallback.
    NeedsSerialFallback,
}

impl PreEncodeSlot {
    /// Recycles any `DispatchAccess` still inside `slots` and resets the buffer
    /// to `len` `PreEncodeSlot::Empty` entries while retaining capacity.
    pub(crate) fn prepare_vec(slots: &mut Vec<Self>, len: usize) {
        for slot in slots.drain(..) {
            if let Self::Ready { access, .. } = slot {
                access.recycle();
            }
        }
        slots.resize_with(len, || Self::Empty);
    }

    /// Resolves all non-dropped fallback / stale-epoch slots in `slots` under
    /// AT MOST ONE lazily-acquired `probe` (`Option<P>`):
    /// - Zero `probe` acquisitions when every non-dropped slot is already
    ///   `Ready` at `cur_epoch`, OR when fallback dispatches only missed
    ///   view/record facts and never needed `heaps.lock()`.
    /// - At most ONE `probe` acquisition when one or more fallback dispatches
    ///   hit a slot-fact miss; that single `probe` is reused across the
    ///   remaining fallback dispatches in the encoder and dropped strictly
    ///   before returning (before any `lf::dispatch_done()` logging).
    ///
    /// `collect_fallback(&mut probe, ordinal)` returns `(access, needed_probe)`
    /// where `needed_probe` is `true` iff this dispatch hit a slot-fact miss
    /// requiring `probe`.
    ///
    /// Returns `(fallback_count, fallback_locks_saved)` where
    /// `fallback_locks_saved == slot_miss_dispatches.saturating_sub(1)`.
    pub(crate) fn resolve_fallbacks_batched<P>(
        slots: &mut [Self],
        cur_epoch: u64,
        is_dropped: impl Fn(usize) -> bool,
        epoch_fn: impl Fn() -> u64,
        mut collect_fallback: impl FnMut(&mut Option<P>, usize) -> (DispatchAccess, bool),
    ) -> (u64, u64) {
        let mut probe: Option<P> = None;
        let mut fallback_count = 0u64;
        let mut slot_miss_dispatches = 0u64;
        for (ordinal, slot) in slots.iter_mut().enumerate() {
            if is_dropped(ordinal) {
                continue;
            }
            if matches!(slot, Self::Ready { epoch, .. } if *epoch == cur_epoch) {
                continue;
            }
            if let Self::Ready { access, .. } = std::mem::take(slot) {
                access.recycle();
            }
            let fallback_epoch = epoch_fn();
            let (access, needed_probe) = collect_fallback(&mut probe, ordinal);
            *slot = Self::Ready { epoch: fallback_epoch, access };
            fallback_count += 1;
            if needed_probe {
                slot_miss_dispatches += 1;
            }
        }
        drop(probe);
        (fallback_count, slot_miss_dispatches.saturating_sub(1))
    }
}

/// Type-erased fork-join job descriptor.
#[derive(Clone, Copy)]
struct Job {
    /// `unsafe fn(ctx_ptr, worker_id, total_workers)`
    run: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    total_workers: usize,
}

// SAFETY: `Job` is only published across threads while the caller's stack frame
// (`ctx`) is pinned and blocked in `fork_join` until all helpers finish (`remaining == 0`).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// High bit of `SharedState::generation` indicates shutdown. Combining the
/// generation counter and shutdown flag into one `AtomicU64` makes the
/// fork-vs-shutdown race mathematically impossible via `compare_exchange`.
const SHUTDOWN_BIT: u64 = 1u64 << 63;

#[inline]
const fn gen_of(word: u64) -> u64 {
    word & !SHUTDOWN_BIT
}

#[inline]
const fn is_shutdown(word: u64) -> bool {
    (word & SHUTDOWN_BIT) != 0
}

struct SharedState {
    /// Low 63 bits: monotonic generation counter. Bit 63: `SHUTDOWN_BIT`.
    generation: AtomicU64,
    remaining: AtomicUsize,
    parked: AtomicUsize,
    worker_panicked: AtomicBool,
    /// Written solely by the caller when `remaining == 0` (all helpers idle);
    /// read by helpers strictly after observing `gen_of(generation) > seen_gen`.
    job: UnsafeCell<Option<Job>>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    shutdown_fn: fn() -> bool,
}

// SAFETY: `job` is synchronized by the generation barrier (`generation` Release/SeqCst
// -> helper Acquire/SeqCst -> `remaining` AcqRel -> caller Acquire).
unsafe impl Sync for SharedState {}

/// Persistent low-latency Fork-Join worker pool.
pub(crate) struct ForkJoinPool {
    total_workers: usize,
    shared: Arc<SharedState>,
    dispatch_lock: Mutex<()>,
    helpers: Vec<JoinHandle<()>>,
}

impl ForkJoinPool {
    /// Creates a new pool with `total_workers` (clamped to `1..=MAX_WORKERS`).
    /// When `total_workers <= 1`, spawns zero helper threads.
    pub(crate) fn new(total_workers: usize, shutdown_fn: fn() -> bool) -> Self {
        Self::new_capped(total_workers, MAX_WORKERS, "metal-e5-prep", shutdown_fn)
    }

    /// Creates a new pool with `total_workers` clamped to `1..=max_workers`
    /// and a custom worker thread name prefix.
    pub(crate) fn new_capped(
        total_workers: usize,
        max_workers: usize,
        name_prefix: &'static str,
        shutdown_fn: fn() -> bool,
    ) -> Self {
        let total_workers = total_workers.clamp(1, max_workers.max(1));
        let shared = Arc::new(SharedState {
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            worker_panicked: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            shutdown_fn,
        });
        let helper_count = total_workers.saturating_sub(1);
        let mut helpers = Vec::with_capacity(helper_count);
        for worker_id in 1..=helper_count {
            let s = Arc::clone(&shared);
            let name = format!("{name_prefix}-{worker_id}");
            let handle = thread::Builder::new()
                .name(name)
                .spawn(move || helper_loop(worker_id, s))
                .expect("failed to spawn metal-e5-prep worker");
            helpers.push(handle);
        }
        Self {
            total_workers,
            shared,
            dispatch_lock: Mutex::new(()),
            helpers,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn helper_count(&self) -> usize {
        self.helpers.len()
    }

    /// Signals helpers to wake and observe shutdown.
    pub(crate) fn notify_shutdown(&self) {
        self.shared.generation.fetch_or(SHUTDOWN_BIT, Ordering::SeqCst);
        let _guard = self.shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.park_cv.notify_all();
    }

    /// Executes `work(worker_id, start_ordinal, sub_slice)` over disjoint mutable
    /// sub-slices of `out`.
    ///
    /// Returns `true` if work was forked to helper threads, or `false` if it ran
    /// inline on the caller (below `MIN_DISPATCHES_FOR_PARALLEL`, 1 worker, or
    /// shutdown requested).
    pub(crate) fn parallel_fill_slice<R, F>(&self, out: &mut [R], work: F) -> bool
    where
        R: Send,
        F: Fn(usize, usize, &mut [R]) + Sync,
    {
        self.parallel_fill_slice_min(out, MIN_DISPATCHES_FOR_PARALLEL, work)
    }

    /// Same as [`Self::parallel_fill_slice`] with a caller-specified minimum
    /// batch threshold `min_items` (e.g. `V2_MIN_DISPATCHES_FOR_PARALLEL = 4`).
    pub(crate) fn parallel_fill_slice_min<R, F>(&self, out: &mut [R], min_items: usize, work: F) -> bool
    where
        R: Send,
        F: Fn(usize, usize, &mut [R]) + Sync,
    {
        if self.helpers.is_empty()
            || out.len() < min_items.max(2)
            || is_shutdown(self.shared.generation.load(Ordering::Acquire))
            || (self.shared.shutdown_fn)()
        {
            work(0, 0, out);
            return false;
        }

        struct Ctx<'a, R, F> {
            ptr: *mut R,
            len: usize,
            work: &'a F,
        }

        unsafe fn trampoline<R, F>(ctx_ptr: *const (), worker_id: usize, total_workers: usize)
        where
            F: Fn(usize, usize, &mut [R]) + Sync,
        {
            // SAFETY: `ctx_ptr` points to the caller's live stack `Ctx<'a, R, F>`
            // until `remaining` reaches 0; `chunk_range` partitions `0..len`
            // into strictly disjoint ranges across `0..total_workers`.
            let ctx = unsafe { &*(ctx_ptr as *const Ctx<'_, R, F>) };
            let range = chunk_range(ctx.len, worker_id, total_workers);
            if !range.is_empty() {
                let sub = unsafe { std::slice::from_raw_parts_mut(ctx.ptr.add(range.start), range.len()) };
                (ctx.work)(worker_id, range.start, sub);
            }
        }

        let _dispatch_guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());

        let cur_word = self.shared.generation.load(Ordering::Acquire);
        if is_shutdown(cur_word) || (self.shared.shutdown_fn)() {
            work(0, 0, out);
            return false;
        }

        let ctx = Ctx {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            work: &work,
        };
        let total_workers = self.total_workers;
        let helper_count = self.helpers.len();

        self.shared.worker_panicked.store(false, Ordering::Relaxed);
        // SAFETY: `remaining == 0` here because `_dispatch_guard` serializes
        // callers and every prior `parallel_fill_slice` waited for `remaining == 0`.
        unsafe {
            *self.shared.job.get() = Some(Job {
                run: trampoline::<R, F>,
                ctx: (&ctx as *const Ctx<'_, R, F>).cast(),
                total_workers,
            });
        }
        self.shared.remaining.store(helper_count, Ordering::Release);
        let next_gen = gen_of(cur_word).wrapping_add(1) & !SHUTDOWN_BIT;
        // CAS ensures we NEVER publish a generation if a helper or shutdown
        // concurrently set `SHUTDOWN_BIT`. SeqCst pairs with helper's
        // `parked.fetch_add(SeqCst)` + `generation.load(SeqCst)` to eliminate
        // lost wakeups.
        if self
            .shared
            .generation
            .compare_exchange(cur_word, next_gen, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            self.shared.remaining.store(0, Ordering::Relaxed);
            // SAFETY: generation was not published; no helper can observe `job`.
            unsafe {
                *self.shared.job.get() = None;
            }
            work(0, 0, out);
            return false;
        }

        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.park_cv.notify_all();
        }

        // Caller participates as worker 0 on its own disjoint slice.
        let caller_result = catch_unwind(AssertUnwindSafe(|| {
            let range = chunk_range(ctx.len, 0, total_workers);
            if !range.is_empty() {
                // SAFETY: `range` is disjoint from worker `1..total_workers`.
                let sub = unsafe { std::slice::from_raw_parts_mut(ctx.ptr.add(range.start), range.len()) };
                (ctx.work)(0, range.start, sub);
            }
        }));

        // Deterministic join barrier: wait for every helper to finish its slice
        // before releasing `ctx` or returning to caller.
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }

        // SAFETY: `remaining == 0` with `Acquire`; no helper will read `job`
        // until the next `generation` increment.
        unsafe {
            *self.shared.job.get() = None;
        }

        if let Err(payload) = caller_result {
            std::panic::resume_unwind(payload);
        }
        if self.shared.worker_panicked.load(Ordering::Acquire) {
            panic!("metal-e5-prep worker panicked during fork-join");
        }
        true
    }

    /// Runs lock-free pre-encode across `0..count` into `slots` (reusing `slots` capacity).
    ///
    /// Returns `true` if helpers were forked, `false` if executed inline.
    pub(super) fn preencode_batch<F>(
        &self,
        count: usize,
        slots: &mut Vec<PreEncodeSlot>,
        epoch_fn: fn() -> u64,
        lockfree_collect: F,
    ) -> bool
    where
        F: Fn(&mut Option<(u64, &'static SlotFactsTable)>, usize) -> Result<DispatchAccess, ()> + Sync,
    {
        PreEncodeSlot::prepare_vec(slots, count);
        if count == 0 {
            return false;
        }
        self.parallel_fill_slice(slots.as_mut_slice(), |_worker_id, start_ordinal, sub_slice| {
            let mut table_cache: Option<(u64, &'static SlotFactsTable)> = None;
            for (local_idx, slot) in sub_slice.iter_mut().enumerate() {
                let ordinal = start_ordinal + local_idx;
                let epoch = epoch_fn();
                *slot = match lockfree_collect(&mut table_cache, ordinal) {
                    Ok(access) => PreEncodeSlot::Ready { epoch, access },
                    Err(()) => PreEncodeSlot::NeedsSerialFallback,
                };
            }
        })
    }
}

impl Drop for ForkJoinPool {
    fn drop(&mut self) {
        self.notify_shutdown();
        for handle in self.helpers.drain(..) {
            let _ = handle.join();
        }
    }
}

struct RemainingGuard<'a>(&'a SharedState);

impl Drop for RemainingGuard<'_> {
    fn drop(&mut self) {
        self.0.remaining.fetch_sub(1, Ordering::AcqRel);
    }
}

fn helper_loop(worker_id: usize, shared: Arc<SharedState>) {
    #[cfg(windows)]
    victory_metal::thread_qos::own_thread_start();

    let mut seen_gen = 0u64;
    loop {
        // 1. Brief spin window for < 5 us wakeup latency between encoders in a frame.
        let mut word = shared.generation.load(Ordering::Acquire);
        if gen_of(word) == seen_gen && !is_shutdown(word) {
            for i in 0..SPIN_ITERS {
                if (i & 15) == 15 {
                    word = shared.generation.load(Ordering::Acquire);
                    if gen_of(word) != seen_gen || is_shutdown(word) || (shared.shutdown_fn)() {
                        break;
                    }
                }
                std::hint::spin_loop();
            }
            word = shared.generation.load(Ordering::Acquire);
        }

        // 2. Park on Condvar when idle between frames (0% idle CPU, zero lost wakeup).
        if gen_of(word) == seen_gen && !is_shutdown(word) && !(shared.shutdown_fn)() {
            let mut guard = shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.parked.fetch_add(1, Ordering::SeqCst);
            loop {
                word = shared.generation.load(Ordering::SeqCst);
                if gen_of(word) != seen_gen || is_shutdown(word) || (shared.shutdown_fn)() {
                    break;
                }
                let (next_guard, _) = shared
                    .park_cv
                    .wait_timeout(guard, Duration::from_millis(PARK_POLL_MS))
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
            }
            shared.parked.fetch_sub(1, Ordering::SeqCst);
            drop(guard);
        }

        let new_gen = gen_of(word);
        if new_gen == seen_gen {
            if is_shutdown(word) {
                break;
            }
            if (shared.shutdown_fn)() {
                // Atomically seal `SHUTDOWN_BIT` at `seen_gen` so no caller can
                // publish `seen_gen + 1` after we exit. If a caller just published
                // `seen_gen + 1`, CAS fails and we loop to execute it before exiting.
                match shared.generation.compare_exchange(
                    seen_gen,
                    seen_gen | SHUTDOWN_BIT,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => {
                        let _g = shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                        shared.park_cv.notify_all();
                        break;
                    }
                    Err(obs) if gen_of(obs) == seen_gen && is_shutdown(obs) => break,
                    Err(_) => continue,
                }
            }
            continue;
        }

        // 3. Execute our disjoint slice for `new_gen`, always decrementing `remaining`.
        seen_gen = new_gen;
        let _done = RemainingGuard(&shared);
        // SAFETY: `new_gen != old seen_gen` observed with Acquire/SeqCst guarantees
        // the caller's write to `job` happens-before this read.
        let job = unsafe { *shared.job.get() };
        if let Some(job) = job
            && worker_id < job.total_workers
        {
            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                (job.run)(job.ctx, worker_id, job.total_workers);
            }));
            if res.is_err() {
                shared.worker_panicked.store(true, Ordering::Release);
            }
        }
    }
}

#[cfg(windows)]
fn process_shutdown_requested() -> bool {
    super::metal_shutdown::requested()
}

#[cfg(not(windows))]
fn process_shutdown_requested() -> bool {
    false
}

static GLOBAL_POOL: OnceLock<ForkJoinPool> = OnceLock::new();
static GLOBAL_V2_POOL: OnceLock<ForkJoinPool> = OnceLock::new();

/// Returns the process-wide E5 Fork-Join pool.
///
/// MUST only be called when `enabled()` is true so `E5=0` spawns zero threads.
pub(crate) fn global_pool() -> &'static ForkJoinPool {
    GLOBAL_POOL.get_or_init(|| {
        ForkJoinPool::new(mode().workers(), process_shutdown_requested)
    })
}

/// Returns the process-wide E5 V2 / unified Fork-Join pool (up to `V2_MAX_WORKERS`),
/// shared by `VICTORY_METAL_E5_COMPUTE_V2` and `VICTORY_METAL_E5_PARALLEL_DRAW`
/// so compute and draw workers NEVER compete for cores while spinning between passes.
///
/// MUST only be called when `v2_enabled()` or `metal_e5_parallel_draw::enabled()` is true.
pub(crate) fn global_v2_pool() -> &'static ForkJoinPool {
    GLOBAL_V2_POOL.get_or_init(|| {
        let desired = v2_workers()
            .max(super::metal_e5_parallel_draw::workers())
            .clamp(2, V2_MAX_WORKERS);
        ForkJoinPool::new_capped(desired, V2_MAX_WORKERS, "metal-e5v2-prep", process_shutdown_requested)
    })
}

/// Wakes any parked E5 helper threads so they exit promptly on shutdown.
pub(crate) fn notify_shutdown() {
    if let Some(pool) = GLOBAL_POOL.get() {
        pool.notify_shutdown();
    }
    if let Some(pool) = GLOBAL_V2_POOL.get() {
        pool.notify_shutdown();
    }
}

// ---------------------------------------------------------------------------
// Telemetry (`[vm-e5-parallel]`)
// ---------------------------------------------------------------------------

pub(crate) struct Counters {
    batches_forked: AtomicU64,
    batches_inline: AtomicU64,
    dispatches_parallel: AtomicU64,
    dispatches_fallback: AtomicU64,
    fallback_locks_saved: AtomicU64,
    mismatches: AtomicU64,
    logged_at: AtomicU64,
}

pub(crate) static COUNTERS: Counters = Counters {
    batches_forked: AtomicU64::new(0),
    batches_inline: AtomicU64::new(0),
    dispatches_parallel: AtomicU64::new(0),
    dispatches_fallback: AtomicU64::new(0),
    fallback_locks_saved: AtomicU64::new(0),
    mismatches: AtomicU64::new(0),
    logged_at: AtomicU64::new(0),
};

pub(crate) fn note_fallback_locks_saved(saved: u64) {
    if saved != 0 {
        COUNTERS.fallback_locks_saved.fetch_add(saved, Ordering::Relaxed);
    }
}

pub(crate) fn note_batch(forked: bool, parallel: u64, fallback: u64) {
    if forked {
        COUNTERS.batches_forked.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.batches_inline.fetch_add(1, Ordering::Relaxed);
    }
    if parallel != 0 {
        COUNTERS.dispatches_parallel.fetch_add(parallel, Ordering::Relaxed);
    }
    if fallback != 0 {
        COUNTERS.dispatches_fallback.fetch_add(fallback, Ordering::Relaxed);
    }
    maybe_log();
}

pub(crate) fn maybe_log() {
    let total = COUNTERS.batches_forked.load(Ordering::Relaxed)
        + COUNTERS.batches_inline.load(Ordering::Relaxed);
    let logged = COUNTERS.logged_at.load(Ordering::Relaxed);
    if total >= logged + LOG_EVERY
        && COUNTERS
            .logged_at
            .compare_exchange(logged, total, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            "[vm-e5-parallel] mode={:?} workers={} batches_forked={} batches_inline={} dispatches_parallel={} dispatches_fallback={} fallback_locks_saved={} mismatches={}",
            mode(),
            workers(),
            COUNTERS.batches_forked.load(Ordering::Relaxed),
            COUNTERS.batches_inline.load(Ordering::Relaxed),
            COUNTERS.dispatches_parallel.load(Ordering::Relaxed),
            COUNTERS.dispatches_fallback.load(Ordering::Relaxed),
            COUNTERS.fallback_locks_saved.load(Ordering::Relaxed),
            COUNTERS.mismatches.load(Ordering::Relaxed),
        );
    }
}

/// Counts a `shadow` comparison; `same`: no difference.
pub(crate) fn mismatch(same: bool, what: &'static str) {
    #[cfg(test)]
    if !same {
        THREAD_MISMATCHES.with(|count| count.set(count.get() + 1));
    }
    if !same && COUNTERS.mismatches.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            what,
            "[vm-e5-parallel] shadow mismatch: parallel pre-encode answer differs from serial"
        );
    }
}

pub(crate) struct V2Counters {
    coalesced_submissions: AtomicU64,
    coalesced_dispatches: AtomicU64,
    batches_forked: AtomicU64,
    batches_inline: AtomicU64,
    dispatches_parallel: AtomicU64,
    dispatches_fallback: AtomicU64,
    fallback_locks_saved: AtomicU64,
    mismatches: AtomicU64,
    logged_at: AtomicU64,
}

pub(crate) static V2_COUNTERS: V2Counters = V2Counters {
    coalesced_submissions: AtomicU64::new(0),
    coalesced_dispatches: AtomicU64::new(0),
    batches_forked: AtomicU64::new(0),
    batches_inline: AtomicU64::new(0),
    dispatches_parallel: AtomicU64::new(0),
    dispatches_fallback: AtomicU64::new(0),
    fallback_locks_saved: AtomicU64::new(0),
    mismatches: AtomicU64::new(0),
    logged_at: AtomicU64::new(0),
};

pub(crate) fn note_v2_fallback_locks_saved(saved: u64) {
    if saved != 0 {
        V2_COUNTERS.fallback_locks_saved.fetch_add(saved, Ordering::Relaxed);
    }
}

pub(crate) fn note_v2_coalesced(forked: bool, dispatches: u64) {
    if forked {
        V2_COUNTERS.coalesced_submissions.fetch_add(1, Ordering::Relaxed);
    }
    if dispatches != 0 {
        V2_COUNTERS.coalesced_dispatches.fetch_add(dispatches, Ordering::Relaxed);
    }
}

pub(crate) fn note_v2_batch(forked: bool, parallel: u64, fallback: u64) {
    if forked {
        V2_COUNTERS.batches_forked.fetch_add(1, Ordering::Relaxed);
    } else {
        V2_COUNTERS.batches_inline.fetch_add(1, Ordering::Relaxed);
    }
    if parallel != 0 {
        V2_COUNTERS.dispatches_parallel.fetch_add(parallel, Ordering::Relaxed);
    }
    if fallback != 0 {
        V2_COUNTERS.dispatches_fallback.fetch_add(fallback, Ordering::Relaxed);
    }
    let total = V2_COUNTERS.batches_forked.load(Ordering::Relaxed)
        + V2_COUNTERS.batches_inline.load(Ordering::Relaxed);
    let logged = V2_COUNTERS.logged_at.load(Ordering::Relaxed);
    if total >= logged + LOG_EVERY
        && V2_COUNTERS
            .logged_at
            .compare_exchange(logged, total, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            "[vm-e5-parallel-v2] mode={:?} workers={} coalesced_subs={} coalesced_disps={} batches_forked={} batches_inline={} dispatches_parallel={} dispatches_fallback={} fallback_locks_saved={} mismatches={}",
            v2_mode(),
            v2_workers(),
            V2_COUNTERS.coalesced_submissions.load(Ordering::Relaxed),
            V2_COUNTERS.coalesced_dispatches.load(Ordering::Relaxed),
            V2_COUNTERS.batches_forked.load(Ordering::Relaxed),
            V2_COUNTERS.batches_inline.load(Ordering::Relaxed),
            V2_COUNTERS.dispatches_parallel.load(Ordering::Relaxed),
            V2_COUNTERS.dispatches_fallback.load(Ordering::Relaxed),
            V2_COUNTERS.fallback_locks_saved.load(Ordering::Relaxed),
            V2_COUNTERS.mismatches.load(Ordering::Relaxed),
        );
    }
}

pub(crate) fn v2_mismatch(same: bool, what: &'static str) {
    #[cfg(test)]
    if !same { THREAD_MISMATCHES.with(|c| c.set(c.get() + 1)); }
    if !same && V2_COUNTERS.mismatches.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            what,
            "[vm-e5-parallel-v2] shadow mismatch: V2 parallel pre-encode answer differs from serial"
        );
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`mismatch`]es counted on this thread.
    pub(crate) static THREAD_MISMATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "metal_e5_parallel_compute_tests.rs"]
mod tests;
