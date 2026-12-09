//! W12-310 `VICTORY_METAL_PARALLEL_SYNC_HEAP` (off by default; `0`/`off`,
//! `shadow`, `1`/`on`/`true` [default 4 workers], `2..=8` [explicit worker
//! count capped at 8]): multi-threaded Fork-Join parallelization of
//! `deferred_ordinary` and `hs_pending` inside `metal-submit` (`boundary_slots`).
//!
//! Architecture:
//! 1. **Strictly OFF by default (`Mode::Off`)**: zero threads spawned, zero
//!    allocations, 100% identical to baseline.
//! 2. **Persistent low-latency Fork-Join pool (`SyncHeapPool`)**:
//!    `1..=7` persistent helper threads (`metal-sync-heap-1..=7`) + caller
//!    (`metal-submit`) as worker 0 (`2..=8` total workers). Brief spin window
//!    (`SPIN_ITERS`) before `Condvar` park with `SeqCst` `parked` counter
//!    (zero lost wakeups, 0% idle CPU between frames, `< 15 us` fork+join
//!    latency on active frames). Tracks per-helper `ready_mask` set AFTER
//!    Windows/Wine thread start (`own_thread_start`) so `metal-submit` holding
//!    `HeapsGuard` never blocks waiting on a thread still in DLL attach.
//! 3. **Minimum threshold gate (`MIN_SLOTS_FOR_PARALLEL = 128`)**: small
//!    batches stay 100% inline on `metal-submit` (`batches_inline`).
//! 4. **Zero data races + 100% deterministic commit**:
//!    - Destination disjointness is verified (or deduplicated preserving strict
//!      last-writer-wins order) before parallel dispatch via [`DisjointPlan`].
//!    - During the parallel worker phase, workers take ZERO heap, texture,
//!      typed, or chunk mutexes; they read immutable snapshots and write ONLY
//!      their disjoint output sub-slices (plus strictly disjoint per-slot
//!      descriptor/stamp/facts cells in active mode).
//!    - Any slow/mutable/contended slot (texture alloc, view creation, cache
//!      miss, `ViewsBusy`, remap, dirty side-table slot) is recorded in the
//!      worker's output as `Fallback` and executed deterministically in exact
//!      original slot order on `metal-submit` after the join barrier.
//! 5. **Shadow mode (`Mode::Shadow`)**:
//!    Runs parallel worker compute into scratch buffers (zero heap mutation)
//!    AND runs the serial baseline path, comparing every descriptor entry,
//!    `SlotMeta`, `SlotFacts`, publication, and fallback list bit-for-bit
//!    (`mismatches=N`).
//!
//! Telemetry:
//! `[vm-parallel-sync-heap] mode=.. workers=.. batches_forked=.. batches_inline=..
//! slots_parallel=.. slots_fallback=.. hs_batches_forked=.. hs_batches_inline=..
//! hs_slots_parallel=.. hs_slots_fallback=.. mismatches=..`
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::UnsafeCell;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(windows)]
use victory_metal::ir::DescriptorEntry;
#[cfg(not(windows))]
use super::metal_pure_write_fast::host::DescriptorEntry;

/// Maximum total workers (including caller as worker 0).
pub const MAX_WORKERS: usize = 8;

/// Default total workers when `1`/`on`/`true` or `shadow` is set.
pub const DEFAULT_WORKERS: usize = 4;

/// Minimum slot count in a `deferred_ordinary` or `hs_pending` batch to fork
/// helper threads. Smaller batches run 100% inline on `metal-submit`.
pub const MIN_SLOTS_FOR_PARALLEL: usize = 128;

/// Brief spin iterations on helpers before parking (~40-80 us on M3 Max Rosetta).
const SPIN_ITERS: u32 = if cfg!(miri) { 16 } else { 4096 };

/// Periodic wakeup interval while parked so shutdown is observed promptly.
const PARK_POLL_MS: u64 = 50;

/// Log `[vm-parallel-sync-heap]` summary every N batches while active.
pub const LOG_EVERY: u64 = 2048;

/// Cap immediate `tracing::warn!` spam on shadow mismatches.
const WARN_FIRST: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Shadow,
    /// Active parallel mode with `2..=MAX_WORKERS` total workers (caller + helpers).
    On(usize),
}

impl Mode {
    #[inline]
    pub const fn workers(self) -> usize {
        match self {
            Self::Off => 1,
            Self::Shadow => DEFAULT_WORKERS,
            Self::On(w) => w,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On(_) => "on",
        }
    }
}

/// Parses `VICTORY_METAL_PARALLEL_SYNC_HEAP`.
///
/// - unset, `0`, `off`, `false`: `Mode::Off`
/// - `shadow`: `Mode::Shadow` (4 workers; parallel scratch vs serial bit-exact check)
/// - `1`, `on`, `true`: `Mode::On(4)`
/// - `2..=8` (or higher, clamped to `MAX_WORKERS`): `Mode::On(n.min(8))`
pub fn parse(value: Option<&str>) -> Mode {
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
pub fn mode() -> Mode {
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
    let parsed = parse(std::env::var("VICTORY_METAL_PARALLEL_SYNC_HEAP").ok().as_deref());
    let code = encode_mode(parsed);
    if MODE
        .compare_exchange(MODE_UNREAD, code, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
        && parsed != Mode::Off
    {
        tracing::info!(
            mode = parsed.as_str(),
            workers = parsed.workers(),
            min_slots = MIN_SLOTS_FOR_PARALLEL,
            "[vm-parallel-sync-heap] parallel deferred_ordinary + hs_pending enabled (VICTORY_METAL_PARALLEL_SYNC_HEAP)"
        );
    }
    parsed
}

#[inline]
pub fn enabled() -> bool {
    mode() != Mode::Off
}

#[inline]
pub fn is_on() -> bool {
    matches!(mode(), Mode::On(_))
}

#[inline]
pub fn is_shadow() -> bool {
    mode() == Mode::Shadow
}

#[inline]
pub fn workers() -> usize {
    mode().workers()
}

/// Disjoint, contiguous, balanced partition of `0..len` across `0..workers`.
#[inline]
pub fn chunk_range(len: usize, worker_id: usize, workers: usize) -> Range<usize> {
    debug_assert!(workers >= 1 && worker_id < workers);
    let base = len / workers;
    let rem = len % workers;
    let start = worker_id * base + worker_id.min(rem);
    let size = base + usize::from(worker_id < rem);
    start..start + size
}

// ---------------------------------------------------------------------------
// Disjointness verification & deterministic last-writer-wins deduplication
// ---------------------------------------------------------------------------

/// Result of verifying that a batch's `(heap_ptr, slot_index)` destinations are
/// strictly disjoint before parallel dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DisjointCheck {
    /// Every destination `(heap_ptr, slot_index)` in the input slice is unique.
    AllUnique,
    /// One or more duplicate destinations existed; `winner_positions` lists the
    /// exact input indices of the last-writer-wins destinations in first-seen
    /// order (matching `BoundarySlots` deduplication semantics).
    Deduped(Vec<usize>),
}

/// Reusable O(N) uniqueness verifier & last-writer-wins deduplicator.
/// Uses a dense epoch-stamped fast path for single-heap batches (`index < 1M`)
/// with zero hashing and zero per-frame clearing, falling back to a hash map
/// only when multiple heaps or indices `>= 1M` appear.
#[derive(Default)]
pub struct DisjointVerifier {
    dense_epoch: Vec<u32>,
    epoch: u32,
    seen: crate::fx::Map<(usize, u32), usize>,
}

const DENSE_CAP: u32 = 1 << 20;

impl DisjointVerifier {
    /// Verifies that all `(heap_ptr, slot_index)` items are disjoint.
    /// When already unique (the common case for `BoundarySlots`), returns
    /// [`DisjointCheck::AllUnique`] with zero vector allocation.
    /// If duplicates exist, preserves strict last-writer-wins semantics in
    /// deterministic first-seen slot position order.
    pub fn check_or_dedup(
        &mut self,
        dests: impl ExactSizeIterator<Item = (usize, u32)> + Clone,
    ) -> DisjointCheck {
        let len = dests.len();
        if len <= 1 {
            return DisjointCheck::AllUnique;
        }

        // Fast dense check: O(1) array probe per slot when all destinations
        // belong to one heap and fit within `DENSE_CAP`.
        let mut fast_iter = dests.clone();
        if let Some((first_heap, first_idx)) = fast_iter.next()
            && first_idx < DENSE_CAP
        {
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.dense_epoch.fill(0);
                self.epoch = 1;
            }
            let cur_gen = self.epoch;
            let mut max_idx = first_idx;
            let mut dense_ok = true;
            let mut found_dup = false;
            if (first_idx as usize) >= self.dense_epoch.len() {
                self.dense_epoch
                    .resize((first_idx as usize + 1).next_power_of_two().min(DENSE_CAP as usize), 0);
            }
            self.dense_epoch[first_idx as usize] = cur_gen;
            for (heap, idx) in fast_iter {
                if heap != first_heap || idx >= DENSE_CAP {
                    dense_ok = false;
                    break;
                }
                if idx > max_idx {
                    max_idx = idx;
                    if (idx as usize) >= self.dense_epoch.len() {
                        self.dense_epoch
                            .resize((idx as usize + 1).next_power_of_two().min(DENSE_CAP as usize), 0);
                    }
                }
                let cell = &mut self.dense_epoch[idx as usize];
                if *cell == cur_gen {
                    found_dup = true;
                    break;
                }
                *cell = cur_gen;
            }
            if dense_ok && !found_dup {
                return DisjointCheck::AllUnique;
            }
        }

        // General path: multi-heap, `>= DENSE_CAP`, or duplicate found.
        self.seen.clear();
        if self.seen.capacity() < len {
            self.seen.reserve(len - self.seen.len());
        }
        let mut winners: Vec<usize> = Vec::new();
        let mut had_dup = false;
        for (pos, key) in dests.enumerate() {
            if let Some(&slot_pos) = self.seen.get(&key) {
                if !had_dup {
                    had_dup = true;
                    winners = (0..pos).collect();
                }
                winners[slot_pos] = pos;
            } else {
                let out_pos = if had_dup { winners.len() } else { pos };
                self.seen.insert(key, out_pos);
                if had_dup {
                    winners.push(pos);
                }
            }
        }
        if had_dup {
            DisjointCheck::Deduped(winners)
        } else {
            DisjointCheck::AllUnique
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent low-latency Fork-Join worker pool (zero per-frame spawn)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Job {
    /// `unsafe fn(ctx_ptr, compact_worker_id, active_workers)`
    run: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    /// Total participants in this round: `1 + active_mask.count_ones()`.
    active_workers: usize,
}

// SAFETY: `Job` is only published across threads while the caller's stack frame
// (`ctx`) is pinned and blocked in the join barrier until `remaining == 0`.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

const SHUTDOWN_BIT: u64 = 1u64 << 63;
const GEN_SHIFT: u32 = 16;
const MASK_BITS: u64 = 0xFFFF;

#[inline]
const fn gen_of(word: u64) -> u64 {
    (word & !SHUTDOWN_BIT) >> GEN_SHIFT
}

#[inline]
const fn mask_of(word: u64) -> u8 {
    (word & MASK_BITS) as u8
}

#[inline]
const fn pack_gen_word(generation: u64, active_mask: u8) -> u64 {
    ((generation << GEN_SHIFT) & !SHUTDOWN_BIT) | (active_mask as u64)
}

#[inline]
const fn is_shutdown(word: u64) -> bool {
    (word & SHUTDOWN_BIT) != 0
}

struct SharedState {
    /// Bit 63: `SHUTDOWN_BIT`.
    /// Bits `16..63`: monotonic generation counter.
    /// Bits `0..16`: enrolled helper worker bitmask for the published generation
    /// (bit `w` for helper `w in 1..=7`). Packing the mask into the same atomic
    /// word lets unenrolled workers skip a round immediately without touching
    /// `job` or `remaining`.
    generation: AtomicU64,
    /// Bit `w` (`1..=7`) is set by helper `w` AFTER OS/DLL thread startup completes.
    ready_mask: AtomicU8,
    remaining: AtomicUsize,
    parked: AtomicUsize,
    worker_panicked: AtomicBool,
    /// Written solely by caller when `remaining == 0`; read by seated helpers
    /// strictly after observing `gen_of(generation) > seen_gen`.
    job: UnsafeCell<Option<Job>>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    shutdown_fn: fn() -> bool,
}

// SAFETY: `job` is synchronized by the generation barrier (`generation` SeqCst
// -> helper Acquire/SeqCst -> `remaining` AcqRel -> caller Acquire).
unsafe impl Sync for SharedState {}

/// Persistent low-latency Fork-Join worker pool for `deferred_ordinary` and
/// `hs_pending` (`1..=8` workers).
pub struct SyncHeapPool {
    total_workers: usize,
    shared: Arc<SharedState>,
    dispatch_lock: Mutex<()>,
    helpers: Vec<JoinHandle<()>>,
}

impl SyncHeapPool {
    /// Creates a pool with `total_workers` (clamped to `1..=MAX_WORKERS`).
    /// Spawns zero helper threads when `total_workers <= 1`.
    pub fn new(total_workers: usize, shutdown_fn: fn() -> bool) -> Self {
        let total_workers = total_workers.clamp(1, MAX_WORKERS);
        let shared = Arc::new(SharedState {
            generation: AtomicU64::new(0),
            ready_mask: AtomicU8::new(0),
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
            let name = format!("metal-sync-heap-{worker_id}");
            match thread::Builder::new()
                .name(name)
                .spawn(move || helper_loop(worker_id, s))
            {
                Ok(handle) => helpers.push(handle),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        worker_id,
                        "[vm-parallel-sync-heap] failed to spawn helper worker; continuing with fewer workers"
                    );
                    break;
                }
            }
        }
        let actual_workers = 1 + helpers.len();
        Self {
            total_workers: actual_workers,
            shared,
            dispatch_lock: Mutex::new(()),
            helpers,
        }
    }

    #[inline]
    pub fn total_workers(&self) -> usize {
        self.total_workers
    }

    #[inline]
    pub fn helper_count(&self) -> usize {
        self.helpers.len()
    }

    #[inline]
    pub fn ready_helpers(&self) -> usize {
        self.shared.ready_mask.load(Ordering::Acquire).count_ones() as usize
    }

    /// Waits up to `timeout` for all spawned helper threads to enter their loop.
    /// Used in benchmarks and tests so timing excludes OS thread creation.
    pub fn wait_ready(&self, timeout: Duration) -> usize {
        let target = self.helpers.len();
        if target == 0 {
            return 0;
        }
        let start = Instant::now();
        while self.ready_helpers() < target && start.elapsed() < timeout {
            thread::yield_now();
        }
        self.ready_helpers()
    }

    /// Signals helpers to wake and exit cleanly.
    pub fn notify_shutdown(&self) {
        self.shared.generation.fetch_or(SHUTDOWN_BIT, Ordering::SeqCst);
        let _guard = self.shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.park_cv.notify_all();
    }

    /// Runs `work(worker_id, start_index, sub_slice)` over disjoint mutable
    /// sub-slices of `out`, using the default [`MIN_SLOTS_FOR_PARALLEL`] gate.
    /// Returns `true` if forked across helper threads, `false` if run inline.
    pub fn parallel_fill_slice<R, F>(&self, out: &mut [R], work: F) -> bool
    where
        R: Send,
        F: Fn(usize, usize, &mut [R]) + Sync,
    {
        self.parallel_fill_slice_with_min(out, MIN_SLOTS_FOR_PARALLEL, work)
    }

    /// Runs `work(worker_id, start_index, sub_slice)` over disjoint mutable
    /// sub-slices of `out` when `out.len() >= min_slots` and at least one
    /// helper is ready.
    pub fn parallel_fill_slice_with_min<R, F>(&self, out: &mut [R], min_slots: usize, work: F) -> bool
    where
        R: Send,
        F: Fn(usize, usize, &mut [R]) + Sync,
    {
        if self.helpers.is_empty()
            || out.len() < min_slots.max(2)
            || is_shutdown(self.shared.generation.load(Ordering::Acquire))
            || (self.shared.shutdown_fn)()
        {
            work(0, 0, out);
            return false;
        }

        struct Ctx<'a, R, F> {
            ptr: *mut R,
            len: usize,
            tile: usize,
            next: AtomicUsize,
            work: &'a F,
        }

        unsafe fn trampoline<R, F>(ctx_ptr: *const (), worker_id: usize, _active_workers: usize)
        where
            F: Fn(usize, usize, &mut [R]) + Sync,
        {
            // SAFETY: `ctx_ptr` points to the caller's live stack `Ctx` until
            // `remaining == 0`. Each worker starts with its unique initial tile
            // `worker_id * tile` and then claims disjoint tiles from `next`
            // (initialized to `active_workers * tile`), guaranteeing strictly
            // non-overlapping `&mut [R]` sub-slices across all workers while
            // load-balancing skewed hit/miss workloads.
            let ctx = unsafe { &*(ctx_ptr as *const Ctx<'_, R, F>) };
            let tile = ctx.tile;
            let first_start = worker_id.saturating_mul(tile);
            if first_start < ctx.len {
                let first_end = (first_start + tile).min(ctx.len);
                let sub = unsafe {
                    std::slice::from_raw_parts_mut(ctx.ptr.add(first_start), first_end - first_start)
                };
                (ctx.work)(worker_id, first_start, sub);
            }
            loop {
                let start = ctx.next.fetch_add(tile, Ordering::Relaxed);
                if start >= ctx.len {
                    break;
                }
                let end = (start + tile).min(ctx.len);
                let sub = unsafe {
                    std::slice::from_raw_parts_mut(ctx.ptr.add(start), end - start)
                };
                (ctx.work)(worker_id, start, sub);
            }
        }

        let len = out.len();
        let tile = (len / (self.total_workers.max(1) * 16)).clamp(16, 128);
        let ctx = Ctx {
            ptr: out.as_mut_ptr(),
            len,
            tile,
            next: AtomicUsize::new(0),
            work: &work,
        };
        self.dispatch_raw_with_init(
            trampoline::<R, F>,
            (&ctx as *const Ctx<'_, R, F>).cast(),
            |active_workers| {
                ctx.next.store(active_workers.saturating_mul(tile), Ordering::Relaxed);
            },
            || {
                // SAFETY: Inline fallback runs exclusively on the caller thread
                // with zero helper workers enrolled; reconstructing from `ctx.ptr`
                // preserves raw-pointer provenance under Stacked/Tree Borrows.
                let slice = unsafe { std::slice::from_raw_parts_mut(ctx.ptr, ctx.len) };
                work(0, 0, slice);
            },
        )
    }

    /// Runs `work(worker_id, chunk_range)` across `0..len` in parallel when
    /// `len >= min_slots` and at least one helper is ready.
    pub fn parallel_for_chunks<F>(&self, len: usize, min_slots: usize, work: F) -> bool
    where
        F: Fn(usize, Range<usize>) + Sync,
    {
        if len == 0 {
            return false;
        }
        if self.helpers.is_empty()
            || len < min_slots.max(2)
            || is_shutdown(self.shared.generation.load(Ordering::Acquire))
            || (self.shared.shutdown_fn)()
        {
            work(0, 0..len);
            return false;
        }

        struct Ctx<'a, F> {
            len: usize,
            work: &'a F,
        }

        unsafe fn trampoline<F>(ctx_ptr: *const (), worker_id: usize, active_workers: usize)
        where
            F: Fn(usize, Range<usize>) + Sync,
        {
            // SAFETY: `ctx_ptr` points to caller's live stack `Ctx` until join completes.
            let ctx = unsafe { &*(ctx_ptr as *const Ctx<'_, F>) };
            let range = chunk_range(ctx.len, worker_id, active_workers);
            if !range.is_empty() {
                (ctx.work)(worker_id, range);
            }
        }

        let ctx = Ctx { len, work: &work };
        self.dispatch_raw(
            trampoline::<F>,
            (&ctx as *const Ctx<'_, F>).cast(),
            || work(0, 0..len),
        )
    }

    fn dispatch_raw(
        &self,
        run: unsafe fn(*const (), usize, usize),
        ctx: *const (),
        inline_fallback: impl FnOnce(),
    ) -> bool {
        self.dispatch_raw_with_init(run, ctx, |_| {}, inline_fallback)
    }

    fn dispatch_raw_with_init(
        &self,
        run: unsafe fn(*const (), usize, usize),
        ctx: *const (),
        on_active_workers: impl FnOnce(usize),
        inline_fallback: impl FnOnce(),
    ) -> bool {
        let _dispatch_guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());

        let cur_word = self.shared.generation.load(Ordering::Acquire);
        if is_shutdown(cur_word) || (self.shared.shutdown_fn)() {
            inline_fallback();
            return false;
        }

        // Snapshot only helpers that have ALREADY entered `helper_loop` (past
        // Windows/Wine DLL attach). SeqCst pairs with helper's
        // `seen_gen = gen_of(generation.load(SeqCst))` followed by
        // `ready_mask.fetch_or(bit, SeqCst)`.
        let active_mask = self.shared.ready_mask.load(Ordering::SeqCst);
        let seated_helpers = active_mask.count_ones() as usize;
        if seated_helpers == 0 {
            inline_fallback();
            return false;
        }
        let active_workers = 1 + seated_helpers;
        on_active_workers(active_workers);

        self.shared.worker_panicked.store(false, Ordering::Relaxed);
        // SAFETY: `remaining == 0` here because `_dispatch_guard` serializes
        // callers and every prior dispatch waited for `remaining == 0`.
        // Unenrolled helpers check `mask_of(generation)` before ever reading `job`.
        unsafe {
            *self.shared.job.get() = Some(Job {
                run,
                ctx,
                active_workers,
            });
        }
        self.shared.remaining.store(seated_helpers, Ordering::Release);
        let next_word = pack_gen_word(gen_of(cur_word).wrapping_add(1), active_mask);
        if self
            .shared
            .generation
            .compare_exchange(cur_word, next_word, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            self.shared.remaining.store(0, Ordering::Relaxed);
            // SAFETY: generation was not published; no helper can observe `job`.
            unsafe {
                *self.shared.job.get() = None;
            }
            inline_fallback();
            return false;
        }

        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.park_cv.notify_all();
        }

        // Caller participates as compact worker 0.
        let caller_result = catch_unwind(AssertUnwindSafe(|| unsafe {
            run(ctx, 0, active_workers);
        }));

        // Deterministic join barrier: wait for every seated helper to finish
        // before releasing `ctx` or returning.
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
            panic!("metal-sync-heap worker panicked during fork-join");
        }
        true
    }
}

impl Drop for SyncHeapPool {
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

    let my_bit = 1u8 << worker_id;
    // Read current generation BEFORE marking ready (both SeqCst) so any
    // generation published after caller observes `my_bit` in `ready_mask` has
    // `new_gen != seen_gen` and includes `my_bit` in `mask_of(word)`.
    let mut seen_gen = gen_of(shared.generation.load(Ordering::SeqCst));
    shared.ready_mask.fetch_or(my_bit, Ordering::SeqCst);

    loop {
        // 1. Brief spin window for < 15 us fork-join wakeup on active frames.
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
                match shared.generation.compare_exchange(
                    word,
                    word | SHUTDOWN_BIT,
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

        // 3. Check the enrolled worker bitmask packed into `generation` BEFORE
        // touching `job` or `remaining`. If this helper was not enrolled in
        // this round, the caller does not wait for it in `remaining` and may
        // already have cleared or overwritten `job`.
        seen_gen = new_gen;
        let active_mask = mask_of(word);
        if (active_mask & my_bit) == 0 {
            continue;
        }
        // SAFETY: `new_gen != old seen_gen` observed with Acquire/SeqCst AND
        // `(active_mask & my_bit) != 0` guarantees this helper is counted in
        // `remaining`, so caller's write to `job` happens-before this read and
        // caller cannot mutate `job` until `_done` drops.
        let job = unsafe { *shared.job.get() };
        if let Some(job) = job {
            let _done = RemainingGuard(&shared);
            let compact_id = 1 + (active_mask & (my_bit - 1)).count_ones() as usize;
            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                (job.run)(job.ctx, compact_id, job.active_workers);
            }));
            // Flush any TLS `flat_v5::count_fast` bumps accumulated on this
            // helper before decrementing `remaining` so submit sees them.
            if super::metal_ordinary_flat_v5::active() {
                super::metal_ordinary_flat_v5::flush_tls();
            }
            if res.is_err() {
                shared.worker_panicked.store(true, Ordering::Release);
            }
        }
    }

    shared.ready_mask.fetch_and(!my_bit, Ordering::Release);
}

#[cfg(windows)]
fn process_shutdown_requested() -> bool {
    super::metal_shutdown::requested()
}

#[cfg(not(windows))]
fn process_shutdown_requested() -> bool {
    false
}

static GLOBAL_POOL: OnceLock<SyncHeapPool> = OnceLock::new();

/// Returns the process-wide Sync-Heap Fork-Join pool.
/// MUST only be called when [`enabled`] is true so `Off` spawns zero threads.
pub fn global_pool() -> &'static SyncHeapPool {
    GLOBAL_POOL.get_or_init(|| SyncHeapPool::new(mode().workers(), process_shutdown_requested))
}

/// Wakes any parked helper threads so they exit promptly on shutdown.
pub fn notify_shutdown() {
    if let Some(pool) = GLOBAL_POOL.get() {
        pool.notify_shutdown();
    }
}

// ---------------------------------------------------------------------------
// Telemetry (`[vm-parallel-sync-heap]`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    pub batches_forked: u64,
    pub batches_inline: u64,
    pub slots_parallel: u64,
    pub slots_fallback: u64,
    pub hs_batches_forked: u64,
    pub hs_batches_inline: u64,
    pub hs_slots_parallel: u64,
    pub hs_slots_fallback: u64,
    pub shadow_raced: u64,
    pub mismatches: u64,
}

struct Counters {
    batches_forked: AtomicU64,
    batches_inline: AtomicU64,
    slots_parallel: AtomicU64,
    slots_fallback: AtomicU64,
    hs_batches_forked: AtomicU64,
    hs_batches_inline: AtomicU64,
    hs_slots_parallel: AtomicU64,
    hs_slots_fallback: AtomicU64,
    shadow_raced: AtomicU64,
    mismatches: AtomicU64,
    logged_at: AtomicU64,
}

static COUNTERS: Counters = Counters {
    batches_forked: AtomicU64::new(0),
    batches_inline: AtomicU64::new(0),
    slots_parallel: AtomicU64::new(0),
    slots_fallback: AtomicU64::new(0),
    hs_batches_forked: AtomicU64::new(0),
    hs_batches_inline: AtomicU64::new(0),
    hs_slots_parallel: AtomicU64::new(0),
    hs_slots_fallback: AtomicU64::new(0),
    shadow_raced: AtomicU64::new(0),
    mismatches: AtomicU64::new(0),
    logged_at: AtomicU64::new(0),
};

pub fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        batches_forked: COUNTERS.batches_forked.load(Ordering::Relaxed),
        batches_inline: COUNTERS.batches_inline.load(Ordering::Relaxed),
        slots_parallel: COUNTERS.slots_parallel.load(Ordering::Relaxed),
        slots_fallback: COUNTERS.slots_fallback.load(Ordering::Relaxed),
        hs_batches_forked: COUNTERS.hs_batches_forked.load(Ordering::Relaxed),
        hs_batches_inline: COUNTERS.hs_batches_inline.load(Ordering::Relaxed),
        hs_slots_parallel: COUNTERS.hs_slots_parallel.load(Ordering::Relaxed),
        hs_slots_fallback: COUNTERS.hs_slots_fallback.load(Ordering::Relaxed),
        shadow_raced: COUNTERS.shadow_raced.load(Ordering::Relaxed),
        mismatches: COUNTERS.mismatches.load(Ordering::Relaxed),
    }
}

pub fn note_ordinary_batch(forked: bool, parallel: u64, fallback: u64) {
    if forked {
        COUNTERS.batches_forked.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.batches_inline.fetch_add(1, Ordering::Relaxed);
    }
    if parallel != 0 {
        COUNTERS.slots_parallel.fetch_add(parallel, Ordering::Relaxed);
    }
    if fallback != 0 {
        COUNTERS.slots_fallback.fetch_add(fallback, Ordering::Relaxed);
    }
    maybe_log();
}

pub fn note_hs_batch(forked: bool, parallel: u64, fallback: u64) {
    if forked {
        COUNTERS.hs_batches_forked.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.hs_batches_inline.fetch_add(1, Ordering::Relaxed);
    }
    if parallel != 0 {
        COUNTERS.hs_slots_parallel.fetch_add(parallel, Ordering::Relaxed);
    }
    if fallback != 0 {
        COUNTERS.hs_slots_fallback.fetch_add(fallback, Ordering::Relaxed);
    }
    maybe_log();
}

pub fn note_shadow_raced() {
    #[cfg(test)]
    THREAD_RACED.with(|c| c.set(c.get() + 1));
    COUNTERS.shadow_raced.fetch_add(1, Ordering::Relaxed);
}

pub fn note_mismatch(site: &'static str, heap_ptr: usize, index: u32, detail: &str) {
    #[cfg(test)]
    THREAD_MISMATCHES.with(|c| c.set(c.get() + 1));
    let n = COUNTERS.mismatches.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= WARN_FIRST {
        tracing::warn!(
            site,
            heap = format_args!("{heap_ptr:#x}"),
            index,
            detail,
            mismatches = n,
            "[vm-parallel-sync-heap] shadow mismatch"
        );
    }
}

fn maybe_log() {
    let total = COUNTERS.batches_forked.load(Ordering::Relaxed)
        + COUNTERS.batches_inline.load(Ordering::Relaxed)
        + COUNTERS.hs_batches_forked.load(Ordering::Relaxed)
        + COUNTERS.hs_batches_inline.load(Ordering::Relaxed);
    let logged = COUNTERS.logged_at.load(Ordering::Relaxed);
    if total >= logged + LOG_EVERY
        && COUNTERS
            .logged_at
            .compare_exchange(logged, total, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let s = telemetry_snapshot();
        tracing::info!(
            "[vm-parallel-sync-heap] mode={} workers={} batches_forked={} batches_inline={} slots_parallel={} slots_fallback={} hs_batches_forked={} hs_batches_inline={} hs_slots_parallel={} hs_slots_fallback={} raced={} mismatches={}",
            mode().as_str(),
            workers(),
            s.batches_forked,
            s.batches_inline,
            s.slots_parallel,
            s.slots_fallback,
            s.hs_batches_forked,
            s.hs_batches_inline,
            s.hs_slots_parallel,
            s.hs_slots_fallback,
            s.shadow_raced,
            s.mismatches,
        );
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static THREAD_MISMATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static THREAD_RACED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// ---------------------------------------------------------------------------
// Eligibility gate for parallel `hs_pending`
// ---------------------------------------------------------------------------

/// Pure eligibility predicate for parallel `hs_pending` in `boundary_slots`.
///
/// Explicitly ALLOWS the live GTA VI Series S / Series X production stack:
/// - `VICTORY_METAL_PENDING_OFFLOCK_V2=1` (`early` is `Some(...)`),
/// - `VICTORY_METAL_HS_PENDING_V2=1` (`pending_v2_on == true`, even when
///   `pending_fast_on == false`),
/// - `VICTORY_METAL_HS_PENDING_FAST=0` (`hpf::Mode::Off`), and
/// - `VICTORY_METAL_CBV_WRITE_THROUGH=1` (`cbv_write_through == true`, where
///   only CBV/table slots `cbv_wt_pending` can touch fall back to serial).
///
/// Excludes only diagnostic shadow sub-levers and incompatible hooks so
/// shadow oracles and submit tracing stay untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsPendingGate {
    pub par_enabled: bool,
    pub pending_fast_on: bool,
    pub pending_v2_on: bool,
    pub stamps_shadow: bool,
    pub po2_shadow: bool,
    pub hsu_active: bool,
    pub cbv_write_through: bool,
    pub pending_v2_shadow: bool,
    pub pending_exact_on: bool,
    pub direct_pin_on: bool,
    pub trace_on: bool,
    /// Diagnostic shadow sub-levers (`metal_ordinary_flat_v5::shadow()` or
    /// `metal_pure_write_fast::mode() == Shadow`).
    pub diag_shadow: bool,
}

impl HsPendingGate {
    #[inline]
    pub const fn eligible(self) -> bool {
        self.par_enabled
            && (self.pending_fast_on || self.pending_v2_on)
            && !self.stamps_shadow
            && !self.po2_shadow
            && !self.hsu_active
            && !self.pending_v2_shadow
            && !self.pending_exact_on
            && !self.direct_pin_on
            && !self.trace_on
            && !self.diag_shadow
    }
}

/// Whether `cbv_wt_pending` (`VICTORY_METAL_CBV_WRITE_THROUGH=1`, optionally
/// paired with `VICTORY_METAL_HS_PENDING_FAST=1|shadow`) can observe or handle
/// a non-held pending slot with `(is_constant, is_table)` record flags.
///
/// Matches `metal_hs_pending_fast::route`:
/// - When `cbv_write_through == false`, `cbv_wt_pending` never runs.
/// - When `cbv_write_through == true` and `hpf_active == false`
///   (`VICTORY_METAL_HS_PENDING_FAST=0`, the live GTA VI config), ONLY inline
///   `CONSTANT` CBV records reach `cbv_wt_pending`; all `TABLE` and `PLACED`
///   slots return `Route::General` immediately with zero side effects and run
///   in parallel.
/// - When `cbv_write_through == true` and `hpf_active == true`, both
///   `CONSTANT` and `TABLE` records route to serial so `cbv_wt` / `hpf`
///   counters and shadow comparisons stay bit-identical.
#[inline]
pub const fn cbv_wt_needs_serial(
    cbv_write_through: bool,
    hpf_active: bool,
    is_constant: bool,
    is_table: bool,
) -> bool {
    cbv_write_through && (is_constant || (hpf_active && is_table))
}

// ---------------------------------------------------------------------------
// Shadow-mode bit-exact verification records
// ---------------------------------------------------------------------------

/// Per-slot `SlotMemory` snapshot captured in `Mode::Shadow` BEFORE parallel
/// evaluation so post-serial shadow verification can distinguish true concurrent
/// title-CPU remaps of this exact VA range from genuine bugs. Never populated in
/// `Mode::On` (zero hot-path cost).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShadowRangeSnap {
    pub(super) va: u64,
    pub(super) bytes: u64,
    pub(super) mem: crate::descriptor::SlotMemory,
    pub(super) is_pool: bool,
}

impl ShadowRangeSnap {
    /// Captures the active pool or guest VA range for `index` before parallel
    /// shadow evaluation.
    ///
    /// Note: `pool_ranges.get(index)` returns `(lo, hi)` bounds whereas
    /// `guest_slots.range(index)` returns `(va, bytes)` directly.
    #[inline]
    pub(super) fn snapshot_ranges(
        pool_ranges: &super::metal_pure_slots::PoolRanges,
        guest_slots: &super::metal_retire::GuestSlots,
        index: u32,
    ) -> Option<Self> {
        if let Some((lo, hi)) = pool_ranges.get(index) {
            let bytes = hi.saturating_sub(lo);
            return (bytes != 0).then(|| Self {
                va: lo,
                bytes,
                mem: crate::descriptor::SlotMemory::for_pool_range(lo, bytes),
                is_pool: true,
            });
        }
        if let Some((va, bytes)) = guest_slots.range(index) {
            return (bytes != 0).then(|| Self {
                va,
                bytes,
                mem: crate::descriptor::SlotMemory::for_range(va, bytes),
                is_pool: false,
            });
        }
        None
    }

    #[inline]
    pub(super) fn has_moved(self) -> bool {
        if self.is_pool {
            crate::descriptor::SlotMemory::for_pool_range(self.va, self.bytes) != self.mem
        } else {
            crate::descriptor::SlotMemory::for_range(self.va, self.bytes) != self.mem
        }
    }
}

/// Outcome of checking whether a pool resolution raced with a title-memory remap.
///
/// `pure_slots::pool_gpu` and `PurePageRun::slow_fallback` fall back to the
/// general path on either a global `TITLE_MEMORY_GEN` bump OR a per-range
/// `SlotMemory` change, but `Mode::Shadow`'s `serial_hit_moved` MUST ONLY be
/// recorded on [`PoolMoveCheck::RangeMoved`] (never on bare
/// [`PoolMoveCheck::GenOnlyMoved`] from an unrelated VA remap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMoveCheck {
    Stable,
    /// Only global `title_memory_generation()` changed; this slot's own
    /// `SlotMemory` / page provenance did NOT move.
    GenOnlyMoved,
    /// This slot's own `SlotMemory` / page provenance moved.
    RangeMoved,
}

impl PoolMoveCheck {
    #[inline]
    pub const fn classify(gen_moved: bool, range_moved: bool) -> Self {
        if range_moved {
            Self::RangeMoved
        } else if gen_moved {
            Self::GenOnlyMoved
        } else {
            Self::Stable
        }
    }

    #[inline]
    pub(crate) fn check_pool_range(
        va: u64,
        bytes: u64,
        gen_before: u64,
        mem_before: crate::descriptor::SlotMemory,
    ) -> Self {
        Self::classify(
            super::title_memory::title_memory_generation() != gen_before,
            crate::descriptor::SlotMemory::for_pool_range(va, bytes) != mem_before,
        )
    }

    #[inline]
    pub(crate) fn check_pool_range_lean(
        va: u64,
        bytes: u64,
        gen_before: u64,
        mem_before: crate::descriptor::SlotMemory,
    ) -> Self {
        Self::classify(
            super::title_memory::title_memory_generation() != gen_before,
            crate::descriptor::SlotMemory::for_pool_range_lean(va, bytes) != mem_before,
        )
    }

    #[inline]
    pub const fn is_moved(self) -> bool {
        !matches!(self, Self::Stable)
    }

    #[inline]
    pub const fn is_range_moved(self) -> bool {
        matches!(self, Self::RangeMoved)
    }
}

/// Tracks exact `(heap_ptr, slot_index)` pairs where serial `pure_pass`
/// observed [`PoolMoveCheck::RangeMoved`] on the *winning* (last) request for
/// that destination in the batch.
///
/// - On a bare global `TITLE_MEMORY_GEN` bump (`PoolMoveCheck::GenOnlyMoved`),
///   the slot is NOT inserted (and any earlier entry for that slot is cleared).
/// - On duplicate `(heap_ptr, slot_index)` requests in the same batch, every
///   subsequent request clears the previous entry first (`clear_slot`), so a
///   losing earlier duplicate's `RangeMoved` never excuses a winning later
///   request's mismatch.
#[derive(Default, Debug)]
pub struct ShadowMovedSlots {
    slots: crate::fx::Set<(usize, u32)>,
}

impl ShadowMovedSlots {
    #[inline]
    pub fn clear_slot(&mut self, heap_ptr: usize, index: u32) {
        if !self.slots.is_empty() {
            self.slots.remove(&(heap_ptr, index));
        }
    }

    #[inline]
    pub fn record_outcome(&mut self, heap_ptr: usize, index: u32, check: PoolMoveCheck) {
        if check.is_range_moved() {
            self.slots.insert((heap_ptr, index));
        } else {
            self.clear_slot(heap_ptr, index);
        }
    }

    #[inline]
    pub fn contains(&self, heap_ptr: usize, index: u32) -> bool {
        self.slots.contains(&(heap_ptr, index))
    }
}

/// Concurrency observations captured between parallel shadow prediction (`t1`)
/// and post-serial verification (`t3`) while `HeapsGuard` is held.
///
/// Even under exclusive `HeapsGuard`, title CPU threads concurrently mutate
/// `title_memory::REGISTRY` (`MapVirtualAddress` / `VirtualAlloc` / `VirtualFree`)
/// and retire descriptor table records (`LIVE_GENERATIONS`). These flags let
/// `Mode::Shadow` classify true concurrent races into `shadow_raced` without
/// masking genuine bugs on un-raced slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowRaceContext {
    /// This specific slot's mapped `[va, va + bytes)` `SlotMemory` moved between
    /// `t1` (before parallel evaluation) and `t3` (after serial commit).
    pub slot_range_moved: bool,
    /// The serial pass (`pure_pass` or `pending_v2_slot`) observed
    /// [`PoolMoveCheck::RangeMoved`] on THIS exact slot's own `SlotMemory` /
    /// page provenance (never set from bare global `title_memory_generation()`
    /// alone so an unrelated VA bump cannot mask a genuine worker mismatch on
    /// untouched slots).
    pub serial_hit_moved: bool,
    /// This slot's descriptor table record became non-live between `t1` and `t3`.
    pub key_died: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowCheckResult {
    Exact,
    Raced,
    Mismatch,
}

/// Predicted post-write state for one ordinary destination in `Mode::Shadow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrdinaryShadowPrediction {
    pub heap_ptr: usize,
    pub index: u32,
    pub entry_words: [u64; 3],
    pub slot_meta: u8,
    pub expects_published: bool,
    pub key: [u32; 2],
    pub is_fallback: bool,
}

/// Compares a predicted parallel ordinary outcome against the actual state left
/// by the serial path in `Mode::Shadow`, accounting for concurrent title-CPU
/// remaps / record retirements between `t1` and `t3`.
#[inline]
pub fn check_ordinary_shadow_with_race(
    pred: &OrdinaryShadowPrediction,
    actual_entry: [u64; 3],
    actual_meta: Option<u8>,
    actual_published: bool,
    race: ShadowRaceContext,
) -> ShadowCheckResult {
    use super::metal_ordinary_flat_v5::{SlotTag, pack_meta};

    if pred.is_fallback {
        return ShadowCheckResult::Exact;
    }
    if pred.entry_words != actual_entry {
        if race.slot_range_moved || race.key_died {
            note_shadow_raced();
            return ShadowCheckResult::Raced;
        }
        note_mismatch(
            "deferred_ordinary_entry",
            pred.heap_ptr,
            pred.index,
            &format!("pred={:#x?} actual={:#x?}", pred.entry_words, actual_entry),
        );
        return ShadowCheckResult::Mismatch;
    }
    if let Some(meta) = actual_meta
        && meta != pred.slot_meta
    {
        // When serial `pure_pass` actually hit `Fallback::Moved` on THIS slot
        // and fell through to `refresh_slots_locked` -> `finish_write_record`,
        // serial writes the exact same plain buffer entry with
        // `SlotTag::DirectPlain (0x02)` instead of `SlotTag::Pool (0x01)`.
        let pure_fallback_moved = race.serial_hit_moved
            && pred.slot_meta == pack_meta(SlotTag::Pool, 0)
            && meta == pack_meta(SlotTag::DirectPlain, 0);
        if race.slot_range_moved || race.key_died || pure_fallback_moved {
            note_shadow_raced();
            return ShadowCheckResult::Raced;
        }
        note_mismatch(
            "deferred_ordinary_meta",
            pred.heap_ptr,
            pred.index,
            &format!("pred_meta={:#04x} actual_meta={:#04x}", pred.slot_meta, meta),
        );
        return ShadowCheckResult::Mismatch;
    }
    if pred.expects_published && !actual_published {
        if race.slot_range_moved || race.key_died {
            note_shadow_raced();
            return ShadowCheckResult::Raced;
        }
        note_mismatch(
            "deferred_ordinary_publish",
            pred.heap_ptr,
            pred.index,
            "parallel predicted published stamp, serial did not publish",
        );
        return ShadowCheckResult::Mismatch;
    }
    ShadowCheckResult::Exact
}

/// Compares a predicted parallel ordinary outcome against the actual state left
/// by the serial path in `Mode::Shadow`. Returns `true` iff bit-exact.
#[inline]
pub fn check_ordinary_shadow(
    pred: &OrdinaryShadowPrediction,
    actual_entry: [u64; 3],
    actual_meta: Option<u8>,
    actual_published: bool,
) -> bool {
    check_ordinary_shadow_with_race(
        pred,
        actual_entry,
        actual_meta,
        actual_published,
        ShadowRaceContext::default(),
    ) == ShadowCheckResult::Exact
}

/// Predicted post-write state for one `hs_pending` slot in `Mode::Shadow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingShadowPrediction {
    pub heap_ptr: usize,
    pub index: u32,
    pub held: bool,
    pub fast_safe: bool,
    pub pool_taken: bool,
    pub entry_words: [u64; 3],
    pub key: [u32; 2],
}

/// Compares a predicted parallel `hs_pending` outcome against the actual state
/// left by the serial path in `Mode::Shadow`, accounting for concurrent
/// title-CPU remaps / record retirements between `t1` and `t3`.
#[inline]
pub fn check_pending_shadow_with_race(
    pred: &PendingShadowPrediction,
    actual_entry: [u64; 3],
    actual_fast_safe: bool,
    actual_pool_taken: bool,
    race: ShadowRaceContext,
) -> ShadowCheckResult {
    if !pred.held && !pred.fast_safe && !pred.pool_taken {
        return ShadowCheckResult::Exact;
    }
    if pred.entry_words != actual_entry {
        if race.slot_range_moved || race.key_died {
            note_shadow_raced();
            return ShadowCheckResult::Raced;
        }
        note_mismatch(
            "hs_pending_entry",
            pred.heap_ptr,
            pred.index,
            &format!("pred={:#x?} actual={:#x?}", pred.entry_words, actual_entry),
        );
        return ShadowCheckResult::Mismatch;
    }
    if pred.fast_safe && !actual_fast_safe {
        if race.slot_range_moved || race.key_died {
            note_shadow_raced();
            return ShadowCheckResult::Raced;
        }
        note_mismatch(
            "hs_pending_fast_safe",
            pred.heap_ptr,
            pred.index,
            "parallel predicted fast_safe, serial fell back",
        );
        return ShadowCheckResult::Mismatch;
    }
    if pred.pool_taken && !actual_pool_taken {
        if race.slot_range_moved || race.key_died || race.serial_hit_moved {
            note_shadow_raced();
            return ShadowCheckResult::Raced;
        }
        note_mismatch(
            "hs_pending_pool_taken",
            pred.heap_ptr,
            pred.index,
            "parallel predicted hs_pending_v2 pool_taken, serial did not take",
        );
        return ShadowCheckResult::Mismatch;
    }
    ShadowCheckResult::Exact
}

/// Compares a predicted parallel `hs_pending` outcome against the actual state
/// left by the serial path in `Mode::Shadow`. Returns `true` iff bit-exact.
#[inline]
pub fn check_pending_shadow(
    pred: &PendingShadowPrediction,
    actual_entry: [u64; 3],
    actual_fast_safe: bool,
) -> bool {
    check_pending_shadow_with_race(
        pred,
        actual_entry,
        actual_fast_safe,
        false,
        ShadowRaceContext::default(),
    ) == ShadowCheckResult::Exact
}

// ---------------------------------------------------------------------------
// Standalone GTA VI heavy-frame benchmark + 100% bit-exact verification harness
// (compiles and runs identically on Linux host AND Windows MSVC .exe!)
// ---------------------------------------------------------------------------

pub mod bench {
    use super::*;
    use crate::backend::metal_alias_slots::AliasSlots;
    use crate::backend::metal_deferred_ordinary_v3::StampPage;
    use crate::backend::metal_fast_slots::{FastWindows, Fill, Validity};
    use crate::backend::metal_lockfree_facts::{
        FactsSink, SlotFact, SlotFactsTable,
    };
    use crate::backend::metal_ordinary_fast_v4::{EntryWords, TypedMirror};
    use crate::backend::metal_ordinary_flat_v5::{
        SIDE_ALIAS, SIDE_TEX_KEY, SlotMetaTable, SlotTag, pack_meta,
    };
    use crate::backend::metal_pending_fast::{BatchCounts as PendingFastCounts, FastKind};
    use crate::backend::metal_pending_offlock_v2::{PerTextureGen, TexGenStamp};
    use crate::backend::metal_pure_slots::{PoolRanges, SlotBits};
    use crate::backend::metal_pure_write_fast::write_live_entry;
    use crate::backend::metal_retire::GuestSlots;
    use crate::backend::metal_tex_evict::SlotKeys;
    use crate::backend::metal_va_radix::RadixWindows;
    use crate::backend::metal_view_same::{
        GuardEnv, HeapViewSame, SlotViewEntry, ViewGuard,
    };
    use crate::descriptor::{SlotMemory, SlotScope, View};

    /// Heavy GTA VI frame defaults matching Wave 12.10b Series S / 10a3 SX-RT.
    pub const DEFAULT_DEFERRED_SLOTS: usize = 32_000;
    pub const DEFAULT_PENDING_SLOTS: usize = 7_500;
    pub const HEAP_SLOTS: u32 = 262_144;
    const STAMP_PAGE_SIZE: usize = 1024;
    const BACKEND_ID: usize = 0x1234_5678;

    #[derive(Clone, Copy, Debug)]
    pub struct BenchConfig {
        pub deferred_slots: usize,
        pub pending_slots: usize,
        pub heap_slots: u32,
        pub warmup_frames: usize,
        pub measured_frames: usize,
        pub seed: u64,
    }

    impl Default for BenchConfig {
        fn default() -> Self {
            Self {
                deferred_slots: DEFAULT_DEFERRED_SLOTS,
                pending_slots: DEFAULT_PENDING_SLOTS,
                heap_slots: HEAP_SLOTS,
                warmup_frames: 4,
                measured_frames: 20,
                seed: 0x51a7_310c_9e37_79b9,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DeferredClass {
        Hit,
        PoolSameKind,
        PoolCrossKind,
        DirectPlain,
        DirectTyped,
        SlowFallback,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct DeferredRequest {
        pub(crate) slot_index: u32,
        pub(crate) key: [u32; 2],
        pub(crate) class: DeferredClass,
        pub(crate) title_va: u64,
        pub(crate) bytes: u64,
        pub(crate) format: u32,
        pub(crate) table: (u64, u32),
        pub(crate) fallback_entry: DescriptorEntry,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PendingClass {
        FastSafeGuest,
        FastSafeTexture,
        FastSafePool,
        Held,
        FallbackScoped,
        FallbackInvalidated,
        FallbackReencode,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct PendingRequest {
        pub(crate) slot_index: u32,
        pub(crate) key: [u32; 2],
        pub(crate) class: PendingClass,
        pub(crate) title_va: u64,
        pub(crate) bytes: u64,
        pub(crate) table: (u64, u32),
        pub(crate) new_entry: DescriptorEntry,
        pub(crate) sampled_address: Option<u64>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BenchBuf {
        gpu_address: u64,
        len: u64,
    }

    struct BenchValidity {
        memory: SlotMemory,
    }

    impl Validity<BenchBuf> for BenchValidity {
        type Version = u64;
        #[inline]
        fn mapping(&self, _at: u64, _len: u64) -> Option<u64> {
            Some(1)
        }
        #[inline]
        fn memory(&self, _at: u64, _len: u64) -> SlotMemory {
            self.memory
        }
        #[inline]
        fn live(&self, _buffer: &BenchBuf) -> bool {
            true
        }
    }

    struct BenchGuardEnv<'a> {
        memory: SlotMemory,
        tex_gen: &'a PerTextureGen,
    }

    impl GuardEnv for BenchGuardEnv<'_> {
        type MappingVersion = u64;
        #[inline]
        fn buffer_bytes(&self, resource: usize) -> Option<(usize, u64)> {
            Some((resource, 65_536))
        }
        #[inline]
        fn mapping_version(&self, _at: u64, _len: u64) -> Option<u64> {
            Some(1)
        }
        #[inline]
        fn range_memory(&self, _at: u64, _len: u64) -> SlotMemory {
            self.memory
        }
        #[inline]
        fn texture_epoch(&self, _bucket: usize) -> u64 {
            1
        }
        #[inline]
        fn aliases_clean(&self) -> bool {
            true
        }
        #[inline]
        fn texture_gen_holds(&self, key: usize, stamp: TexGenStamp) -> bool {
            self.tex_gen.holds(key, stamp)
        }
        #[inline]
        fn pending_offlock_v2_on(&self) -> bool {
            true
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct PoolSpan {
        va_start: u64,
        va_end: u64,
        gpu_base: u64,
    }

    /// Deterministic xorshift64* PRNG for workload generation and stress tests.
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
        }

        #[inline]
        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        #[inline]
        pub fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }
    }

    /// Pre-built realistic workload + immutable read-only caches (pool spans,
    /// `FastWindows`, `RadixWindows`, `TypedMirror`, `PerTextureGen`).
    pub(crate) struct Workload {
        pub(crate) heap_slots: u32,
        pub(crate) deferred: Vec<DeferredRequest>,
        pub(crate) pending: Vec<PendingRequest>,
        pool_spans: Vec<PoolSpan>,
        windows: FastWindows<BenchBuf>,
        radix: RadixWindows<BenchBuf, u64>,
        typed_mirror: TypedMirror,
        tex_gen: PerTextureGen,
        base_memory: SlotMemory,
        epoch: u64,
        typed_evict_gen: u64,
        /// Initial per-slot state snapshot so each timed frame resets identically.
        init_entries: Vec<DescriptorEntry>,
        init_meta: Vec<u8>,
        init_probed: Vec<u32>,
    }

    impl Workload {
        pub fn generate(cfg: BenchConfig) -> Self {
            let mut rng = Rng::new(cfg.seed);
            let heap_slots = cfg
                .heap_slots
                .max((cfg.deferred_slots + cfg.pending_slots + 256) as u32);
            let base_memory = SlotMemory::now();
            let epoch = 42u64;
            let typed_evict_gen = 7u64;

            // 1. Build 128 sorted pool spans (2 MiB each) starting at 0x1_0000_0000.
            let mut pool_spans = Vec::with_capacity(128);
            for i in 0..128u64 {
                let va_start = 0x1_0000_0000 + i * (2 << 20);
                pool_spans.push(PoolSpan {
                    va_start,
                    va_end: va_start + (2 << 20),
                    gpu_base: 0x20_0000_0000 + i * (2 << 20),
                });
            }

            // 2. Build 64 Direct 2 MiB windows in FastWindows + RadixWindows at 0x2_0000_0000.
            let mut windows = FastWindows::<BenchBuf>::default();
            let mut radix = RadixWindows::<BenchBuf, u64>::new();
            for i in 0..64u64 {
                let va = 0x2_0000_0000 + i * (2 << 20);
                let len = 2u64 << 20;
                let buf = BenchBuf {
                    gpu_address: 0x30_0000_0000 + i * len,
                    len,
                };
                let fill = Fill::new(va, len, buf, 0, len, (va, va + len), base_memory, false)
                    .expect("direct window fill")
                    .with_direct(true);
                let restarted = windows.fill(fill.clone());
                radix.follow(fill, Some(1), restarted);
            }

            // 3. Build TypedMirror with 4,096 typed views (100% hit for DirectTyped).
            let mut typed_mirror = TypedMirror::with_cap(8192);
            for i in 0..4096u64 {
                let win = i % 64;
                let off = ((i / 64) * 256) & ((2 << 20) - 256);
                let gpu = 0x30_0000_0000 + win * (2 << 20) + off;
                let bytes = 256u64;
                let fmt = 28u32;
                let entry: EntryWords = [gpu, 0x9000_0000 + i, bytes];
                typed_mirror.insert(BACKEND_ID, typed_evict_gen, typed_evict_gen, (gpu, bytes, fmt), entry);
            }

            let tex_gen = PerTextureGen::new();

            // 4. Pick disjoint slot indices across [0..heap_slots) in shuffled order
            //    to stress L2/L3 cache misses realistically (like real GTA VI heaps).
            let total_needed = cfg.deferred_slots + cfg.pending_slots;
            let mut all_indices: Vec<u32> = (0..heap_slots).collect();
            for i in 0..total_needed.min(all_indices.len()) {
                let j = i + rng.next_usize(all_indices.len() - i);
                all_indices.swap(i, j);
            }
            let deferred_indices = &all_indices[..cfg.deferred_slots.min(all_indices.len())];
            let pending_start = deferred_indices.len();
            let pending_end = (pending_start + cfg.pending_slots).min(all_indices.len());
            let pending_indices = &all_indices[pending_start..pending_end];

            let mut init_entries = vec![DescriptorEntry::NULL; heap_slots as usize];
            let mut init_meta = vec![0u8; heap_slots as usize];
            let mut init_probed = Vec::with_capacity(total_needed / 4);

            // 5. Generate 32,000 deferred ordinary destinations:
            //    - 10,000 hits (~31.25%)
            //    - 22,000 misses:
            //      * ~1,600 slow fallbacks (5.0% of total)
            //      * remaining misses split across PoolSameKind (45%), PoolCrossKind (20%),
            //        DirectPlain (20%), DirectTyped (15%).
            let hits_target = (cfg.deferred_slots * 10) / 32;
            let fallback_target = (cfg.deferred_slots * 5) / 100;
            let mut deferred = Vec::with_capacity(deferred_indices.len());
            for (pos, &slot_index) in deferred_indices.iter().enumerate() {
                let class = if pos < hits_target {
                    DeferredClass::Hit
                } else if pos < hits_target + fallback_target {
                    DeferredClass::SlowFallback
                } else {
                    match (pos - hits_target - fallback_target) % 20 {
                        0..=8 => DeferredClass::PoolSameKind,
                        9..=12 => DeferredClass::PoolCrossKind,
                        13..=16 => DeferredClass::DirectPlain,
                        _ => DeferredClass::DirectTyped,
                    }
                };
                let span_idx = rng.next_usize(128);
                let win_idx = rng.next_usize(64);
                let offset = ((rng.next_u64() & 0x1ff) * 256) % ((2 << 20) - 512);
                let key = [slot_index.wrapping_mul(3).wrapping_add(11), (1u32 << 28) | ((pos as u32) & 0x0fff_ffff) | 1];
                let (title_va, bytes, format, fallback_entry) = match class {
                    DeferredClass::Hit | DeferredClass::PoolSameKind | DeferredClass::PoolCrossKind => {
                        let sp = pool_spans[span_idx];
                        let va = sp.va_start + offset;
                        let gpu = sp.gpu_base + offset;
                        (va, 256, 0, DescriptorEntry::buffer(gpu, 256))
                    }
                    DeferredClass::DirectPlain => {
                        let va = 0x2_0000_0000 + (win_idx as u64) * (2 << 20) + offset;
                        let gpu = 0x30_0000_0000 + (win_idx as u64) * (2 << 20) + offset;
                        (va, 512, 0, DescriptorEntry::buffer(gpu, 512))
                    }
                    DeferredClass::DirectTyped => {
                        let ti = (pos as u64) % 4096;
                        let win = ti % 64;
                        let off = ((ti / 64) * 256) & ((2 << 20) - 256);
                        let va = 0x2_0000_0000 + win * (2 << 20) + off;
                        let gpu = 0x30_0000_0000 + win * (2 << 20) + off;
                        (va, 256, 28, DescriptorEntry { gpu_va: gpu, texture_view_id: 0x9000_0000 + ti, metadata: 256 })
                    }
                    DeferredClass::SlowFallback => {
                        // Uncached texture / slow mutable slot outside fast caches.
                        let va = 0x9_0000_0000 + (pos as u64) * 4096;
                        let tex_id = 0x7000_0000 + pos as u64;
                        (va, 0, 0, DescriptorEntry { gpu_va: 0, texture_view_id: tex_id, metadata: 0 })
                    }
                };
                match class {
                    DeferredClass::Hit => {
                        init_entries[slot_index as usize] = fallback_entry;
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Pool, 0);
                    }
                    DeferredClass::PoolSameKind => {
                        // Previously held a different pool entry so it writes/updates.
                        init_entries[slot_index as usize] = DescriptorEntry::buffer(fallback_entry.gpu_va ^ 0x100, 256);
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Pool, 0);
                    }
                    DeferredClass::PoolCrossKind => {
                        init_entries[slot_index as usize] = DescriptorEntry::buffer(0x30_0000_0100, 128);
                        init_meta[slot_index as usize] = pack_meta(SlotTag::DirectPlain, 0);
                    }
                    DeferredClass::DirectPlain | DeferredClass::DirectTyped => {
                        init_entries[slot_index as usize] = DescriptorEntry::buffer(0x30_0000_0200, 128);
                        init_meta[slot_index as usize] = pack_meta(SlotTag::DirectPlain, 0);
                    }
                    DeferredClass::SlowFallback => {
                        init_entries[slot_index as usize] = DescriptorEntry { gpu_va: 0, texture_view_id: 0x5555, metadata: 0 };
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Texture, SIDE_TEX_KEY);
                    }
                }
                if pos % 4 == 0 {
                    init_probed.push(slot_index);
                }
                deferred.push(DeferredRequest {
                    slot_index,
                    key,
                    class,
                    title_va,
                    bytes,
                    format,
                    table: (title_va, bytes as u32),
                    fallback_entry,
                });
            }

            // 6. Generate 7,500 hs_pending slots:
            //    - 85% fast_safe (split across GuestBuffer, Texture, PoolBuffer)
            //    - 15% fast_fallback + held/scoped/invalidated/reencode
            let fast_safe_target = (pending_indices.len() * 85) / 100;
            let mut pending = Vec::with_capacity(pending_indices.len());
            for (pos, &slot_index) in pending_indices.iter().enumerate() {
                let class = if pos < fast_safe_target {
                    match pos % 10 {
                        0..=5 => PendingClass::FastSafeGuest,
                        6..=8 => PendingClass::FastSafeTexture,
                        _ => PendingClass::FastSafePool,
                    }
                } else {
                    match (pos - fast_safe_target) % 4 {
                        0 => PendingClass::Held,
                        1 => PendingClass::FallbackScoped,
                        2 => PendingClass::FallbackInvalidated,
                        _ => PendingClass::FallbackReencode,
                    }
                };
                let va = 0x2_0000_0000 + ((pos as u64) % 64) * (2 << 20) + (((pos as u64) * 64) & 0xffff);
                let gpu = 0x30_0000_0000 + ((pos as u64) % 64) * (2 << 20) + (((pos as u64) * 64) & 0xffff);
                let key = [slot_index.wrapping_mul(5).wrapping_add(7), (1u32 << 28) | ((pos as u32) + 1)];
                let (new_entry, sampled_address) = match class {
                    PendingClass::FastSafeGuest | PendingClass::Held => {
                        let e = DescriptorEntry::buffer(gpu, 256);
                        init_entries[slot_index as usize] = e;
                        init_meta[slot_index as usize] = pack_meta(SlotTag::DirectPlain, 0);
                        (e, None)
                    }
                    PendingClass::FastSafeTexture => {
                        let e = DescriptorEntry { gpu_va: 0, texture_view_id: 0x8000_0000 + pos as u64, metadata: 0 };
                        let alias = Some(0x4_0000_0000 + (pos as u64) * 4096);
                        init_entries[slot_index as usize] = e;
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Texture, SIDE_TEX_KEY | SIDE_ALIAS);
                        (e, alias)
                    }
                    PendingClass::FastSafePool => {
                        let sp = pool_spans[pos % 128];
                        let pgpu = sp.gpu_base + (((pos as u64) * 64) & 0xffff);
                        let e = DescriptorEntry::buffer(pgpu, 256);
                        init_entries[slot_index as usize] = e;
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Pool, 0);
                        (e, None)
                    }
                    PendingClass::FallbackScoped => {
                        let e = DescriptorEntry::buffer(gpu ^ 0x200, 512);
                        init_entries[slot_index as usize] = DescriptorEntry::buffer(gpu, 256);
                        init_meta[slot_index as usize] = pack_meta(SlotTag::DirectPlain, 0);
                        (e, None)
                    }
                    PendingClass::FallbackInvalidated => {
                        let e = DescriptorEntry::buffer(gpu ^ 0x400, 1024);
                        init_entries[slot_index as usize] = DescriptorEntry::NULL;
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Empty, 0);
                        (e, None)
                    }
                    PendingClass::FallbackReencode => {
                        let e = DescriptorEntry { gpu_va: 0, texture_view_id: 0x9900_0000 + pos as u64, metadata: 0 };
                        init_entries[slot_index as usize] = DescriptorEntry { gpu_va: 0, texture_view_id: 0x9800_0000 + pos as u64, metadata: 0 };
                        init_meta[slot_index as usize] = pack_meta(SlotTag::Texture, SIDE_TEX_KEY);
                        (e, None)
                    }
                };
                if pos % 4 == 0 {
                    init_probed.push(slot_index);
                }
                let final_va = if class == PendingClass::FastSafePool {
                    let sp = pool_spans[pos % 128];
                    sp.va_start + (((pos as u64) * 64) & 0xffff)
                } else {
                    va
                };
                pending.push(PendingRequest {
                    slot_index,
                    key,
                    class,
                    title_va: final_va,
                    bytes: 256,
                    table: (final_va, 256),
                    new_entry,
                    sampled_address,
                });
            }

            Self {
                heap_slots,
                deferred,
                pending,
                pool_spans,
                windows,
                radix,
                typed_mirror,
                tex_gen,
                base_memory,
                epoch,
                typed_evict_gen,
                init_entries,
                init_meta,
                init_probed,
            }
        }

        #[inline]
        fn resolve_pool(&self, va: u64, bytes: u64) -> Option<DescriptorEntry> {
            let idx = self
                .pool_spans
                .binary_search_by(|sp| {
                    if va < sp.va_start {
                        std::cmp::Ordering::Greater
                    } else if va >= sp.va_end {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .ok()?;
            let sp = self.pool_spans[idx];
            if va.checked_add(bytes)? > sp.va_end {
                return None;
            }
            let gpu = sp.gpu_base + (va - sp.va_start);
            Some(DescriptorEntry::buffer(gpu, bytes))
        }
    }

    /// Complete mutable heap state exercised by both serial and parallel runs.
    pub(super) struct BenchHeap {
        pub(super) entries: Box<[DescriptorEntry]>,
        pub(super) stamps: Vec<StampPage>,
        pub(super) slot_meta: SlotMetaTable,
        pub(super) facts_table: Arc<SlotFactsTable>,
        pub(super) facts: FactsSink,
        pub(super) pool_ranges: PoolRanges,
        pub(super) pool_marked: SlotBits,
        pub(super) guest_slots: GuestSlots,
        pub(super) gpu_slots: GuestSlots,
        pub(super) texture_keys: SlotKeys,
        pub(super) aliases: AliasSlots,
        pub(super) view_same: HeapViewSame,
        pub(super) tables: Box<[(u64, u32)]>,
        pub(super) pending_publish: Vec<(u32, [u32; 2])>,
        pub(super) deferred_publish: Vec<(u32, [u32; 2])>,
        pub(super) deferred_fallbacks: Vec<u32>,
        pub(super) pending_fallbacks: Vec<u32>,
        pub(super) deferred_hits: u64,
        pub(super) deferred_misses: u64,
        pub(super) pending_held: u64,
        pub(super) pending_fast_counts: PendingFastCounts,
    }

    impl BenchHeap {
        pub fn new_from(w: &Workload) -> Self {
            let n = w.heap_slots as usize;
            let pages = n.div_ceil(STAMP_PAGE_SIZE);
            let stamps: Vec<StampPage> = (0..pages)
                .map(|_| StampPage::new_with_flat_v5(STAMP_PAGE_SIZE, true, true))
                .collect();
            let facts_table = Arc::new(SlotFactsTable::new_with_flat_v5(
                0x1000,
                0x2000,
                w.heap_slots,
                w.heap_slots,
                false,
                true,
            ));
            let facts = FactsSink::new(Some(Arc::clone(&facts_table)));
            let mut heap = Self {
                entries: w.init_entries.clone().into_boxed_slice(),
                stamps,
                slot_meta: SlotMetaTable::new(w.heap_slots, true),
                facts_table,
                facts,
                pool_ranges: PoolRanges::default(),
                pool_marked: SlotBits::default(),
                guest_slots: GuestSlots::default(),
                gpu_slots: GuestSlots::default(),
                texture_keys: SlotKeys::default(),
                aliases: AliasSlots::default(),
                view_same: HeapViewSame::default(),
                tables: vec![(0u64, 0u32); n].into_boxed_slice(),
                pending_publish: Vec::with_capacity(w.pending.len()),
                deferred_publish: Vec::with_capacity(w.deferred.len()),
                deferred_fallbacks: Vec::with_capacity(w.deferred.len() / 16),
                pending_fallbacks: Vec::with_capacity(w.pending.len() / 4),
                deferred_hits: 0,
                deferred_misses: 0,
                pending_held: 0,
                pending_fast_counts: PendingFastCounts::default(),
            };
            heap.reset_from(w);
            heap
        }

        pub fn reset_from(&mut self, w: &Workload) {
            self.entries.copy_from_slice(&w.init_entries);
            for (idx, &m) in w.init_meta.iter().enumerate() {
                self.slot_meta.set(idx as u32, SlotTag::from_byte(m), m & 0xF8);
            }
            self.pool_ranges = PoolRanges::default();
            self.pool_marked = SlotBits::default();
            self.guest_slots = GuestSlots::default();
            self.gpu_slots = GuestSlots::default();
            self.texture_keys = SlotKeys::default();
            self.aliases = AliasSlots::default();
            self.view_same = HeapViewSame::default();
            let _ = self.facts.take_flat_dirty();
            self.pending_publish.clear();
            self.deferred_publish.clear();
            self.deferred_fallbacks.clear();
            self.pending_fallbacks.clear();
            self.deferred_hits = 0;
            self.deferred_misses = 0;
            self.pending_held = 0;
            self.pending_fast_counts = PendingFastCounts::default();

            // Seed SlotFacts cells + probed bits.
            for &idx in &w.init_probed {
                let e = self.entries[idx as usize];
                self.facts_table.fill(
                    idx,
                    SlotFact {
                        gpu_va: e.gpu_va,
                        metadata: e.metadata,
                        key: Some([idx, 1]),
                        gpu_pool: self.slot_meta.is_clean_pool(idx),
                        is_pool_key: self.slot_meta.is_clean_pool(idx),
                        is_null_entry: e == DescriptorEntry::NULL,
                    },
                );
                let _ = self.facts_table.read_counted(idx);
            }

            // Seed initial stamps and side tables for deferred slots.
            for req in &w.deferred {
                let idx = req.slot_index;
                let stamp = self.stamp(idx);
                stamp.invalidate_locked();
                match req.class {
                    DeferredClass::Hit => {
                        stamp.publish_scoped(
                            req.key,
                            w.epoch,
                            None,
                            SlotScope::Pool(req.title_va, req.bytes, w.base_memory),
                        );
                        self.pool_ranges.set(idx, Some(((req.title_va, req.title_va + req.bytes), req.key)));
                        self.pool_marked.set(idx);
                        self.tables[idx as usize] = req.table;
                    }
                    DeferredClass::PoolSameKind => {
                        let old_key = [req.key[0], req.key[1].wrapping_sub(1)];
                        self.pool_ranges.set(idx, Some(((req.title_va, req.title_va + req.bytes), old_key)));
                        self.pool_marked.set(idx);
                        self.tables[idx as usize] = (req.table.0 ^ 0x40, req.table.1);
                    }
                    DeferredClass::PoolCrossKind
                    | DeferredClass::DirectPlain
                    | DeferredClass::DirectTyped => {
                        let old_key = [req.key[0], req.key[1].wrapping_sub(1)];
                        let old_gpu = 0x30_0000_0000
                            + ((idx as u64 & 63) << 21)
                            + ((idx as u64 & 0x1ff) * 256);
                        self.guest_slots.update(idx, Some(((req.title_va, req.title_va + req.bytes), old_key)));
                        self.gpu_slots.update(idx, Some(((old_gpu, old_gpu + 1), old_key)));
                        self.tables[idx as usize] = (req.table.0 ^ 0x40, req.table.1);
                    }
                    DeferredClass::SlowFallback => {
                        self.texture_keys.rewrite(idx, Some([req.key[0], 1]), false, true);
                    }
                }
            }

            // Seed initial stamps, side tables, and `view_same` entries for pending slots.
            for req in &w.pending {
                let idx = req.slot_index;
                let stamp = self.stamp(idx);
                stamp.invalidate_locked();
                let prev_key = [req.key[0], req.key[1].wrapping_sub(1)];
                match req.class {
                    PendingClass::Held => {
                        stamp.publish_scoped(
                            req.key,
                            w.epoch,
                            Some(w.base_memory),
                            SlotScope::Global,
                        );
                        self.guest_slots.update(idx, Some(((req.title_va, req.title_va + req.bytes), req.key)));
                        self.gpu_slots.update(
                            idx,
                            Some(((req.new_entry.gpu_va, req.new_entry.gpu_va + 1), req.key)),
                        );
                    }
                    PendingClass::FastSafeGuest => {
                        let range = (req.title_va, req.title_va + req.bytes);
                        self.guest_slots.update(idx, Some((range, prev_key)));
                        self.gpu_slots.update(
                            idx,
                            Some(((req.new_entry.gpu_va, req.new_entry.gpu_va + 1), prev_key)),
                        );
                        self.tables[idx as usize] = req.table;
                        self.view_same.set(
                            idx,
                            SlotViewEntry {
                                key: req.key,
                                view: View::Constant(req.title_va, req.bytes as u32),
                                entry: [req.new_entry.gpu_va, req.new_entry.texture_view_id, req.new_entry.metadata],
                                table_as: req.table,
                                sampled_address: None,
                                guest_range: Some(range),
                                guard: ViewGuard::Buffer {
                                    check_at: req.title_va,
                                    check_len: req.bytes,
                                    memory: w.base_memory,
                                    resource_buf: Some((idx as usize + 1, idx as usize + 1, 65_536)),
                                    is_pool: false,
                                },
                            },
                        );
                    }
                    PendingClass::FastSafeTexture => {
                        self.texture_keys.rewrite(idx, Some(prev_key), false, true);
                        self.aliases.record(idx, Some(prev_key), req.sampled_address);
                        self.tables[idx as usize] = req.table;
                        let rkey = idx as usize + 0x1000;
                        let rgen = w.tex_gen.snapshot(rkey);
                        let agen = req.sampled_address.map(|a| (a as usize, w.tex_gen.snapshot(a as usize)));
                        self.view_same.set(
                            idx,
                            SlotViewEntry {
                                key: req.key,
                                view: View::Shader(rkey, None),
                                entry: [req.new_entry.gpu_va, req.new_entry.texture_view_id, req.new_entry.metadata],
                                table_as: req.table,
                                sampled_address: req.sampled_address,
                                guest_range: None,
                                guard: ViewGuard::Texture {
                                    resource_bucket: 0,
                                    resource_epoch: 1,
                                    alias: req.sampled_address.map(|_| (0, 1)),
                                    resource_key: rkey,
                                    resource_gen: rgen,
                                    alias_exact: agen,
                                },
                            },
                        );
                    }
                    PendingClass::FastSafePool => {
                        let range = (req.title_va, req.title_va + req.bytes);
                        self.pool_ranges.set(idx, Some((range, prev_key)));
                        self.pool_marked.set(idx);
                        self.tables[idx as usize] = req.table;
                        self.view_same.set(
                            idx,
                            SlotViewEntry {
                                key: req.key,
                                view: View::Constant(req.title_va, req.bytes as u32),
                                entry: [req.new_entry.gpu_va, req.new_entry.texture_view_id, req.new_entry.metadata],
                                table_as: req.table,
                                sampled_address: None,
                                guest_range: Some(range),
                                guard: ViewGuard::Static,
                            },
                        );
                    }
                    PendingClass::FallbackScoped
                    | PendingClass::FallbackInvalidated
                    | PendingClass::FallbackReencode => {
                        // Intentionally no matching `view_same` hit -> falls back cleanly.
                        if req.class == PendingClass::FallbackReencode {
                            self.texture_keys.rewrite(idx, Some(prev_key), false, true);
                        }
                    }
                }
            }
        }

        #[inline]
        pub(crate) fn stamp(&self, index: u32) -> crate::descriptor::SlotStampRef<'_> {
            let page = &self.stamps[index as usize / STAMP_PAGE_SIZE];
            page.get_ref(index as usize % STAMP_PAGE_SIZE)
                .expect("stamp index within page")
        }

        #[inline]
        fn slot_holds(&self, index: u32, key: [u32; 2], epoch: u64) -> bool {
            self.stamp(index).holds_scoped(key, || epoch)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum ParOrdinaryOut {
        Hit,
        PoolFast {
            entry: DescriptorEntry,
            va: u64,
            bytes: u64,
            key: [u32; 2],
            cross_kind: bool,
            range_done: bool,
            facts_dirty: bool,
        },
        DirectFast {
            entry: DescriptorEntry,
            va: u64,
            bytes: u64,
            key: [u32; 2],
            tag: SlotTag,
            facts_dirty: bool,
        },
        Fallback,
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum ParPendingOut {
        Held,
        FastSafe {
            kind: FastKind,
            key: [u32; 2],
            entry: DescriptorEntry,
            tables_skipped: bool,
            guest_range: Option<(u64, u64)>,
            sampled_address: Option<u64>,
        },
        Fallback,
    }

    /// Audited read-only + disjoint-per-slot view of `BenchHeap` for parallel workers.
    /// SAFETY: `BenchHeap` is exclusively owned by the caller for the duration of
    /// the scoped fork-join; workers only read shared immutable metadata or write
    /// strictly disjoint slot indices verified by `DisjointVerifier`.
    struct ParHeapRef<'a> {
        entries_ptr: *mut DescriptorEntry,
        tables_ptr: *mut (u64, u32),
        stamps: &'a [StampPage],
        slot_meta: &'a SlotMetaTable,
        facts: &'a FactsSink,
        pool_ranges: &'a PoolRanges,
        pool_marked: &'a SlotBits,
        guest_slots: &'a GuestSlots,
        gpu_slots: &'a GuestSlots,
        texture_keys: &'a SlotKeys,
        aliases: &'a AliasSlots,
        view_same: &'a HeapViewSame,
    }

    unsafe impl Sync for ParHeapRef<'_> {}

    impl ParHeapRef<'_> {
        #[inline]
        fn stamp(&self, index: u32) -> crate::descriptor::SlotStampRef<'_> {
            self.stamps[index as usize / STAMP_PAGE_SIZE]
                .get_ref(index as usize % STAMP_PAGE_SIZE)
                .expect("stamp index within page")
        }
    }

    fn resolve_ordinary_one(
        w: &Workload,
        h: &ParHeapRef<'_>,
        req: &DeferredRequest,
        mutate_disjoint_slots: bool,
    ) -> ParOrdinaryOut {
        let idx = req.slot_index;
        if h.stamp(idx).holds_scoped(req.key, || w.epoch) {
            return ParOrdinaryOut::Hit;
        }
        let validity = BenchValidity { memory: w.base_memory };
        match req.class {
            DeferredClass::Hit => ParOrdinaryOut::Hit,
            DeferredClass::PoolSameKind | DeferredClass::PoolCrossKind => {
                let Some(entry) = w.resolve_pool(req.title_va, req.bytes) else {
                    return ParOrdinaryOut::Fallback;
                };
                let is_clean_pool = h.slot_meta.is_clean_pool(idx);
                let is_cross = !is_clean_pool && h.slot_meta.can_fast_cross_to_pool(idx);
                if !is_clean_pool && !is_cross {
                    return ParOrdinaryOut::Fallback;
                }
                let mut facts_dirty = false;
                let mut range_done = false;
                if mutate_disjoint_slots {
                    facts_dirty = h.facts.mark_parallel(idx);
                    if is_clean_pool {
                        range_done = h.pool_ranges.try_set_same_page_disjoint(
                            idx,
                            req.title_va,
                            req.title_va + req.bytes,
                            req.key,
                            &mut facts_dirty,
                        );
                    }
                    let st = h.stamp(idx);
                    if st.is_published() {
                        st.invalidate_locked();
                    }
                    // SAFETY: `idx < entries_len` and all indices in the parallel
                    // batch are strictly disjoint.
                    unsafe {
                        let dst = h.entries_ptr.add(idx as usize);
                        let old = dst.read();
                        if old != entry {
                            if old == DescriptorEntry::NULL {
                                dst.write(entry);
                            } else {
                                write_live_entry(dst, entry);
                            }
                        }
                        h.tables_ptr.add(idx as usize).write(req.table);
                    }
                    h.slot_meta.set_atomic(idx, SlotTag::Pool, 0);
                    st.publish_scoped(
                        req.key,
                        1,
                        None,
                        SlotScope::Pool(req.title_va, req.bytes, w.base_memory),
                    );
                }
                ParOrdinaryOut::PoolFast {
                    entry,
                    va: req.title_va,
                    bytes: req.bytes,
                    key: req.key,
                    cross_kind: is_cross,
                    range_done,
                    facts_dirty,
                }
            }
            DeferredClass::DirectPlain => {
                if !h.slot_meta.can_fast_direct(idx) {
                    return ParOrdinaryOut::Fallback;
                }
                let Some((hit, _)) = w
                    .radix
                    .lookup_readonly(req.title_va, req.bytes, &validity)
                    .or_else(|| w.windows.lookup_readonly(req.title_va, req.bytes, &validity))
                else {
                    return ParOrdinaryOut::Fallback;
                };
                let gpu = hit.buffer.gpu_address + hit.offset;
                let entry = DescriptorEntry::buffer(gpu, req.bytes);
                let mut facts_dirty = false;
                if mutate_disjoint_slots {
                    facts_dirty = h.facts.mark_parallel(idx);
                    let st = h.stamp(idx);
                    if st.is_published() {
                        st.invalidate_locked();
                    }
                    // SAFETY: strictly disjoint slot index.
                    unsafe {
                        let dst = h.entries_ptr.add(idx as usize);
                        if dst.read() != entry {
                            write_live_entry(dst, entry);
                        }
                        h.tables_ptr.add(idx as usize).write(req.table);
                    }
                    h.slot_meta.set_atomic(idx, SlotTag::DirectPlain, 0);
                    st.publish_scoped(
                        req.key,
                        w.epoch,
                        Some(w.base_memory),
                        SlotScope::Range(hit.check.0, hit.check.1 - hit.check.0, hit.memory),
                    );
                }
                ParOrdinaryOut::DirectFast {
                    entry,
                    va: req.title_va,
                    bytes: req.bytes,
                    key: req.key,
                    tag: SlotTag::DirectPlain,
                    facts_dirty,
                }
            }
            DeferredClass::DirectTyped => {
                if !h.slot_meta.can_fast_direct(idx) {
                    return ParOrdinaryOut::Fallback;
                }
                let Some((hit, _)) = w
                    .radix
                    .lookup_readonly(req.title_va, req.bytes, &validity)
                    .or_else(|| w.windows.lookup_readonly(req.title_va, req.bytes, &validity))
                else {
                    return ParOrdinaryOut::Fallback;
                };
                let gpu = hit.buffer.gpu_address + hit.offset;
                let Some(words) =
                    w.typed_mirror
                        .get_readonly(BACKEND_ID, w.typed_evict_gen, (gpu, req.bytes, req.format))
                else {
                    return ParOrdinaryOut::Fallback;
                };
                let entry = DescriptorEntry {
                    gpu_va: words[0],
                    texture_view_id: words[1],
                    metadata: words[2],
                };
                let mut facts_dirty = false;
                if mutate_disjoint_slots {
                    facts_dirty = h.facts.mark_parallel(idx);
                    let st = h.stamp(idx);
                    if st.is_published() {
                        st.invalidate_locked();
                    }
                    // SAFETY: strictly disjoint slot index.
                    unsafe {
                        let dst = h.entries_ptr.add(idx as usize);
                        if dst.read() != entry {
                            write_live_entry(dst, entry);
                        }
                        h.tables_ptr.add(idx as usize).write(req.table);
                    }
                    h.slot_meta.set_atomic(idx, SlotTag::DirectTyped, 0);
                    st.publish_scoped(
                        req.key,
                        w.epoch,
                        Some(w.base_memory),
                        SlotScope::Range(hit.check.0, hit.check.1 - hit.check.0, hit.memory),
                    );
                }
                ParOrdinaryOut::DirectFast {
                    entry,
                    va: req.title_va,
                    bytes: req.bytes,
                    key: req.key,
                    tag: SlotTag::DirectTyped,
                    facts_dirty,
                }
            }
            DeferredClass::SlowFallback => ParOrdinaryOut::Fallback,
        }
    }

    fn resolve_pending_one(
        w: &Workload,
        h: &ParHeapRef<'_>,
        req: &PendingRequest,
        mutate_disjoint_slots: bool,
    ) -> ParPendingOut {
        let idx = req.slot_index;
        if h.stamp(idx).holds_scoped(req.key, || w.epoch) {
            return ParPendingOut::Held;
        }
        // SAFETY: `idx < entries_len`, read-only during parallel phase.
        let old = unsafe { h.entries_ptr.add(idx as usize).read() };
        if old == DescriptorEntry::NULL {
            return ParPendingOut::Fallback;
        }
        let Some(cached) = h.view_same.get(idx) else {
            return ParPendingOut::Fallback;
        };
        if [old.gpu_va, old.texture_view_id, old.metadata] != cached.entry {
            return ParPendingOut::Fallback;
        }
        if req.key != cached.key {
            return ParPendingOut::Fallback;
        }
        let env = BenchGuardEnv {
            memory: w.base_memory,
            tex_gen: &w.tex_gen,
        };
        if cached.guard.holds_detailed(&env).is_err() {
            return ParPendingOut::Fallback;
        }
        // Classify exact `FastKind` matching production `classify_pending_fast_parts`.
        let kind = if old.gpu_va != 0 && cached.sampled_address.is_none() {
            let gpu_range = (old.gpu_va, old.gpu_va.saturating_add(1));
            match h.pool_ranges.get(idx) {
                None => {
                    if h.guest_slots.bounds(idx) == cached.guest_range
                        && h.gpu_slots.bounds(idx) == Some(gpu_range)
                    {
                        FastKind::GuestBuffer
                    } else {
                        return ParPendingOut::Fallback;
                    }
                }
                Some(pr) => {
                    if Some(pr) == cached.guest_range
                        && h.pool_marked.contains(idx)
                        && h.guest_slots.key(idx).is_none()
                        && h.gpu_slots.key(idx).is_none()
                    {
                        FastKind::PoolBuffer
                    } else {
                        return ParPendingOut::Fallback;
                    }
                }
            }
        } else if old.gpu_va == 0
            && old.texture_view_id != 0
            && cached.guest_range.is_none()
            && h.aliases.sampled_address(idx) == cached.sampled_address
            && h.texture_keys.get(idx).is_some()
        {
            FastKind::Texture
        } else {
            return ParPendingOut::Fallback;
        };

        let mut tables_skipped = false;
        if mutate_disjoint_slots {
            let st = h.stamp(idx);
            if st.is_published() {
                st.invalidate_locked();
            }
            // SAFETY: strictly disjoint slot index.
            unsafe {
                let tptr = h.tables_ptr.add(idx as usize);
                if tptr.read() == cached.table_as {
                    tables_skipped = true;
                } else {
                    tptr.write(cached.table_as);
                }
            }
            st.publish_scoped(req.key, w.epoch, Some(w.base_memory), SlotScope::Global);
        }
        ParPendingOut::FastSafe {
            kind,
            key: req.key,
            entry: old,
            tables_skipped,
            guest_range: cached.guest_range,
            sampled_address: cached.sampled_address,
        }
    }

    fn apply_ordinary_fallback(w: &Workload, heap: &mut BenchHeap, req: &DeferredRequest) {
        let idx = req.slot_index;
        heap.deferred_fallbacks.push(idx);
        heap.facts.mark(idx);
        heap.stamp(idx).invalidate_locked();
        let entry = req.fallback_entry;
        // SAFETY: caller owns `heap` exclusively.
        unsafe {
            let dst = heap.entries.as_mut_ptr().add(idx as usize);
            if dst.read() != entry {
                write_live_entry(dst, entry);
            }
        }
        heap.texture_keys.rewrite(idx, Some(req.key), true, entry.texture_view_id != 0 && entry.gpu_va == 0);
        heap.tables[idx as usize] = req.table;
        let tag = SlotTag::from_entry_words([entry.gpu_va, entry.texture_view_id, entry.metadata]);
        let sides = if tag == SlotTag::Texture { SIDE_TEX_KEY } else { 0 };
        heap.slot_meta.set(idx, tag, sides);
        heap.stamp(idx).publish_scoped(req.key, w.epoch, None, SlotScope::Global);
        heap.deferred_publish.push((idx, req.key));
    }

    fn apply_pending_fallback(w: &Workload, heap: &mut BenchHeap, req: &PendingRequest) {
        let idx = req.slot_index;
        heap.pending_fallbacks.push(idx);
        heap.pending_fast_counts.fallback += 1;
        heap.facts.mark(idx);
        heap.stamp(idx).invalidate_locked();
        let entry = req.new_entry;
        // SAFETY: caller owns `heap` exclusively.
        unsafe {
            let dst = heap.entries.as_mut_ptr().add(idx as usize);
            if dst.read() != entry {
                write_live_entry(dst, entry);
            }
        }
        heap.tables[idx as usize] = req.table;
        if entry.gpu_va != 0 {
            let range = (req.title_va, req.title_va + req.bytes);
            heap.guest_slots.update(idx, Some((range, req.key)));
            heap.gpu_slots.update(idx, Some(((entry.gpu_va, entry.gpu_va + 1), req.key)));
            heap.slot_meta.set(idx, SlotTag::DirectPlain, 0);
        } else {
            heap.texture_keys.rewrite(idx, Some(req.key), false, true);
            heap.slot_meta.set(idx, SlotTag::Texture, SIDE_TEX_KEY);
        }
        heap.stamp(idx).publish_scoped(req.key, w.epoch, Some(w.base_memory), SlotScope::Global);
        heap.pending_publish.push((idx, req.key));
    }

    /// Executes one full frame (`deferred_ordinary` + `hs_pending`) serially (1T).
    pub(super) fn run_frame_serial(w: &Workload, heap: &mut BenchHeap) -> (f64, f64) {
        let t_ord = Instant::now();
        let mut verifier = DisjointVerifier::default();
        let dedup = verifier.check_or_dedup(w.deferred.iter().map(|r| (0usize, r.slot_index)));
        let iter_indices: Option<Vec<usize>> = match dedup {
            DisjointCheck::AllUnique => None,
            DisjointCheck::Deduped(v) => Some(v),
        };
        let count = iter_indices.as_ref().map_or(w.deferred.len(), Vec::len);
        for k in 0..count {
            let pos = iter_indices.as_ref().map_or(k, |v| v[k]);
            let req = &w.deferred[pos];
            let out = {
                let h = ParHeapRef {
                    entries_ptr: heap.entries.as_mut_ptr(),
                    tables_ptr: heap.tables.as_mut_ptr(),
                    stamps: &heap.stamps,
                    slot_meta: &heap.slot_meta,
                    facts: &heap.facts,
                    pool_ranges: &heap.pool_ranges,
                    pool_marked: &heap.pool_marked,
                    guest_slots: &heap.guest_slots,
                    gpu_slots: &heap.gpu_slots,
                    texture_keys: &heap.texture_keys,
                    aliases: &heap.aliases,
                    view_same: &heap.view_same,
                };
                resolve_ordinary_one(w, &h, req, true)
            };
            commit_ordinary_outcome(w, heap, req, out);
        }
        let ord_ms = t_ord.elapsed().as_secs_f64() * 1000.0;

        let t_pend = Instant::now();
        for req in &w.pending {
            let out = {
                let h = ParHeapRef {
                    entries_ptr: heap.entries.as_mut_ptr(),
                    tables_ptr: heap.tables.as_mut_ptr(),
                    stamps: &heap.stamps,
                    slot_meta: &heap.slot_meta,
                    facts: &heap.facts,
                    pool_ranges: &heap.pool_ranges,
                    pool_marked: &heap.pool_marked,
                    guest_slots: &heap.guest_slots,
                    gpu_slots: &heap.gpu_slots,
                    texture_keys: &heap.texture_keys,
                    aliases: &heap.aliases,
                    view_same: &heap.view_same,
                };
                resolve_pending_one(w, &h, req, true)
            };
            commit_pending_outcome(w, heap, req, out);
        }
        let pend_ms = t_pend.elapsed().as_secs_f64() * 1000.0;
        (ord_ms, pend_ms)
    }

    fn commit_ordinary_outcome(
        w: &Workload,
        heap: &mut BenchHeap,
        req: &DeferredRequest,
        out: ParOrdinaryOut,
    ) {
        let idx = req.slot_index;
        match out {
            ParOrdinaryOut::Hit => {
                heap.deferred_hits += 1;
            }
            ParOrdinaryOut::PoolFast {
                va,
                bytes,
                key,
                cross_kind,
                range_done,
                facts_dirty,
                ..
            } => {
                heap.deferred_misses += 1;
                if facts_dirty {
                    heap.facts.extend_flat_dirty(&[idx]);
                }
                if !range_done {
                    if cross_kind {
                        if heap.guest_slots.key(idx).is_some() {
                            heap.guest_slots.update(idx, None);
                        }
                        if heap.gpu_slots.key(idx).is_some() {
                            heap.gpu_slots.update(idx, None);
                        }
                        heap.pool_ranges.set_counted(idx, Some(((va, va + bytes), key)), true);
                        heap.pool_marked.set(idx);
                    } else {
                        heap.pool_ranges.set_pool_fast_memo(idx, va, va + bytes, key, true);
                    }
                }
                heap.deferred_publish.push((idx, key));
            }
            ParOrdinaryOut::DirectFast {
                entry,
                va,
                bytes,
                key,
                facts_dirty,
                ..
            } => {
                heap.deferred_misses += 1;
                if facts_dirty {
                    heap.facts.extend_flat_dirty(&[idx]);
                }
                let guest_range = (va, va + bytes);
                if !heap.guest_slots.replace_key(idx, guest_range, key) {
                    heap.guest_slots.update(idx, Some((guest_range, key)));
                }
                let gpu_range = (entry.gpu_va, entry.gpu_va + 1);
                if !heap.gpu_slots.replace_key(idx, gpu_range, key) {
                    heap.gpu_slots.update(idx, Some((gpu_range, key)));
                }
                heap.deferred_publish.push((idx, key));
            }
            ParOrdinaryOut::Fallback => {
                heap.deferred_misses += 1;
                apply_ordinary_fallback(w, heap, req);
            }
        }
    }

    fn commit_pending_outcome(
        w: &Workload,
        heap: &mut BenchHeap,
        req: &PendingRequest,
        out: ParPendingOut,
    ) {
        let idx = req.slot_index;
        match out {
            ParPendingOut::Held => {
                heap.pending_held += 1;
            }
            ParPendingOut::FastSafe {
                kind,
                key,
                entry,
                tables_skipped,
                guest_range,
                sampled_address,
            } => {
                match kind {
                    FastKind::GuestBuffer => {
                        let gpu_range = (entry.gpu_va, entry.gpu_va.saturating_add(1));
                        let ok = heap.gpu_slots.replace_key(idx, gpu_range, key);
                        debug_assert!(ok);
                        if let Some(r) = guest_range {
                            let ok2 = heap.guest_slots.replace_key(idx, r, key);
                            debug_assert!(ok2);
                        }
                    }
                    FastKind::PoolBuffer => {
                        if let Some(r) = guest_range {
                            let ok = heap.pool_ranges.replace_key(idx, r, key);
                            debug_assert!(ok);
                        }
                    }
                    FastKind::Texture => {
                        let ok = heap.texture_keys.replace_key(idx, key);
                        debug_assert!(ok);
                        if let Some(addr) = sampled_address {
                            let ok2 = heap.aliases.replace_key(idx, addr, key);
                            debug_assert!(ok2);
                        }
                    }
                }
                if tables_skipped {
                    heap.pending_fast_counts.tables_skipped += 1;
                }
                heap.view_same.update_key(idx, key);
                heap.pending_fast_counts.safe += 1;
                heap.pending_publish.push((idx, key));
            }
            ParPendingOut::Fallback => {
                apply_pending_fallback(w, heap, req);
            }
        }
    }

    /// Executes one full frame (`deferred_ordinary` + `hs_pending`) in parallel
    /// across `pool`, returning `(deferred_ordinary_ms, hs_pending_ms, ord_forked, hs_forked)`.
    pub(super) fn run_frame_parallel(
        w: &Workload,
        heap: &mut BenchHeap,
        pool: &SyncHeapPool,
        ord_out: &mut Vec<ParOrdinaryOut>,
        pend_out: &mut Vec<ParPendingOut>,
        verifier: &mut DisjointVerifier,
    ) -> (f64, f64, bool, bool) {
        // ---- Phase 1: Parallel deferred_ordinary ----
        let t_ord = Instant::now();
        let dedup = verifier.check_or_dedup(w.deferred.iter().map(|r| (0usize, r.slot_index)));
        let active_reqs: Vec<DeferredRequest>;
        let reqs: &[DeferredRequest] = match dedup {
            DisjointCheck::AllUnique => &w.deferred,
            DisjointCheck::Deduped(winners) => {
                active_reqs = winners.into_iter().map(|i| w.deferred[i]).collect();
                &active_reqs
            }
        };
        ord_out.clear();
        ord_out.resize(reqs.len(), ParOrdinaryOut::Fallback);

        let ord_forked = {
            let h = ParHeapRef {
                entries_ptr: heap.entries.as_mut_ptr(),
                tables_ptr: heap.tables.as_mut_ptr(),
                stamps: &heap.stamps,
                slot_meta: &heap.slot_meta,
                facts: &heap.facts,
                pool_ranges: &heap.pool_ranges,
                pool_marked: &heap.pool_marked,
                guest_slots: &heap.guest_slots,
                gpu_slots: &heap.gpu_slots,
                texture_keys: &heap.texture_keys,
                aliases: &heap.aliases,
                view_same: &heap.view_same,
            };
            pool.parallel_fill_slice(ord_out.as_mut_slice(), |_worker_id, start, sub| {
                for (i, slot) in sub.iter_mut().enumerate() {
                    let req = &reqs[start + i];
                    *slot = resolve_ordinary_one(w, &h, req, true);
                }
            })
        };

        // Deterministic post-join commit in strict slot order.
        for (req, &out) in reqs.iter().zip(ord_out.iter()) {
            commit_ordinary_outcome(w, heap, req, out);
        }
        let ord_ms = t_ord.elapsed().as_secs_f64() * 1000.0;

        // ---- Phase 2: Parallel hs_pending ----
        let t_pend = Instant::now();
        let p_dedup = verifier.check_or_dedup(w.pending.iter().map(|r| (0usize, r.slot_index)));
        let active_p: Vec<PendingRequest>;
        let preqs: &[PendingRequest] = match p_dedup {
            DisjointCheck::AllUnique => &w.pending,
            DisjointCheck::Deduped(winners) => {
                active_p = winners.into_iter().map(|i| w.pending[i]).collect();
                &active_p
            }
        };
        pend_out.clear();
        pend_out.resize(preqs.len(), ParPendingOut::Fallback);
        let hs_forked = {
            let h = ParHeapRef {
                entries_ptr: heap.entries.as_mut_ptr(),
                tables_ptr: heap.tables.as_mut_ptr(),
                stamps: &heap.stamps,
                slot_meta: &heap.slot_meta,
                facts: &heap.facts,
                pool_ranges: &heap.pool_ranges,
                pool_marked: &heap.pool_marked,
                guest_slots: &heap.guest_slots,
                gpu_slots: &heap.gpu_slots,
                texture_keys: &heap.texture_keys,
                aliases: &heap.aliases,
                view_same: &heap.view_same,
            };
            pool.parallel_fill_slice(pend_out.as_mut_slice(), |_worker_id, start, sub| {
                for (i, slot) in sub.iter_mut().enumerate() {
                    *slot = resolve_pending_one(w, &h, &preqs[start + i], true);
                }
            })
        };
        for (req, &out) in preqs.iter().zip(pend_out.iter()) {
            commit_pending_outcome(w, heap, req, out);
        }
        let pend_ms = t_pend.elapsed().as_secs_f64() * 1000.0;
        (ord_ms, pend_ms, ord_forked, hs_forked)
    }

    /// Runs `Mode::Shadow`: computes parallel scratch predictions WITHOUT
    /// mutating the heap, executes the exact serial path, and compares every
    /// prediction bit-for-bit. Returns total mismatch count (must be 0).
    pub(super) fn run_frame_shadow(
        w: &Workload,
        heap: &mut BenchHeap,
        pool: &SyncHeapPool,
    ) -> usize {
        let mut ord_preds = vec![ParOrdinaryOut::Fallback; w.deferred.len()];
        let mut pend_preds = vec![ParPendingOut::Fallback; w.pending.len()];
        {
            let h = ParHeapRef {
                entries_ptr: heap.entries.as_mut_ptr(),
                tables_ptr: heap.tables.as_mut_ptr(),
                stamps: &heap.stamps,
                slot_meta: &heap.slot_meta,
                facts: &heap.facts,
                pool_ranges: &heap.pool_ranges,
                pool_marked: &heap.pool_marked,
                guest_slots: &heap.guest_slots,
                gpu_slots: &heap.gpu_slots,
                texture_keys: &heap.texture_keys,
                aliases: &heap.aliases,
                view_same: &heap.view_same,
            };
            pool.parallel_fill_slice(ord_preds.as_mut_slice(), |_wid, start, sub| {
                for (i, slot) in sub.iter_mut().enumerate() {
                    *slot = resolve_ordinary_one(w, &h, &w.deferred[start + i], false);
                }
            });
            pool.parallel_fill_slice(pend_preds.as_mut_slice(), |_wid, start, sub| {
                for (i, slot) in sub.iter_mut().enumerate() {
                    *slot = resolve_pending_one(w, &h, &w.pending[start + i], false);
                }
            });
        }

        // Run serial baseline.
        let _ = run_frame_serial(w, heap);

        // Compare every prediction against actual serial heap state.
        let mut mismatches = 0usize;
        for (req, pred) in w.deferred.iter().zip(ord_preds.iter()) {
            let idx = req.slot_index;
            let actual_e = heap.entries[idx as usize];
            let actual_words = [actual_e.gpu_va, actual_e.texture_view_id, actual_e.metadata];
            let actual_meta = heap.slot_meta.get(idx);
            let actual_pub = heap.stamp(idx).is_published();
            let shadow_pred = match *pred {
                ParOrdinaryOut::Hit => OrdinaryShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    entry_words: actual_words,
                    slot_meta: actual_meta,
                    expects_published: true,
                    key: req.key,
                    is_fallback: false,
                },
                ParOrdinaryOut::PoolFast { entry, key, .. } => OrdinaryShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    entry_words: [entry.gpu_va, entry.texture_view_id, entry.metadata],
                    slot_meta: pack_meta(SlotTag::Pool, 0),
                    expects_published: true,
                    key,
                    is_fallback: false,
                },
                ParOrdinaryOut::DirectFast { entry, key, tag, .. } => OrdinaryShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    entry_words: [entry.gpu_va, entry.texture_view_id, entry.metadata],
                    slot_meta: pack_meta(tag, 0),
                    expects_published: true,
                    key,
                    is_fallback: false,
                },
                ParOrdinaryOut::Fallback => OrdinaryShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    entry_words: [0; 3],
                    slot_meta: 0,
                    expects_published: false,
                    key: req.key,
                    is_fallback: true,
                },
            };
            if !check_ordinary_shadow(&shadow_pred, actual_words, Some(actual_meta), actual_pub) {
                mismatches += 1;
            }
        }
        for (req, pred) in w.pending.iter().zip(pend_preds.iter()) {
            let idx = req.slot_index;
            let actual_e = heap.entries[idx as usize];
            let actual_words = [actual_e.gpu_va, actual_e.texture_view_id, actual_e.metadata];
            let is_fb = heap.pending_fallbacks.contains(&idx);
            let shadow_pred = match *pred {
                ParPendingOut::Held => PendingShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    held: true,
                    fast_safe: false,
                    pool_taken: false,
                    entry_words: actual_words,
                    key: req.key,
                },
                ParPendingOut::FastSafe { entry, key, .. } => PendingShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    held: false,
                    fast_safe: true,
                    pool_taken: false,
                    entry_words: [entry.gpu_va, entry.texture_view_id, entry.metadata],
                    key,
                },
                ParPendingOut::Fallback => PendingShadowPrediction {
                    heap_ptr: 0x1000,
                    index: idx,
                    held: false,
                    fast_safe: false,
                    pool_taken: false,
                    entry_words: [0; 3],
                    key: req.key,
                },
            };
            if !check_pending_shadow(&shadow_pred, actual_words, !is_fb) {
                mismatches += 1;
            }
        }
        mismatches
    }

    /// Detailed bit-exact diff report between a serial `BenchHeap` and a parallel `BenchHeap`.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct VerifyReport {
        pub entry_diffs: usize,
        pub meta_diffs: usize,
        pub facts_diffs: usize,
        pub stamp_diffs: usize,
        pub table_diffs: usize,
        pub side_table_diffs: usize,
        pub publish_diffs: usize,
        pub fallback_diffs: usize,
        pub telemetry_diffs: usize,
    }

    impl VerifyReport {
        pub fn total_diffs(&self) -> usize {
            self.entry_diffs
                + self.meta_diffs
                + self.facts_diffs
                + self.stamp_diffs
                + self.table_diffs
                + self.side_table_diffs
                + self.publish_diffs
                + self.fallback_diffs
                + self.telemetry_diffs
        }
    }

    /// Compares EVERY descriptor entry, `SlotMeta`, `SlotFacts` cell & dirty list,
    /// `SlotStamp` publication, `ViewTables`, side-table (`pool_ranges`, `pool_marked`,
    /// `guest_slots`, `gpu_slots`, `texture_keys`, `aliases`, `view_same`),
    /// publication list, fallback order, and telemetry counters bit-for-bit!
    pub(super) fn verify_bit_exact(
        w: &Workload,
        serial: &BenchHeap,
        parallel: &BenchHeap,
    ) -> VerifyReport {
        let mut rep = VerifyReport::default();
        for idx in 0..w.heap_slots {
            let i = idx as usize;
            if serial.entries[i] != parallel.entries[i] {
                rep.entry_diffs += 1;
            }
            if serial.slot_meta.get(idx) != parallel.slot_meta.get(idx) {
                rep.meta_diffs += 1;
            }
            if serial.tables[i] != parallel.tables[i] {
                rep.table_diffs += 1;
            }
            if serial.stamp(idx).is_published() != parallel.stamp(idx).is_published() {
                rep.stamp_diffs += 1;
            }
            if serial.pool_ranges.get(idx) != parallel.pool_ranges.get(idx)
                || serial.pool_ranges.key(idx) != parallel.pool_ranges.key(idx)
                || serial.pool_marked.contains(idx) != parallel.pool_marked.contains(idx)
                || serial.guest_slots.bounds(idx) != parallel.guest_slots.bounds(idx)
                || serial.guest_slots.key(idx) != parallel.guest_slots.key(idx)
                || serial.gpu_slots.bounds(idx) != parallel.gpu_slots.bounds(idx)
                || serial.gpu_slots.key(idx) != parallel.gpu_slots.key(idx)
                || serial.texture_keys.get(idx) != parallel.texture_keys.get(idx)
                || serial.aliases.sampled_address(idx) != parallel.aliases.sampled_address(idx)
            {
                rep.side_table_diffs += 1;
            }
            if serial.facts_table.read_counted(idx).map(|(r, _)| r)
                != parallel.facts_table.read_counted(idx).map(|(r, _)| r)
            {
                rep.facts_diffs += 1;
            }
        }
        // Check exact SlotStamp `holds_scoped` for every touched slot.
        for req in &w.deferred {
            if serial.slot_holds(req.slot_index, req.key, w.epoch)
                != parallel.slot_holds(req.slot_index, req.key, w.epoch)
            {
                rep.stamp_diffs += 1;
            }
        }
        for req in &w.pending {
            if serial.slot_holds(req.slot_index, req.key, w.epoch)
                != parallel.slot_holds(req.slot_index, req.key, w.epoch)
            {
                rep.stamp_diffs += 1;
            }
            if serial.view_same.get(req.slot_index).map(|v| v.key)
                != parallel.view_same.get(req.slot_index).map(|v| v.key)
            {
                rep.side_table_diffs += 1;
            }
        }
        if serial.facts.flat_dirty_slice() != parallel.facts.flat_dirty_slice() {
            rep.facts_diffs += 1;
        }

        if serial.deferred_publish != parallel.deferred_publish
            || serial.pending_publish != parallel.pending_publish
        {
            rep.publish_diffs += 1;
        }
        if serial.deferred_fallbacks != parallel.deferred_fallbacks
            || serial.pending_fallbacks != parallel.pending_fallbacks
        {
            rep.fallback_diffs += 1;
        }
        if serial.deferred_hits != parallel.deferred_hits
            || serial.deferred_misses != parallel.deferred_misses
            || serial.pending_held != parallel.pending_held
            || serial.pending_fast_counts != parallel.pending_fast_counts
        {
            rep.telemetry_diffs += 1;
        }
        rep
    }

    #[derive(Clone, Debug)]
    pub struct BenchRow {
        pub label: String,
        pub threads: usize,
        pub deferred_p50_ms: f64,
        pub deferred_p90_ms: f64,
        pub pending_p50_ms: f64,
        pub pending_p90_ms: f64,
        pub total_p50_ms: f64,
        pub total_p90_ms: f64,
        pub verify_diffs: usize,
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    /// Runs the full `1T` vs `worker_counts` benchmark + 100% bit-exact verification
    /// + shadow mode verification.
    pub fn run_suite(
        cfg: BenchConfig,
        worker_counts: &[usize],
    ) -> Result<(Vec<BenchRow>, usize), String> {
        let w = Workload::generate(cfg);
        let mut serial_heap = BenchHeap::new_from(&w);

        // 1. Warmup & measure 1T serial baseline.
        for _ in 0..cfg.warmup_frames {
            serial_heap.reset_from(&w);
            let _ = run_frame_serial(&w, &mut serial_heap);
        }
        let mut s_ord = Vec::with_capacity(cfg.measured_frames);
        let mut s_pend = Vec::with_capacity(cfg.measured_frames);
        let mut s_tot = Vec::with_capacity(cfg.measured_frames);
        for _ in 0..cfg.measured_frames {
            serial_heap.reset_from(&w);
            let (o, p) = run_frame_serial(&w, &mut serial_heap);
            s_ord.push(o);
            s_pend.push(p);
            s_tot.push(o + p);
        }
        s_ord.sort_by(f64::total_cmp);
        s_pend.sort_by(f64::total_cmp);
        s_tot.sort_by(f64::total_cmp);

        let mut rows = vec![BenchRow {
            label: "serial (1T)".to_string(),
            threads: 1,
            deferred_p50_ms: percentile(&s_ord, 0.50),
            deferred_p90_ms: percentile(&s_ord, 0.90),
            pending_p50_ms: percentile(&s_pend, 0.50),
            pending_p90_ms: percentile(&s_pend, 0.90),
            total_p50_ms: percentile(&s_tot, 0.50),
            total_p90_ms: percentile(&s_tot, 0.90),
            verify_diffs: 0,
        }];

        // Keep one canonical serial post-frame state for exact comparison.
        serial_heap.reset_from(&w);
        let _ = run_frame_serial(&w, &mut serial_heap);

        let mut par_heap = BenchHeap::new_from(&w);
        let mut ord_out = Vec::new();
        let mut pend_out = Vec::new();
        let mut verifier = DisjointVerifier::default();

        // 2. Measure each parallel worker count & verify 0 diffs bit-for-bit.
        for &threads in worker_counts {
            if threads <= 1 {
                continue;
            }
            let pool = SyncHeapPool::new(threads, || false);
            pool.wait_ready(Duration::from_secs(2));
            for _ in 0..cfg.warmup_frames {
                par_heap.reset_from(&w);
                let _ = run_frame_parallel(
                    &w,
                    &mut par_heap,
                    &pool,
                    &mut ord_out,
                    &mut pend_out,
                    &mut verifier,
                );
            }
            let mut p_ord = Vec::with_capacity(cfg.measured_frames);
            let mut p_pend = Vec::with_capacity(cfg.measured_frames);
            let mut p_tot = Vec::with_capacity(cfg.measured_frames);
            for _ in 0..cfg.measured_frames {
                par_heap.reset_from(&w);
                let (o, p, _, _) = run_frame_parallel(
                    &w,
                    &mut par_heap,
                    &pool,
                    &mut ord_out,
                    &mut pend_out,
                    &mut verifier,
                );
                p_ord.push(o);
                p_pend.push(p);
                p_tot.push(o + p);
            }
            let report = verify_bit_exact(&w, &serial_heap, &par_heap);
            let diffs = report.total_diffs();
            if diffs != 0 {
                return Err(format!(
                    "VERIFY FAIL ({threads}T): {report:?} (total_diffs={diffs})"
                ));
            }
            p_ord.sort_by(f64::total_cmp);
            p_pend.sort_by(f64::total_cmp);
            p_tot.sort_by(f64::total_cmp);
            rows.push(BenchRow {
                label: format!("parallel ({threads}T)"),
                threads,
                deferred_p50_ms: percentile(&p_ord, 0.50),
                deferred_p90_ms: percentile(&p_ord, 0.90),
                pending_p50_ms: percentile(&p_pend, 0.50),
                pending_p90_ms: percentile(&p_pend, 0.90),
                total_p50_ms: percentile(&p_tot, 0.50),
                total_p90_ms: percentile(&p_tot, 0.90),
                verify_diffs: diffs,
            });
            drop(pool);
        }

        // 3. Verify `Mode::Shadow` produces 0 mismatches.
        let shadow_pool = SyncHeapPool::new(DEFAULT_WORKERS, || false);
        shadow_pool.wait_ready(Duration::from_secs(2));
        par_heap.reset_from(&w);
        let shadow_mismatches = run_frame_shadow(&w, &mut par_heap, &shadow_pool);
        if shadow_mismatches != 0 {
            return Err(format!(
                "SHADOW VERIFY FAIL: shadow_mismatches={shadow_mismatches}"
            ));
        }

        Ok((rows, shadow_mismatches))
    }

    pub fn main_cli() -> i32 {
        let mut cfg = BenchConfig::default();
        let mut worker_counts = vec![2usize, 4, 6];
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--frames" => {
                    if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                        cfg.measured_frames = v;
                    }
                }
                "--warmup" => {
                    if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                        cfg.warmup_frames = v;
                    }
                }
                "--deferred" => {
                    if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                        cfg.deferred_slots = v;
                    }
                }
                "--pending" => {
                    if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                        cfg.pending_slots = v;
                    }
                }
                "--workers" => {
                    if let Some(v) = args.next() {
                        let parsed: Vec<usize> = v
                            .split(',')
                            .filter_map(|p| p.trim().parse::<usize>().ok())
                            .filter(|&n| (2..=MAX_WORKERS).contains(&n))
                            .collect();
                        if !parsed.is_empty() {
                            worker_counts = parsed;
                        }
                    }
                }
                _ => {}
            }
        }

        let (rows, shadow_mismatches) = match run_suite(cfg, &worker_counts) {
            Ok(res) => res,
            Err(err) => {
                eprintln!("{err}");
                return 1;
            }
        };

        println!(
            "=== W12-310 parallel_sync_heap_bench (deferred={}, pending={}, warmup={}, frames={}) ===",
            cfg.deferred_slots, cfg.pending_slots, cfg.warmup_frames, cfg.measured_frames
        );
        println!(
            "{:<16} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8}",
            "Config",
            "ord_p50",
            "ord_p90",
            "pend_p50",
            "pend_p90",
            "tot_p50",
            "tot_p90",
            "speedup"
        );
        println!("{}", "-".repeat(104));
        let base_tot = rows[0].total_p50_ms.max(1e-9);
        for r in &rows {
            let speedup = base_tot / r.total_p50_ms.max(1e-9);
            println!(
                "{:<16} | {:>8.3}ms | {:>8.3}ms | {:>8.3}ms | {:>8.3}ms | {:>8.3}ms | {:>8.3}ms | {:>7.2}x",
                r.label,
                r.deferred_p50_ms,
                r.deferred_p90_ms,
                r.pending_p50_ms,
                r.pending_p90_ms,
                r.total_p50_ms,
                r.total_p90_ms,
                speedup,
            );
        }
        println!(
            "VERIFY PASS: 0 diffs across all {} deferred descriptors + {} pending slots + SlotMeta + SlotFacts + fallback order (shadow_mismatches={})",
            cfg.deferred_slots, cfg.pending_slots, shadow_mismatches
        );
        0
    }
}

#[cfg(test)]
#[path = "metal_parallel_sync_heap_tests.rs"]
mod tests;
