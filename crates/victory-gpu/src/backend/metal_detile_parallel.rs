//! `VICTORY_METAL_PARALLEL_DETILE` (W12-299): multithreaded subresource and
//! row-band CPU detiling on a persistent, zero-busy-spin work-stealing pool.
//!
//! Modes:
//! - `0` / unset (default): off — callers use the existing scalar/scoped path.
//! - `1` / `on`: parallel subresource + horizontal row-band / 3D depth-band
//!   detiling across a persistent pool (`metal-detile-1..N`), with the calling
//!   thread participating as worker 0 and small uploads bypassing the pool.
//! - `shadow`: runs both parallel detile and scalar reference `Layout::detile`,
//!   asserting 100% byte-for-byte equality and identical success/error results.
//!
//! Thread count defaults to `min(available_parallelism / 2, 6).max(1)` and can
//! be overridden with `VICTORY_METAL_PARALLEL_DETILE_THREADS`.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use victory_formats::texture::Layout;

/// Total output byte threshold below which detiling runs directly on the
/// calling thread without touching the worker pool.
pub const MIN_POOL_BYTES: usize = 256 << 10;

/// Per-subresource output byte threshold above which a single subresource is
/// split into disjoint row bands (2D/array) or depth-slice bands (3D).
pub const BAND_THRESHOLD_BYTES: usize = 32 << 10;

/// Target output bytes per work-stealing band.
pub const TARGET_BAND_BYTES: usize = 32 << 10;

/// Minimum element rows required before splitting a 2D subresource into bands.
pub const MIN_BAND_ROWS: u32 = 8;

/// Maximum worker threads (including caller) allowed by the pool.
pub const MAX_POOL_THREADS: usize = 16;

/// Runtime mode of `VICTORY_METAL_PARALLEL_DETILE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    On,
    Shadow,
}

impl Mode {
    pub fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Parses `VICTORY_METAL_PARALLEL_DETILE`: `1`/`on` -> `On`, `shadow` ->
/// `Shadow`, anything else (or unset) -> `Off`.
pub fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") => Mode::On,
        Some(v) if v.eq_ignore_ascii_case("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// Process-wide `VICTORY_METAL_PARALLEL_DETILE` mode, read once.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var("VICTORY_METAL_PARALLEL_DETILE").ok().as_deref());
        match m {
            Mode::On => tracing::info!(
                threads = configured_threads(),
                "Metal: parallel subresource+row-band CPU detile enabled (VICTORY_METAL_PARALLEL_DETILE=1)"
            ),
            Mode::Shadow => tracing::info!(
                threads = configured_threads(),
                "Metal: parallel CPU detile shadow verification enabled (VICTORY_METAL_PARALLEL_DETILE=shadow)"
            ),
            Mode::Off => {}
        }
        m
    })
}

/// Parses `VICTORY_METAL_PARALLEL_DETILE_THREADS`, falling back to
/// `min(available_parallelism / 2, 6).max(1)`.
pub fn parse_threads(value: Option<&str>, available: usize) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or_else(|| (available / 2).min(6).max(1))
        .clamp(1, MAX_POOL_THREADS)
}

/// Configured total thread count (caller + background workers), read once.
pub fn configured_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        parse_threads(
            std::env::var("VICTORY_METAL_PARALLEL_DETILE_THREADS").ok().as_deref(),
            avail,
        )
    })
}

/// One subresource to detile into a disjoint slice of a staging linear buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresourceDesc {
    pub mip: u32,
    pub slice: u32,
    pub offset: usize,
    pub row_pitch: usize,
    pub image_pitch: usize,
    pub depth: u32,
}

impl SubresourceDesc {
    /// Total output byte span `[offset .. offset + image_pitch * depth]`.
    #[inline]
    pub fn byte_len(self) -> Option<usize> {
        self.image_pitch.checked_mul(self.depth as usize)
    }

    #[inline]
    pub fn end(self) -> Option<usize> {
        self.offset.checked_add(self.byte_len()?)
    }
}

/// One upload job (a single texture's tiled snapshot + linear output buffer +
/// the subresources that still need CPU detiling).
pub struct UploadJob<'a> {
    pub layout: &'a Layout,
    pub tiled: &'a [u8],
    pub linear: &'a mut [u8],
    pub subresources: &'a [SubresourceDesc],
}

/// Partitions `0..total` into `num_bands.clamp(1, total)` contiguous,
/// non-empty, load-balanced ranges whose union is exact `0..total`.
pub fn partition_range(total: u32, num_bands: u32) -> impl Iterator<Item = Range<u32>> {
    let bands = if total == 0 { 0 } else { num_bands.clamp(1, total) };
    let base = total.checked_div(bands).unwrap_or(0);
    let rem = total.checked_rem(bands).unwrap_or(0);
    (0..bands).map(move |i| {
        let start = i * base + i.min(rem);
        let end = start + base + u32::from(i < rem);
        start..end
    })
}

/// Computes the band count for a 2D subresource (`depth == 1`).
pub fn bands_for_2d(sub_bytes: usize, height: u32, threads: usize) -> u32 {
    if threads <= 1 || sub_bytes < BAND_THRESHOLD_BYTES || height < MIN_BAND_ROWS {
        return 1;
    }
    let max_bands = ((threads * 4) as u32).min(height / 4).max(1);
    let want = (sub_bytes / TARGET_BAND_BYTES).max(1) as u32;
    want.clamp(1, max_bands)
}

/// Computes the band count for a 3D subresource (`depth > 1`).
pub fn bands_for_3d(sub_bytes: usize, depth: u32, threads: usize) -> u32 {
    if threads <= 1 || sub_bytes < BAND_THRESHOLD_BYTES || depth <= 1 {
        return 1;
    }
    let max_bands = ((threads * 4) as u32).min(depth).max(1);
    let want = (sub_bytes / TARGET_BAND_BYTES).max(1) as u32;
    want.clamp(1, max_bands)
}

/// One work-stealing unit: a strictly disjoint mutable output subslice of one
/// subresource band.
struct DetileTask {
    layout: *const Layout,
    tiled_ptr: *const u8,
    tiled_len: usize,
    linear_ptr: *mut u8,
    linear_len: usize,
    mip: u32,
    slice: u32,
    z_start: u32,
    z_end: u32,
    y_start: u32,
    y_end: u32,
    row_pitch: usize,
    depth_pitch: usize,
    upload_idx: usize,
}

// SAFETY: `layout` and `tiled` are immutable borrows alive for the entire
// synchronous `execute` call; `linear` is a uniquely owned, strictly disjoint
// mutable slice constructed via safe `split_at_mut`, also alive until every
// worker finishes (`BatchGuard::drop`).
unsafe impl Send for DetileTask {}
unsafe impl Sync for DetileTask {}

#[derive(Clone, Copy)]
struct SharedBatch {
    tasks_ptr: *const DetileTask,
    tasks_len: usize,
    ok_flags_ptr: *const AtomicBool,
    ok_flags_len: usize,
}

// SAFETY: pointers are valid only while `BatchGuard` is alive on the caller's
// stack and `active_workers > 0`.
unsafe impl Send for SharedBatch {}

struct PoolInner {
    generation: u64,
    shutdown: bool,
    active_workers: usize,
    pending_wakes: usize,
    batch: Option<SharedBatch>,
}

struct PoolState {
    mutex: Mutex<PoolInner>,
    wake_cv: Condvar,
    done_cv: Condvar,
    next_task: AtomicUsize,
    panicked: AtomicBool,
}

/// Persistent, zero-busy-spin work-stealing pool for CPU texture detiling.
///
/// Background workers sleep on a `Condvar` (0% CPU when idle). The calling
/// thread always participates as worker 0.
pub struct DetilePool {
    dispatch_lock: Mutex<()>,
    state: Arc<PoolState>,
    worker_count: usize,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl DetilePool {
    /// Creates a pool with `total_threads` threads (including the caller:
    /// `total_threads - 1` background workers).
    pub fn new(total_threads: usize) -> Self {
        let total = total_threads.clamp(1, MAX_POOL_THREADS);
        let state = Arc::new(PoolState {
            mutex: Mutex::new(PoolInner {
                generation: 0,
                shutdown: false,
                active_workers: 0,
                pending_wakes: 0,
                batch: None,
            }),
            wake_cv: Condvar::new(),
            done_cv: Condvar::new(),
            next_task: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        let mut threads = Vec::with_capacity(total.saturating_sub(1));
        for idx in 1..total {
            let worker_state = Arc::clone(&state);
            let name = format!("metal-detile-{idx}");
            if let Ok(handle) = std::thread::Builder::new().name(name).spawn(move || {
                worker_loop(worker_state);
            }) {
                threads.push(handle);
            }
        }
        let worker_count = threads.len();
        Self {
            dispatch_lock: Mutex::new(()),
            state,
            worker_count,
            threads,
        }
    }

    /// Total threads participating in work (caller + live background workers).
    pub fn threads(&self) -> usize {
        self.worker_count + 1
    }

    /// Runs all `tasks` to completion across worker threads + caller.
    ///
    /// Guarantees every worker has finished touching `tasks` and `ok_flags`
    /// before returning, even if a task panics.
    fn execute(&self, tasks: &[DetileTask], ok_flags: &[AtomicBool]) {
        if tasks.is_empty() {
            return;
        }
        if tasks.len() == 1 || self.worker_count == 0 {
            for task in tasks {
                run_task(task, ok_flags);
            }
            return;
        }

        let _dispatch = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.state.next_task.store(0, Ordering::Relaxed);
        self.state.panicked.store(false, Ordering::Relaxed);

        let wake = self.worker_count.min(tasks.len() - 1);
        {
            let mut inner = self.state.mutex.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert_eq!(inner.active_workers, 0);
            inner.batch = Some(SharedBatch {
                tasks_ptr: tasks.as_ptr(),
                tasks_len: tasks.len(),
                ok_flags_ptr: ok_flags.as_ptr(),
                ok_flags_len: ok_flags.len(),
            });
            inner.active_workers = wake;
            inner.pending_wakes = wake;
            inner.generation = inner.generation.wrapping_add(1);
            if wake == self.worker_count {
                self.state.wake_cv.notify_all();
            } else {
                for _ in 0..wake {
                    self.state.wake_cv.notify_one();
                }
            }
        }

        // Guard guarantees all background workers finish and `inner.batch` is
        // cleared before `tasks` and `ok_flags` can be dropped.
        struct BatchGuard<'a> {
            state: &'a PoolState,
        }
        impl Drop for BatchGuard<'_> {
            fn drop(&mut self) {
                let mut inner = self.state.mutex.lock().unwrap_or_else(|e| e.into_inner());
                while inner.active_workers > 0 {
                    inner = self.state.done_cv.wait(inner).unwrap_or_else(|e| e.into_inner());
                }
                inner.batch = None;
            }
        }

        let _guard = BatchGuard { state: &self.state };
        drain_tasks(tasks, ok_flags, &self.state.next_task);
        drop(_guard);

        if self.state.panicked.load(Ordering::Acquire) {
            panic!("metal_detile_parallel: worker thread panicked");
        }
    }

    /// Detiles a single texture upload's CPU subresources in parallel on this pool.
    pub fn detile_upload(
        &self,
        layout: &Layout,
        tiled: &[u8],
        linear: &mut [u8],
        subresources: &[SubresourceDesc],
    ) -> bool {
        let mut job = [UploadJob {
            layout,
            tiled,
            linear,
            subresources,
        }];
        let results = self.detile_batch(&mut job);
        results[0]
    }

    /// Detiles a batch of texture uploads in a single flattened work-stealing
    /// wave on this pool, returning one `bool` per upload (`true` iff every
    /// subresource succeeded).
    pub fn detile_batch(&self, jobs: &mut [UploadJob<'_>]) -> Vec<bool> {
        if jobs.is_empty() {
            return Vec::new();
        }
        let threads = self.threads();
        let total_bytes: usize = jobs
            .iter()
            .flat_map(|j| j.subresources.iter())
            .filter_map(|s| s.byte_len())
            .fold(0usize, usize::saturating_add);

        if threads <= 1 || total_bytes < MIN_POOL_BYTES {
            return jobs
                .iter_mut()
                .map(|job| detile_upload_scalar(job.layout, job.tiled, job.linear, job.subresources))
                .collect();
        }

        let ok_flags: Vec<AtomicBool> = (0..jobs.len()).map(|_| AtomicBool::new(true)).collect();
        let mut tasks = Vec::with_capacity(jobs.iter().map(|j| j.subresources.len()).sum::<usize>().max(1));

        for (upload_idx, job) in jobs.iter_mut().enumerate() {
            if !push_upload_tasks(upload_idx, job, threads, &mut tasks) {
                ok_flags[upload_idx].store(false, Ordering::Relaxed);
            }
        }

        self.execute(&tasks, &ok_flags);
        ok_flags.into_iter().map(|f| f.load(Ordering::Acquire)).collect()
    }
}

impl Drop for DetilePool {
    fn drop(&mut self) {
        {
            let mut inner = self.state.mutex.lock().unwrap_or_else(|e| e.into_inner());
            inner.shutdown = true;
            self.state.wake_cv.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(state: Arc<PoolState>) {
    let mut seen_gen = 0u64;
    loop {
        let batch = {
            let mut inner = state.mutex.lock().unwrap_or_else(|e| e.into_inner());
            while (inner.generation == seen_gen || inner.pending_wakes == 0) && !inner.shutdown {
                inner = state.wake_cv.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
            if inner.shutdown {
                return;
            }
            inner.pending_wakes -= 1;
            seen_gen = inner.generation;
            inner.batch
        };
        if let Some(batch) = batch {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: `BatchGuard` guarantees `tasks` and `ok_flags` stay
                // alive until `active_workers` drops to 0.
                let tasks = unsafe { std::slice::from_raw_parts(batch.tasks_ptr, batch.tasks_len) };
                let ok_flags = unsafe { std::slice::from_raw_parts(batch.ok_flags_ptr, batch.ok_flags_len) };
                drain_tasks(tasks, ok_flags, &state.next_task);
            }));
            if res.is_err() {
                state.panicked.store(true, Ordering::Release);
            }
        }
        let mut inner = state.mutex.lock().unwrap_or_else(|e| e.into_inner());
        inner.active_workers -= 1;
        if inner.active_workers == 0 {
            state.done_cv.notify_one();
        }
    }
}

#[inline]
fn drain_tasks(tasks: &[DetileTask], ok_flags: &[AtomicBool], next_task: &AtomicUsize) {
    loop {
        let idx = next_task.fetch_add(1, Ordering::AcqRel);
        if idx >= tasks.len() {
            break;
        }
        run_task(&tasks[idx], ok_flags);
    }
}

#[inline]
fn run_task(task: &DetileTask, ok_flags: &[AtomicBool]) {
    if !ok_flags[task.upload_idx].load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: `layout` and `tiled` are immutable borrows valid for the batch;
    // `linear` is a uniquely owned, disjoint mutable subslice for this task.
    let (layout, tiled, linear) = unsafe {
        (
            &*task.layout,
            std::slice::from_raw_parts(task.tiled_ptr, task.tiled_len),
            std::slice::from_raw_parts_mut(task.linear_ptr, task.linear_len),
        )
    };
    let ok = layout
        .detile_band(
            tiled,
            task.mip,
            task.slice,
            task.z_start..task.z_end,
            task.y_start..task.y_end,
            linear,
            task.row_pitch,
            task.depth_pitch,
        )
        .is_ok();
    if !ok {
        ok_flags[task.upload_idx].store(false, Ordering::Release);
    }
}

/// Splits `job.linear` into strictly disjoint mutable subslices via safe
/// `split_at_mut` and appends band tasks to `tasks`. Returns `false` if any
/// subresource has out-of-bounds or overlapping linear extents.
fn push_upload_tasks(
    upload_idx: usize,
    job: &mut UploadJob<'_>,
    threads: usize,
    tasks: &mut Vec<DetileTask>,
) -> bool {
    if job.subresources.is_empty() {
        return true;
    }

    // Sort indices by linear offset so we can carve disjoint subslices with
    // safe `split_at_mut` in a single forward pass.
    let mut order: Vec<usize> = (0..job.subresources.len()).collect();
    let already_sorted = job
        .subresources
        .windows(2)
        .all(|w| w[0].offset <= w[1].offset);
    if !already_sorted {
        order.sort_unstable_by_key(|&i| job.subresources[i].offset);
    }

    let mut cursor = 0usize;
    let mut rest: &mut [u8] = job.linear;
    let layout_ptr = job.layout as *const Layout;
    let tiled_ptr = job.tiled.as_ptr();
    let tiled_len = job.tiled.len();

    for idx in order {
        let sub = job.subresources[idx];
        let Some(sub_len) = sub.byte_len() else {
            return false;
        };
        let Some(end) = sub.offset.checked_add(sub_len) else {
            return false;
        };
        if sub.offset < cursor || end > cursor + rest.len() {
            return false;
        }
        let skip = sub.offset - cursor;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (sub_slice, tail) = after_skip.split_at_mut(sub_len);
        cursor = end;
        rest = tail;

        let Some(mip) = job.layout.mips.get(sub.mip as usize) else {
            // Invalid mip: emit 1 task so `detile_band` returns Err(Invalid).
            tasks.push(DetileTask {
                layout: layout_ptr,
                tiled_ptr,
                tiled_len,
                linear_ptr: sub_slice.as_mut_ptr(),
                linear_len: sub_slice.len(),
                mip: sub.mip,
                slice: sub.slice,
                z_start: 0,
                z_end: 1,
                y_start: 0,
                y_end: 1,
                row_pitch: sub.row_pitch,
                depth_pitch: sub.image_pitch,
                upload_idx,
            });
            continue;
        };

        if mip.depth > 1 {
            let num_bands = bands_for_3d(sub_len, mip.depth, threads);
            let can_split = num_bands > 1
                && (mip.depth as usize)
                    .checked_mul(sub.image_pitch)
                    .is_some_and(|need| need <= sub_slice.len());
            if can_split {
                let mut z_rest = sub_slice;
                let bands: Vec<Range<u32>> = partition_range(mip.depth, num_bands).collect();
                let last_idx = bands.len() - 1;
                for (bi, zr) in bands.into_iter().enumerate() {
                    let band_slice = if bi == last_idx {
                        std::mem::take(&mut z_rest)
                    } else {
                        let take = (zr.end - zr.start) as usize * sub.image_pitch;
                        let (head, tail) = std::mem::take(&mut z_rest).split_at_mut(take);
                        z_rest = tail;
                        head
                    };
                    tasks.push(DetileTask {
                        layout: layout_ptr,
                        tiled_ptr,
                        tiled_len,
                        linear_ptr: band_slice.as_mut_ptr(),
                        linear_len: band_slice.len(),
                        mip: sub.mip,
                        slice: sub.slice,
                        z_start: zr.start,
                        z_end: zr.end,
                        y_start: 0,
                        y_end: mip.height,
                        row_pitch: sub.row_pitch,
                        depth_pitch: sub.image_pitch,
                        upload_idx,
                    });
                }
            } else {
                tasks.push(DetileTask {
                    layout: layout_ptr,
                    tiled_ptr,
                    tiled_len,
                    linear_ptr: sub_slice.as_mut_ptr(),
                    linear_len: sub_slice.len(),
                    mip: sub.mip,
                    slice: sub.slice,
                    z_start: 0,
                    z_end: mip.depth,
                    y_start: 0,
                    y_end: mip.height,
                    row_pitch: sub.row_pitch,
                    depth_pitch: sub.image_pitch,
                    upload_idx,
                });
            }
        } else {
            let num_bands = bands_for_2d(sub_len, mip.height, threads);
            let can_split = num_bands > 1
                && (mip.height as usize)
                    .checked_mul(sub.row_pitch)
                    .is_some_and(|need| need <= sub_slice.len());
            if can_split {
                let mut y_rest = sub_slice;
                let bands: Vec<Range<u32>> = partition_range(mip.height, num_bands).collect();
                let last_idx = bands.len() - 1;
                for (bi, yr) in bands.into_iter().enumerate() {
                    let band_slice = if bi == last_idx {
                        std::mem::take(&mut y_rest)
                    } else {
                        let take = (yr.end - yr.start) as usize * sub.row_pitch;
                        let (head, tail) = std::mem::take(&mut y_rest).split_at_mut(take);
                        y_rest = tail;
                        head
                    };
                    tasks.push(DetileTask {
                        layout: layout_ptr,
                        tiled_ptr,
                        tiled_len,
                        linear_ptr: band_slice.as_mut_ptr(),
                        linear_len: band_slice.len(),
                        mip: sub.mip,
                        slice: sub.slice,
                        z_start: 0,
                        z_end: 1,
                        y_start: yr.start,
                        y_end: yr.end,
                        row_pitch: sub.row_pitch,
                        depth_pitch: sub.image_pitch,
                        upload_idx,
                    });
                }
            } else {
                tasks.push(DetileTask {
                    layout: layout_ptr,
                    tiled_ptr,
                    tiled_len,
                    linear_ptr: sub_slice.as_mut_ptr(),
                    linear_len: sub_slice.len(),
                    mip: sub.mip,
                    slice: sub.slice,
                    z_start: 0,
                    z_end: 1,
                    y_start: 0,
                    y_end: mip.height,
                    row_pitch: sub.row_pitch,
                    depth_pitch: sub.image_pitch,
                    upload_idx,
                });
            }
        }
    }
    true
}

/// Scalar reference implementation matching the original `TextureUpload::detile_on_cpu`.
pub fn detile_upload_scalar(
    layout: &Layout,
    tiled: &[u8],
    linear: &mut [u8],
    subresources: &[SubresourceDesc],
) -> bool {
    subresources.iter().all(|sub| {
        let Some(end) = sub.end() else { return false };
        if end > linear.len() {
            return false;
        }
        layout
            .detile(
                tiled,
                sub.mip,
                sub.slice,
                &mut linear[sub.offset..end],
                sub.row_pitch,
                sub.image_pitch,
            )
            .is_ok()
    })
}

/// Global lazily-initialized persistent pool.
pub fn global_pool() -> &'static DetilePool {
    static POOL: OnceLock<DetilePool> = OnceLock::new();
    POOL.get_or_init(|| DetilePool::new(configured_threads()))
}

/// Shadow-verified single-upload detile: runs parallel detile into `linear`
/// AND scalar reference into a scratch buffer, asserting byte-for-byte parity.
pub fn detile_upload_shadow(
    pool: &DetilePool,
    layout: &Layout,
    tiled: &[u8],
    linear: &mut [u8],
    subresources: &[SubresourceDesc],
) -> bool {
    let mut reference = linear.to_vec();
    let par_ok = pool.detile_upload(layout, tiled, linear, subresources);
    let ref_ok = detile_upload_scalar(layout, tiled, &mut reference, subresources);
    assert_eq!(
        par_ok, ref_ok,
        "VICTORY_METAL_PARALLEL_DETILE=shadow: result mismatch (parallel={par_ok}, scalar={ref_ok})"
    );
    if ref_ok {
        for sub in subresources {
            if let Some(end) = sub.end() && end <= linear.len() {
                assert_eq!(
                    &linear[sub.offset..end],
                    &reference[sub.offset..end],
                    "VICTORY_METAL_PARALLEL_DETILE=shadow: byte mismatch at mip={} slice={} offset={}..{}",
                    sub.mip, sub.slice, sub.offset, end
                );
            }
        }
    }
    par_ok
}

/// Production entry point for a single upload (inline `stage_texture`),
/// honoring `VICTORY_METAL_PARALLEL_DETILE`.
pub fn detile_upload_with_mode(
    mode: Mode,
    layout: &Layout,
    tiled: &[u8],
    linear: &mut [u8],
    subresources: &[SubresourceDesc],
) -> bool {
    match mode {
        Mode::Off => detile_upload_scalar(layout, tiled, linear, subresources),
        Mode::On => global_pool().detile_upload(layout, tiled, linear, subresources),
        Mode::Shadow => detile_upload_shadow(global_pool(), layout, tiled, linear, subresources),
    }
}

/// Production entry point for a batch of uploads (`UploadBatch::detile`),
/// honoring `VICTORY_METAL_PARALLEL_DETILE`.
pub fn detile_batch_with_mode(mode: Mode, jobs: &mut [UploadJob<'_>]) -> Vec<bool> {
    match mode {
        Mode::Off => jobs
            .iter_mut()
            .map(|j| detile_upload_scalar(j.layout, j.tiled, j.linear, j.subresources))
            .collect(),
        Mode::On => global_pool().detile_batch(jobs),
        Mode::Shadow => {
            let pool = global_pool();
            let refs: Vec<Vec<u8>> = jobs.iter().map(|j| j.linear.to_vec()).collect();
            let par_results = pool.detile_batch(jobs);
            for ((job, mut reference), &par_ok) in jobs.iter().zip(refs).zip(&par_results) {
                let ref_ok = detile_upload_scalar(job.layout, job.tiled, &mut reference, job.subresources);
                assert_eq!(
                    par_ok, ref_ok,
                    "VICTORY_METAL_PARALLEL_DETILE=shadow: batch result mismatch (parallel={par_ok}, scalar={ref_ok})"
                );
                if ref_ok {
                    for sub in job.subresources {
                        if let Some(end) = sub.end() && end <= job.linear.len() {
                            assert_eq!(
                                &job.linear[sub.offset..end],
                                &reference[sub.offset..end],
                                "VICTORY_METAL_PARALLEL_DETILE=shadow: batch byte mismatch at mip={} slice={}",
                                sub.mip, sub.slice
                            );
                        }
                    }
                }
            }
            par_results
        }
    }
}

#[cfg(test)]
#[path = "metal_detile_parallel_tests.rs"]
mod tests;
