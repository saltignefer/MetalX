//! Native ray tracing on Metal (M1 step 2c): Track 2's state
//! (`metal_rt_exec`, `metal_rt_heap`) on Track 1's acceleration structures
//! (`victory_metal::accel`).
//!
//! The title thread records the builder's calls (`rt::register_recorder`)
//! into its list as one [`RtRun`] per run, with the title windows its builds
//! read and write resolved there and then: a new window commits residency,
//! which the submit path never does. The submit path runs each run in its
//! command buffer under the RT lock, a leaf (nothing is locked under it):
//! one prepare and one encode crossing, then one blit for the C3 images,
//! the postbuild answers, the C4 slot headers and `contribution[]`, all from
//! this frame's staging partition, so nothing a frame in flight reads
//! changes under it. Its serial comes at commit ([`seal`]); until then what
//! it took is [`UNSEALED`] and never released. Heaps are made on a worker
//! of their own, outside the lock ([`GrowGuard`]).
//!
//! A structure is released only once no address names it, no live top
//! level holds it as an instance ([`Pins`]: Metal's indirect instances name
//! bottom levels by resource id, which the registry does not see) and the
//! command buffer that retired it completed.
//!
//! Off unless `VICTORY_RT=native`, `VICTORY_METAL_NATIVE_RT=1` and a device
//! with row-major instances: then nothing here runs, allocates or locks.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

use super::metal_rt_exec::{Codes, RtState, RunReport, UNSEALED};
use super::metal_rt_heap::{GrowPlan, HeapPool};
use crate::rt::{self, ObjectHandle};
use crate::rt_gpu_sanitize as sanitize;

/// C4: slot 0 (the empty top level) and the top-level slots 1..=8.
pub(crate) const SLOTS: usize = rt::TLAS_SLOTS + 1;
/// `contribution[instance]` entries kept per slot (C4 header +8).
pub(crate) const SLOT_INSTANCES: usize = 1 << 16;
const HEADERS_BYTES: u64 = (SLOTS * rt::SLOT_HEADER_BYTES) as u64;
/// The slot table: the nine headers, then each slot's `contribution[]`.
const SLOT_TABLE_BYTES: u64 = HEADERS_BYTES + (SLOTS * SLOT_INSTANCES * 4) as u64;
/// `VICTORY_RT_SCRATCH_MB` (three frame partitions).
pub(crate) const DEFAULT_SCRATCH_MB: u64 = 192;
/// `VICTORY_RT_STAGING_MB` (likewise).
pub(crate) const DEFAULT_STAGING_MB: u64 = 48;
/// A top-level build names at least one 72-byte instance record (Metal is
/// never asked for 0): room past any staging offset for it.
const STAGING_TAIL: u64 = rt::METAL_INSTANCE_BYTES as u64;

/// A size in MiB from the environment: `> 0`, else `default`.
pub(crate) fn parse_mb(value: Option<&str>, default: u64) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(default)
}

/// Slot `slot`'s header in the slot table.
fn header_at(slot: usize) -> u64 {
    (slot * rt::SLOT_HEADER_BYTES) as u64
}

/// Slot `slot`'s `contribution[]` in the slot table.
fn contributions_at(slot: usize) -> u64 {
    HEADERS_BYTES + (slot * SLOT_INSTANCES * 4) as u64
}

/// `IRRaytracingAccelerationStructureGPUHeader` (64 B, C4): +0
/// accelerationStructureID, +8 addressOfInstanceContributions, +16..64 zero.
pub(crate) fn slot_header(resource_id: u64, contributions_va: u64) -> [u8; rt::SLOT_HEADER_BYTES] {
    let mut h = [0u8; rt::SLOT_HEADER_BYTES];
    h[0..8].copy_from_slice(&resource_id.to_le_bytes());
    h[8..16].copy_from_slice(&contributions_va.to_le_bytes());
    h
}

/// The `maxInstanceCount` a top-level build of `count` instances asks of
/// Metal: never 0 (unproven in `rt_smoke`). Its count buffer still says
/// `count`, so with 0 no record is read; [`STAGING_TAIL`] keeps one there.
pub(crate) fn instance_room(count: u32) -> u32 {
    count.max(1)
}

/// Whether an upload of `len` bytes at staging offset `at` stays inside
/// the `room` the rings hand out (the tail past it is [`STAGING_TAIL`]).
fn upload_fits(at: u64, len: u64, room: u64) -> bool {
    at.checked_add(len).is_some_and(|end| end <= room)
}

/// Default sweep amortization cadence (in frames) when
/// `VICTORY_METAL_RT_SUBMIT_FAST` is on (the default) (still sweeps immediately
/// under heap-pool pressure or TLAS-slot pressure).
const RT_SWEEP_INTERVAL_FRAMES: u64 = 8;

/// Parses `VICTORY_METAL_RT_SUBMIT_FAST`: on when unset or empty (the
/// default) and for `1` / `on` / `true`; `0`, `off` and anything else: off.
pub(crate) fn parse_rt_submit_fast(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return true;
    };
    matches!(raw.trim().to_ascii_lowercase().as_str(), "" | "1" | "on" | "true")
}

/// Cached process-wide `VICTORY_METAL_RT_SUBMIT_FAST` flag (default `true`).
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn rt_submit_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_rt_submit_fast(std::env::var("VICTORY_METAL_RT_SUBMIT_FAST").ok().as_deref()))
}

/// Whether `RtNative::execute` should run `state.sweep` before executing a run.
/// When `fast` is `false`, preserves exact every-frame sweep behavior.
/// When `fast` is `true`, amortizes full registry canary scans to once every
/// [`RT_SWEEP_INTERVAL_FRAMES`] frames unless `pool_pressure` or
/// `tlas_pressure` demands an immediate sweep.
#[inline]
fn should_run_sweep(
    fast: bool,
    frames_since_sweep: u64,
    pool_pressure: bool,
    tlas_pressure: bool,
) -> bool {
    !fast || pool_pressure || tlas_pressure || frames_since_sweep >= RT_SWEEP_INTERVAL_FRAMES
}

/// Whether `commands` builds or copies a top-level AS at an address that does
/// not currently hold a valid-slotted top-level entry in `state`.
fn run_has_new_tlas(state: &RtState, commands: &[rt::Command]) -> bool {
    commands.iter().any(|c| match c {
        rt::Command::Build(b) if matches!(b.inputs, rt::Inputs::Instances { .. }) => {
            state.registry.get(b.dest).is_none_or(|e| e.kind != rt::Kind::Top || e.slot == 0)
        }
        rt::Command::Copy(copy) => {
            state.registry.get(copy.src).is_some_and(|e| e.kind == rt::Kind::Top)
                && state.registry.get(copy.dst).is_none_or(|e| e.kind != rt::Kind::Top || e.slot == 0)
        }
        _ => false,
    })
}

/// Evaluates [`should_run_sweep`] against live `state` and upcoming `commands`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn should_sweep_for_run(
    fast: bool,
    frames_since_sweep: u64,
    state: &RtState,
    commands: &[rt::Command],
) -> bool {
    let pool_pressure = state.pool.wants_heap()
        || state.pool.current().is_none()
        || state.pool.is_starved_or_near_full();
    let tlas_pressure = !state.registry.has_free_tlas_slot() || run_has_new_tlas(state, commands);
    should_run_sweep(fast, frames_since_sweep, pool_pressure, tlas_pressure)
}

/// Streams Metal instance records to resolve bottom-level `ObjectHandle`s for
/// `Pins::built_top` without allocating an intermediate `Vec<u64>`.
/// When `dedup` is `true` (`VICTORY_METAL_RT_SUBMIT_FAST=1`), deduplicates
/// `ObjectHandle`s so `Pins` does O(unique BLAS) instead of O(total instances)
/// HashMap work per TLAS build/retire (identical liveness semantics).
fn collect_tlas_kids(
    records: &[u8],
    count: u32,
    dedup: bool,
    mut lookup: impl FnMut(u64) -> Option<ObjectHandle>,
) -> Vec<ObjectHandle> {
    let mut kids: Vec<ObjectHandle> = records
        .chunks_exact(rt::METAL_INSTANCE_BYTES)
        .take(count as usize)
        .filter_map(|r| {
            let rid = u64::from_le_bytes(r[64..72].try_into().expect("8 bytes"));
            (rid != 0).then(|| lookup(rid)).flatten()
        })
        .collect();
    if dedup {
        kids.sort_unstable();
        kids.dedup();
    }
    kids
}

/// The resource ids of the bottom levels `count` Metal instance records
/// name (0 for an invisible instance: no bottom level of ours).
#[cfg(test)]
fn instance_resource_ids(records: &[u8], count: u32) -> Vec<u64> {
    records
        .chunks_exact(rt::METAL_INSTANCE_BYTES)
        .take(count as usize)
        .map(|r| u64::from_le_bytes(r[64..72].try_into().expect("8 bytes")))
        .collect()
}

/// Encoders a run may make: one AS encoder plus one per split (at most two
/// per build), a vertex rebase blit, and a publication blit.
fn encoder_bound(builds: u32) -> usize {
    (2 * builds as usize + 3).min(64)
}

/// Bytes of one index of C1's `index_type` (0: none).
fn index_bytes(index_type: u16) -> u64 {
    match index_type {
        1 => 2,
        2 => 4,
        _ => 0,
    }
}

/// Whether `offset` is a multiple of every non-zero `of`.
fn aligned(offset: u64, of: &[u64]) -> bool {
    of.iter().all(|&a| a == 0 || offset % a == 0)
}

/// Physical extent of a single no-copy region. Apple Silicon uses 16 KiB
/// VM pages, also a multiple of the Intel Mac page size.
const WRAP_PAGE: u64 = 16 * 1024;
fn wrap_bytes(logical: u64) -> Option<u64> {
    logical.checked_next_multiple_of(WRAP_PAGE).filter(|&bytes| bytes != 0)
}

/// Each of `slots` RT scratch buffers: `total` split evenly, rounded up to
/// [`WRAP_PAGE`]. One slot: `total` (a whole number of MiB).
fn scratch_slot_bytes(total: u64, slots: usize) -> Option<u64> {
    total.div_ceil(slots.max(1) as u64).checked_next_multiple_of(WRAP_PAGE)
}

/// The RT scratch buffers (`VICTORY_RT_SCRATCH_SLOTS`): the ring
/// `state.scratch[i]` indexes buffer `i`.
pub(crate) struct ScratchSlots<B> {
    slots: Vec<B>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl<B> ScratchSlots<B> {
    /// `count` buffers from `make`; `None` if one is refused.
    pub(crate) fn new(count: usize, make: impl FnMut(usize) -> Option<B>) -> Option<Self> {
        let slots = (0..count.max(1)).map(make).collect::<Option<Vec<_>>>()?;
        Some(Self { slots })
    }

    /// The buffer of [`rt::Op::scratch_slot`].
    pub(crate) fn get(&self, slot: u8) -> Option<&B> {
        self.slots.get(usize::from(slot))
    }

    fn first(&self) -> &B {
        &self.slots[0]
    }

    fn iter(&self) -> impl Iterator<Item = &B> {
        self.slots.iter()
    }

    /// What an AS encoder of the run makes resident (`useResources`): every
    /// scratch buffer, then `staging`.
    pub(crate) fn uses(&self, handle: impl Fn(&B) -> u64, staging: u64) -> Vec<u64> {
        self.slots.iter().map(handle).chain([staging]).collect()
    }
}

/// A slot's header and contributions share one staging reservation. Until
/// both fit, the only safe header for this slot is the permanent empty TLAS.
fn slot_upload(rid: u64, contributions_va: u64, contributions: &[u32]) -> Option<Vec<u8>> {
    if rid == 0 || contributions.len() > SLOT_INSTANCES {
        return None;
    }
    let mut bytes = Vec::with_capacity(rt::SLOT_HEADER_BYTES + contributions.len() * 4);
    bytes.extend(slot_header(rid, contributions_va));
    bytes.extend(contributions.iter().flat_map(|c| c.to_le_bytes()));
    Some(bytes)
}

/// The AS descriptor can point directly into the title buffer only at a
/// multiple of both the platform alignment and the effective vertex stride.
fn vertex_alignment(stride: u32, platform: u64) -> Option<u64> {
    let stride = u64::from(stride);
    let (mut a, mut b) = (stride, platform);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    stride.checked_div(a)?.checked_mul(platform).filter(|&align| align != 0)
}

/// What the bridge did beyond Track 2's [`RunReport`].
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BridgeReport {
    /// Builds into an object prepared with another usage (after A1 a guard).
    pub usage_refusals: u32,
    /// Geometries whose windows the run does not hold (or no longer aligned).
    pub unwindowed_geometries: u32,
    /// Title writes outside the run's windows: not written (H13).
    pub unwindowed_writes: u32,
    pub staging_overflows: u32,
    /// Slots with more instances than [`SLOT_INSTANCES`].
    pub truncated_contributions: u32,
    /// Objects a prepare made that no build took.
    pub orphans: u32,
    /// Copies the blit could not take.
    pub lost_copies: u32,
}

/// Saturating: `total` is the device's lifetime.
fn add_run(total: &mut RunReport, r: &RunReport) {
    total.builds = total.builds.saturating_add(r.builds);
    total.refits = total.refits.saturating_add(r.refits);
    total.made = total.made.saturating_add(r.made);
    total.deferred = total.deferred.saturating_add(r.deferred);
    total.copies = total.copies.saturating_add(r.copies);
    total.phases = total.phases.saturating_add(r.phases);
    total.ops = total.ops.saturating_add(r.ops);
    total.encodes = total.encodes.saturating_add(r.encodes);
    total.writes = total.writes.saturating_add(r.writes);
    total.refused_writes = total.refused_writes.saturating_add(r.refused_writes);
    total.skipped_geometries = total.skipped_geometries.saturating_add(r.skipped_geometries);
    total.skips.add(&r.skips);
    total.missing_bottom = total.missing_bottom.saturating_add(r.missing_bottom);
    total.settles = total.settles.saturating_add(r.settles);
    total.unsettled = total.unsettled.saturating_add(r.unsettled);
    total.unreadable_instances = total.unreadable_instances.saturating_add(r.unreadable_instances);
    total.failed_ops = total.failed_ops.saturating_add(r.failed_ops);
    total.stub_copies = total.stub_copies.saturating_add(r.stub_copies);
    total.truncated_copies = total.truncated_copies.saturating_add(r.truncated_copies);
    total.past_window = total.past_window.saturating_add(r.past_window);
    total.refit_rebuilds = total.refit_rebuilds.saturating_add(r.refit_rebuilds);
}

fn tally_codes(total: &mut BTreeMap<u32, u64>, run: &Codes) {
    for (code, n) in run.iter() {
        let total = total.entry(code).or_default();
        *total = total.saturating_add(u64::from(n));
    }
}

/// The most skipped format codes, `code:count` by count: `16:9000,53:4000`
/// (`-` for none).
fn top_codes(codes: &BTreeMap<u32, u64>) -> String {
    let mut top: Vec<(u32, u64)> = codes.iter().map(|(&c, &n)| (c, n)).collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let shown: Vec<String> = top.iter().take(6).map(|(c, n)| format!("{c}:{n}")).collect();
    if shown.is_empty() { "-".to_owned() } else { shown.join(",") }
}

fn add_bridge(total: &mut BridgeReport, r: &BridgeReport) {
    total.usage_refusals += r.usage_refusals;
    total.unwindowed_geometries += r.unwindowed_geometries;
    total.unwindowed_writes += r.unwindowed_writes;
    total.staging_overflows += r.staging_overflows;
    total.truncated_contributions += r.truncated_contributions;
    total.orphans += r.orphans;
    total.lost_copies += r.lost_copies;
}

// ---------------------------------------------------------------------------
// Instance pins (§3.8)
// ---------------------------------------------------------------------------

/// The bottom levels each live top level holds as instances: Metal's
/// indirect instances name them by resource id, which the registry's
/// address references do not see. A bottom level retired while pinned is a
/// zombie until the top level is rebuilt without it (and that command
/// buffer completed) or retires itself.
#[derive(Default, Debug)]
pub(crate) struct Pins {
    /// Top level → the bottom levels of its last encoded build.
    children: HashMap<ObjectHandle, Vec<ObjectHandle>>,
    count: HashMap<ObjectHandle, u32>,
    /// Children of a replaced build, unpinned once `serial` completes.
    unpin: Vec<(u64, Vec<ObjectHandle>)>,
    /// Retired while pinned.
    zombies: HashSet<ObjectHandle>,
}

impl Pins {
    /// `top` was built over `kids` in command buffer `serial`: they are
    /// pinned; the ones of its last build go once `serial` completes.
    pub(crate) fn built_top(&mut self, top: ObjectHandle, kids: Vec<ObjectHandle>, serial: u64) {
        for &kid in &kids {
            *self.count.entry(kid).or_default() += 1;
        }
        if let Some(old) = self.children.insert(top, kids) {
            self.unpin.push((serial, old));
        }
    }

    /// `object` retired and its command buffer completed: true if it can
    /// be released now, false if a live top level holds it (a zombie). A
    /// top level's own children are unpinned at the next [`Pins::completed`].
    pub(crate) fn retired(&mut self, object: ObjectHandle) -> bool {
        if let Some(kids) = self.children.remove(&object) {
            self.unpin.push((0, kids));
        }
        if self.count.get(&object).is_some_and(|&n| n > 0) {
            self.zombies.insert(object);
            return false;
        }
        true
    }

    /// What was pinned with [`UNSEALED`] belongs to command buffer `serial`.
    pub(crate) fn seal(&mut self, serial: u64) {
        for e in self.unpin.iter_mut().filter(|e| e.0 == UNSEALED) {
            e.0 = serial;
        }
    }

    /// Command buffers up to `serial` completed: the zombies no top level
    /// holds any more, to release.
    pub(crate) fn completed(&mut self, serial: u64) -> Vec<ObjectHandle> {
        let (due, kept): (Vec<_>, Vec<_>) = self.unpin.drain(..).partition(|e| e.0 <= serial);
        self.unpin = kept;
        let mut freed = Vec::new();
        for kid in due.into_iter().flat_map(|(_, kids)| kids) {
            let Some(n) = self.count.get_mut(&kid) else { continue };
            *n -= 1;
            if *n == 0 {
                self.count.remove(&kid);
                if self.zombies.remove(&kid) {
                    freed.push(kid);
                }
            }
        }
        freed
    }

    /// Unpins wait for their command buffers.
    pub(crate) fn waiting(&self) -> bool {
        !self.unpin.is_empty()
    }

    pub(crate) fn pinned(&self) -> usize {
        self.count.len()
    }

    pub(crate) fn zombies(&self) -> usize {
        self.zombies.len()
    }
}

// ---------------------------------------------------------------------------
// Heap growth (§3.7)
// ---------------------------------------------------------------------------

/// What owns the pool a [`GrowGuard`] plans on (the bridge's state; a bare
/// [`HeapPool`] in tests).
pub(crate) trait PoolHost {
    type Heap;
    fn pool(&mut self) -> &mut HeapPool;
    /// Keeps the heap made under `key`.
    fn keep(&mut self, key: u64, heap: Self::Heap);
}

impl PoolHost for HeapPool {
    type Heap = ();
    fn pool(&mut self) -> &mut HeapPool {
        self
    }
    fn keep(&mut self, _key: u64, _heap: ()) {}
}

/// The one planned heap, from `plan_grow` to `install_heap`. Whatever
/// happens in between (a refusal, an early return, a panic in Metal), its
/// drop gives the plan back, so the pool's `growing` can never stay set.
/// Never held while the caller holds `lock`.
#[must_use]
pub(crate) struct GrowGuard<'a, T: PoolHost> {
    lock: &'a Mutex<T>,
    plan: Option<GrowPlan>,
}

impl<'a, T: PoolHost> GrowGuard<'a, T> {
    /// Plans under `lock` and releases it before returning: the guard
    /// exists only unlocked.
    pub(crate) fn plan(lock: &'a Mutex<T>) -> Option<Self> {
        let plan = lock.lock().unwrap_or_else(PoisonError::into_inner).pool().plan_grow()?;
        Some(Self { lock, plan: Some(plan) })
    }

    pub(crate) fn plan_ref(&self) -> &GrowPlan {
        self.plan.as_ref().expect("planned until installed")
    }

    /// Locks, keeps the heap, installs it (or gives the plan back on
    /// `None`). True if a heap joined the pool.
    pub(crate) fn install(mut self, made: Option<(u64, T::Heap)>) -> bool {
        let plan = self.plan.take().expect("planned until installed");
        let mut host = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let key = made.as_ref().map(|(k, _)| *k);
        if let Some((k, heap)) = made {
            host.keep(k, heap);
        }
        host.pool().install_heap(plan, key)
    }
}

impl<T: PoolHost> Drop for GrowGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(plan) = self.plan.take() {
            let mut host = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            // growing = false: asked again later.
            let _ = host.pool().install_heap(plan, None);
        }
    }
}

// ---------------------------------------------------------------------------
// Title windows of a run (§3.9)
// ---------------------------------------------------------------------------

/// One title range a run's builds read or write, as a buffer and offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Window<B> {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) buffer: B,
    pub(crate) offset: u64,
}

/// A run's windows by their first address (the longer of two wins).
#[derive(Clone, Debug)]
pub(crate) struct Windows<B> {
    windows: Vec<Window<B>>,
    index: HashMap<u64, usize>,
}

impl<B> Default for Windows<B> {
    fn default() -> Self {
        Self { windows: Vec::new(), index: HashMap::new() }
    }
}

impl<B> Windows<B> {
    pub(crate) fn add(&mut self, w: Window<B>) {
        match self.index.get(&w.va) {
            Some(&i) if self.windows[i].len >= w.len => {}
            Some(&i) => self.windows[i] = w,
            None => {
                self.index.insert(w.va, self.windows.len());
                self.windows.push(w);
            }
        }
    }

    /// `w` in place of any window starting at its address.
    pub(crate) fn replace(&mut self, w: Window<B>) {
        match self.index.get(&w.va) {
            Some(&i) => self.windows[i] = w,
            None => {
                self.index.insert(w.va, self.windows.len());
                self.windows.push(w);
            }
        }
    }

    /// The length of the window starting at `va`.
    pub(crate) fn len_at(&self, va: u64) -> Option<u64> {
        self.index.get(&va).map(|&i| self.windows[i].len)
    }

    /// The bytes a read from `va` finds in the window there: its length,
    /// and no more than `linear` says its buffer holds of the title's bytes
    /// from there now (a refresh may have given it another buffer).
    pub(crate) fn room(&self, va: u64, linear: impl FnOnce(&B, u64, u64) -> u64) -> Option<u64> {
        let w = &self.windows[*self.index.get(&va)?];
        Some(w.len.min(linear(&w.buffer, w.va, w.offset)))
    }

    /// The window starting at `va` holding at least `len` bytes.
    pub(crate) fn find(&self, va: u64, len: u64) -> Option<(&B, u64)> {
        let w = &self.windows[*self.index.get(&va)?];
        (w.len >= len).then_some((&w.buffer, w.offset))
    }

    pub(crate) fn append(&mut self, other: Self) {
        for w in other.windows {
            self.add(w);
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &Window<B>> {
        self.windows.iter()
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Window<B>> {
        self.windows.iter_mut()
    }
}

/// Resolves again, at submission, the destination ranges a run's recording
/// found no window for (`missed`): a range a queue-ordered remap mapped
/// after the title recorded the list. Each one `resolve` finds now replaces
/// whatever window the run held at its address, leaves `missed`, and puts
/// its address in `rebound` (that window is the one mapped at submission);
/// returns how many. Never taken from a window an earlier command of the
/// run recorded at the same address: the title may have mapped that range
/// to other pages since, and the stub belongs where it maps at submission.
/// Without this the run's stub write to that range is dropped (or lands on
/// pages the title no longer names there), and a compacting copy into it
/// is refused and unbinds its destination (`missing_bottom`).
pub(crate) fn rebind_missed<B>(
    windows: &mut Windows<B>,
    missed: &mut Vec<(u64, u64)>,
    rebound: &mut Vec<u64>,
    mut resolve: impl FnMut(u64, u64) -> Option<(B, u64)>,
) -> u32 {
    let before = missed.len();
    missed.retain(|&(va, len)| {
        // As long as what the run already reads or writes from `va`, if it can.
        let held = windows.len_at(va).filter(|&held| held > len);
        let found = held
            .and_then(|held| resolve(va, held).map(|w| (held, w)))
            .or_else(|| resolve(va, len).map(|w| (len, w)));
        match found {
            Some((len, (buffer, offset))) => {
                windows.replace(Window { va, len, buffer, offset });
                if !rebound.contains(&va) {
                    rebound.push(va);
                }
                false
            }
            None => true,
        }
    });
    (before - missed.len()) as u32
}

/// The window a run's write of `len` bytes to `va` goes through. At an
/// address some miss of which is still `missed` (its mapping lock was busy
/// at submission, or nothing maps that much), only a window bound there at
/// submission (`rebound`), as long as it holds `len` bytes: never one an
/// earlier command recorded — the title no longer maps that range to the
/// window's pages. A shorter miss bound at submission still gets its write
/// when a longer one at the same address stays missed.
pub(crate) fn write_window<'a, B>(
    windows: &'a Windows<B>,
    missed: &[(u64, u64)],
    rebound: &[u64],
    va: u64,
    len: u64,
) -> Option<(&'a B, u64)> {
    if missed.iter().any(|&(m, _)| m == va) && !rebound.contains(&va) {
        return None;
    }
    windows.find(va, len)
}

/// Why a kept geometry gets no windows (it is then kept empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unwindowed {
    Missing,
    Misaligned,
}

/// The windows a build of triangles `t` reads: vertices, indices and the
/// transform. A vertex source can be rebased before encoding. Index and
/// transform windows are used directly and must satisfy Metal alignment.
/// What `VICTORY_RT_XBOX_DECODE` decodes (format 16 vertices, format 53
/// indices) Metal reads from staging, not the title: no window for it.
#[cfg(test)]
pub(crate) fn geometry_windows<B>(
    desc: &rt::GeometryDesc,
    align: u64,
    window: impl FnMut(u64, u64) -> Option<(B, u64)>,
) -> Result<Vec<Window<B>>, Unwindowed> {
    geometry_windows_used(desc, None, align, window, |_, _, _| 0)
}

/// [`geometry_windows`] with the vertices the indices name now (`used`,
/// [`crate::rt_xbox_decode::window_vertices`]): the vertex window holds
/// that many when it is past `VertexCount`, and is missing when the title
/// does not map that much.
pub(crate) fn geometry_windows_used<B>(
    desc: &rt::GeometryDesc,
    used: Option<u32>,
    align: u64,
    mut window: impl FnMut(u64, u64) -> Option<(B, u64)>,
    room: impl Fn(&B, u64, u64) -> u64,
) -> Result<Vec<Window<B>>, Unwindowed> {
    if desc.triangle_count == 0 {
        return Ok(Vec::new());
    }
    let index = if desc.xbox.meshlet() { 0 } else { index_bytes(desc.index_type) };
    let mut windows = Vec::with_capacity(3);
    if !desc.xbox.q16 {
        let plain = desc.vertex_bytes().ok_or(Unwindowed::Missing)?;
        // Past `VertexCount` the plan needs every vertex the indices name:
        // `VertexCount`'s window would only fail the run at its resolve.
        let len = match used.filter(|&u| u > desc.vertex_count) {
            Some(u) => desc.vertex_bytes_for(u).ok_or(Unwindowed::Missing)?,
            None => plain,
        };
        let (buffer, offset) = window(desc.vertex_va, len).ok_or(Unwindowed::Missing)?;
        // Decoded (`VICTORY_RT_XBOX_DECODE`): as far as the buffer holds
        // the title's bytes from `vertex_va` on (`room`), so indices that
        // name more by the plan still find their vertices in it.
        let len = if desc.xbox.on { len.max(room(&buffer, desc.vertex_va, offset)) } else { len };
        // This is a source window, even when the stride or platform alignment
        // requires rebasing. Only the resolved descriptor is handed to Metal.
        windows.push(Window { va: desc.vertex_va, len, buffer, offset });
    }
    let mut ranges = Vec::with_capacity(2);
    if index != 0 {
        ranges.push((desc.index_va, u64::from(desc.triangle_count) * 3 * index, index));
    }
    if desc.transform_va != 0 {
        ranges.push((desc.transform_va, 48, 4));
    }
    for (va, len, size) in ranges {
        let (buffer, offset) = window(va, len).ok_or(Unwindowed::Missing)?;
        if !aligned(offset, &[align, size]) {
            return Err(Unwindowed::Misaligned);
        }
        windows.push(Window { va, len, buffer, offset });
    }
    Ok(windows)
}

#[derive(Debug, PartialEq)]
enum VertexBuffer<'run, B> {
    Title(&'run B, u64),
    Staging(u64),
}

struct VertexCopy<'run, B> {
    buffer: &'run B,
    source: u64,
    destination: u64,
    bytes: u64,
}

// One copy per (guest VA, byte extent, required alignment) in this run.
// Geometries often share one vertex stream and select different indices.
type VertexCopies<'run, B> = HashMap<(u64, u64, u64), VertexCopy<'run, B>>;

/// Resolve after remap. The source interval must fit in the recorded
/// window and the actual buffer. A GPU copy preserves earlier GPU writes.
fn vertex_window<'run, B>(
    windows: &'run Windows<B>, g: &rt::GeometryDesc, platform: u64,
    buffer_len: impl FnOnce(&B) -> u64, copies: &mut VertexCopies<'run, B>,
    stage: &mut dyn FnMut(u64, u64) -> Option<u64>,
) -> Option<VertexBuffer<'run, B>> {
    let bytes = g.vertex_bytes()?;
    let (buffer, source) = windows.find(g.vertex_va, bytes)?;
    if !upload_fits(source, bytes, buffer_len(buffer)) {
        return None;
    }
    let align = vertex_alignment(g.vertex_stride, platform)?;
    if source.is_multiple_of(align) {
        return Some(VertexBuffer::Title(buffer, source));
    }
    let copy = match copies.entry((g.vertex_va, bytes, align)) {
        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(VertexCopy { buffer, source, destination: stage(bytes, align)?, bytes })
        }
    };
    Some(VertexBuffer::Staging(copy.destination))
}

/// Sanitized packed-vertex staging offsets within one resolve pass, keyed by
/// `(vertex_va, vertex_count, vertex_stride)` for indexed geometries.
#[cfg_attr(not(windows), allow(dead_code))]
type SanitizeVertexCache = HashMap<(u64, u32, u32), u64>;

#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StagedSanitize {
    vertex_offset: u64,
    index_offset: u64,
    reused_vertices: bool,
}

/// Allocate staging copies for one sanitized geometry under `1`.
/// Indexed geometries sharing `(vertex_va, vertex_count, vertex_stride)` reuse
/// one packed-vertex staging buffer per resolve pass; unindexed geometries
/// allocate their own.
#[cfg_attr(not(windows), allow(dead_code))]
fn stage_sanitize_copies(
    cache: &mut SanitizeVertexCache,
    vertex_va: u64,
    source: &sanitize::Source,
    align: u64,
    stage: &mut dyn FnMut(u64, u64) -> Option<u64>,
) -> Option<StagedSanitize> {
    let v_align = vertex_alignment(12, align)?;
    if source.index == sanitize::IndexKind::None {
        let vertex_offset = stage(source.out_vertex_bytes(), v_align)?;
        return Some(StagedSanitize { vertex_offset, index_offset: 0, reused_vertices: false });
    }
    let key = (vertex_va, source.vertex_count, u32::try_from(source.vertex_stride).ok()?);
    let (vertex_offset, reused_vertices) = match cache.get(&key).copied() {
        Some(at) => (at, true),
        None => (stage(source.out_vertex_bytes(), v_align)?, false),
    };
    let index_offset = stage(source.out_index_bytes(), align.max(source.index.bytes()))?;
    if !reused_vertices {
        cache.insert(key, vertex_offset);
    }
    Some(StagedSanitize { vertex_offset, index_offset, reused_vertices })
}

fn slim_needs_downgrade(request: Option<&std::ffi::OsStr>, native: impl FnOnce() -> bool) -> bool {
    request.is_some_and(|v| v == "slim") && !native()
}

fn require_native_order(
    mode: rt::Mode,
    renders: impl FnOnce() -> bool,
    has_memory_order: impl FnOnce() -> bool,
) -> Result<(), Option<&'static str>> {
    if mode != rt::Mode::Native {
        return Err(None);
    }
    if !renders() {
        return Err(Some("needs VICTORY_METAL=render"));
    }
    if !has_memory_order() {
        return Err(Some("no shared event for ordering acceleration structure encoders"));
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) use native::{RtRun, active, configure_lift, note_dest_rebinds, probe_slots, reclaim, seal, slot_entries, start, tlas_rows, tracing_now, use_set};

/// The heap slot of RT slot 0 in a title view heap of `count` slots (the
/// `USER_RT_BASE` word); the nine entries there never move.
pub(crate) fn slot_base(count: u32) -> Option<u32> {
    super::metal_memory::HeapLayout::new(count, super::metal_views::HALF_TWINS).map(|l| l.rt().start)
}

#[cfg(windows)]
pub(crate) mod native {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, OnceLock};
    use std::time::Duration;

    use victory_metal::accel::{self, AccelerationStructure, Fence, Geometry, PrepareItem, RtCaps, RtOp};
    use victory_metal::{Buffer, CommandBuffer, Compute, ComputePipeline, Device, Heap, Queue, ResidencySet};

    use crate::rt_gpu_sanitize::{self as sanitize, IndexKind, Mode as SanitizeMode};

    use super::super::metal_as_async;
    use super::super::metal_rt_exec::{FastAs, FastTrace, GuestMemory, MAX_SCRATCH_SLOTS, RtState, parse_scratch_slots};
    use super::super::metal_rt_heap::{HeapBackend, make_heap};
    use super::*;
    use crate::rt::{Command, GeometryDesc, Op, Prepare, Prepared, RtBridge};

    // C1/C2 copies against their owner (Track 1).
    const _: () = {
        use victory_metal::accel as a;
        assert!(
            rt::usage::REFIT == a::USAGE_REFIT
                && rt::usage::FAST_BUILD == a::USAGE_FAST_BUILD
                && rt::usage::FAST_TRACE == a::USAGE_FAST_TRACE
        );
        assert!(
            rt::as_kind::BLAS_TRIANGLES == a::Kind::BlasTriangles as u16
                && rt::as_kind::BLAS_BOXES == a::Kind::BlasBoxes as u16
                && rt::as_kind::TLAS_INDIRECT == a::Kind::TlasIndirect as u16
        );
        assert!(
            rt::op_type::BUILD_BLAS == a::OpType::BuildBlas as u16
                && rt::op_type::REFIT_BLAS == a::OpType::RefitBlas as u16
                && rt::op_type::BUILD_TLAS == a::OpType::BuildTlas as u16
                && rt::op_type::SPLIT == a::OpType::Split as u16
        );
        assert!(
            rt::mtl_format::FLOAT3 == a::VERTEX_FLOAT3
                && rt::mtl_format::HALF3 == a::VERTEX_HALF3
                && rt::mtl_format::SHORT3_NORMALIZED == a::VERTEX_SHORT3_NORMALIZED
        );
        assert!(
            rt::instance_flags::TRIANGLE_CULL_DISABLE == a::INSTANCE_DISABLE_TRIANGLE_CULLING
                && rt::instance_flags::TRIANGLE_FRONT_COUNTERCLOCKWISE == a::INSTANCE_FRONT_FACING_WINDING_COUNTER_CLOCKWISE
                && rt::instance_flags::FORCE_OPAQUE == a::INSTANCE_OPAQUE
                && rt::instance_flags::FORCE_NON_OPAQUE == a::INSTANCE_NON_OPAQUE
        );
        assert!(rt::METAL_INSTANCE_BYTES == size_of::<a::IndirectInstance>());
        assert!(
            rt::build_flags::ALLOW_UPDATE == a::D3D12_ALLOW_UPDATE
                && rt::build_flags::PREFER_FAST_TRACE == a::D3D12_PREFER_FAST_TRACE
                && rt::build_flags::PREFER_FAST_BUILD == a::D3D12_PREFER_FAST_BUILD
                && rt::build_flags::PERFORM_UPDATE == a::D3D12_PERFORM_UPDATE
        );
    };

    static NATIVE: OnceLock<Option<RtNative>> = OnceLock::new();
    /// Heap keys (HeapPool's opaque handles), from 1.
    static NEXT_HEAP: AtomicU64 = AtomicU64::new(1);
    /// A run was encoded since the last seal: lets [`seal`] skip the lock.
    static UNSEALED_WORK: AtomicBool = AtomicBool::new(false);
    /// Something waits to be released: lets [`reclaim`] skip the lock.
    static RETIRING: AtomicBool = AtomicBool::new(false);
    /// Recorder counters (the title thread takes no bridge lock).
    static REFUSED_LISTS: AtomicU64 = AtomicU64::new(0);
    static RECORD_UNWINDOWED: AtomicU64 = AtomicU64::new(0);
    static RECORD_MISALIGNED: AtomicU64 = AtomicU64::new(0);
    static RECORD_DEST_MISSES: AtomicU64 = AtomicU64::new(0);
    /// Decoded geometries whose plan named more vertices than the record's
    /// window holds: built empty, the rest of the run goes on.
    static RESOLVE_PAST_WINDOW: AtomicU64 = AtomicU64::new(0);
    /// Of those, resolved again at submission ([`super::rebind_missed`]).
    static SUBMIT_DEST_REBINDS: AtomicU64 = AtomicU64::new(0);

    /// `n` recorded destination misses resolved at submission.
    pub(crate) fn note_dest_rebinds(n: u32) {
        if n != 0 {
            SUBMIT_DEST_REBINDS.fetch_add(u64::from(n), Ordering::Relaxed);
        }
    }
    fn remember_room(rooms: &mut HashMap<u64, u64>, va: u64, room: u64) {
        if room == 1024 {
            rooms.remove(&va);
        } else {
            rooms.insert(va, room);
        }
    }

    /// Non-default compacted sizes for acquiring copy destination windows.
    static COMPACT_ROOMS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

    /// The native ray-tracing state of the device.
    pub(crate) struct RtNative {
        device: Device,
        caps: RtCaps,
        /// The structures' own residency set: heaps join once, when made.
        residency: Arc<ResidencySet>,
        /// The RT lock: a leaf (§9).
        exec: Mutex<Exec>,
        /// Wakes the heap worker.
        wake: Condvar,
        slots: SlotTable,
    }

    struct Exec {
        state: RtState,
        tables: Tables,
        last_frame: u64,
        frames_since_sweep: u64,
        stats: Stats,
    }

    impl PoolHost for Exec {
        type Heap = Heap;
        fn pool(&mut self) -> &mut HeapPool {
            &mut self.state.pool
        }
        fn keep(&mut self, key: u64, heap: Heap) {
            self.tables.heaps.insert(key, heap);
        }
    }

    struct Tables {
        /// Heap key → the heap (`Heap::handle` is not ours to use as a key).
        heaps: HashMap<u64, Heap>,
        /// `AccelerationStructure::handle()` → the owned object; dropping it
        /// releases it.
        objects: HashMap<ObjectHandle, Owned>,
        /// gpuResourceID → handle, for a top level's children.
        by_resource: HashMap<u64, ObjectHandle>,
        pins: Pins,
        /// Made by a prepare and bound to no address: released after `serial`.
        orphans: Vec<(u64, ObjectHandle)>,
        /// `state.scratch` indexes them.
        scratch: ScratchSlots<Staged>,
        /// `state.staging` indexes it (plus [`STAGING_TAIL`]).
        staging: Staged,
        /// For [`Op::Split`].
        fence: Fence,
        /// Slot 0 and the default of every slot.
        _empty: EmptyTop,
        /// Grows with every change to `objects` (`VICTORY_RT_USE_HEAPS`).
        generation: u64,
        /// `VICTORY_RT_USE_HEAPS`: the last [`use_set`] and the
        /// `generation` it was made at.
        use_set: Option<(u64, Arc<crate::rt_use_heaps::UseSet>)>,
        /// `VICTORY_RT_GPU_SANITIZE_VF6` (`None`: off, or its kernels or
        /// record buffer could not be made).
        sanitize: Option<SanitizePass>,
    }

    /// Record slots of `VICTORY_RT_GPU_SANITIZE_VF6`: one per geometry in
    /// flight (32 bytes each).
    const SANITIZE_RECORDS: u32 = 4096;

    /// `VICTORY_RT_GPU_SANITIZE_VF6`: its kernels, the buffer of its records
    /// and which of them wait for their command buffer.
    struct SanitizePass {
        mode: SanitizeMode,
        scan: ComputePipeline,
        write: ComputePipeline,
        records: Staged,
        slots: sanitize::Records<SanitizeMeta>,
        repeats: sanitize::RepeatTracker,
    }

    /// What a record slot was taken for (its log line).
    #[derive(Clone, Copy)]
    struct SanitizeMeta {
        plan_frame: u64,
        object: ObjectHandle,
        tris: u32,
        fixed: bool,
    }

    impl SanitizePass {
        /// Off, or on with its kernels and records; a failure warns and
        /// leaves it off.
        fn make(device: &Device, residency: &Arc<ResidencySet>) -> Option<Self> {
            let mode = sanitize::mode();
            if mode == SanitizeMode::Off {
                return None;
            }
            let pipeline = |name| device.compute_pipeline_msl(sanitize::MSL, name)
                .inspect_err(|error| tracing::warn!(target: "rt", %error, "[vm-rt-gpu-sanitize] kernel unavailable: VICTORY_RT_GPU_SANITIZE_VF6 stays off"))
                .ok();
            let scan = pipeline(sanitize::SCAN_FUNCTION)?;
            let write = pipeline(sanitize::WRITE_FUNCTION)?;
            let records = Staged::new(device, residency, u64::from(SANITIZE_RECORDS) * sanitize::RECORD_BYTES, "rt sanitize records")
                .or_else(|| {
                    tracing::warn!(target: "rt", "[vm-rt-gpu-sanitize] no record buffer: VICTORY_RT_GPU_SANITIZE_VF6 stays off");
                    None
                })?;
            tracing::info!(target: "rt", ?mode, limit = sanitize::LIMIT, records = SANITIZE_RECORDS, "[vm-rt-gpu-sanitize] on");
            Some(Self {
                mode,
                scan,
                write,
                records,
                slots: sanitize::Records::new(SANITIZE_RECORDS),
                repeats: sanitize::RepeatTracker::new(sanitize::REPEAT_TRACKER_CAP),
            })
        }

        /// Records of command buffers up to `completed`, read and freed:
        /// the frame profile's `rt_gpu_bad_tris` and `rt_gpu_bad_geoms`.
        fn completed(&mut self, completed: u64) {
            let Self { records, slots, .. } = self;
            let mut tally = sanitize::Tally::default();
            slots.completed(UNSEALED, completed, |slot, meta| {
                let Some(record) = records.read(sanitize::record_offset(slot), sanitize::RECORD_BYTES).as_deref().and_then(sanitize::Record::from_bytes) else { return };
                sanitize::note_record(&record, meta.plan_frame, meta.object, meta.tris, meta.fixed);
                tally.add(&record);
            });
            use crate::backend::metal_frame_profile::{Counter, count};
            count(Counter::RtGpuBadTris, tally.bad_tris);
            count(Counter::RtGpuBadGeoms, tally.bad_geoms);
        }
    }

    /// One geometry's pass of a run, before its record slot is taken.
    struct SanitizeJob<'run> {
        vertices: &'run Buffer,
        /// Title indices (`None`: staging's, or none).
        indices: Option<&'run Buffer>,
        job: sanitize::Job,
        meta: SanitizeMeta,
        copy_bytes: u64,
        is_build: bool,
        geom_key: sanitize::GeomKey,
        write_gen: u64,
    }

    /// What [`resolve`] needs for `VICTORY_RT_GPU_SANITIZE_VF6`: the mode,
    /// record slots still free for this run, the jobs so far, and what the
    /// next ones are for.
    struct Sanitizing<'run> {
        mode: SanitizeMode,
        room: u32,
        jobs: Vec<SanitizeJob<'run>>,
        vertices: SanitizeVertexCache,
        plan_frame: u64,
        object: ObjectHandle,
        refittable: bool,
        is_build: bool,
    }

    struct Owned {
        object: AccelerationStructure,
        /// What it was prepared with = what every build of it uses (A1).
        usage: u16,
        heap: u64,
        heap_size: u64,
    }

    struct Mapping(*mut std::ffi::c_void);

    impl Drop for Mapping {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: this is the base of the region returned by VirtualAlloc.
            unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
        }
    }

    struct Staged {
        residency: Arc<ResidencySet>,
        buffer: Buffer,
        // Field order releases the no-copy wrapper before its backing.
        mapping: Mapping,
        len: u64,
    }

    // SAFETY: only startup and the RT lock write these owned mappings, in
    // ranges fenced against GPU access.
    unsafe impl Send for Staged {}
    unsafe impl Sync for Staged {}

    impl Drop for Staged {
        fn drop(&mut self) {
            self.residency.remove(&[self.buffer.residency_allocation()]);
        }
    }

    impl Staged {
        fn new(device: &Device, residency: &Arc<ResidencySet>, bytes: u64, label: &'static str) -> Option<Self> {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            let physical = wrap_bytes(bytes)?;
            admit_startup(device, label, physical)?;
            let len = usize::try_from(physical).ok()?;
            // SAFETY: a fresh committed region, owned by Mapping.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if mem.is_null() { return None; }
            let mapping = Mapping(mem);
            if !(mem as u64).is_multiple_of(WRAP_PAGE) { return None; }
            // SAFETY: both ends are VM-page aligned and Mapping outlives the wrapper.
            let buffer = unsafe { device.wrap(mem, physical) }.ok()?;
            #[cfg(windows)]
            let _cause = victory_metal::add_cause(victory_metal::AddCause::RayTracing);
            residency.add_removable(&[buffer.residency_allocation()]);
            Some(Self { buffer, mapping, residency: Arc::clone(residency), len: bytes })
        }

        fn write(&self, at: u64, bytes: &[u8]) -> bool {
            if !upload_fits(at, bytes.len() as u64, self.len) {
                return false;
            }
            // SAFETY: inside the allocation (checked above); the range is
            // this command buffer's alone (the rings' partitions).
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapping.0.cast::<u8>().add(at as usize), bytes.len()) };
            true
        }

        /// `len` bytes at `at`, as the GPU left them (its command buffer completed).
        fn read(&self, at: u64, len: u64) -> Option<Vec<u8>> {
            if !upload_fits(at, len, self.len) {
                return None;
            }
            let mut out = vec![0u8; usize::try_from(len).ok()?];
            // SAFETY: inside the allocation (checked above); the GPU is done with the range.
            unsafe { std::ptr::copy_nonoverlapping(self.mapping.0.cast::<u8>().add(at as usize), out.as_mut_ptr(), out.len()) };
            Some(out)
        }
    }

    /// The C4 slot headers and their `contribution[]` arrays.
    struct SlotTable(Staged);

    impl SlotTable {
        fn header_va(&self, slot: usize) -> u64 {
            self.0.buffer.gpu_address + header_at(slot)
        }

        fn contributions_va(&self, slot: usize) -> u64 {
            self.0.buffer.gpu_address + contributions_at(slot)
        }

        /// Every slot names `resource_id` (before any GPU use).
        fn write_all(&self, resource_id: u64) {
            for k in 0..SLOTS {
                self.0.write(header_at(k), &slot_header(resource_id, self.contributions_va(k)));
            }
        }
    }

    /// One mask-0 instance over a one-triangle bottom level: no ray hits it
    /// (`0 & mask == 0`), which a top level of 0 instances is not proven to
    /// do (H4).
    struct EmptyTop {
        _blas: AccelerationStructure,
        tlas: AccelerationStructure,
    }

    impl EmptyTop {
        /// Built at start on `heap` and waited for; the heap bytes it took.
        fn build(device: &Device, queue: &Queue, heap: &Heap, staging: &Staged, scratch: &Staged, fence: &Fence, align: u64) -> Result<(Self, u64), &'static str> {
            let instance_at = align.max(64);
            let count_at = (instance_at + rt::METAL_INSTANCE_BYTES as u64)
                .checked_next_multiple_of(align.max(4)).ok_or("the empty top level count offset overflows")?;
            let sizing = Geometry {
                vertex_stride: 12,
                vertex_format: accel::VERTEX_FLOAT3,
                triangle_count: 1,
                index_type: accel::INDEX_NONE,
                opaque: 1,
                ..Geometry::default()
            };
            let mut items = [
                PrepareItem::blas(accel::Kind::BlasTriangles, 0, std::slice::from_ref(&sizing)),
                PrepareItem::tlas(accel::USAGE_FAST_BUILD, 1),
            ];
            // SAFETY: `sizing` outlives the call and names no buffer.
            let made = unsafe { accel::prepare(device, Some(heap), &mut items) };
            let (blas, tlas) = (AccelerationStructure::take(&mut items[0]), AccelerationStructure::take(&mut items[1]));
            let (2, Some(blas), Some(tlas)) = (made, blas, tlas) else {
                return Err("the empty top level could not be made");
            };
            let tlas_scratch = items[0].out_build_scratch.max(1).checked_next_multiple_of(align.max(256))
                .ok_or("the empty top level scratch size overflows")?;
            if !upload_fits(tlas_scratch, items[1].out_build_scratch.max(1), scratch.len) {
                return Err("the empty top level does not fit the scratch buffer");
            }
            let mut instance = [0u8; rt::METAL_INSTANCE_BYTES];
            for r in 0..3 {
                instance[16 * r + 4 * r..16 * r + 4 * r + 4].copy_from_slice(&1f32.to_le_bytes());
            }
            instance[48..52].copy_from_slice(&accel::INSTANCE_DISABLE_TRIANGLE_CULLING.to_le_bytes());
            instance[64..72].copy_from_slice(&blas.resource_id().to_le_bytes());
            if !(staging.write(0, &[0u8; 36]) && staging.write(instance_at, &instance) && staging.write(count_at, &1u32.to_le_bytes())) {
                return Err("the empty top level does not fit the staging buffer");
            }
            let geometry = Geometry { vertex_buffer: staging.buffer.handle(), ..sizing };
            let ops = [
                RtOp::build_blas(blas.handle(), 0, std::slice::from_ref(&geometry), scratch.buffer.handle(), 0),
                RtOp::split(),
                RtOp::build_tlas(
                    tlas.handle(),
                    accel::USAGE_FAST_BUILD,
                    1,
                    staging.buffer.handle(),
                    instance_at,
                    staging.buffer.handle(),
                    count_at,
                    scratch.buffer.handle(),
                    tlas_scratch,
                ),
            ];
            let cb = queue.command_buffer().map_err(|_| "no command buffer for the empty top level")?;
            let uses = [scratch.buffer.handle(), staging.buffer.handle()];
            // SAFETY: the objects, buffers and `geometry` live through the
            // call and (the buffers and objects) until the wait below.
            let done = unsafe { accel::encode(&cb, &ops, &uses, Some(fence), Some("victory rt: empty top level")) };
            if done as usize != ops.len() {
                return Err("the empty top level could not be encoded");
            }
            let cb = crate::backend::metal_shutdown::commit(cb).ok_or("the empty top level was not committed")?;
            cb.wait().map_err(|_| "the empty top level failed on the GPU")?;
            Ok((Self { _blas: blas, tlas }, items[0].out_heap_size + items[1].out_heap_size))
        }
    }

    // -----------------------------------------------------------------------
    // Start
    // -----------------------------------------------------------------------

    /// Once, while the backend is made (before any view heap): starts
    /// native ray tracing if asked for and possible; otherwise builds stay
    /// with the title's DLL, as with `VICTORY_RT=log`.
    pub(crate) fn start(device: &Device, queue: &Queue) {
        let native = match begin(device, queue) {
            Ok(native) => Some(native),
            Err(None) => None,
            Err(Some(why)) => {
                tracing::warn!(target: "rt", why, "native ray tracing unavailable: builds stay with XboxBvhBuilder.dll (as VICTORY_RT=log)");
                None
            }
        };
        if NATIVE.set(native).is_err() {
            return;
        }
        let Some(native) = active() else { return };
        let spawned = std::thread::Builder::new().name("Metal RT heaps".into()).spawn(move || { victory_metal::thread_qos::own_thread_start(); heap_worker(native) });
        if spawned.is_err() {
            tracing::warn!(target: "rt", "no heap worker: the first heap is all there is");
        }
        if rt::register_recorder(record).is_err() {
            tracing::warn!(target: "rt", "a ray-tracing recorder was already registered: builds stay with the DLL");
        }
    }

    /// Native ray tracing, if it started.
    pub(crate) fn active() -> Option<&'static RtNative> {
        NATIVE.get()?.as_ref()
    }

    /// `VICTORY_MEM_CENSUS`: bytes of the structures' heaps, the scratch
    /// buffers and the staging buffer (all 0 without native ray tracing);
    /// `None` while the RT lock is held (never waits).
    pub(crate) fn census_bytes() -> Option<[u64; 3]> {
        let Some(native) = active() else { return Some([0; 3]) };
        super::super::metal_mem_census::try_with(&native.exec, |exec| {
            [
                exec.state.pool.total(),
                exec.tables.scratch.iter().map(|s| s.buffer.len).sum(),
                exec.tables.staging.buffer.len,
            ]
        })
    }

    fn available_now() -> bool {
        if rt::mode() != rt::Mode::Native || !crate::backend::metal::mode().renders() {
            return false;
        }
        let _ = crate::backend::metal::backend();
        active().is_some() && rt::native()
    }

    pub(crate) fn tracing_now() -> bool {
        available_now() && victory_shader::emit::rt_lift() != victory_shader::emit::RtMode::Off
    }

    /// Before the emitter or a fingerprint latches the lift environment.
    /// Only an explicit slim request starts the backend to check readiness.
    pub(crate) fn configure_lift() {
        let requested = std::env::var_os("VICTORY_RT_LIFT");
        if super::slim_needs_downgrade(requested.as_deref(), available_now) {
            tracing::warn!(target: "rt", "VICTORY_RT_LIFT=slim needs active native RT; disabling the lift before shader translation");
            // SAFETY: Windows permits concurrent access to process environment
            // variables. This startup hook precedes translation and cache use.
            unsafe { std::env::remove_var("VICTORY_RT_LIFT") };
        }
    }

    fn begin(device: &Device, queue: &Queue) -> Result<RtNative, Option<&'static str>> {
        require_native_order(
            rt::mode(),
            || crate::backend::metal::mode().renders(),
            || crate::backend::metal_render::has_memory_order(device),
        )?;
        // H11: heap indices past the clamp read the null slot.
        if victory_shader::emit::view_heap_limit() != 0 {
            return Err(Some("a view heap clamp is set: heap indices past it read the null slot"));
        }
        let caps = accel::caps(device).ok_or(Some("victorymetal.dll has no VM_RtCaps or speaks another RT ABI"))?;
        if !caps.supports_raytracing {
            return Err(Some("the device has no ray tracing"));
        }
        // `rt::metal_instance` writes row-major transforms.
        if !caps.row_major_instances {
            return Err(Some("row-major TLAS instances need macOS 15"));
        }
        if std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(target: "rt", "VICTORY_BVH_BUILDER=1 is ignored with native structures");
        }
        let align = caps.buffer_offset_alignment.max(1);
        if !align.is_power_of_two() {
            return Err(Some("unsupported AS buffer offset alignment"));
        }
        let residency = Arc::new(ResidencySet::new(device).map_err(|_| Some("no residency set"))?);
        let mb = |name: &str, default: u64| {
            parse_mb(std::env::var(name).ok().as_deref(), default)
                .checked_mul(1 << 20).ok_or(Some("RT buffer size overflow"))
        };
        let scratch_bytes = mb("VICTORY_RT_SCRATCH_MB", DEFAULT_SCRATCH_MB)?;
        let raw_slots = victory_flags::flag_var!("VICTORY_RT_SCRATCH_SLOTS");
        let scratch_slots = parse_scratch_slots(raw_slots.as_deref()).unwrap_or_else(|one| {
            tracing::warn!(target: "rt", value = ?raw_slots, "VICTORY_RT_SCRATCH_SLOTS is not 1..={MAX_SCRATCH_SLOTS}: one scratch buffer");
            one
        });
        let slot_bytes = scratch_slot_bytes(scratch_bytes, scratch_slots).ok_or(Some("RT scratch size overflow"))?;
        let staging_bytes = mb("VICTORY_RT_STAGING_MB", DEFAULT_STAGING_MB)?
            .checked_add(STAGING_TAIL).ok_or(Some("RT staging size overflow"))?;
        let scratch = ScratchSlots::new(scratch_slots, |_| Staged::new(device, &residency, slot_bytes, "rt scratch"))
            .ok_or(Some("no scratch buffer"))?;
        let staging = Staged::new(device, &residency, staging_bytes, "rt staging")
            .ok_or(Some("no staging buffer"))?;
        let slots = SlotTable(Staged::new(device, &residency, SLOT_TABLE_BYTES, "rt slots").ok_or(Some("no slot table"))?);
        let sanitize = SanitizePass::make(device, &residency);
        // Committed here, before any GPU work: never on the submit path.
        residency.flush();
        let fence = Fence::new(device).ok_or(Some("no MTLFence"))?;
        let mut state = RtState::new(HeapPool::from_env(), slot_bytes, staging_bytes - STAGING_TAIL, rt::Compact::from_env(), align)
            .with_scratch_slots(scratch_slots)
            .with_fast_as(FastAs::from_env())
            .with_fast_trace(FastTrace::from_env());
        state.begin_frame();
        let mut maker = HeapMaker { device, residency: &residency, backend: None, made: None };
        if !state.pool.grow(&mut maker) {
            return Err(Some("the first structure heap was refused (breaker, envelope or Metal)"));
        }
        let (key, heap) = maker.made.take().ok_or(Some("the first structure heap was not kept"))?;
        crate::backend::metal_async_queue::add_residency_set(queue, &residency);
        let (empty, bytes) = EmptyTop::build(device, queue, &heap, &staging, scratch.first(), &fence, align)
            .inspect_err(|_| residency.clear_all_for_shutdown()).map_err(Some)?;
        state.pool.placed(key, bytes, 2, 2);
        slots.write_all(empty.tlas.resource_id());
        tracing::info!(
            target: "rt",
            buffer_offset_alignment = caps.buffer_offset_alignment,
            heap_mb = rt::heap_cap_bytes() >> 20,
            scratch_mib = scratch.first().len >> 20,
            staging_mib = staging.len >> 20,
            scratch_slots,
            "Metal: native ray tracing on"
        );
        let mut heaps = HashMap::new();
        heaps.insert(key, heap);
        let tables = Tables {
            heaps,
            objects: HashMap::new(),
            by_resource: HashMap::new(),
            pins: Pins::default(),
            orphans: Vec::new(),
            scratch,
            staging,
            fence,
            _empty: empty,
            generation: 0,
            use_set: None,
            sanitize,
        };
        Ok(RtNative {
            device: device.clone(),
            caps,
            residency,
            exec: Mutex::new(Exec { state, tables, last_frame: 0, frames_since_sweep: 0, stats: Stats::default() }),
            wake: Condvar::new(),
            slots,
        })
    }

    // -----------------------------------------------------------------------
    // Heaps
    // -----------------------------------------------------------------------

    // The backend has not been published yet. No title wrappers exist during
    // bootstrap. All RT resources count as nonwrapped in currentAllocatedSize.
    fn admit_startup(device: &Device, what: &'static str, bytes: u64) -> Option<()> {
        use victory_metal::{host, retire::{self, Budget}};
        if retire::growth_blocked() {
            host::note_breaker_refusal(what, bytes);
            return None;
        }
        let recommended = device.recommended_max_working_set_size();
        let total = Budget::total_limit_bytes(recommended);
        let pin = host::pin_budget(total);
        let hard = Budget::from_env().hard_limit_bytes(recommended);
        // Count each physical allocation exactly once.
        let allocated = victory_metal::pool::allocated_without_pool(device);
        if !super::super::metal_retire::fits(bytes, allocated, 0, hard, total.min(pin.bytes)) {
            if pin.limit.host() && allocated.saturating_add(bytes) > pin.bytes {
                host::note_refusal(what, bytes, allocated, pin);
            } else {
                tracing::warn!(target: "rt", what, bytes, allocated, hard, total, "RT startup allocation exceeds the Metal budget");
            }
            return None;
        }
        Some(())
    }

    /// Metal's side of a heap, made outside the RT lock.
    struct HeapMaker<'a> {
        device: &'a Device,
        residency: &'a ResidencySet,
        backend: Option<&'a crate::backend::metal::MetalBackend>,
        made: Option<(u64, Heap)>,
    }

    impl HeapBackend for HeapMaker<'_> {
        fn new_heap(&mut self, bytes: u64) -> Option<u64> {
            // Growing after startup shares the same admission lock and measurement
            // as textures and wrappers. Placement inside this heap is already paid for.
            let _permit = match self.backend {
                Some(backend) => Some(backend.admit_allocation(bytes, false).ok()?),
                None => { admit_startup(self.device, "rt heap", bytes)?; None }
            };
            let heap = self.device.new_automatic_private_untracked_heap(bytes)?;
            let key = NEXT_HEAP.fetch_add(1, Ordering::Relaxed);
            self.made = Some((key, heap));
            Some(key)
        }

        fn add_to_residency(&mut self, key: u64) {
            if let Some((k, heap)) = &self.made
                && *k == key
            {
                #[cfg(windows)]
                let _cause = victory_metal::add_cause(victory_metal::AddCause::RayTracing);
                self.residency.add(&[heap.allocation()]);
            }
        }

        /// The only commit there is, on this thread.
        fn commit_residency(&mut self) {
            self.residency.flush();
        }
    }

    /// Makes heaps when the pool asks: plans and installs under the RT lock,
    /// makes, adds and commits without it.
    fn heap_worker(native: &'static RtNative) {
        let Some(backend) = crate::backend::metal::backend() else { return };
        loop {
            {
                let exec = native.exec.lock().unwrap_or_else(PoisonError::into_inner);
                let _exec = native
                    .wake
                    .wait_timeout_while(exec, Duration::from_secs(1), |e| {
                        !e.state.pool.wants_heap() && !crate::backend::metal_shutdown::requested()
                    })
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if crate::backend::metal_shutdown::requested() {
                return;
            }
            let Some(guard) = GrowGuard::plan(&native.exec) else { continue };
            let mut maker = HeapMaker { device: &native.device, residency: &native.residency, backend: Some(backend), made: None };
            let key = make_heap(guard.plan_ref(), &mut maker);
            let made = key.and_then(|k| maker.made.take().filter(|(m, _)| *m == k));
            let ok = made.is_some();
            guard.install(made);
            if !ok {
                // The breaker or the envelope: no busy loop.
                std::thread::sleep(Duration::from_millis(250));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Recording (title thread)
    // -----------------------------------------------------------------------

    /// The `MetalOp::Rt` payload: one run of builder commands, with the title
    /// windows its builds read and write, resolved while recording.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct RtRun {
        pub(crate) commands: Vec<Command>,
        pub(crate) windows: Windows<Buffer>,
        /// Destination ranges recording found no window for, resolved
        /// again at submission (`metal_guest::refresh_guest_ops`).
        pub(crate) missed: Vec<(u64, u64)>,
        /// Addresses of `missed` whose window was bound at submission
        /// ([`super::rebind_missed`], [`super::write_window`]).
        pub(crate) rebound: Vec<u64>,
        pub(crate) builds: u32,
    }

    impl RtRun {
        /// Encoders the run may make (the submit plan's budget).
        pub(crate) fn encoder_bound(&self) -> usize {
            encoder_bound(self.builds)
        }

        /// Builder commands that follow each other on a list are one run.
        pub(crate) fn append(&mut self, other: RtRun) {
            self.commands.extend(other.commands);
            self.windows.append(other.windows);
            self.missed.extend(other.missed);
            self.rebound.extend(other.rebound);
            self.builds += other.builds;
        }
    }

    /// The bytes from title address `va` on that `buffer` (holding `va` at
    /// `offset`) names as the title maps them: to its end for a wrapper of
    /// those pages in place; for a section's buffer (an alias wrapper, a
    /// pool heap) only while the title's views map that section linearly
    /// (`title_memory::linear_alias_extent`, as `fast_check_range`).
    fn linear_room(buffer: &Buffer, va: u64, offset: u64) -> u64 {
        let to_end = buffer.len.saturating_sub(offset);
        if buffer.cpu_address.and_then(|at| at.checked_add(offset)) == Some(va) {
            return to_end;
        }
        crate::backend::title_memory::linear_alias_extent(va, va, va.saturating_add(to_end))
            .map_or(0, |(_, last)| last.saturating_sub(va).min(to_end))
    }

    /// `rt::Recorder`: takes one builder call for title list `list`; false
    /// leaves it to the DLL.
    fn record(list: usize, mut commands: Vec<Command>) -> bool {
        let Some(native) = active() else { return false };
        if !crate::list::is_metal_list(list) {
            if REFUSED_LISTS.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(target: "rt", list, "a builder call on a list that is not native Metal's: left to the DLL");
            }
            return false;
        }
        let Some(backend) = crate::backend::metal::backend() else { return false };
        let align = native.caps.buffer_offset_alignment.max(1);
        let compact = rt::Compact::from_env();
        let mut run = RtRun::default();
        let window = |run: &mut RtRun, va: u64, len: u64| match crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Rt, false, || backend.title_window(va, len)) {
            Some((buffer, offset)) => run.windows.add(Window { va, len, buffer, offset }),
            None => {
                RECORD_DEST_MISSES.fetch_add(1, Ordering::Relaxed);
                run.missed.push((va, len));
            }
        };
        for command in &mut commands {
            match command {
                Command::Build(build) => {
                    run.builds += 1;
                    let update = build.is_update();
                    if let rt::Inputs::Geometry(geometry) = &mut build.inputs {
                        for g in geometry.iter_mut() {
                            let (desc, supported) = GeometryDesc::from_geometry(g);
                            let desc = crate::rt_xbox_decode::for_build(desc, g, update);
                            if !supported {
                                continue;
                            }
                            // Formula A: the vertices the indices name now (`VICTORY_RT_XBOX_DECODE`).
                            let used = crate::rt_xbox_decode::window_vertices(&desc, &|va, len| TITLE.read(va, len));
                            match geometry_windows_used(&desc, used, align, |va, len| crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Rt, false, || backend.title_window(va, len)), linear_room) {
                                Ok(windows) => windows.into_iter().for_each(|w| run.windows.add(w)),
                                Err(miss) => {
                                    let counter = match miss {
                                        Unwindowed::Missing => &RECORD_UNWINDOWED,
                                        Unwindowed::Misaligned => &RECORD_MISALIGNED,
                                    };
                                    counter.fetch_add(1, Ordering::Relaxed);
                                    // Kept empty: C5's geometry ids stay.
                                    *g = rt::Geometry { flags: g.flags, shape: rt::Shape::Unwindowed };
                                }
                            }
                        }
                    }
                    let extent = rt::prebuild_size(build.kind(), build.inputs.elements());
                    {
                        let mut rooms = COMPACT_ROOMS.lock().unwrap_or_else(PoisonError::into_inner);
                        remember_room(rooms.get_or_insert_default(), build.dest, build.inputs.compact_room(extent, compact));
                    }
                    // Only the bytes submit writes: an oversized range may
                    // cross an unmapped page (an in-place rehydrate of a
                    // compacted BLAS holds its image, not the prebuild size).
                    window(&mut run, build.dest, rt::image_extent(&build.inputs));
                    for post in &build.postbuild {
                        if let Some(width) = rt::postbuild_width(post.info) {
                            window(&mut run, post.dest, width);
                        }
                    }
                }
                Command::Copy(copy) if copy.mode == rt::copy_mode::COMPACT => {
                    let room = {
                        let mut rooms = COMPACT_ROOMS.lock().unwrap_or_else(PoisonError::into_inner);
                        let rooms = rooms.get_or_insert_default();
                        let room = rooms.get(&copy.src).copied().unwrap_or(1024);
                        remember_room(rooms, copy.dst, room);
                        room
                    };
                    window(&mut run, copy.dst, room);
                }
                Command::Copy(_) => {}
            }
        }
        run.commands = commands;
        crate::list::record_metal_rt(list, run)
    }

    // -----------------------------------------------------------------------
    // Submission
    // -----------------------------------------------------------------------

    /// Title memory, for instance descriptors and canaries; with a run's
    /// windows, what each recorded window holds ([`GuestMemory::window_room`]).
    struct Title<'w>(Option<&'w Windows<Buffer>>);

    const TITLE: Title<'static> = Title(None);

    impl GuestMemory for Title<'_> {
        fn window_room(&self, va: u64) -> Option<u64> {
            self.0?.room(va, linear_room)
        }

        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            let at = usize::try_from(va).ok().filter(|&a| a != 0 && len != 0)? as *const u8;
            if !crate::texture::committed(at, len) {
                return None;
            }
            // SAFETY: committed above; the title may be writing it (unified
            // memory): copied as it is.
            Some(unsafe { std::slice::from_raw_parts(at, len) }.to_vec())
        }

        fn read_u32(&self, va: u64) -> Option<u32> {
            let at = usize::try_from(va).ok().filter(|&a| a != 0)? as *const u8;
            if !crate::texture::committed(at, 4) {
                return None;
            }
            // SAFETY: 4 bytes committed above; unaligned read avoids UB and
            // avoids a per-BLAS heap `Vec<u8>` allocation during `sweep`.
            let bytes = unsafe { (at as *const [u8; 4]).read_unaligned() };
            Some(u32::from_le_bytes(bytes))
        }

        fn overlap(&self) -> bool {
            crate::backend::metal_async_queue::active()
        }

        fn settle_lanes(&self, at_ordered: &mut dyn FnMut()) -> crate::backend::metal_rt_exec::SettleOutcome {
            crate::backend::metal_async_queue::settle_lanes(at_ordered)
        }

        fn views(&self) -> Option<u64> {
            crate::backend::metal_async_queue::views()
        }

        fn settle_again(&self) -> crate::backend::metal_rt_exec::SettleOutcome {
            crate::backend::metal_async_queue::settle_again()
        }

        fn settle_lanes_reading(
            &self,
            reads: &mut dyn FnMut() -> Option<crate::backend::metal_rt_ordered_settle::ReadSet>,
            at_ordered: &mut dyn FnMut(),
        ) -> crate::backend::metal_rt_exec::SettleOutcome {
            crate::backend::metal_async_queue::settle_lanes_reading(reads, at_ordered)
        }

        fn settled(&self, serial: u64) -> bool {
            crate::backend::metal_async_queue::settle_serial(serial)
        }

        fn ordered_parity(&self, same: bool) {
            crate::backend::metal_async_queue::ordered_parity(same);
        }
    }

    /// The buffers and offsets a geometry's build reads.
    #[derive(Clone, Copy, Default)]
    struct Resolved {
        vertex: (u64, u64),
        index: (u64, u64),
        transform: (u64, u64),
    }

    /// C1's `vm_rt_geometry` for `g`. An empty geometry (Track 2 keeps it
    /// for C5's ids: 0 triangles, `vertex_format` 0 = invalid) becomes a
    /// Float3, stride-12, 0-triangle geometry over `dummy`, the same while
    /// sizing and building. `at`: the windows a build reads (None: sizing).
    fn metal_geometry(g: &GeometryDesc, at: Option<Resolved>, dummy: u64) -> Geometry {
        let opaque = u8::from(g.opaque);
        let flags = if g.no_duplicate_anyhit { accel::GEOMETRY_NO_DUPLICATE_ANYHIT } else { 0 };
        if g.triangle_count == 0 {
            return Geometry {
                vertex_buffer: dummy,
                vertex_stride: 12,
                vertex_format: accel::VERTEX_FLOAT3,
                index_type: accel::INDEX_NONE,
                opaque,
                flags,
                ..Geometry::default()
            };
        }
        let at = at.unwrap_or_default();
        Geometry {
            vertex_buffer: at.vertex.0,
            vertex_offset: at.vertex.1,
            index_buffer: at.index.0,
            index_offset: at.index.1,
            transform_buffer: at.transform.0,
            transform_offset: at.transform.1,
            vertex_stride: g.vertex_stride,
            vertex_format: g.vertex_format,
            triangle_count: g.triangle_count,
            index_type: g.index_type,
            opaque,
            flags,
        }
    }

    /// The geometries of a build over the run's windows (`None`: one has
    /// none, or its offset moved out of alignment since recording). A
    /// `build`'s decoded geometry whose vertices outgrew its window is built
    /// empty instead.
    #[allow(clippy::too_many_arguments)]
    fn resolve<'run>(
        run: &'run RtRun, geometries: &[GeometryDesc], staging: u64, align: u64,
        uses: &mut Vec<u64>, copies: &mut VertexCopies<'run, Buffer>,
        stage: &mut dyn FnMut(u64, u64) -> Option<u64>, build: bool,
        sanitizing: &mut Sanitizing<'run>,
    ) -> Option<Vec<Geometry>> {
        let mut out = Vec::with_capacity(geometries.len());
        for g in geometries {
            if g.triangle_count == 0 {
                out.push(metal_geometry(g, None, staging));
                continue;
            }
            // `VICTORY_RT_XBOX_DECODE`: what the plan decoded is in staging;
            // never the title's bytes in its place.
            if (g.xbox.q16 && g.xbox.staged_vertex.is_none()) || (g.xbox.meshlet() && g.xbox.staged_index.is_none()) {
                return None;
            }
            if let Some(fixed) = sanitize_geometry(run, g, staging, align, uses, stage, sanitizing) {
                out.push(fixed);
                continue;
            }
            let vertex = match g.xbox.staged_vertex {
                Some(at) => (staging, at),
                None => match vertex_window(&run.windows, g, align, |buffer| buffer.len, copies, stage) {
                    // A refit keeps its build's triangles: never emptied here.
                    None if build && g.xbox.on => {
                        RESOLVE_PAST_WINDOW.fetch_add(1, Ordering::Relaxed);
                        out.push(metal_geometry(&g.emptied(), None, staging));
                        continue;
                    }
                    None => return None,
                    Some(VertexBuffer::Title(buffer, offset)) => {
                        uses.push(buffer.handle());
                        (buffer.handle(), offset)
                    }
                    Some(VertexBuffer::Staging(offset)) => (staging, offset),
                },
            };
            let mut at = |va: u64, bytes: u64, size: u64| {
                let (buffer, offset) = run.windows.find(va, bytes)?;
                (aligned(offset, &[align, size]) && upload_fits(offset, bytes, buffer.len)).then(|| {
                    uses.push(buffer.handle());
                    (buffer.handle(), offset)
                })
            };
            let index_size = index_bytes(g.index_type);
            let index = match g.xbox.staged_index {
                Some(at) => (staging, at),
                None if g.index_type == 0 => (0, 0),
                None => at(g.index_va, u64::from(g.triangle_count) * 3 * index_size, index_size)?,
            };
            let transform = if g.transform_va == 0 { (0, 0) } else { at(g.transform_va, 48, 4)? };
            out.push(metal_geometry(g, Some(Resolved { vertex, index, transform }), staging));
        }
        Some(out)
    }

    /// `VICTORY_RT_GPU_SANITIZE_VF6` for one geometry Metal would read from
    /// the title as Float3: a pass of the run ([`SanitizeJob`]). Under `1`
    /// the geometry over its sanitized copy in staging (packed at 12 bytes,
    /// indices copied); `None` under `count`, or when the pass cannot take
    /// it (the geometry then resolves as without the lever, counted).
    fn sanitize_geometry<'run>(
        run: &'run RtRun, g: &GeometryDesc, staging: u64, align: u64, uses: &mut Vec<u64>,
        stage: &mut dyn FnMut(u64, u64) -> Option<u64>, sanitizing: &mut Sanitizing<'run>,
    ) -> Option<Geometry> {
        if sanitizing.mode == SanitizeMode::Off || g.vertex_format != rt::mtl_format::FLOAT3 || g.xbox.staged_vertex.is_some() {
            return None;
        }
        if sanitizing.room == 0 {
            sanitize::note_skip(sanitize::Skip::NoRecord);
            return None;
        }
        let index = IndexKind::from_metal(g.index_type)?;
        let bytes = g.vertex_bytes()?;
        let (vertices, vertex_offset) = run.windows.find(g.vertex_va, bytes).filter(|(b, at)| upload_fits(*at, bytes, b.len))?;
        let index_len = u64::from(g.triangle_count) * 3 * index.bytes();
        let (indices, index_offset) = match (index, g.xbox.staged_index) {
            (IndexKind::None, _) => (None, 0),
            (_, Some(at)) => (None, at),
            _ => {
                let (b, at) = run.windows.find(g.index_va, index_len).filter(|(b, at)| upload_fits(*at, index_len, b.len))?;
                (Some(b), at)
            }
        };
        let source = sanitize::Source {
            vertex_offset,
            vertex_stride: u64::from(g.vertex_stride),
            vertex_count: g.vertex_count,
            triangle_count: g.triangle_count,
            index,
            index_offset,
        };
        let mut at = |va: u64, bytes: u64, size: u64| {
            let (buffer, offset) = run.windows.find(va, bytes)?;
            (aligned(offset, &[align, size]) && upload_fits(offset, bytes, buffer.len)).then(|| {
                uses.push(buffer.handle());
                (buffer.handle(), offset)
            })
        };
        let transform = if g.transform_va == 0 { (0, 0) } else { at(g.transform_va, 48, 4)? };
        let stable_flag = if sanitizing.refittable && index != IndexKind::None {
            sanitize::FLAG_STABLE_INDICES
        } else {
            0
        };
        // Refused before any staging is taken: a refused geometry must not
        // spend ring bytes the title's own vertex copies may need.
        if source.job(0, None, sanitize::LIMIT, stable_flag).is_err() {
            sanitize::note_skip(sanitize::Skip::Refused);
            return None;
        }
        // `1`: room for the copies in staging, else this geometry is only
        // counted and built from the title (a full ring counts
        // `staging_overflows`).
        let staged = match sanitizing.mode {
            SanitizeMode::Fix => stage_sanitize_copies(&mut sanitizing.vertices, g.vertex_va, &source, align, stage).or_else(|| {
                sanitize::note_skip(sanitize::Skip::NoStaging);
                None
            }),
            _ => None,
        };
        let (out, flags) = match staged {
            Some(s) => (
                Some((s.vertex_offset, s.index_offset)),
                stable_flag | if s.reused_vertices { sanitize::FLAG_SKIP_VERTICES } else { 0 },
            ),
            None => (None, stable_flag),
        };
        let job = match source.job(0, out, sanitize::LIMIT, flags) {
            Ok(job) => job,
            Err(_) => {
                if staged.is_some_and(|s| !s.reused_vertices) && index != IndexKind::None {
                    sanitizing.vertices.remove(&(g.vertex_va, g.vertex_count, g.vertex_stride));
                }
                sanitize::note_skip(sanitize::Skip::Refused);
                return None;
            }
        };
        sanitizing.room -= 1;
        let fixed = out.is_some();
        let copy_bytes = sanitize::copy_bytes_for(&source, job.params.flags, fixed);
        let (index_va, index_bytes) = if index == IndexKind::None { (0, 0) } else { (g.index_va, index_len) };
        let geom_key = sanitize::GeomKey {
            vertex_va: g.vertex_va,
            vertex_bytes: bytes,
            index_va,
            index_bytes,
        };
        let v_mem = crate::descriptor::SlotMemory::for_pool_range_lean(g.vertex_va, bytes);
        let i_epochs = if indices.is_some() && index_len != 0 {
            let i_mem = crate::descriptor::SlotMemory::for_pool_range_lean(g.index_va, index_len);
            (i_mem.title, i_mem.wrappers)
        } else {
            (0, 0)
        };
        let write_gen = sanitize::mix_write_gen(
            (v_mem.title, v_mem.wrappers),
            i_epochs,
            vertices.handle(),
            indices.map_or(0, Buffer::handle),
        );
        sanitizing.jobs.push(SanitizeJob {
            vertices,
            indices,
            job,
            meta: SanitizeMeta { plan_frame: sanitizing.plan_frame, object: sanitizing.object, tris: g.triangle_count, fixed },
            copy_bytes,
            is_build: sanitizing.is_build,
            geom_key,
            write_gen,
        });
        let (at_vertices, at_indices) = out?;
        sanitize::note_fixed();
        let index = if index == IndexKind::None { (0, 0) } else { (staging, at_indices) };
        let packed = GeometryDesc { vertex_stride: 12, ..*g };
        Some(metal_geometry(&packed, Some(Resolved { vertex: (staging, at_vertices), index, transform }), staging))
    }

    /// Track 2's bridge for one run: lives one [`RtNative::execute`], under
    /// the RT lock.
    struct Session<'a> {
        native: &'a RtNative,
        tables: &'a mut Tables,
        cb: &'a CommandBuffer,
        run: &'a RtRun,
        barrier: &'a dyn Fn(&CommandBuffer, bool),
        /// `(id, va, bytes)` in command order.
        writes: Vec<(u64, u64, Vec<u8>)>,
        /// The last `set_slot` of each slot wins.
        slots: [Option<(u64, Vec<u32>)>; SLOTS],
        made: Vec<ObjectHandle>,
        /// Top levels encoded: (op index, object, its children).
        tops: Vec<(usize, ObjectHandle, Vec<ObjectHandle>)>,
        report: BridgeReport,
        /// #5981: the last encode's `pad` (a ticket, or 0).
        pad: u32,
        /// The frame that planned the run (`VICTORY_RT_GPU_SANITIZE_VF6` records).
        frame: u64,
    }

    /// #5981 `VICTORY_METAL_ASYNC_AS_ENCODE`: reads the answer of the pass
    /// `state` still waits for (before the next run, and at seal) through
    /// the proxy and settles it ([`metal_as_async::settle_pending`]).
    fn settle_pending(state: &mut RtState, at: metal_as_async::Wait) {
        metal_as_async::settle_pending(state, at, |query| {
            let ((done, pad), waited_us) = super::super::metal_frame_profile::wall_us(|| accel::as_query(query));
            (done, pad, waited_us)
        });
    }

    impl RtBridge for Session<'_> {
        fn prepare(&mut self, heap: u64, items: &mut [Prepare]) -> usize {
            let Some(h) = self.tables.heaps.get(&heap) else { return 0 };
            let geoms: Vec<Vec<Geometry>> =
                items.iter().map(|p| p.geometries.iter().map(|g| metal_geometry(g, None, 0)).collect()).collect();
            let mut c: Vec<PrepareItem> = items
                .iter()
                .zip(&geoms)
                .map(|(p, g)| {
                    if p.kind == rt::as_kind::TLAS_INDIRECT {
                        PrepareItem::tlas(p.usage, p.count.max(1))
                    } else {
                        PrepareItem {
                            kind: p.kind,
                            usage: p.usage,
                            count: g.len() as u32,
                            geometries: if g.is_empty() { 0 } else { g.as_ptr() as u64 },
                            ..PrepareItem::default()
                        }
                    }
                })
                .collect();
            // SAFETY: `geoms` outlive the call; their buffers are 0 (sizing).
            let made = unsafe { accel::prepare(&self.native.device, Some(h), &mut c) }.min(items.len());
            for (i, item) in c.iter_mut().enumerate() {
                // Taken for every item, so nothing past `made` leaks.
                let Some(object) = AccelerationStructure::take(item).filter(|_| i < made) else { continue };
                let handle = object.handle();
                items[i].made = Some(Prepared {
                    object: handle,
                    resource_id: object.resource_id(),
                    size: item.out_size,
                    build_scratch: item.out_build_scratch,
                    refit_scratch: item.out_refit_scratch,
                    heap_size: item.out_heap_size,
                });
                self.tables.by_resource.insert(object.resource_id(), handle);
                self.tables.objects.insert(handle, Owned { object, usage: items[i].usage, heap, heap_size: item.out_heap_size });
                self.tables.generation += 1;
                self.made.push(handle);
            }
            made
        }

        fn encode(&mut self, ops: &[Op], uploads: &[(u64, Vec<u8>)], label: &str) -> u32 {
            self.encode_with_staging(ops, uploads, label, &mut |_, _| None)
        }

        fn encode_with_staging(
            &mut self, ops: &[Op], uploads: &[(u64, Vec<u8>)], label: &str,
            stage: &mut dyn FnMut(u64, u64) -> Option<u64>,
        ) -> u32 {
            let mut sanitizing = Sanitizing {
                mode: self.tables.sanitize.as_ref().map_or(SanitizeMode::Off, |s| s.mode),
                room: self.tables.sanitize.as_ref().map_or(0, |s| s.slots.free()),
                jobs: Vec::new(),
                vertices: SanitizeVertexCache::new(),
                plan_frame: self.frame,
                object: 0,
                refittable: false,
                is_build: true,
            };
            let tables = &*self.tables;
            let room = tables.staging.len - STAGING_TAIL;
            if uploads.iter().any(|(at, bytes)| !upload_fits(*at, bytes.len() as u64, room)) {
                self.report.staging_overflows += 1;
                return 0;
            }
            for (at, bytes) in uploads {
                tables.staging.write(*at, bytes);
            }
            let staging = tables.staging.buffer.handle();
            let align = self.native.caps.buffer_offset_alignment.max(1);
            let usage_of = |o: ObjectHandle| tables.objects.get(&o).map(|e| e.usage);
            // Inner vectors do not move when the outer one grows: the ops'
            // geometry pointers stay good.
            let mut geoms: Vec<Vec<Geometry>> = Vec::with_capacity(ops.len());
            let mut c: Vec<RtOp> = Vec::with_capacity(ops.len());
            let mut uses = tables.scratch.uses(|s| s.buffer.handle(), staging);
            let mut copies = VertexCopies::new();
            let mut tops = Vec::new();
            for op in ops {
                // Exec has a ring per buffer: a slot past them is a bug, not encoded.
                let scratch = match op.scratch_slot().map(|i| tables.scratch.get(i)) {
                    Some(Some(slot)) => slot.buffer.handle(),
                    Some(None) => break,
                    None => 0,
                };
                let encoded = match op {
                    Op::BuildBlas { dst, usage, geometries, scratch: at, .. } => {
                        if usage_of(*dst) != Some(*usage) {
                            self.report.usage_refusals += 1;
                            break;
                        }
                        sanitizing.object = *dst;
                        sanitizing.refittable = *usage & rt::usage::REFIT != 0;
                        sanitizing.is_build = true;
                        let Some(g) = resolve(self.run, geometries, staging, align, &mut uses, &mut copies, stage, true, &mut sanitizing) else {
                            self.report.unwindowed_geometries += 1;
                            break;
                        };
                        geoms.push(g);
                        RtOp::build_blas(*dst, *usage, geoms.last().expect("pushed"), scratch, *at)
                    }
                    Op::RefitBlas { dst, src, geometries, scratch: at, .. } => {
                        // rt::Op::RefitBlas carries no usage: the object's.
                        let from = if *src == 0 { *dst } else { *src };
                        let usage = usage_of(from).filter(|u| u & rt::usage::REFIT != 0 && usage_of(*dst) == Some(*u));
                        let Some(usage) = usage else {
                            self.report.usage_refusals += 1;
                            break;
                        };
                        sanitizing.object = *dst;
                        sanitizing.refittable = true;
                        sanitizing.is_build = false;
                        let Some(g) = resolve(self.run, geometries, staging, align, &mut uses, &mut copies, stage, false, &mut sanitizing) else {
                            self.report.unwindowed_geometries += 1;
                            break;
                        };
                        geoms.push(g);
                        RtOp::refit_blas(*dst, *src, usage, geoms.last().expect("pushed"), scratch, *at)
                    }
                    Op::BuildTlas { dst, usage, instances, count, count_at, scratch: at, refit, .. } => {
                        // A refit names an object made refittable.
                        if usage_of(*dst) != Some(*usage) || (*refit && *usage & rt::usage::REFIT == 0) {
                            self.report.usage_refusals += 1;
                            break;
                        }
                        let fast = rt_submit_fast_enabled();
                        let kids: Vec<ObjectHandle> = uploads
                            .iter()
                            .find(|(o, _)| o == instances)
                            .map(|(_, records)| {
                                collect_tlas_kids(records, *count, fast, |rid| tables.by_resource.get(&rid).copied())
                            })
                            .unwrap_or_default();
                        tops.push((c.len(), *dst, kids));
                        let build = RtOp::build_tlas(*dst, *usage, instance_room(*count), staging, *instances, staging, *count_at, scratch, *at);
                        // In place: src 0. Under #5981 `1` its scratch is
                        // build-sized (`RtState::top`), so the daemon's
                        // stand-in may build there.
                        if *refit {
                            let reserved = if metal_as_async::standin_scratch() { metal_as_async::OP_STANDIN_SCRATCH } else { 0 };
                            RtOp { reserved, ..RtOp::refit_tlas(build, 0) }
                        } else {
                            build
                        }
                    }
                    Op::Split => RtOp::split(),
                };
                c.push(encoded);
            }
            if c.is_empty() {
                return 0;
            }
            if !copies.is_empty() {
                // Capture the latest GPU-produced vertices after the preceding encoder.
                (self.barrier)(self.cb, false);
                let copied = self.cb.blit_encoder().is_ok_and(|mut blit| {
                    for copy in copies.values() {
                        blit.copy_buffer(copy.buffer, copy.source, &tables.staging.buffer, copy.destination, copy.bytes);
                    }
                    blit.try_finish().is_ok()
                });
                if !copied {
                    self.report.lost_copies += copies.len() as u32;
                    return 0;
                }
            }
            // Only builds over a sanitized copy depend on the pass: under
            // `count`, a compute encoder failure must not abort AS work.
            if !sanitizing.jobs.is_empty() && !self.sanitize(&mut sanitizing.jobs) && sanitizing.jobs.iter().any(|j| j.meta.fixed) {
                return 0;
            }
            let tables = &*self.tables;
            uses.sort_unstable();
            uses.dedup();
            // AS encoders are outside the buffer's intra fence chain: event
            // barriers before and after (after: what a ring pass's consumers wait on).
            let (cb, barrier) = (self.cb, self.barrier);
            // SAFETY: every handle is a live object of `tables` or a
            // resident window the run holds until the command buffer
            // completes (MetalOp::Rt keeps the RtRun); `geoms` outlive the call.
            // A ring pass (#5981) deep-copies them into its record.
            let (done, pad) = metal_as_async::fenced(&mut |outside| barrier(cb, outside), || unsafe {
                accel::encode_ticketed(cb, &c, &uses, Some(&tables.fence), Some(label))
            });
            if pad != 0 {
                metal_as_async::note(metal_as_async::Census::Submitted, 1);
            }
            self.pad = pad;
            tops.retain(|(at, ..)| *at < done as usize);
            self.tops = tops;
            done
        }

        fn write(&mut self, id: u64, va: u64, bytes: &[u8]) {
            self.writes.push((id, va, bytes.to_vec()));
        }

        fn can_write_image(&self, va: u64, bytes: u64) -> bool {
            write_window(&self.run.windows, &self.run.missed, &self.run.rebound, va, bytes).is_some_and(|(buffer, offset)| upload_fits(offset, bytes, buffer.len))
        }

        fn take_pad(&mut self) -> u32 {
            std::mem::take(&mut self.pad)
        }

        fn set_slot(&mut self, slot: u8, resource_id: u64, contributions: &[u32]) {
            if let Some(s) = self.slots.get_mut(slot as usize) {
                *s = Some((resource_id, contributions.to_vec()));
            }
        }
    }

    /// One geometry's dispatch of the bound sanitize kernel: unused bindings
    /// name staging (the scan writes no copy, an unindexed geometry reads no
    /// indices).
    fn sanitize_dispatch<'s>(
        steps: &mut Vec<Compute<'s>>, job: &'s SanitizeJob<'_>, params: &'s [u8; sanitize::PARAMS_BYTES],
        staging: &'s Buffer, records: &'s Buffer,
    ) {
        let j = &job.job;
        steps.extend([
            Compute::Buffer { buffer: job.vertices, offset: j.vertex_bind, index: sanitize::VERTICES_INDEX },
            Compute::Buffer { buffer: job.indices.unwrap_or(staging), offset: j.index_bind, index: sanitize::INDICES_INDEX },
            Compute::Buffer { buffer: staging, offset: j.out_vertex_bind, index: sanitize::OUT_VERTICES_INDEX },
            Compute::Buffer { buffer: staging, offset: j.out_index_bind, index: sanitize::OUT_INDICES_INDEX },
            Compute::Buffer { buffer: records, offset: j.record_bind, index: sanitize::RECORDS_INDEX },
            Compute::Bytes { bytes: params, index: sanitize::PARAMS_INDEX },
            Compute::Dispatch { groups: j.groups },
        ]);
    }

    impl<'run> Session<'run> {
        /// `VICTORY_RT_GPU_SANITIZE_VF6`: the run's passes, right before its
        /// structure encoder (after the title's work in this command buffer):
        /// every scan, a barrier, then the copies of those under `1`. Each
        /// takes a record slot (the resolve kept room for it), read back once
        /// the command buffer completed. False: the encoder was refused, and
        /// no build may read copies that were never written.
        fn sanitize(&mut self, jobs: &mut [SanitizeJob<'run>]) -> bool {
            let Some(pass) = self.tables.sanitize.as_mut() else { return false };
            // The resolve kept room for every job; never panic under the RT lock.
            if (pass.slots.free() as usize) < jobs.len() {
                return false;
            }
            for job in jobs.iter_mut() {
                let Some(slot) = pass.slots.take(UNSEALED, job.meta) else { return false };
                let at = sanitize::record_offset(slot);
                pass.records.write(at, &sanitize::record_init());
                job.job.record_bind = at;
            }
            let tables = &*self.tables;
            let pass = tables.sanitize.as_ref().expect("taken above");
            let staging = &tables.staging.buffer;
            let params: Vec<[u8; sanitize::PARAMS_BYTES]> = jobs.iter().map(|j| j.job.params.bytes()).collect();
            let mut steps: Vec<Compute<'_>> = Vec::with_capacity(8 * jobs.len() + 3);
            let threads = [sanitize::THREADS, 1, 1];
            steps.push(Compute::Pipeline { pipeline: &pass.scan, threads_per_group: threads });
            for (job, p) in jobs.iter().zip(&params) {
                sanitize_dispatch(&mut steps, job, p, staging, &pass.records.buffer);
            }
            let scan_dispatches = jobs.len() as u64;
            let mut write_dispatches = 0u64;
            if jobs.iter().any(|j| j.meta.fixed) {
                steps.push(Compute::BufferBarrier);
                steps.push(Compute::Pipeline { pipeline: &pass.write, threads_per_group: threads });
                for (job, p) in jobs.iter().zip(&params).filter(|(j, _)| j.meta.fixed) {
                    sanitize_dispatch(&mut steps, job, p, staging, &pass.records.buffer);
                    write_dispatches += 1;
                }
            }
            let dispatches = scan_dispatches + write_dispatches;
            (self.barrier)(self.cb, false);
            let mark = super::super::metal_gpu_profile::mark(self.cb);
            if self.cb.compute_labeled(&steps, Some("victory rt: vf6 sanitize")).is_err() {
                self.report.lost_copies += jobs.len() as u32;
                return false;
            }
            super::super::metal_gpu_profile::note_sanitize(self.cb, mark, dispatches);
            drop(steps);
            let mut copy_bytes = 0u64;
            let mut static_geoms = 0u64;
            let mut dynamic_geoms = 0u64;
            let mut repeat_geoms = 0u64;
            let mut repeat_dynamic_geoms = 0u64;
            if let Some(pass) = self.tables.sanitize.as_mut() {
                for job in jobs.iter() {
                    copy_bytes += job.copy_bytes;
                    if job.is_build {
                        static_geoms += 1;
                    } else {
                        dynamic_geoms += 1;
                    }
                    if pass.repeats.observe(job.geom_key, job.write_gen) {
                        repeat_geoms += 1;
                        repeat_dynamic_geoms += u64::from(!job.is_build);
                    }
                }
            }
            sanitize::note_pass(copy_bytes, dispatches, static_geoms, dynamic_geoms, repeat_geoms, repeat_dynamic_geoms);
            true
        }
    }

    impl Session<'_> {
        /// After the run: one blit in command order for the title writes and
        /// the slots (from this frame's staging), then orphans and pins.
        fn finish(self, state: &mut RtState) -> BridgeReport {
            let Session { native, tables, cb, run, barrier, writes, slots, made, tops, mut report, pad: _, frame: _ } = self;
            let slot_table = &native.slots.0.buffer;
            let mut copies: Vec<(&Buffer, u64, &Buffer, u64, u64)> = Vec::new();
            let mut noted = Vec::new();
            let mut stage = |bytes: &[u8], report: &mut BridgeReport| {
                // A full partition is rescued as for the run's own staging.
                let src = crate::backend::metal_rt_exec::take(&mut state.staging, bytes.len() as u64, 16, UNSEALED, &TITLE)
                    .filter(|&at| tables.staging.write(at, bytes));
                if src.is_none() {
                    report.staging_overflows += 1;
                }
                src
            };
            // The writes that never reach title memory, by id: only those
            // stubs are not taken as visible (RtState::unpublished).
            let mut dropped = Vec::new();
            for (id, va, bytes) in &writes {
                let len = bytes.len() as u64;
                let Some((buffer, offset)) = write_window(&run.windows, &run.missed, &run.rebound, *va, len).filter(|(b, at)| upload_fits(*at, len, b.len)) else {
                    report.unwindowed_writes += 1;
                    dropped.push(*id);
                    continue;
                };
                let Some(src) = stage(bytes.as_slice(), &mut report) else {
                    dropped.push(*id);
                    continue;
                };
                copies.push((&tables.staging.buffer, src, buffer, offset, len));
                noted.push((*id, *va, bytes.len()));
            }
            let header_bytes = rt::SLOT_HEADER_BYTES as u64;
            for (k, slot) in slots.iter().enumerate().skip(1) {
                let Some((resource_id, contributions)) = slot else { continue };
                report.truncated_contributions += u32::from(contributions.len() > SLOT_INSTANCES);
                let upload = slot_upload(*resource_id, native.slots.contributions_va(k), contributions);
                if let Some(src) = upload.as_deref().and_then(|b| stage(b, &mut report)) {
                    let len = (contributions.len() * 4) as u64;
                    if len != 0 {
                        copies.push((&tables.staging.buffer, src + header_bytes, slot_table, contributions_at(k), len));
                    }
                    copies.push((&tables.staging.buffer, src, slot_table, header_at(k), header_bytes));
                } else {
                    // Slot zero always names the empty TLAS, even when staging is full.
                    copies.push((slot_table, header_at(0), slot_table, header_at(k), header_bytes));
                }
            }
            if !copies.is_empty() {
                barrier(cb, false);
                let written = cb.blit_encoder().is_ok_and(|mut blit| {
                    for &(buffer, src, dst, offset, len) in &copies {
                        blit.copy_buffer(buffer, src, dst, offset, len);
                    }
                    blit.try_finish().is_ok()
                });
                barrier(cb, false);
                if written {
                    for (_, va, len) in noted {
                        crate::note_write(va as usize, len, 1);
                    }
                } else {
                    report.lost_copies += copies.len() as u32;
                    dropped.extend(noted.iter().map(|&(id, ..)| id));
                }
            }
            state.unpublished(&dropped);
            for h in made {
                if state.registry.refs(h) == 0 && !state.registry.is_dead(h) {
                    tables.orphans.push((UNSEALED, h));
                    report.orphans += 1;
                }
            }
            for (_, top, kids) in tops {
                tables.pins.built_top(top, kids, UNSEALED);
            }
            report
        }
    }

    impl Tables {
        fn free(&mut self, state: &mut RtState, object: ObjectHandle) {
            if let Some(o) = self.objects.remove(&object) {
                self.generation += 1;
                // The cached set holds the object alive past `released` below; drop it now.
                self.use_set = None;
                self.by_resource.remove(&o.object.resource_id());
                let (heap, size) = (o.heap, o.heap_size);
                drop(o);
                state.released(object, heap, size);
            }
        }

        /// Command buffers up to `completed` are done: release what they
        /// retired, unless a live top level still holds it.
        fn reclaim(&mut self, state: &mut RtState, completed: u64) {
            if let Some(pass) = self.sanitize.as_mut() {
                pass.completed(completed);
            }
            for r in state.completed(completed) {
                if self.pins.retired(r.object) {
                    self.free(state, r.object);
                }
            }
            for z in self.pins.completed(completed) {
                self.free(state, z);
            }
            let mut i = 0;
            while i < self.orphans.len() {
                if self.orphans[i].0 <= completed {
                    let (_, h) = self.orphans.swap_remove(i);
                    self.free(state, h);
                } else {
                    i += 1;
                }
            }
            let records = self.sanitize.as_ref().is_some_and(|s| s.slots.waiting());
            RETIRING.store(!self.orphans.is_empty() || state.retiring() || self.pins.waiting() || records, Ordering::Release);
        }
    }

    /// Cumulative telemetry, logged at power-of-two runs (target `rt`).
    #[derive(Default)]
    struct Stats {
        runs: u64,
        report: RunReport,
        bridge: BridgeReport,
        canary_drops: u64,
        /// Skipped geometries by DXGI vertex / index format code.
        vertex_codes: BTreeMap<u32, u64>,
        index_codes: BTreeMap<u32, u64>,
        /// When the last peaks line was given ([`super::super::metal_rt_exec::peaks_due`]).
        peaks_at: Option<u64>,
        /// Previous `[vm-rt-gpu-sanitize]` cost snapshot for per-window deltas.
        last_sanitize_cost: sanitize::CostSnapshot,
    }

    impl Stats {
        fn note(&mut self, run: &RunReport, bridge: &BridgeReport, state: &mut RtState, tables: &Tables) {
            self.runs += 1;
            add_run(&mut self.report, run);
            add_bridge(&mut self.bridge, bridge);
            tally_codes(&mut self.vertex_codes, &run.skips.vertex_codes);
            tally_codes(&mut self.index_codes, &run.skips.index_codes);
            if super::super::metal_rt_exec::peaks_due(&mut self.peaks_at, victory_metal::retire::now_ms()) {
                // Peaks since the last peaks line, MiB rounded up: 0 only when nothing was taken.
                let (scratch_peak, staging_peak, heap_used_peak) = state.take_peaks();
                let mib_up = |bytes: u64| bytes.div_ceil(1 << 20);
                tracing::info!(target: "rt", runs = self.runs, scratch_peak_mib = mib_up(scratch_peak),
                    staging_peak_mib = mib_up(staging_peak), heap_used_peak_mib = mib_up(heap_used_peak),
                    staging_deferred = state.staging_deferred,
                    "Metal: native ray tracing peaks");
            }
            if !self.runs.is_power_of_two() {
                return;
            }
            let r = &self.report;
            let k = &r.skips;
            let scratch_counts = state.scratch_counts();
            tracing::info!(
                target: "rt",
                runs = self.runs,
                builds = r.builds,
                refits = r.refits,
                copies = r.copies,
                deferred = r.deferred,
                made = r.made,
                failed_ops = r.failed_ops,
                missing_bottom = r.missing_bottom,
                settles = r.settles,
                unsettled = r.unsettled,
                unreadable_instances = r.unreadable_instances,
                refused_writes = r.refused_writes,
                stub_copies = r.stub_copies,
                skipped_geometries = r.skipped_geometries,
                skip_boxes = k.boxes,
                skip_type = k.types,
                skip_unwindowed = k.unwindowed,
                skip_vfmt = k.vertex_formats,
                skip_vstride = k.vertex_strides,
                skip_ifmt = k.index_formats,
                empty_tris = k.empty_triangles,
                skip_vfmt_top = %top_codes(&self.vertex_codes),
                skip_ifmt_top = %top_codes(&self.index_codes),
                extra_vertex_formats = rt::extra_vertex_formats(),
                report = ?self.report,
                bridge = ?self.bridge,
                refused_lists = REFUSED_LISTS.load(Ordering::Relaxed),
                record_unwindowed = RECORD_UNWINDOWED.load(Ordering::Relaxed),
                record_misaligned = RECORD_MISALIGNED.load(Ordering::Relaxed),
                record_dest_misses = RECORD_DEST_MISSES.load(Ordering::Relaxed),
                resolve_past_window = RESOLVE_PAST_WINDOW.load(Ordering::Relaxed),
                submit_dest_rebinds = SUBMIT_DEST_REBINDS.load(Ordering::Relaxed),
                pool = ?state.pool.stats,
                heap_used_mib = state.pool.used() >> 20,
                heap_total_mib = state.pool.total() >> 20,
                rt_allocated_bytes = state.pool.total() + tables.scratch.iter().map(|s| s.buffer.len).sum::<u64>() + tables.staging.buffer.len
                    + wrap_bytes(SLOT_TABLE_BYTES).expect("constant slot table size"),
                scratch_overflows = scratch_counts.0,
                scratch_stalls = scratch_counts.1,
                scratch_rescues = scratch_counts.2,
                staging_overflows = state.staging.overflows,
                staging_stalls = state.staging.stalls,
                staging_rescues = state.staging.rescues,
                objects = state.registry.objects(),
                pinned = tables.pins.pinned(),
                zombies = tables.pins.zombies(),
                orphans = tables.orphans.len(),
                slot_overflows = state.registry.slot_overflows,
                canary_drops = self.canary_drops,
                lost_stub_drops = state.registry.lost_drops,
                as_encoders = state.census.encoders,
                as_segments = state.census.segments,
                as_ops = state.census.ops,
                as_ops_max_seg = state.census.max_seg_ops,
                as_par_eligible = state.census.par_eligible,
                scratch_handles_distinct = state.census.max_seg_scratch,
                rt_instance_nonfinite = rt::instance_nonfinite(),
                rt_instance_huge = rt::instance_huge(),
                "Metal: native ray tracing"
            );
            if crate::rt_xbox_decode::enabled()
                || crate::rt_xbox_decode::guard_enabled()
                || crate::rt_gpu_probe::on()
                || crate::rt_xbox_decode::refit_as_rebuild() != crate::rt_xbox_decode::RefitAsRebuild::Off
            {
                let [q16, meshlet, flip, rejected, decode_us, decode_tris, nonfinite, huge, past, guarded, bad_refs] = crate::rt_xbox_decode::counters();
                tracing::info!(
                    target: "rt",
                    runs = self.runs,
                    rt_q16_geoms = q16,
                    rt_meshlet_idx_geoms = meshlet,
                    rt_flip_geoms = flip,
                    rt_decode_rejected = rejected,
                    rt_decode_us = decode_us,
                    rt_decode_tris = decode_tris,
                    rt_decode_nonfinite = nonfinite,
                    rt_decode_huge = huge,
                    rt_decode_past_count = past,
                    rt_guard_bad_vf6 = guarded,
                    rt_blas_bad_refs = bad_refs,
                    rt_refit_rebuilds = crate::rt_xbox_decode::refit_counters()[0],
                    rt_refit_blowup = crate::rt_xbox_decode::refit_counters()[1],
                    staging_overflows = state.staging.overflows,
                    "Metal: native ray tracing xbox decode"
                );
            }
            if let Some(pass) = tables.sanitize.as_ref() {
                let [geoms, bad_geoms, bad_tris, bad_verts, nonfinite, oob_tris, fixed, refused, no_staging, no_record] = sanitize::counters();
                let cost = sanitize::cost_snapshot();
                let win = cost.delta(&self.last_sanitize_cost);
                self.last_sanitize_cost = cost;
                tracing::info!(
                    target: "rt",
                    runs = self.runs,
                    mode = ?pass.mode,
                    in_flight = SANITIZE_RECORDS - pass.slots.free(),
                    rt_gpu_geoms = geoms,
                    rt_gpu_bad_geoms = bad_geoms,
                    rt_gpu_bad_tris = bad_tris,
                    rt_gpu_bad_verts = bad_verts,
                    rt_gpu_nonfinite_verts = nonfinite,
                    rt_gpu_oob_tris = oob_tris,
                    rt_gpu_fixed = fixed,
                    rt_gpu_refused = refused,
                    rt_gpu_no_staging = no_staging,
                    rt_gpu_no_record = no_record,
                    passes = cost.passes,
                    copy_bytes = cost.copy_bytes,
                    dispatches = cost.dispatches,
                    static_geoms = cost.static_geoms,
                    dynamic_geoms = cost.dynamic_geoms,
                    repeat_geoms = cost.repeat_geoms,
                    repeat_dynamic_geoms = cost.repeat_dynamic_geoms,
                    gpu_us = cost.gpu_us(),
                    gpu_samples = cost.gpu_samples,
                    win_passes = win.passes,
                    win_copy_bytes = win.copy_bytes,
                    win_dispatches = win.dispatches,
                    win_static_geoms = win.static_geoms,
                    win_dynamic_geoms = win.dynamic_geoms,
                    win_repeat_geoms = win.repeat_geoms,
                    win_repeat_dynamic_geoms = win.repeat_dynamic_geoms,
                    win_gpu_us = win.gpu_us(),
                    pass_copy_bytes = win.pass_copy_bytes(),
                    pass_dispatches = win.pass_dispatches(),
                    pass_gpu_us = win.pass_gpu_us(),
                    max_abs_decades = %sanitize::histogram_line(),
                    staging_overflows = state.staging.overflows,
                    scratch_overflows = scratch_counts.0,
                    "[vm-rt-gpu-sanitize] Metal: native ray tracing vf6 sanitize"
                );
            }
        }
    }

    /// A run's [`AsOps`] into the frame profile. The run executes on the
    /// submit thread before that frame's present closes the profile's
    /// window (`queue.rs`, `SubmitItem::Present`), so they count in the
    /// frame that planned them.
    fn count_as_ops(ops: &super::super::metal_rt_exec::AsOps) {
        use crate::backend::metal_frame_profile::{Counter, count};
        for (counter, n) in [
            (Counter::RtBlasBuilds, ops.blas_builds),
            (Counter::RtBlasBuildTris, ops.blas_build_tris),
            (Counter::RtBlasStaticBuilds, ops.blas_static_builds),
            (Counter::RtBlasStaticBuildTris, ops.blas_static_build_tris),
            (Counter::RtBlasRefits, ops.blas_refits),
            (Counter::RtBlasRefitTris, ops.blas_refit_tris),
            (Counter::RtTlasBuilds, ops.tlas_builds),
            (Counter::RtTlasRefits, ops.tlas_refits),
            (Counter::RtTlasRefitInst, ops.tlas_refit_inst),
            (Counter::RtUpdBuiltNosrc, ops.upd_built_nosrc),
            (Counter::RtUpdBuiltNorefit, ops.upd_built_norefit),
            (Counter::RtUpdBuiltShape, ops.upd_built_shape),
            (Counter::RtUpdBuiltPolicy, ops.upd_built_policy),
            (Counter::RtRefitSrcFlat, ops.refit_src_flat),
            (Counter::RtRefitSrcPoison, ops.refit_src_poison),
            (Counter::RtRefitSrcPre3d, ops.refit_src_pre3d),
            (Counter::RtRefitBlown, ops.refit_blown),
            (Counter::RtRefitRatioMax, ops.refit_ratio_max),
            (Counter::RtRefitChainMax, ops.refit_chain_max),
            (Counter::RtRefitChainGe64, ops.refit_chain_ge64),
        ] {
            count(counter, n);
        }
    }

    impl RtNative {
        /// `MetalOp::Rt` at its place in `cb`. `barrier(cb, outside)`: an
        /// event barrier for what is outside the fence chain (AS encoders),
        /// the chain's barrier otherwise (the blit).
        pub(crate) fn execute(&self, cb: &CommandBuffer, run: &RtRun, frame: u64, barrier: &dyn Fn(&CommandBuffer, bool)) -> RunReport {
            let mut exec = self.exec.lock().unwrap_or_else(PoisonError::into_inner);
            let Exec { state, tables, last_frame, frames_since_sweep, stats } = &mut *exec;
            if *last_frame != frame {
                *last_frame = frame;
                tables.reclaim(state, crate::backend::metal_render::completed_submission());
                *frames_since_sweep += 1;
                state.begin_frame();
            }
            // The title reused the memory of these (their canary is gone), or
            // their stub never reached it. Checked outside `last_frame != frame`
            // while `*frames_since_sweep > 0` so a later RT run in the same
            // frame that introduces a new TLAS or pool pressure still sweeps
            // immediately if an earlier run deferred the sweep.
            if *frames_since_sweep > 0
                && should_sweep_for_run(rt_submit_fast_enabled(), *frames_since_sweep, state, &run.commands)
            {
                stats.canary_drops += state.sweep(UNSEALED, &TITLE) as u64;
                *frames_since_sweep = 0;
            }
            let mut session = Session {
                native: self,
                tables: &mut *tables,
                cb,
                run,
                barrier,
                writes: Vec::new(),
                slots: std::array::from_fn(|_| None),
                made: Vec::new(),
                tops: Vec::new(),
                report: BridgeReport::default(),
                pad: 0,
                frame,
            };
            settle_pending(state, metal_as_async::Wait::Run);
            crate::rt_xbox_decode::set_plan_frame(frame);
            state.set_plan(frame, crate::backend::metal_render::three_d_frame_count() > 0);
            let report = state.run(UNSEALED, &run.commands, &mut session, &Title(Some(&run.windows)));
            // Per frame: the bottom levels built with poisoned used vertices.
            crate::backend::metal_frame_profile::count(
                crate::backend::metal_frame_profile::Counter::RtBlasBadRefs,
                crate::rt_xbox_decode::take_bad_refs(),
            );
            count_as_ops(&report.as_ops);
            let bridge = session.finish(state);
            UNSEALED_WORK.store(true, Ordering::Release);
            RETIRING.store(true, Ordering::Release);
            if state.pool.wants_heap() {
                self.wake.notify_one();
            }
            stats.note(&report, &bridge, state, tables);
            report
        }
    }

    /// `VICTORY_RT_AS_VIEW_ADDR` TLAS census: each top level's stub at its
    /// `Dest`, the slot table's header and `heap` (heap entries
    /// `rt_start..`, `gpu_va`, when the bound view heap has a Metal heap).
    /// Empty without native ray tracing. Takes the RT lock.
    pub(crate) fn tlas_rows(heap: Option<&[u64]>) -> Vec<crate::rt_as_view_addr::TlasRow> {
        let Some(n) = active() else { return Vec::new() };
        let e = n.exec.lock().unwrap_or_else(PoisonError::into_inner);
        let registry = &e.state.registry;
        let mut rows = Vec::new();
        for slot in 1..=rt::TLAS_SLOTS as u8 {
            let Some(dest) = registry.slot_address(slot) else { continue };
            let k = usize::from(slot);
            let at = header_at(k) as usize;
            // SAFETY: the slot table's mapping holds every header; the GPU's
            // blits may be writing it (read as it is).
            let header_rid = unsafe { n.slots.0.mapping.0.cast::<u8>().add(at).cast::<u64>().read_unaligned() };
            let image = TITLE.read(dest, rt::INSTANCE_BASE);
            let root = image
                .as_deref()
                .and_then(|b| b.get(rt::HEADER_ROOT..rt::HEADER_ROOT + 4))
                .and_then(|w| <[u8; 4]>::try_from(w).ok())
                .map(u32::from_le_bytes);
            let state = registry.get(dest).map(|a| crate::rt_as_view_addr::AsState {
                built: a.built,
                elements: a.elements,
                generation: a.generation,
                stub_visible: a.stub_visible,
                stub_lost: a.stub_lost,
            });
            rows.push(crate::rt_as_view_addr::TlasRow {
                slot,
                dest,
                magic: TITLE.read_u32(dest + rt::STUB as u64),
                stub: image.as_deref().and_then(rt::read_stub),
                root,
                state,
                registry_rid: registry.slot_resource(slot),
                header_rid,
                header_va: n.slots.header_va(k),
                heap_entry: heap.and_then(|h| h.get(k).copied()),
            });
        }
        rows
    }

    /// `VICTORY_RT_GPU_PROBE`: each occupied top-level slot, its registry
    /// entry and the host's instance nodes of its last build (sampled and
    /// summarized). Empty without native ray tracing. Takes the RT lock.
    pub(crate) fn probe_slots() -> Vec<crate::rt_gpu_probe::SlotSample> {
        let Some(n) = active() else { return Vec::new() };
        let e = n.exec.lock().unwrap_or_else(PoisonError::into_inner);
        let registry = &e.state.registry;
        let mut slots = Vec::new();
        for slot in 1..=rt::TLAS_SLOTS as u8 {
            let Some(dest) = registry.slot_address(slot) else { continue };
            slots.push(crate::rt_gpu_probe::sample_slot(
                slot,
                dest,
                registry.get(dest).map_or(0, |a| a.elements),
                registry.slot_resource(slot),
                e.state.top_nodes(dest),
                |va| registry.bottom(va).is_some(),
                |va| registry.bottom(va).and_then(|b| crate::rt_ray_flags::geometry_of(&b.geometry_flags)),
                crate::rt_gpu_probe::suspect,
                |va| {
                    registry.bottom(va).map(|b| crate::rt_gpu_probe::History {
                        chain: b.note.refits,
                        ratio: b.note.ratio,
                        build_frame: b.note.frame,
                    })
                },
            ));
        }
        slots
    }

    /// `VICTORY_RT_USE_HEAPS`: every structure the bridge owns (each in a
    /// heap of the pool, the empty top level too) and the slot table, as
    /// clones that keep them alive while an op holds the set. Rebuilt only
    /// when the structures changed since the last call. Takes the RT lock
    /// (a leaf: nothing else is taken under it). `None` without native ray
    /// tracing.
    pub(crate) fn use_set() -> Option<Arc<crate::rt_use_heaps::UseSet>> {
        let n = active()?;
        let mut e = n.exec.lock().unwrap_or_else(PoisonError::into_inner);
        let t = &mut e.tables;
        let objects = &t.objects;
        let empty = &t._empty;
        Some(crate::rt_use_heaps::cached(&mut t.use_set, t.generation, || crate::rt_use_heaps::UseSet {
            structures: objects.values().map(|o| o.object.clone())
                .chain([empty._blas.clone(), empty.tlas.clone()]).collect(),
            slots: n.slots.0.buffer.clone(),
        }))
    }

    /// Every commit of the submit path: what was encoded since belongs to
    /// command buffer `serial`.
    pub(crate) fn seal(serial: u64) {
        if UNSEALED_WORK.swap(false, Ordering::AcqRel)
            && let Some(n) = active()
        {
            let mut e = n.exec.lock().unwrap_or_else(PoisonError::into_inner);
            settle_pending(&mut e.state, metal_as_async::Wait::Seal);
            e.state.seal(serial);
            e.tables.pins.seal(serial);
            if let Some(pass) = e.tables.sanitize.as_mut() {
                pass.slots.seal(UNSEALED, serial);
            }
            for o in &mut e.tables.orphans {
                if o.0 == UNSEALED {
                    o.0 = serial;
                }
            }
        }
    }

    /// Command buffers up to `completed` are done: release what they retired.
    pub(crate) fn reclaim(completed: u64) {
        if RETIRING.load(Ordering::Acquire)
            && let Some(n) = active()
        {
            let mut e = n.exec.lock().unwrap_or_else(PoisonError::into_inner);
            let Exec { state, tables, .. } = &mut *e;
            tables.reclaim(state, completed);
        }
    }

    /// The nine view-heap entries of the C4 slots (heap slots
    /// `HeapLayout::rt`): `IRDescriptorTableSetAccelerationStructure` of each
    /// slot header. None without native ray tracing.
    pub(crate) fn slot_entries() -> Option<[victory_metal::ir::DescriptorEntry; SLOTS]> {
        let n = active()?;
        Some(std::array::from_fn(|k| victory_metal::ir::DescriptorEntry {
            gpu_va: n.slots.header_va(k),
            texture_view_id: 0,
            metadata: 0,
        }))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The bridge never maps D3D12 flags itself: Track 2's usage is
        /// Track 1's, plus fast builds for top levels.
        #[test]
        fn usage_parity() {
            for f in 0..64 {
                assert_eq!(rt::usage_bits(rt::Kind::Bottom, f), accel::usage_from_d3d12(f), "{f:#x}");
                assert_eq!(rt::usage_bits(rt::Kind::Top, f), accel::usage_from_d3d12(f) | accel::USAGE_FAST_BUILD, "{f:#x}");
            }
            assert_eq!(rt::index_type(rt::dxgi::R16_UINT), Some(accel::INDEX_U16));
            assert_eq!(rt::index_type(rt::dxgi::R32_UINT), Some(accel::INDEX_U32));
            assert_eq!(rt::index_type(rt::dxgi::UNKNOWN), Some(accel::INDEX_NONE));
        }

        /// Sizing and building describe an empty geometry the same way.
        #[test]
        fn empty_geometry_is_normalized() {
            let empty = GeometryDesc { opaque: true, ..GeometryDesc::default() };
            let sized = metal_geometry(&empty, None, 0);
            let built = metal_geometry(&empty, Some(Resolved::default()), 0x77);
            assert_eq!(Geometry { vertex_buffer: 0, ..built }, sized);
            assert_eq!((sized.vertex_format, sized.vertex_stride, sized.triangle_count), (accel::VERTEX_FLOAT3, 12, 0));
            assert_eq!(built.vertex_buffer, 0x77);
            let kept = GeometryDesc { vertex_va: 1, vertex_stride: 16, vertex_format: accel::VERTEX_HALF3, triangle_count: 3, ..empty };
            let resolved = Resolved { vertex: (5, 64), ..Resolved::default() };
            let (sized, built) = (metal_geometry(&kept, None, 0), metal_geometry(&kept, Some(resolved), 0x77));
            assert_eq!(Geometry { vertex_buffer: 0, vertex_offset: 0, ..built }, sized);
            assert_eq!((built.vertex_buffer, built.vertex_offset, built.triangle_count), (5, 64, 3));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::metal_rt_heap::{HeapBackend, make_heap};
    use super::*;

    /// A recorded destination miss (formal/rt-missing-bottom-fix): bound at
    /// submission once something maps it, kept missed while nothing does.
    #[test]
    fn rebind_missed_binds_what_maps_now_and_keeps_the_rest() {
        let mut windows: Windows<u32> = Windows::default();
        let mut missed = vec![(0x1000, 256), (0x2000, 128)];
        let mut asked = Vec::new();
        let rebound = rebind_missed(&mut windows, &mut missed, &mut Vec::new(), |va, len| {
            asked.push((va, len));
            (va == 0x1000).then_some((7, 0x40))
        });
        assert_eq!(rebound, 1);
        assert_eq!(asked, vec![(0x1000, 256), (0x2000, 128)]);
        assert_eq!(missed, vec![(0x2000, 128)]);
        assert_eq!(windows.find(0x1000, 256), Some((&7, 0x40)));
        assert!(windows.find(0x2000, 1).is_none());
        // Mapped by the next submission.
        assert_eq!(rebind_missed(&mut windows, &mut missed, &mut Vec::new(), |_, _| Some((9, 0))), 1);
        assert!(missed.is_empty());
        assert_eq!(rebind_missed(&mut windows, &mut missed, &mut Vec::new(), |_, _| unreachable!()), 0);
    }

    /// Astra P1-3, TLC `MutStaleWindowShortcut` (formal/rt-missing-bottom-fix):
    /// command 1 records `A` on page 1, the title unmaps `A` and command 2
    /// misses it, then `A` is mapped to page 2 before submission. The miss
    /// is resolved again although a window at `A` exists, and the run's
    /// writes to `A` (`Session::finish` finds them through `windows`) land
    /// on page 2, not on page 1 the title no longer names there.
    #[test]
    fn tlc_rebind_missed_never_keeps_a_stale_window_at_the_same_address() {
        const A: u64 = 0x4000;
        const PAGE1: u32 = 1;
        const PAGE2: u32 = 2;
        let mut windows: Windows<u32> = Windows::default();
        // Command 1: its build destination and a longer read at A.
        windows.add(Window { va: A, len: 512, buffer: PAGE1, offset: 0x100 });
        // Command 2: A unmapped while it was recorded.
        let mut missed = vec![(A, 64)];
        let mut asked = Vec::new();
        let rebound = rebind_missed(&mut windows, &mut missed, &mut Vec::new(), |va, len| {
            asked.push((va, len));
            Some((PAGE2, 0x200))
        });
        assert_eq!(rebound, 1);
        assert_eq!(asked, vec![(A, 512)], "resolved again, as long as the window the run holds");
        assert!(missed.is_empty());
        assert_eq!(windows.find(A, 64), Some((&PAGE2, 0x200)));
        assert_eq!(windows.find(A, 512), Some((&PAGE2, 0x200)));

        // Only the missed length still maps: the window shrinks to it, on
        // the new page (the longer one on page 1 is stale too).
        let mut windows: Windows<u32> = Windows::default();
        windows.add(Window { va: A, len: 512, buffer: PAGE1, offset: 0 });
        let mut missed = vec![(A, 64)];
        let rebound = rebind_missed(&mut windows, &mut missed, &mut Vec::new(), |_, len| (len <= 64).then_some((PAGE2, 0)));
        assert_eq!(rebound, 1);
        assert_eq!(windows.find(A, 64), Some((&PAGE2, 0)));
        assert!(windows.find(A, 512).is_none());

        // Nothing maps A at submission (or its mapping lock is busy): it
        // stays missed, and no write goes to page 1 through command 1's
        // window. Another address keeps its window.
        let mut windows: Windows<u32> = Windows::default();
        windows.add(Window { va: A, len: 512, buffer: PAGE1, offset: 0 });
        windows.add(Window { va: 2 * A, len: 64, buffer: PAGE1, offset: 0x40 });
        let mut missed = vec![(A, 64)];
        assert_eq!(rebind_missed(&mut windows, &mut missed, &mut Vec::new(), |_, _| None), 0);
        assert_eq!(missed, vec![(A, 64)]);
        assert!(write_window(&windows, &missed, &[], A, 64).is_none());
        assert!(write_window(&windows, &missed, &[], A, 512).is_none());
        assert_eq!(write_window(&windows, &missed, &[], 2 * A, 64), Some((&PAGE1, 0x40)));
        assert_eq!(write_window(&windows, &[], &[], A, 64), Some((&PAGE1, 0)));
    }

    /// Astra P1-C: two misses at A, 256 and 4096 bytes; at submission A
    /// maps page 2 for 1024 bytes only. The 256-byte write goes to page 2;
    /// the 4096-byte one is refused, and never falls back to page 1 (the
    /// window an earlier command recorded at A), whichever order the
    /// misses were recorded in.
    #[test]
    fn shorter_miss_bound_at_submission_writes_while_a_longer_one_stays_missed() {
        const A: u64 = 0x4000;
        const PAGE1: u32 = 1;
        const PAGE2: u32 = 2;
        for misses in [[(A, 256), (A, 4096)], [(A, 4096), (A, 256)]] {
            let mut windows: Windows<u32> = Windows::default();
            windows.add(Window { va: A, len: 8192, buffer: PAGE1, offset: 0 });
            let mut missed = misses.to_vec();
            let mut rebound = Vec::new();
            let n = rebind_missed(&mut windows, &mut missed, &mut rebound, |_, len| (len <= 1024).then_some((PAGE2, 0x80)));
            assert_eq!(n, 1, "{misses:?}");
            assert_eq!(missed, vec![(A, 4096)]);
            assert_eq!(rebound, vec![A]);
            assert_eq!(write_window(&windows, &missed, &rebound, A, 256), Some((&PAGE2, 0x80)));
            assert!(write_window(&windows, &missed, &rebound, A, 4096).is_none());
            assert!(write_window(&windows, &missed, &rebound, A, 1024).is_none(), "only the length bound at submission");
        }
    }

    #[test]
    fn only_an_armed_native_renderer_requests_the_shared_event() {
        let untouched = || panic!("inactive RT must not touch the device");
        for requested in [None, Some("off"), Some("log")] {
            let mode = rt::Mode::parse(requested, Some("1")).0;
            assert_eq!(require_native_order(mode, untouched, untouched), Err(None));
        }
        assert!(require_native_order(rt::Mode::Native, || false, untouched).is_err());
        assert!(matches!(require_native_order(rt::Mode::Native, || true, || false), Err(Some(_))));
        assert_eq!(require_native_order(rt::Mode::Native, || true, || true), Ok(()));
    }

    #[test]
    fn slim_requires_native() {
        let slim = Some(std::ffi::OsStr::new("slim"));
        for (mode, arm, recorder) in [
            (None, None, false), (Some("off"), Some("1"), true),
            (Some("log"), Some("1"), true), (Some("native"), None, true),
            (Some("native"), Some("1"), false), (Some("native"), Some("1"), true),
        ] {
            let native = rt::Mode::parse(mode, arm).0 == rt::Mode::Native && recorder;
            assert_eq!(slim_needs_downgrade(slim, || native), !native);
        }
        for request in [None, Some("0"), Some("off"), Some("1"), Some("SLIM")] {
            assert!(!slim_needs_downgrade(request.map(std::ffi::OsStr::new), || {
                panic!("regular startup must not initialize native RT")
            }));
        }
    }

    #[test]
    fn slot_header_layout() {
        let h = slot_header(0x1122_3344_5566_7788, 0xaabb_ccdd_0000_1000);
        assert_eq!(h.len(), 64);
        assert_eq!(u64::from_le_bytes(h[0..8].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(u64::from_le_bytes(h[8..16].try_into().unwrap()), 0xaabb_ccdd_0000_1000);
        assert!(h[16..].iter().all(|&b| b == 0));
    }

    /// The nine headers, then nine `contribution[]` arrays, none overlapping.
    #[test]
    fn slot_table_layout() {
        assert_eq!(SLOTS, 9);
        assert_eq!(HEADERS_BYTES, 576);
        for k in 0..SLOTS {
            assert_eq!(header_at(k), 64 * k as u64);
            assert!(contributions_at(k) >= HEADERS_BYTES);
            assert_eq!(contributions_at(k) % 16, 0);
        }
        assert_eq!(contributions_at(SLOTS - 1) + SLOT_INSTANCES as u64 * 4, SLOT_TABLE_BYTES);
        assert_eq!(parse_mb(None, DEFAULT_SCRATCH_MB), 192);
        assert_eq!(parse_mb(Some(" 64 "), DEFAULT_STAGING_MB), 64);
        assert_eq!(parse_mb(Some("0"), DEFAULT_STAGING_MB), 48);
        assert_eq!(parse_mb(Some("x"), 7), 7);
    }

    /// H4: Metal is never asked for a top level of 0 instances, and the
    /// one record it may then look at lies inside staging.
    #[test]
    fn tlas_never_asks_for_zero_instances() {
        assert_eq!(instance_room(0), 1);
        assert_eq!(instance_room(5), 5);
        assert!(STAGING_TAIL >= rt::METAL_INSTANCE_BYTES as u64);
        // An upload ending at the ring's room leaves the tail for the record.
        let room = 3 << 20;
        assert!(upload_fits(room - 72, 72, room));
        assert!(!upload_fits(room - 71, 72, room));
        assert!(!upload_fits(u64::MAX, 2, room));
        // A run of n builds makes at most 2n + 1 AS encoders and one blit.
        assert_eq!(encoder_bound(0), 3);
        assert_eq!(encoder_bound(4), 11);
        assert_eq!(encoder_bound(1000), 64);
    }

    #[test]
    fn top_level_children_by_resource_id() {
        let mut records = vec![0u8; 3 * rt::METAL_INSTANCE_BYTES];
        for (i, rid) in [0xa1u64, 0, 0xa3].into_iter().enumerate() {
            records[72 * i + 64..72 * i + 72].copy_from_slice(&rid.to_le_bytes());
        }
        assert_eq!(instance_resource_ids(&records, 3), [0xa1, 0, 0xa3]);
        assert_eq!(instance_resource_ids(&records, 2), [0xa1, 0]);
        assert!(instance_resource_ids(&records, 0).is_empty());
    }

    struct Made(u64);
    impl HeapBackend for Made {
        fn new_heap(&mut self, _bytes: u64) -> Option<u64> {
            Some(self.0)
        }
        fn add_to_residency(&mut self, _heap: u64) {}
        fn commit_residency(&mut self) {}
    }

    struct Panics;
    impl HeapBackend for Panics {
        fn new_heap(&mut self, _bytes: u64) -> Option<u64> {
            panic!("Metal fell over");
        }
        fn add_to_residency(&mut self, _heap: u64) {}
        fn commit_residency(&mut self) {}
    }

    /// Whatever becomes of a planned heap, the pool plans again.
    #[test]
    fn grow_guard_never_leaks_growing() {
        let lock = Mutex::new(HeapPool::new(100, 1000));
        let guard = GrowGuard::plan(&lock).expect("no heap yet");
        assert!(lock.lock().unwrap().plan_grow().is_none(), "one heap in flight");
        drop(guard);
        assert!(lock.lock().unwrap().wants_heap(), "dropped: asked again");

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard = GrowGuard::plan(&lock).expect("asked again");
            let _ = make_heap(guard.plan_ref(), &mut Panics);
            guard.install(None)
        }));
        assert!(panicked.is_err());
        assert!(!lock.is_poisoned(), "Metal is never called under the lock");
        assert!(lock.lock().unwrap().wants_heap(), "after a panic");

        let guard = GrowGuard::plan(&lock).unwrap();
        assert!(!guard.install(None));
        assert!(lock.lock().unwrap().wants_heap(), "after a refusal");

        let guard = GrowGuard::plan(&lock).unwrap();
        let key = make_heap(guard.plan_ref(), &mut Made(7));
        assert!(guard.install(key.map(|k| (k, ()))));
        let pool = lock.lock().unwrap();
        assert_eq!(pool.current(), Some(7));
        assert!(!pool.wants_heap(), "an empty heap needs no other");
    }

    /// A backend that checks the lock is free whenever Metal is called.
    struct Unlocked<'a>(&'a Mutex<HeapPool>, u64);
    impl HeapBackend for Unlocked<'_> {
        fn new_heap(&mut self, _bytes: u64) -> Option<u64> {
            assert!(self.0.try_lock().is_ok(), "new_heap under the lock");
            Some(0x4ea9)
        }
        fn add_to_residency(&mut self, _heap: u64) {
            assert!(self.0.try_lock().is_ok(), "residency under the lock");
        }
        fn commit_residency(&mut self) {
            assert!(self.0.try_lock().is_ok(), "commit under the lock");
            self.1 += 1;
        }
    }

    #[test]
    fn grow_guard_commits_outside_the_lock() {
        let lock = Mutex::new(HeapPool::new(100, 300));
        let guard = GrowGuard::plan(&lock).unwrap();
        let mut backend = Unlocked(&lock, 0);
        let key = make_heap(guard.plan_ref(), &mut backend);
        assert_eq!(backend.1, 1);
        assert!(guard.install(key.map(|k| (k, ()))));
        let pool = lock.lock().unwrap();
        assert_eq!((pool.stats.heaps_made, pool.stats.commits), (1, 1));
    }

    /// H8: a bottom level a live top level holds as an instance is not
    /// released when it retires, only once that top level was rebuilt
    /// without it (and that command buffer completed) or retired itself.
    #[test]
    fn pins_hold_a_bottom_level_until_its_top_level_is_rebuilt_and_done() {
        const T: ObjectHandle = 100;
        const A: ObjectHandle = 1;
        const B: ObjectHandle = 2;
        let mut pins = Pins::default();
        assert!(pins.retired(42), "never pinned: free at once");
        pins.built_top(T, vec![A, B, B], UNSEALED);
        pins.seal(5);
        assert!(!pins.retired(A), "T holds A");
        assert_eq!(pins.zombies(), 1);
        assert!(pins.completed(5).is_empty(), "T is still built over A");

        // T rebuilt over B alone in command buffer 7.
        pins.built_top(T, vec![B], UNSEALED);
        pins.seal(7);
        assert!(pins.completed(6).is_empty());
        assert_eq!(pins.completed(7), [A], "unpinned once 7 is done");
        assert_eq!(pins.pinned(), 1);

        // B retires while T holds it; then T retires: B goes with it.
        assert!(!pins.retired(B));
        assert!(pins.retired(T), "a top level is never pinned");
        assert!(pins.waiting());
        assert_eq!(pins.completed(7), [B]);
        assert!(!pins.waiting());
        assert_eq!((pins.pinned(), pins.zombies()), (0, 0));
    }

    #[test]
    fn run_windows_merge_and_find() {
        let w = |va, len, buffer, offset| Window { va, len, buffer, offset };
        let mut windows = Windows::default();
        windows.add(w(0x1000, 16, 1u64, 0));
        windows.add(w(0x1000, 64, 2, 8));
        windows.add(w(0x1000, 32, 3, 0));
        assert_eq!(windows.find(0x1000, 64), Some((&2, 8)), "the longer wins");
        assert_eq!(windows.find(0x1000, 65), None);
        assert_eq!(windows.find(0x1001, 1), None, "by first address");
        let mut other = Windows::default();
        other.add(w(0x2000, 8, 4, 0));
        other.add(w(0x1000, 128, 5, 16));
        windows.append(other);
        assert_eq!(windows.find(0x2000, 8), Some((&4, 0)));
        assert_eq!(windows.find(0x1000, 100), Some((&5, 16)));
        assert_eq!(windows.iter().count(), 2);
        for w in windows.iter_mut() {
            w.offset += 1;
        }
        assert_eq!(windows.find(0x2000, 8), Some((&4, 1)));
    }

    fn triangle_desc(triangles: rt::Triangles) -> rt::GeometryDesc {
        let (desc, supported) = rt::GeometryDesc::from_geometry(&rt::Geometry { flags: 3, shape: rt::Shape::Triangles(triangles) });
        assert!(supported);
        desc
    }

    /// The windows of one geometry: vertices, indices, transform; a missing
    /// or misaligned one keeps the geometry empty.
    #[test]
    fn geometry_windows_need_aligned_offsets() {
        let t = rt::Triangles {
            index_format: rt::dxgi::R32_UINT,
            vertex_format: rt::dxgi::R32G32B32_FLOAT,
            index_count: 6,
            vertex_count: 4,
            index_va: 0x2_0000,
            vertex_va: 0x1_0000,
            vertex_stride: 12,
            transform_va: 0x3_0000,
        };
        // Each window at its address's low byte.
        let at = |va: u64, _len: u64| Some((va, va & 0xff));
        let got = geometry_windows(&triangle_desc(t), 4, at).unwrap();
        let lens: Vec<(u64, u64)> = got.iter().map(|w| (w.va, w.len)).collect();
        assert_eq!(lens, [(0x1_0000, 48), (0x2_0000, 24), (0x3_0000, 48)]);
        let moved = rt::Triangles { vertex_va: 0x1_0002, ..t };
        assert_eq!(geometry_windows(&triangle_desc(moved), 4, at).unwrap()[0].offset, 2, "source for a rebase blit");
        let indices = rt::Triangles { index_va: 0x2_0002, index_format: rt::dxgi::R32_UINT, ..t };
        assert_eq!(geometry_windows(&triangle_desc(indices), 2, at).unwrap_err(), Unwindowed::Misaligned, "u32 indices");
        let short = rt::Triangles { index_format: rt::dxgi::R16_UINT, ..indices };
        assert_eq!(geometry_windows(&triangle_desc(short), 2, at).unwrap()[1].len, 12, "six u16 indices");
        let matrix = rt::Triangles { transform_va: t.transform_va + 2, ..t };
        assert_eq!(geometry_windows(&triangle_desc(matrix), 2, at).unwrap_err(), Unwindowed::Misaligned, "packed transform needs four bytes");
        let none = |_: u64, _: u64| None::<(u64, u64)>;
        assert_eq!(geometry_windows(&triangle_desc(t), 4, none).unwrap_err(), Unwindowed::Missing);
        let empty = rt::Triangles { vertex_count: 2, index_format: rt::dxgi::UNKNOWN, ..t };
        assert!(geometry_windows(&triangle_desc(empty), 4, none).unwrap().is_empty(), "no triangle, no window");
    }

    /// Formula A: past `VertexCount` the vertex window holds what the
    /// indices name, and is missing (not `VertexCount`'s) when the title
    /// maps less: the plan would need the wide one.
    #[test]
    fn geometry_windows_used_never_falls_back_to_vertex_count() {
        let t = rt::Triangles {
            index_format: rt::dxgi::R16_UINT,
            vertex_format: rt::dxgi::R32G32B32_FLOAT,
            index_count: 6,
            vertex_count: 4,
            index_va: 0x2_0000,
            vertex_va: 0x1_0000,
            vertex_stride: 12,
            transform_va: 0,
        };
        let desc = triangle_desc(t);
        let narrow = |va: u64, len: u64| (len <= 48 || va != 0x1_0000).then_some((va, 0u64));
        assert_eq!(geometry_windows_used(&desc, Some(10), 4, narrow, |_, _, _| 0).unwrap_err(), Unwindowed::Missing);
        assert_eq!(geometry_windows_used(&desc, Some(4), 4, narrow, |_, _, _| 0).unwrap()[0].len, 48, "within VertexCount");
        let wide = |va: u64, _len: u64| Some((va, 0u64));
        assert_eq!(geometry_windows_used(&desc, Some(10), 4, wide, |_, _, _| 0).unwrap()[0].len, 120, "ten vertices");
    }

    // ---- v3.1: decoded windows past VertexCount, past_window updates, REFIT_AS_REBUILD ----

    fn v31_decoded(vertex_count: u32) -> (rt::GeometryDesc, rt::GeometryDesc) {
        let t = rt::Triangles {
            index_format: rt::dxgi::R16_UINT,
            vertex_format: rt::dxgi::R32G32B32_FLOAT,
            index_count: 6,
            vertex_count,
            index_va: 0x2_0000,
            vertex_va: 0x1_0000,
            vertex_stride: 12,
            transform_va: 0x3_0000,
        };
        let g = rt::Geometry { flags: 3, shape: rt::Shape::Triangles(t) };
        let (on, skip) = rt::GeometryDesc::classify_xbox(&g, false, rt::TypelessIndex(false), true);
        assert!(skip.is_none() && on.xbox.on, "an indexed geometry is the decoder's");
        let (off, skip) = rt::GeometryDesc::classify_xbox(&g, false, rt::TypelessIndex(false), false);
        assert!(skip.is_none() && !off.xbox.on);
        (on, off)
    }

    /// (b): only a decoded geometry's vertex window runs to the end of its
    /// buffer; its index and transform windows, and an undecoded geometry's
    /// vertex window, stay as asked.
    #[test]
    fn decoded_vertex_window_runs_to_the_buffer_end() {
        let (on, off) = v31_decoded(4);
        // Each range 0x40 into a buffer of its own; the buffer is its length.
        let at = |_va: u64, _len: u64| Some((0x1000u64, 0x40u64));
        let room = |b: &u64, va: u64, offset: u64| {
            assert_eq!((va, offset), (0x1_0000, 0x40), "asked of the vertex window only");
            *b - offset
        };
        let got = geometry_windows_used(&on, Some(4), 4, at, room).unwrap();
        assert_eq!(got.iter().map(|w| (w.va, w.len)).collect::<Vec<_>>(), [(0x1_0000, 0x1000 - 0x40), (0x2_0000, 12), (0x3_0000, 48)]);
        // A section's buffer that is not linear past the request: as asked.
        assert_eq!(geometry_windows_used(&on, Some(4), 4, at, |_, _, _| 0).unwrap()[0].len, 48);
        let got = geometry_windows_used(&off, None, 4, at, room).unwrap();
        assert_eq!(got.iter().map(|w| (w.va, w.len)).collect::<Vec<_>>(), [(0x1_0000, 48), (0x2_0000, 12), (0x3_0000, 48)]);
        // Longer wins: a decoded window and an undecoded one of the same stream.
        let mut windows = Windows::default();
        for w in geometry_windows_used(&on, Some(4), 4, at, room).unwrap() {
            windows.add(w);
        }
        assert_eq!(windows.room(0x1_0000, |b, _, offset| b.saturating_sub(offset)), Some(0x1000 - 0x40));
        assert_eq!(windows.len_at(0x1_0000), Some(0x1000 - 0x40), "what rebind_missed and the write taint read too");
    }

    /// After a refresh gave the window a shorter buffer
    /// (`metal_guest::refresh_guest_buffer` resolves the buffer's own
    /// request, not the window's length) the plan's room is what the buffer
    /// holds now, as resolve's `upload_fits` asks: the two agree.
    #[test]
    fn room_follows_a_shorter_refreshed_buffer_as_resolve_does() {
        let (on, _) = v31_decoded(4);
        let mut windows = Windows::default();
        for w in geometry_windows_used(&on, Some(4), 4, |_va: u64, _len: u64| Some((0x1000u64, 0x40u64)), |b, _, offset| *b - offset).unwrap() {
            windows.add(w);
        }
        for w in windows.iter_mut() {
            w.buffer = 0x100;
        }
        // 30 vertices by the plan: 29 * 12 + 12 = 360 bytes, past the new buffer's 0xc0.
        let grown = rt::GeometryDesc { vertex_count: 30, ..on };
        let bytes = grown.vertex_bytes().unwrap();
        assert_eq!(windows.room(0x1_0000, |b, _, offset| b.saturating_sub(offset)), Some(0x100 - 0x40), "no more than the buffer holds now");
        assert!(windows.room(0x1_0000, |b, _, offset| b.saturating_sub(offset)).is_some_and(|room| bytes > room), "the plan empties the geometry");
        let mut copies = VertexCopies::new();
        let found = vertex_window(&windows, &grown, 4, |b| *b, &mut copies, &mut |_, _| None);
        assert!(found.is_none(), "as resolve would refuse it");
        let fits = rt::GeometryDesc { vertex_count: 16, ..on };
        assert!(windows.room(0x1_0000, |b, _, offset| b.saturating_sub(offset)).is_some_and(|room| fits.vertex_bytes().unwrap() <= room));
        assert!(vertex_window(&windows, &fits, 4, |b| *b, &mut copies, &mut |_, _| Some(0)).is_some(), "kept by both");
    }

    /// With `VICTORY_RT_TYPELESS_INDEX=1`, typeless indices get the windows
    /// of their typed forms: the exact extent, the index-size and platform
    /// offset alignment, and nothing past the window's end.
    #[test]
    fn typeless_index_windows_match_their_typed_forms() {
        let on = rt::TypelessIndex(true);
        let desc = |index_format: u32, index_va: u64| {
            let t = rt::Triangles {
                index_format,
                vertex_format: rt::dxgi::R32G32B32_FLOAT,
                index_count: 6,
                vertex_count: 4,
                index_va,
                vertex_va: 0x1_0000,
                vertex_stride: 12,
                transform_va: 0,
            };
            let (desc, kept) = rt::GeometryDesc::from_geometry_with(&rt::Geometry { flags: 0, shape: rt::Shape::Triangles(t) }, on);
            assert!(kept);
            desc
        };
        // Buffers of 0x100 bytes; offsets are the address's low byte.
        let at = |va: u64, len: u64| ((va & 0xff) + len <= 0x100).then_some((va, va & 0xff));
        for (typeless, typed, bytes) in [(rt::dxgi::R16_TYPELESS, rt::dxgi::R16_UINT, 12), (rt::dxgi::R32_TYPELESS, rt::dxgi::R32_UINT, 24)] {
            let got = geometry_windows(&desc(typeless, 0x2_0000), 4, at).unwrap();
            assert_eq!(got.iter().map(|w| (w.va, w.len)).collect::<Vec<_>>(), [(0x1_0000, 48), (0x2_0000, bytes)]);
            assert_eq!(got, geometry_windows(&desc(typed, 0x2_0000), 4, at).unwrap());
            // The last whole extent at the buffer's end fits; one more index does not.
            assert!(geometry_windows(&desc(typeless, 0x2_0100 - bytes), 2, at).is_ok());
            let short = 0x2_0100 - bytes + if typeless == rt::dxgi::R16_TYPELESS { 2 } else { 4 };
            assert_eq!(geometry_windows(&desc(typeless, short), 2, at).unwrap_err(), Unwindowed::Missing, "truncated");
        }
        // Index-size aligned but not platform aligned.
        assert_eq!(geometry_windows(&desc(rt::dxgi::R16_TYPELESS, 0x2_0002), 4, at).unwrap_err(), Unwindowed::Misaligned);
        assert_eq!(geometry_windows(&desc(rt::dxgi::R32_TYPELESS, 0x2_0004), 8, at).unwrap_err(), Unwindowed::Misaligned);
        // An offset off the index size even where the address is aligned.
        let skewed = |va: u64, len: u64| at(va, len).map(|(b, o)| (b, o + 2));
        assert_eq!(geometry_windows(&desc(rt::dxgi::R32_TYPELESS, 0x2_0000), 1, skewed).unwrap_err(), Unwindowed::Misaligned);
    }

    #[test]
    fn a_slot_stages_all_contributions_with_its_header() {
        let bytes = slot_upload(9, 0x1234, &[4, 7]).unwrap();
        assert_eq!(&bytes[..rt::SLOT_HEADER_BYTES], &slot_header(9, 0x1234));
        assert_eq!(&bytes[rt::SLOT_HEADER_BYTES..], &[4, 0, 0, 0, 7, 0, 0, 0]);
        assert!(slot_upload(0, 0x1234, &[]).is_none());
        assert!(slot_upload(9, 0x1234, &vec![0; SLOT_INSTANCES + 1]).is_none());
    }

    #[test]
    fn no_copy_regions_cover_the_logical_tail_in_whole_macos_pages() {
        assert_eq!(wrap_bytes(DEFAULT_SCRATCH_MB << 20), Some(192 << 20));
        assert_eq!(wrap_bytes((DEFAULT_STAGING_MB << 20) + STAGING_TAIL), Some(50_348_032));
        assert_eq!(wrap_bytes(SLOT_TABLE_BYTES), Some(2_375_680));
        assert_eq!(wrap_bytes(0), None);
        assert_eq!(wrap_bytes(u64::MAX), None);
    }

    /// `VICTORY_RT_SCRATCH_SLOTS`: unset or `1` is the one buffer of the
    /// base, the same size and the same `useResources` list; a bad value is
    /// one buffer too (the caller warns).
    #[test]
    fn scratch_slots_default_to_the_one_buffer_of_the_base() {
        use super::super::metal_rt_exec::{MAX_SCRATCH_SLOTS, parse_scratch_slots};
        assert_eq!(parse_scratch_slots(None), Ok(1));
        assert_eq!(parse_scratch_slots(Some("1")), Ok(1));
        assert_eq!(parse_scratch_slots(Some(" 4 ")), Ok(4));
        assert_eq!(parse_scratch_slots(Some("8")), Ok(MAX_SCRATCH_SLOTS));
        for bad in ["", "0", "9", "-1", "two", "2.0"] {
            assert_eq!(parse_scratch_slots(Some(bad)), Err(1), "{bad:?}");
        }

        let total = DEFAULT_SCRATCH_MB << 20;
        assert_eq!(scratch_slot_bytes(total, 1), Some(total));
        assert_eq!(scratch_slot_bytes(total, 4), Some(48 << 20));
        // 192 MiB / 7 rounds up to whole 16 KiB pages.
        let seventh = scratch_slot_bytes(total, 7).unwrap();
        assert!(seventh.is_multiple_of(WRAP_PAGE) && seventh * 7 >= total && seventh - total / 7 < WRAP_PAGE);

        let one = ScratchSlots::new(1, |i| Some(0x5c00 + i as u64)).unwrap();
        assert_eq!(one.uses(|&h| h, 0x57a9), [0x5c00, 0x57a9], "the base's [scratch, staging]");
        assert_eq!((one.get(0), one.get(1)), (Some(&0x5c00), None));
        let four = ScratchSlots::new(4, |i| Some(0x5c00 + i as u64)).unwrap();
        assert_eq!(four.uses(|&h| h, 0x57a9), [0x5c00, 0x5c01, 0x5c02, 0x5c03, 0x57a9]);
        assert!(ScratchSlots::new(4, |i| (i < 3).then_some(i)).is_none(), "a refused buffer fails startup");
    }

    #[test]
    fn vertex_offset_four_with_stride_twelve_is_rebased_even_after_remap() {
        let triangles = rt::Triangles {
            vertex_va: 0x1004, vertex_format: rt::dxgi::R32G32B32_FLOAT,
            vertex_stride: 12, vertex_count: 3, ..Default::default()
        };
        let desc = triangle_desc(triangles);
        let mut windows = Windows::default();
        for w in geometry_windows(&desc, 4, |_, _| Some((7, 4))).unwrap() { windows.add(w); }
        let mut copies = VertexCopies::new();
        let mut stage = |bytes, align| { assert_eq!((bytes, align), (36, 12)); Some(120) };
        assert_eq!(vertex_window(&windows, &desc, 4, |_| 40, &mut copies, &mut stage), Some(VertexBuffer::Staging(120)));
        assert_eq!(vertex_window(&windows, &desc, 4, |_| 40, &mut copies, &mut |_, _| panic!("already staged")),
            Some(VertexBuffer::Staging(120)));
        let copy = copies.values().next().unwrap();
        assert_eq!((*copy.buffer, copy.source, copy.destination, copy.bytes), (7, 4, 120, 36));
        drop(copies);
        windows.iter_mut().next().unwrap().offset = 24;
        assert_eq!(vertex_window(&windows, &desc, 4, |_| 60, &mut HashMap::new(), &mut |_, _| panic!("direct")),
            Some(VertexBuffer::Title(&7, 24)));
        windows.iter_mut().next().unwrap().offset = 4;
        assert!(vertex_window(&windows, &desc, 4, |_| 40, &mut HashMap::new(), &mut |_, _| None).is_none());
        assert!(vertex_window(&windows, &desc, 4, |_| 39, &mut HashMap::new(), &mut |_, _| panic!("short buffer")).is_none());
        windows.iter_mut().next().unwrap().len = 35;
        assert!(vertex_window(&windows, &desc, 4, |_| 40, &mut HashMap::new(), &mut |_, _| panic!("short window")).is_none());
        assert_eq!(vertex_alignment(12, 256), Some(768));
    }

    #[test]
    fn reports_add_up() {
        let mut total = RunReport::default();
        let one = RunReport { builds: 2, deferred: 1, missing_bottom: 3, unreadable_instances: 1, ..RunReport::default() };
        add_run(&mut total, &one);
        add_run(&mut total, &one);
        assert_eq!((total.builds, total.deferred, total.missing_bottom, total.unreadable_instances), (4, 2, 6, 2));
        let mut skipped = RunReport::default();
        for skip in [rt::Skip::Boxes, rt::Skip::Unwindowed, rt::Skip::VertexFormat(16), rt::Skip::VertexFormat(16), rt::Skip::IndexFormat(53)] {
            skipped.skips.note(skip);
        }
        skipped.skips.empty_triangles = 1;
        add_run(&mut total, &skipped);
        add_run(&mut total, &skipped);
        let k = &total.skips;
        assert_eq!((k.boxes, k.unwindowed, k.vertex_formats, k.index_formats, k.empty_triangles, k.total()), (2, 2, 4, 2, 2, 10));
        let (mut vertex, mut index) = (BTreeMap::new(), BTreeMap::new());
        assert_eq!(top_codes(&vertex), "-");
        tally_codes(&mut vertex, &skipped.skips.vertex_codes);
        tally_codes(&mut vertex, &skipped.skips.vertex_codes);
        tally_codes(&mut index, &skipped.skips.index_codes);
        assert_eq!((top_codes(&vertex), top_codes(&index)), ("16:4".to_owned(), "53:1".to_owned()));
        vertex.insert(34, 9);
        vertex.insert(2, 4);
        assert_eq!(top_codes(&vertex), "34:9,2:4,16:4", "by count, then code");
        // Every distinct code of a run is kept: a fifth, skipped most, leads.
        let mut many = RunReport::default();
        for code in [1, 2, 3, 4] {
            many.skips.note(rt::Skip::VertexFormat(code));
        }
        for _ in 0..1000 {
            many.skips.note(rt::Skip::VertexFormat(99));
        }
        let mut codes = BTreeMap::new();
        tally_codes(&mut codes, &many.skips.vertex_codes);
        assert_eq!(top_codes(&codes), "99:1000,1:1,2:1,3:1,4:1");
        // Lifetime totals saturate.
        let mut full = RunReport { skipped_geometries: u32::MAX, ..RunReport::default() };
        full.skips.boxes = u32::MAX;
        full.skips.empty_triangles = u32::MAX;
        add_run(&mut full, &RunReport { skipped_geometries: 5, ..skipped.clone() });
        let k = &full.skips;
        assert_eq!((full.skipped_geometries, k.boxes, k.empty_triangles, k.total()), (u32::MAX, u32::MAX, u32::MAX, u32::MAX));
        let mut bridge = BridgeReport::default();
        add_bridge(&mut bridge, &BridgeReport { orphans: 2, unwindowed_writes: 1, ..BridgeReport::default() });
        assert_eq!((bridge.orphans, bridge.unwindowed_writes), (2, 1));
    }

    #[test]
    fn rt_submit_fast_parse_and_sweep_cadence() {
        assert!(parse_rt_submit_fast(None), "unset is on");
        assert!(parse_rt_submit_fast(Some("")), "empty is on");
        assert!(!parse_rt_submit_fast(Some("0")));
        assert!(!parse_rt_submit_fast(Some("off")));
        assert!(!parse_rt_submit_fast(Some("false")));
        assert!(parse_rt_submit_fast(Some("1")));
        assert!(parse_rt_submit_fast(Some("on")));
        assert!(parse_rt_submit_fast(Some("TRUE")));

        // Off (`0`): always sweeps every frame.
        for f in 0..=RT_SWEEP_INTERVAL_FRAMES {
            assert!(should_run_sweep(false, f, false, false));
        }
        // Fast (on): skips frames 1..RT_SWEEP_INTERVAL_FRAMES unless pool or TLAS pressure is true.
        for f in 1..RT_SWEEP_INTERVAL_FRAMES {
            assert!(!should_run_sweep(true, f, false, false));
            assert!(should_run_sweep(true, f, true, false), "pool pressure must trigger immediate sweep");
            assert!(should_run_sweep(true, f, false, true), "TLAS pressure must trigger immediate sweep");
        }
        assert!(should_run_sweep(true, RT_SWEEP_INTERVAL_FRAMES, false, false));
    }

    #[test]
    fn rt_submit_fast_tlas_kids_dedup_pins_parity() {
        // Build 6 Metal instance records: 3 pointing to rid 101 (-> handle 11),
        // 2 pointing to rid 202 (-> handle 22), 1 invisible (rid 0).
        let rids = [101u64, 202, 101, 0, 202, 101];
        let mut records = vec![0u8; rids.len() * rt::METAL_INSTANCE_BYTES];
        for (idx, &rid) in rids.iter().enumerate() {
            let base = idx * rt::METAL_INSTANCE_BYTES;
            records[base + 64..base + 72].copy_from_slice(&rid.to_le_bytes());
        }
        let lookup = |rid: u64| match rid {
            101 => Some(11u64),
            202 => Some(22u64),
            _ => None,
        };

        let raw_kids = collect_tlas_kids(&records, rids.len() as u32, false, lookup);
        let dedup_kids = collect_tlas_kids(&records, rids.len() as u32, true, lookup);
        assert_eq!(raw_kids, vec![11, 22, 11, 22, 11]);
        assert_eq!(dedup_kids, vec![11, 22]);

        // Verify exact Pins liveness parity across build, retire, replace, and complete.
        let (mut pins_raw, mut pins_dedup) = (Pins::default(), Pins::default());
        pins_raw.built_top(900, raw_kids, 1);
        pins_dedup.built_top(900, dedup_kids, 1);
        assert_eq!(pins_raw.pinned(), pins_dedup.pinned());
        assert_eq!(pins_raw.retired(11), pins_dedup.retired(11)); // both false (pinned)
        assert_eq!(pins_raw.zombies(), pins_dedup.zombies());

        // Replace TLAS 900 with empty kids at serial 2.
        pins_raw.built_top(900, Vec::new(), 2);
        pins_dedup.built_top(900, Vec::new(), 2);
        assert_eq!(pins_raw.completed(1), pins_dedup.completed(1)); // still waiting on serial 2
        let mut freed_raw = pins_raw.completed(2);
        let mut freed_dedup = pins_dedup.completed(2);
        freed_raw.sort_unstable();
        freed_dedup.sort_unstable();
        assert_eq!(freed_raw, vec![11]);
        assert_eq!(freed_dedup, freed_raw);
        assert_eq!(pins_raw.pinned(), pins_dedup.pinned());
        assert_eq!(pins_raw.zombies(), pins_dedup.zombies());
    }

    /// P2-2: N indexed geometries sharing `(vertex_va, vertex_count, stride)`
    /// allocate the packed vertex staging buffer once instead of N times;
    /// unindexed geometries stay per-geometry, and a failed index allocation
    /// never caches an unwritten vertex staging buffer.
    #[test]
    fn sanitize_vertex_staging_deduplicates_shared_indexed_streams() {
        let mut cache = SanitizeVertexCache::new();
        let mut next = 0u64;
        let mut allocs: Vec<u64> = Vec::new();
        let make = |index: sanitize::IndexKind, vcount: u32, stride: u64, tris: u32| sanitize::Source {
            vertex_offset: 0,
            vertex_stride: stride,
            vertex_count: vcount,
            triangle_count: tris,
            index,
            index_offset: 0,
        };
        // 4 indexed geometries sharing (va = 0x1000, vcount = 100, stride = 24):
        // vertex buffer (1200 B) is allocated ONCE, index buffers 4 times.
        let mut results = Vec::new();
        {
            let mut stage = |bytes: u64, align: u64| -> Option<u64> {
                let at = next.next_multiple_of(align);
                next = at + bytes;
                allocs.push(bytes);
                Some(at)
            };
            for t in [10u32, 20, 30, 40] {
                let src = make(sanitize::IndexKind::U16, 100, 24, t);
                results.push(stage_sanitize_copies(&mut cache, 0x1000, &src, 16, &mut stage).expect("staged"));
            }
        }
        assert!(!results[0].reused_vertices);
        for r in &results[1..] {
            assert!(r.reused_vertices);
            assert_eq!(r.vertex_offset, results[0].vertex_offset);
        }
        assert_eq!(allocs.iter().filter(|&&b| b == 1200).count(), 1);
        assert_eq!(allocs.len(), 1 + 4);

        let mut stage = |bytes: u64, align: u64| -> Option<u64> {
            let at = next.next_multiple_of(align);
            next = at + bytes;
            allocs.push(bytes);
            Some(at)
        };
        // Different stride allocates a fresh vertex buffer.
        let diff_stride = make(sanitize::IndexKind::U32, 100, 32, 5);
        let r_stride = stage_sanitize_copies(&mut cache, 0x1000, &diff_stride, 16, &mut stage).expect("staged");
        assert!(!r_stride.reused_vertices);
        assert_ne!(r_stride.vertex_offset, results[0].vertex_offset);

        // Unindexed geometries stay per-geometry even at the same (va, vcount, stride).
        let unindexed = make(sanitize::IndexKind::None, 100, 24, 10);
        let r_u1 = stage_sanitize_copies(&mut cache, 0x1000, &unindexed, 16, &mut stage).expect("staged");
        let r_u2 = stage_sanitize_copies(&mut cache, 0x1000, &unindexed, 16, &mut stage).expect("staged");
        assert!(!r_u1.reused_vertices);
        assert!(!r_u2.reused_vertices);
        assert_ne!(r_u1.vertex_offset, results[0].vertex_offset);
        assert_ne!(r_u1.vertex_offset, r_u2.vertex_offset);

        // If index allocation fails on a cache miss, the key is not cached.
        let mut fail_idx_calls = 0usize;
        let mut fail_stage = |_bytes: u64, _align: u64| -> Option<u64> {
            fail_idx_calls += 1;
            (fail_idx_calls == 1).then_some(0x8000)
        };
        let fresh = make(sanitize::IndexKind::U16, 50, 16, 8);
        assert!(stage_sanitize_copies(&mut cache, 0x9000, &fresh, 16, &mut fail_stage).is_none());
        assert!(!cache.contains_key(&(0x9000, 50, 16)));
    }
}
