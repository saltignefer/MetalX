//! W12-258 `VICTORY_METAL_COMPUTE_ENCODE_V3` (off by default; `1`, `shadow`):
//! single-thread waste cuts in the compute encoder planner (`encode_compute`):
//!
//! 1. Lock-free `record_slot_uavs` and `compute_indirect_writes`: reads
//!    `SlotFactsTable` + `RecordFacts` with zero `heaps`/`VIEWS` locks on warm
//!    paths, falling back to single-lock batched probes only on cold miss or
//!    when `VICTORY_METAL_LOCKFREE_FACTS` is off.
//! 2. O(1) flat open-addressed `AccessMemo` (`PtrMemo::flat`) replacing O(N²)
//!    `PtrMemo::Sorted` linear memmoves, with reusable `PassScratch` capacity
//!    and `OrdinalMemo` ready for future E5 fork-join.
//! 3. Cached `Translated::root_layout` (`OnceLock<Box<[RootSlot]>>`) avoiding
//!    per-dispatch `Vec<RootSlot>` heap allocations in `collect_in`.
//! 4. Zero-alloc `resolved` tracking in `metal_ccs_lockfree::Probes::run` when
//!    `deferred_slots.is_empty()` (and `SmallVec<[u32; 128]>` otherwise),
//!    `REACHED_INLINE = 128`, and encoder-scoped `SlotFactsTable` cache
//!    eliminating per-dispatch `REGISTRY` scans.
//! 5. O(1) Bloom dedup in `DispatchAccess::push_from_in` (sound `HazardFast`
//!    filter picked by V3 only when `Dedup::resolve_mode` is given no
//!    `VICTORY_METAL_HAZARD_WAVE_FAST`: the environment now always gives one,
//!    `2` when unset, and only an explicit `0` turns the filter off).
//! 6. Single-copy direct-to-arena compute chain in `victory-metal`'s
//!    `OpQueue::push_pass_direct` (no intermediate `Vec<ComputeCommand>` copy).
//!
//! - unset, `0`, `off`: as before; nothing below runs.
//! - `shadow`: default paths decide; V3 paths run beside them and compare
//!   every result (`mismatches` must stay 0; WARN on first mismatch).
//! - `1`, `on`, `true`: V3 paths run.
//!
//! `[vm-compute-encode-v3] mode=.. interval_lockfree_hits=..
//! interval_fallbacks=.. indirect_lockfree_hits=.. memo_hits=.. mismatches=..`
//! is logged every [`LOG_EVERY`] encoders.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::metal_ccs_hazards::{TitleRange, ViewFacts};
use super::metal_lockfree_facts::{self as lf, CellRead, Inline, SlotFact, SlotFactsTable};
use super::metal_submit_plan::{DeferredSlot, GpuRange, IndirectMemoryRange};

/// One root parameter of a translated shader's Metal root signature, in
/// order: user data constants, root CBVs, then the title's root SRVs/UAVs
/// as one-view tables (bounded, as the D3D12 path's tables), victory's own
/// (strides, memory directory, faults) as root descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootSlot {
    Constants(u32),
    Cbv(u8),
    Srv(u8),
    Uav(u8),
    TableSrv(u8),
    TableUav(u8),
}

pub(crate) fn root_layout(t: &victory_shader::emit::HostShader) -> Vec<RootSlot> {
    let mut out = Vec::new();
    root_layout_into(t, &mut out);
    out
}

pub(crate) fn root_layout_into(t: &victory_shader::emit::HostShader, out: &mut Vec<RootSlot>) {
    use victory_shader::emit::{
        SLOT_CONST_WINDOW_FAULTS, SLOT_FAULTS, SLOT_MEMORY, SLOT_SAMPLER_HEAP, SLOT_STRIDES, SLOT_VIEW_ADDRESSES,
    };
    out.clear();
    let dwords = t.user_data_dwords();
    if dwords > 0 {
        out.push(RootSlot::Constants(dwords));
    }
    out.extend(t.root_cbvs.iter().map(|&s| RootSlot::Cbv(s)));
    out.extend(t.root_srvs.iter().map(|&s| {
        if matches!(s, SLOT_STRIDES | SLOT_MEMORY | SLOT_VIEW_ADDRESSES | SLOT_SAMPLER_HEAP) { RootSlot::Srv(s) } else { RootSlot::TableSrv(s) }
    }));
    // Ours stay root descriptors: the memory faults and the constant
    // windows' shadow counters.
    out.extend(t.root_uavs.iter().map(|&s| {
        if matches!(s, SLOT_FAULTS | SLOT_CONST_WINDOW_FAULTS) { RootSlot::Uav(s) } else { RootSlot::TableUav(s) }
    }));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Mode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
        Some("shadow") => Mode::Shadow,
        Some("1" | "on" | "true") => Mode::On,
        _ => Mode::Off,
    }
}

const MODE_UNREAD: u8 = u8::MAX;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNREAD);

/// Read once per process; then one relaxed byte load.
#[inline]
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Shadow,
        2 => Mode::On,
        _ => mode_init(),
    }
}

#[cold]
#[inline(never)]
fn mode_init() -> Mode {
    let parsed = parse(std::env::var("VICTORY_METAL_COMPUTE_ENCODE_V3").ok().as_deref());
    let code = parsed as u8;
    if MODE.compare_exchange(MODE_UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() && parsed != Mode::Off {
        tracing::info!(
            ?parsed,
            "[vm-compute-encode-v3] single-thread compute encode waste cuts enabled (VICTORY_METAL_COMPUTE_ENCODE_V3)"
        );
    }
    parsed
}

/// Whether the switch is `1` or `shadow`.
#[inline]
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// Whether the switch is `1` (`On`).
#[inline]
pub(crate) fn is_on() -> bool {
    mode() == Mode::On
}

/// Whether the switch is `shadow`.
#[inline]
pub(crate) fn is_shadow() -> bool {
    mode() == Mode::Shadow
}

thread_local! {
    /// Encoder-scoped cache of the last `(buffer_handle, table)` lookup in
    /// `metal_lockfree_facts::REGISTRY` so an encoder sharing one view heap
    /// does not linearly scan `REGISTRY` on every dispatch.
    static VIEW_TABLE_CACHE: Cell<Option<(u64, &'static SlotFactsTable)>> = const { Cell::new(None) };
    static ENCODER_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Scope of one compute encoder for V3's encoder-local caches and telemetry.
pub(crate) struct EncoderScope {
    active: bool,
}

impl Drop for EncoderScope {
    fn drop(&mut self) {
        if self.active {
            ENCODER_ACTIVE.with(|a| a.set(false));
            VIEW_TABLE_CACHE.with(|c| c.set(None));
        }
    }
}

/// Opens a compute encoder scope on this thread.
pub(crate) fn encoder() -> EncoderScope {
    if !enabled() {
        return EncoderScope { active: false };
    }
    VIEW_TABLE_CACHE.with(|c| c.set(None));
    ENCODER_ACTIVE.with(|a| a.set(true));
    COUNTERS.encoders.fetch_add(1, Ordering::Relaxed);
    EncoderScope { active: true }
}

/// Look up a `SlotFactsTable` by Metal buffer handle, reusing the encoder's
/// last hit without scanning `REGISTRY` when the buffer handle matches.
#[inline]
pub(crate) fn cached_by_buffer(buffer_handle: u64) -> Option<&'static SlotFactsTable> {
    if ENCODER_ACTIVE.with(Cell::get) {
        if let Some((cached_handle, table)) = VIEW_TABLE_CACHE.with(Cell::get)
            && cached_handle == buffer_handle
        {
            return Some(table);
        }
        let table = lf::by_buffer(buffer_handle)?;
        VIEW_TABLE_CACHE.with(|c| c.set(Some((buffer_handle, table))));
        Some(table)
    } else {
        lf::by_buffer(buffer_handle)
    }
}

/// Pure lock-free resolution of UAV descriptor entries for `record_slot_uavs`.
///
/// Returns `Ok(entries)` in the exact order of `record_slot_uavs` when every
/// slot is resolved without taking `heaps`, or `Err(())` when any slot misses
/// (cold cell, torn read, unregistered heap, or `gpu_pool` mismatch), telling
/// the caller to fall back to the single-lock batched path.
pub(super) fn resolve_uav_entries_lockfree<D, I, R, F>(
    deferred_slots: &[DeferredSlot],
    heap_slots: Option<&[u32]>,
    gpu_pool: bool,
    mut read_deferred_uav: D,
    mut read_deferred_cell: I,
    mut read_heap_cell: F,
    mut read_record: R,
) -> Result<Inline<(u64, u64), 16>, ()>
where
    D: FnMut(DeferredSlot) -> Option<bool>,
    I: FnMut(usize, u32) -> Result<Option<SlotFact>, ()>,
    F: FnMut(u32) -> Result<Option<SlotFact>, ()>,
    R: FnMut([u32; 2]) -> Option<ViewFacts>,
{
    let mut seen_slots = Inline::<u32, 16>::new();
    let mut entries = Inline::<(u64, u64), 16>::new();
    for &slot in deferred_slots {
        let physical = slot.twin.unwrap_or(slot.index);
        if seen_slots.as_slice().contains(&physical) {
            continue;
        }
        seen_slots.push(physical);
        let is_uav = read_deferred_uav(slot).ok_or(())?;
        if !is_uav {
            continue;
        }
        if let Some(fact) = read_deferred_cell(slot.heap, physical)? {
            if fact.gpu_pool != gpu_pool {
                return Err(());
            }
            entries.push((fact.gpu_va, fact.metadata));
        }
    }
    if let Some(slots) = heap_slots {
        for &slot in slots {
            if seen_slots.as_slice().contains(&slot) {
                continue;
            }
            seen_slots.push(slot);
            if let Some(fact) = read_heap_cell(slot)? {
                if fact.gpu_pool != gpu_pool {
                    return Err(());
                }
                if !fact.is_pool_key
                    && let Some(key) = fact.key
                    && let Some(vf) = read_record(key)
                    && vf.is_uav
                {
                    entries.push((fact.gpu_va, fact.metadata));
                }
            }
        }
    }
    Ok(entries)
}

/// Pure lock-free resolution of one `ComputeWriteBinding::Heap(index)` for
/// `compute_indirect_writes`.
///
/// - `Ok(Some(Some(range)))`: resolved to a valid `IndirectMemoryRange`.
/// - `Ok(Some(None))`: NULL descriptor entry (caller continues to next binding).
/// - `Ok(None)`: proven non-disjoint / invalid / counter / texture / null view
///   (caller returns `None` for the whole dispatch).
/// - `Err(())`: cold miss, torn read, `gpu_pool` mismatch, or `u32::MAX`-capped
///   title extent (caller falls back to locked `compute_indirect_writes_fast`).
pub(super) fn resolve_indirect_heap_binding_lockfree(
    fact: Option<SlotFact>,
    gpu_pool: bool,
    read_record: impl FnOnce([u32; 2]) -> Option<ViewFacts>,
) -> Result<Option<Option<IndirectMemoryRange>>, ()> {
    let Some(fact) = fact else {
        // Out of range of heap -> probe returns None -> whole dispatch returns None.
        return Ok(None);
    };
    if fact.gpu_pool != gpu_pool {
        return Err(());
    }
    if fact.is_null_entry {
        return Ok(Some(None));
    }
    let key = if fact.is_pool_key { None } else { fact.key };
    let Some(key) = key else {
        return Ok(None);
    };
    let Some(vf) = read_record(key) else {
        return Ok(None);
    };
    if vf.counter.is_some() {
        return Ok(None);
    }
    let title = match vf.title {
        TitleRange::Range(_, bytes) if bytes >= u32::MAX as u64 => {
            // `title_range` caps at `u32::MAX`; fall back to exact locked view check.
            return Err(());
        }
        TitleRange::Range(va, bytes) => match GpuRange::new(va, bytes) {
            Some(r) => r,
            None => return Ok(None),
        },
        TitleRange::Null | TitleRange::Unknown => return Ok(None),
    };
    let Some(gpu) = GpuRange::new(fact.gpu_va, fact.metadata & 0xffff_ffff) else {
        return Ok(None);
    };
    if title.end - title.start < gpu.end - gpu.start {
        return Ok(None);
    }
    Ok(Some(Some(IndirectMemoryRange { gpu, title: Some(title) })))
}

/// Reads a single title slot (`index < table.count`) from a `SlotFactsTable`
/// without locking, matching `MetalBackend::probe_locked_with` and
/// `Facts::view_slot`.
/// - `Ok(Some(fact))`: hit.
/// - `Ok(None)`: `index >= table.count` (past the heap's title slots; same as locked `None`).
/// - `Err(())`: cold/empty/torn cell (caller must fall back to lock).
#[inline]
pub(crate) fn read_table_slot_lockfree(table: &SlotFactsTable, index: u32) -> Result<Option<SlotFact>, ()> {
    if index >= table.count {
        return Ok(None);
    }
    read_deferred_slot_lockfree(table, index)
}

/// Reads a single deferred physical slot (title slot or twin, `index < table.slots`)
/// from a `SlotFactsTable` without locking, matching `MetalBackend::trace_locked`
/// and `Facts::deferred`.
/// - `Ok(Some(fact))`: hit.
/// - `Ok(None)`: `index >= table.slots` (past `memory_base`; same as locked `None`).
/// - `Err(())`: cold/empty/torn cell (caller must fall back to lock).
#[inline]
pub(crate) fn read_deferred_slot_lockfree(table: &SlotFactsTable, index: u32) -> Result<Option<SlotFact>, ()> {
    match table.read_counted(index) {
        None => Ok(None),
        Some((CellRead::Hit(fact), _)) => Ok(Some(fact)),
        Some((CellRead::Miss | CellRead::Torn, _)) => Err(()),
    }
}

/// Lines of `[vm-compute-encode-v3]`, one per this many encoders.
pub(crate) const LOG_EVERY: u64 = 4096;

pub(crate) struct Counters {
    encoders: AtomicU64,
    interval_lockfree_hits: AtomicU64,
    interval_fallbacks: AtomicU64,
    indirect_lockfree_hits: AtomicU64,
    memo_hits: AtomicU64,
    mismatches: AtomicU64,
    logged_at: AtomicU64,
}

pub(crate) static COUNTERS: Counters = Counters {
    encoders: AtomicU64::new(0),
    interval_lockfree_hits: AtomicU64::new(0),
    interval_fallbacks: AtomicU64::new(0),
    indirect_lockfree_hits: AtomicU64::new(0),
    memo_hits: AtomicU64::new(0),
    mismatches: AtomicU64::new(0),
    logged_at: AtomicU64::new(0),
};

#[inline]
pub(crate) fn note_interval_lockfree_hit() {
    COUNTERS.interval_lockfree_hits.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_interval_fallback() {
    COUNTERS.interval_fallbacks.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_indirect_lockfree_hit() {
    COUNTERS.indirect_lockfree_hits.fetch_add(1, Ordering::Relaxed);
}

/// Records memo hits and logs `[vm-compute-encode-v3]` every [`LOG_EVERY`] encoders.
pub(crate) fn note_memo(reused: u64) {
    if reused != 0 {
        COUNTERS.memo_hits.fetch_add(reused, Ordering::Relaxed);
    }
    maybe_log();
}

pub(crate) fn maybe_log() {
    let encoders = COUNTERS.encoders.load(Ordering::Relaxed);
    let logged = COUNTERS.logged_at.load(Ordering::Relaxed);
    if encoders >= logged + LOG_EVERY
        && COUNTERS.logged_at.compare_exchange(logged, encoders, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        tracing::info!(
            "[vm-compute-encode-v3] mode={:?} interval_lockfree_hits={} interval_fallbacks={} indirect_lockfree_hits={} memo_hits={} mismatches={}",
            mode(),
            COUNTERS.interval_lockfree_hits.load(Ordering::Relaxed),
            COUNTERS.interval_fallbacks.load(Ordering::Relaxed),
            COUNTERS.indirect_lockfree_hits.load(Ordering::Relaxed),
            COUNTERS.memo_hits.load(Ordering::Relaxed),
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
        tracing::warn!(what, "[vm-compute-encode-v3] shadow mismatch: V3 answer differs from default");
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`mismatch`]es counted on this thread.
    pub(crate) static THREAD_MISMATCHES: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
#[path = "metal_compute_encode_v3_tests.rs"]
mod tests;
