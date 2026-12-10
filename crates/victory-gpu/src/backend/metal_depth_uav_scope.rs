//! `VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE`: eliminate false `Split::RenderDepthConflict`
//! TBDR render-pass splits caused by dynamic `image_store` pixel shaders whose UAV
//! heap index is loaded from a CPU-immutable CBV (e.g. `d4f7cbbbf181e452` and its
//! 148 siblings in GTA V).
//!
//! Modes:
//! - `0` / `off` / unset (default): disabled, zero analysis or runtime overhead.
//! - `1` / `on`: resolve proven CPU-immutable CBV write slots at submit time and pass
//!   exact `writes: Some(slots)` to `DepthWrites::of` / `join_draw_depth`.
//! - `shadow`: run the exact resolution and verify invariants without suppressing splits.
//!
//! Soundness invariants:
//! 1. Every `Mimg` write instruction in the pixel shader must be accounted for (either
//!    static root/table slot or `s_lshl_b32(s_buffer_load_dword*[static CBV], const_shift)`
//!    with non-negative constant offset and zero `soffset`).
//! 2. The CBV descriptor in the bound heap must be a live `View::Constant(va, size)`
//!    matching the live Metal wrapper (`span_live() && gpu_address + offset == entry.gpu_va`)
//!    with full load bounds inside `min(size, entry.metadata & 0xffff_ffff)` and `buffer.len`.
//! 3. Zero prior GPU writes may overlap `[va + cb_byte, va + cb_byte + 4)` (or its buffer
//!    handle): every buffer UAV descriptor, root UAV, `CopyBuffer`, `CopyTextureToBuffer`,
//!    and `WriteBuffer` taints its destination range in [`GpuWriteTracker`].
//! 4. If any check fails, or if the resolved slot names a shadow depth UAV in
//!    `DepthHeapViews`, the split is preserved (`KeptUnknown` / `KeptDepthUav`).

use std::collections::{HashSet, VecDeque};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use victory_shader::gfx10::{Encoding, Fields, NULL, Operand, decode};
use victory_shader::native::RootType;
use victory_shader::resource::{Role, Source};
use victory_shader::{HwStage, NativeProgram, ir, resource, structure};

use super::metal_depth_access::DepthHeapView;
use super::metal_depth_sync::{DepthImageSlots, DepthWriteKinds};

/// Runtime mode for `VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Mode {
    #[default]
    Off,
    On,
    Shadow,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("1") || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") => Self::On,
            Some(v) if v.eq_ignore_ascii_case("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(crate) fn enabled(self) -> bool {
        self != Self::Off
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Shadow => "shadow",
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let val = std::env::var("VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE").ok();
        Mode::parse(val.as_deref())
    })
}

/// One CBV-indexed dynamic `image_store`/`image_atomic` write site in a pixel shader.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CbvWriteSlot {
    pub(crate) dst_root: RootType,
    pub(crate) dst_slot: u8,
    pub(crate) dst_byte_offset: u32,
    pub(crate) shift: u8,
    pub(crate) cbv_root: RootType,
    pub(crate) cbv_slot: u8,
    pub(crate) cbv_byte_offset: u32,
    pub(crate) cb_byte: u32,
    pub(crate) cb_load_end: u32,
}

/// Complete write-slot description for a pixel shader whose dynamic image stores
/// all read their descriptor index from a static CBV.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct CbvImageWrites {
    pub(crate) static_slots: Vec<(RootType, u8, u32)>,
    pub(crate) cbv_slots: Vec<CbvWriteSlot>,
}

/// Recording-time resolved CBV write query attached to a `MetalDrawCmd`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CbvWriteQuery {
    pub(crate) cbv_heap_slot: u32,
    pub(crate) cb_byte: u32,
    pub(crate) cb_load_end: u32,
    pub(crate) dst_base_byte: u32,
    pub(crate) dst_byte_offset: u32,
    pub(crate) shift: u8,
}

/// All static + CBV-resolved write queries for one draw command.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DrawCbvWriteQueries {
    pub(crate) static_slots: Vec<u32>,
    pub(crate) cbv_queries: Vec<CbvWriteQuery>,
    /// Effective heap-index clamp (`min` of non-zero `view_heap_limit()` and `USER_VIEW_COUNT`
    /// when the pixel shader clamps indices to the title's view count, matching `lower.rs:8577-8582`).
    pub(crate) heap_limit: Option<u32>,
}

/// Computes the effective heap-index clamp from `view_heap_limit()` (0 = disabled)
/// and an optional per-heap `USER_VIEW_COUNT` clamp.
pub(crate) fn effective_heap_limit(view_limit: u32, user_view_count: Option<u32>) -> Option<u32> {
    match (NonZeroU32::new(view_limit), user_view_count) {
        (Some(l), Some(c)) => Some(l.get().min(c)),
        (Some(l), None) => Some(l.get()),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

impl DrawCbvWriteQueries {
    pub(crate) fn build(
        primary_static: &[(RootType, u8, u32)],
        pixel_cbv: &CbvImageWrites,
        heap_limit: Option<u32>,
        mut base: impl FnMut(RootType, u8) -> u32,
    ) -> Self {
        let mut static_slots = Vec::with_capacity(primary_static.len() + pixel_cbv.static_slots.len());
        for &(root, slot, off) in primary_static.iter().chain(&pixel_cbv.static_slots) {
            let b = if root == RootType::ResourceHeap { 0 } else { base(root, slot) };
            static_slots.push(heap_slot(b.wrapping_add(off), heap_limit));
        }
        let mut cbv_queries = Vec::with_capacity(pixel_cbv.cbv_slots.len());
        for q in &pixel_cbv.cbv_slots {
            let cbv_base = if q.cbv_root == RootType::ResourceHeap { 0 } else { base(q.cbv_root, q.cbv_slot) };
            let dst_base = if q.dst_root == RootType::ResourceHeap { 0 } else { base(q.dst_root, q.dst_slot) };
            cbv_queries.push(CbvWriteQuery {
                cbv_heap_slot: heap_slot(cbv_base.wrapping_add(q.cbv_byte_offset), heap_limit),
                cb_byte: q.cb_byte,
                cb_load_end: q.cb_load_end,
                dst_base_byte: dst_base,
                dst_byte_offset: q.dst_byte_offset,
                shift: q.shift,
            });
        }
        Self { static_slots, cbv_queries, heap_limit }
    }
}

/// Hardware address wrap-before-clamp heap slot calculation (matches `depth_index_trace::heap_slot`
/// and `lower.rs:8577-8582` `USER_VIEW_COUNT` clamp).
pub(crate) fn heap_slot(byte: u32, limit: Option<u32>) -> u32 {
    let slot = byte >> 5;
    match limit {
        Some(limit) => slot.min(limit),
        None => slot,
    }
}

fn stores_image(name: &str) -> bool {
    name.starts_with("image_store") || name.starts_with("image_atomic")
}

fn find_def(ir: &ir::Program, v: ir::Value) -> Option<(usize, usize)> {
    for (bi, b) in ir.blocks.iter().enumerate() {
        for (ii, i) in b.insts.iter().enumerate() {
            if i.writes.iter().any(|w| w.1 == v) {
                return Some((bi, ii));
            }
        }
    }
    None
}

fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c) if (128..=192).contains(&c) => Some(u32::from(c - 128)),
        Operand::Literal(k) => Some(k),
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        _ => None,
    }
}

fn smem_load_dwords(name: &str) -> Option<u32> {
    match name {
        "s_buffer_load_dword" => Some(1),
        "s_buffer_load_dwordx2" => Some(2),
        "s_buffer_load_dwordx4" => Some(4),
        "s_buffer_load_dwordx8" => Some(8),
        "s_buffer_load_dwordx16" => Some(16),
        _ => None,
    }
}

/// Extracts static + CBV-indexed image write slots from a pixel shader `NativeProgram`.
/// Returns `None` unless EVERY `Mimg` write site in the shader is provably static or
/// `s_lshl_b32(s_buffer_load_dword*[static CBV], const_shift)`.
pub(crate) fn extract_cbv_image_writes(program: &NativeProgram) -> Option<CbvImageWrites> {
    if program.stage != HwStage::Ps {
        return None;
    }
    let code = program.patched_code();
    let decoded = decode(&code).ok()?;
    let unresolved_write_sites: std::collections::BTreeSet<usize> = decoded
        .iter()
        .filter(|inst| inst.encoding == Encoding::Mimg && inst.name().is_none_or(stores_image))
        .map(|inst| inst.offset)
        .collect();
    if unresolved_write_sites.is_empty() {
        return None;
    }
    let ir = ir::build(&code, program.wave64, program.vgprs).ok()?;
    let lanes = structure::structure(&ir).ok()?;
    let resources = resource::track(&ir, &program.layout, program.stage, Some(&lanes)).ok()?;
    extract_cbv_image_writes_tracked(program, &ir, &resources, unresolved_write_sites)
}

fn extract_cbv_image_writes_tracked(
    program: &NativeProgram,
    ir: &ir::Program,
    resources: &resource::Resources,
    mut unresolved_write_sites: std::collections::BTreeSet<usize>,
) -> Option<CbvImageWrites> {
    let mut out = CbvImageWrites::default();
    for descriptor in resources.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let (block, inst_idx) = descriptor.site;
        let instruction = &ir.blocks[block].insts[inst_idx];
        if !matches!(instruction.fields, Fields::Image { .. })
            || instruction.name().starts_with("image_bvh")
        {
            continue;
        }
        let is_write = instruction.machine.name().is_none_or(stores_image);
        if !is_write {
            continue;
        }
        let leaves = descriptor.source.leaves();
        if leaves.is_empty() {
            return None;
        }
        for source in leaves {
            let (Source::Loaded { load, first } | Source::Fetched { load, first }) = source else {
                return None;
            };
            let address = resources.scalar.iter().find(|(site, _)| site == load)?.1;
            let dst_root = program.layout.get(address.param)?;
            if !matches!(dst_root.root, RootType::Table | RootType::ResourceHeap) {
                return None;
            }
            let dst_byte_offset = address.offset.wrapping_add(u32::from(*first) * 4);
            if let Some(dyn_val) = address.dynamic {
                let (sbi, sii) = find_def(ir, dyn_val)?;
                let sinst = &ir.blocks[sbi].insts[sii];
                if sinst.name() != "s_lshl_b32" {
                    return None;
                }
                let Fields::Sop { src, .. } = &sinst.fields else {
                    return None;
                };
                let shift = src.get(1).and_then(const_u32).filter(|&k| k < 32)? as u8;
                let &(_, load_val) = sinst.reads.iter().find(|(r, _)| matches!(r, ir::Reg::S(_)))?;
                let (lbi, lii) = find_def(ir, load_val)?;
                let linst = &ir.blocks[lbi].insts[lii];
                let load_dwords = smem_load_dwords(linst.name())?;
                let Fields::Smem { offset, soffset, .. } = &linst.fields else {
                    return None;
                };
                if *offset < 0 || const_u32(soffset) != Some(0) {
                    return None;
                }
                let lane_idx = u32::try_from(linst.writes.iter().position(|(_, w)| *w == load_val)?).ok()?;
                let base_off = u32::try_from(*offset).ok()?;
                let cb_byte = base_off.checked_add(lane_idx.checked_mul(4)?)?;
                let cb_load_end = base_off.checked_add(load_dwords.checked_mul(4)?)?;
                let cbv_desc = resources.descriptors.iter().find(|d| d.site == (lbi, lii))?;
                let (Source::Loaded { load: cload, first: cfirst } | Source::Fetched { load: cload, first: cfirst }) = &cbv_desc.source else {
                    return None;
                };
                let cbv_addr = resources.scalar.iter().find(|(site, _)| site == cload)?.1;
                if cbv_addr.dynamic.is_some() {
                    return None;
                }
                let cbv_root = program.layout.get(cbv_addr.param)?;
                if !matches!(cbv_root.root, RootType::Table | RootType::ResourceHeap) {
                    return None;
                }
                let cbv_byte_offset = cbv_addr.offset.wrapping_add(u32::from(*cfirst) * 4);
                out.cbv_slots.push(CbvWriteSlot {
                    dst_root: dst_root.root,
                    dst_slot: dst_root.slot,
                    dst_byte_offset,
                    shift,
                    cbv_root: cbv_root.root,
                    cbv_slot: cbv_root.slot,
                    cbv_byte_offset,
                    cb_byte,
                    cb_load_end,
                });
            } else {
                out.static_slots.push((dst_root.root, dst_root.slot, dst_byte_offset));
            }
        }
        unresolved_write_sites.remove(&instruction.machine.offset);
    }
    if !unresolved_write_sites.is_empty() || out.cbv_slots.is_empty() {
        return None;
    }
    Some(out)
}

/// One bucket of GPU-writable guest VA ranges, canonical physical section alias ranges,
/// non-guest handles, and unbounded flag.
#[derive(Default)]
pub(crate) struct FlightWriteSet {
    /// Sorted, non-overlapping half-open guest VA intervals `[lo, hi)` with `lo < hi`.
    ranges: Vec<(u64, u64)>,
    /// Sorted, non-overlapping half-open canonical `XMemMapPhysicalPages` section spans
    /// `[alias_lo, alias_hi)` with `alias_lo < alias_hi` (catches dual-VA physical aliases).
    alias_ranges: Vec<(u64, u64)>,
    /// Sorted, non-overlapping half-open Metal GPU VA byte ranges `[gpu_lo, gpu_hi)`
    /// (catches `CopyBuffer` / `WriteBuffer` / `CopyTextureToBuffer` / UAV writes even
    /// across guest VA unmap/remap races without tainting whole shared pool handles).
    gpu_va_ranges: Vec<(u64, u64)>,
    /// True if any genuinely unbounded GPU write (e.g. `SLOT_MEMORY` raw store) was observed.
    unbounded: bool,
    /// True if a bounded alias write exceeded `MAX_ALIAS_SPANS` disjoint physical views.
    /// Affects ONLY alias/remappable queries (NOT private `TitleRange::Direct` CBVs).
    alias_unbounded: bool,
    /// Non-guest Metal buffer handles written by `CopyTextureToBuffer` / `Rt`.
    handles: HashSet<u64>,
}

const MAX_TRACKED_RANGES: usize = 4096;

fn insert_merged_range(list: &mut Vec<(u64, u64)>, va: u64, hi: u64) {
    let mut idx = list.partition_point(|&(_, end)| end < va);
    let mut lo = va;
    let mut new_hi = hi;
    let start = idx;
    while idx < list.len() && list[idx].0 <= new_hi {
        lo = lo.min(list[idx].0);
        new_hi = new_hi.max(list[idx].1);
        idx += 1;
    }
    if start == idx {
        list.insert(start, (lo, new_hi));
    } else {
        list[start] = (lo, new_hi);
        if idx > start + 1 {
            list.drain(start + 1..idx);
        }
    }
    if list.len() > MAX_TRACKED_RANGES {
        let mut best = 0;
        let mut best_gap = u64::MAX;
        for i in 0..list.len() - 1 {
            let gap = list[i + 1].0.saturating_sub(list[i].1);
            if gap < best_gap {
                best_gap = gap;
                best = i;
            }
        }
        let merged_hi = list[best + 1].1;
        list[best].1 = merged_hi;
        list.remove(best + 1);
    }
}

impl FlightWriteSet {
    pub(crate) fn is_empty(&self) -> bool {
        !self.unbounded
            && !self.alias_unbounded
            && self.ranges.is_empty()
            && self.alias_ranges.is_empty()
            && self.gpu_va_ranges.is_empty()
            && self.handles.is_empty()
    }

    pub(crate) fn has_alias_writes(&self) -> bool {
        self.alias_unbounded || !self.alias_ranges.is_empty()
    }

    pub(crate) fn is_alias_unbounded(&self) -> bool {
        self.alias_unbounded
    }

    pub(crate) fn record_range(&mut self, va: u64, len: Option<u64>) {
        if self.unbounded {
            return;
        }
        let Some(len) = len else {
            self.unbounded = true;
            return;
        };
        if va == 0 || len == 0 {
            return;
        }
        let hi = va.saturating_add(len);
        if hi <= va {
            return;
        }
        insert_merged_range(&mut self.ranges, va, hi);
    }

    pub(crate) fn record_alias_range(&mut self, alias_va: u64, len: u64) {
        if self.unbounded || self.alias_unbounded || alias_va == 0 || len == 0 {
            return;
        }
        let hi = alias_va.saturating_add(len);
        if hi <= alias_va {
            return;
        }
        insert_merged_range(&mut self.alias_ranges, alias_va, hi);
    }

    pub(crate) fn record_gpu_va_range(&mut self, gpu_va: u64, len: u64) {
        if self.unbounded || gpu_va == 0 || len == 0 {
            return;
        }
        let hi = gpu_va.saturating_add(len);
        if hi <= gpu_va {
            return;
        }
        insert_merged_range(&mut self.gpu_va_ranges, gpu_va, hi);
    }

    pub(crate) fn record_unbounded(&mut self) {
        self.unbounded = true;
    }

    pub(crate) fn record_alias_unbounded(&mut self) {
        self.alias_unbounded = true;
    }

    fn record_handle(&mut self, handle: u64) {
        if handle != 0 {
            self.handles.insert(handle);
        }
    }

    fn merge_from(&mut self, other: Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other;
            return;
        }
        if other.unbounded {
            self.unbounded = true;
        }
        if other.alias_unbounded {
            self.alias_unbounded = true;
        }
        for (lo, hi) in other.ranges {
            let len = hi.saturating_sub(lo);
            if len > 0 {
                self.record_range(lo, Some(len));
            }
        }
        for (lo, hi) in other.alias_ranges {
            let len = hi.saturating_sub(lo);
            if len > 0 {
                self.record_alias_range(lo, len);
            }
        }
        for (lo, hi) in other.gpu_va_ranges {
            let len = hi.saturating_sub(lo);
            if len > 0 {
                self.record_gpu_va_range(lo, len);
            }
        }
        self.handles.extend(other.handles);
    }

    pub(crate) fn overlaps(&self, va: u64, len: u64, handle: u64, gpu_va: u64) -> bool {
        if self.unbounded {
            return true;
        }
        if handle != 0 && self.handles.contains(&handle) {
            return true;
        }
        if va == 0 || len == 0 {
            return true;
        }
        let Some(hi) = va.checked_add(len) else {
            return true;
        };
        let idx = self.ranges.partition_point(|&(_, end)| end <= va);
        if idx < self.ranges.len() && self.ranges[idx].0 < hi {
            return true;
        }
        if gpu_va != 0 {
            let Some(gpu_hi) = gpu_va.checked_add(len) else {
                return true;
            };
            let gidx = self.gpu_va_ranges.partition_point(|&(_, end)| end <= gpu_va);
            if gidx < self.gpu_va_ranges.len() && self.gpu_va_ranges[gidx].0 < gpu_hi {
                return true;
            }
        }
        false
    }

    pub(crate) fn overlaps_alias(&self, alias_va: u64, len: u64) -> bool {
        if self.unbounded || self.alias_unbounded {
            return true;
        }
        if alias_va == 0 || len == 0 {
            return true;
        }
        let Some(hi) = alias_va.checked_add(len) else {
            return true;
        };
        let idx = self.alias_ranges.partition_point(|&(_, end)| end <= alias_va);
        idx < self.alias_ranges.len() && self.alias_ranges[idx].0 < hi
    }

    /// The clause of [`Self::overlaps`] or [`Self::overlaps_alias_query`] that taints the read.
    fn taint_clause(
        &self,
        va: u64,
        len: u64,
        handle: u64,
        gpu_va: u64,
        aliases: Option<&[(u64, u64)]>,
        is_alias_or_remappable: bool,
    ) -> Option<TaintClause> {
        if self.unbounded {
            Some(TaintClause::Unbounded)
        } else if handle != 0 && self.handles.contains(&handle) {
            Some(TaintClause::Handle)
        } else if self.overlaps(va, len, 0, gpu_va) {
            Some(TaintClause::Range)
        } else if self.overlaps_alias_query(aliases, is_alias_or_remappable) {
            Some(if self.alias_unbounded { TaintClause::AliasUnbounded } else { TaintClause::AliasRange })
        } else {
            None
        }
    }

    pub(crate) fn overlaps_alias_query(
        &self,
        aliases: Option<&[(u64, u64)]>,
        is_alias_or_remappable: bool,
    ) -> bool {
        if self.unbounded {
            return true;
        }
        let Some(spans) = aliases else {
            return true;
        };
        if self.alias_unbounded && (is_alias_or_remappable || !spans.is_empty()) {
            return true;
        }
        spans.iter().any(|&(a, l)| self.overlaps_alias(a, l))
    }
}

#[derive(Clone, Copy)]
enum TaintClause {
    Unbounded,
    Handle,
    Range,
    AliasUnbounded,
    AliasRange,
}

/// Which bucket of [`GpuWriteTracker`] (`persistent`, or a submission's flight:
/// current, open CB or in flight) and which clause tainted a CBV read. Keys of
/// `cbv_taint=` on the `[vm-tbdr-exact-draw]` line, in [`TAINT_SOURCE_KEYS`] order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(crate) enum TaintSource {
    PersistentUnbounded = 0,
    PersistentHandle = 1,
    PersistentRange = 2,
    PersistentAliasUnbounded = 3,
    PersistentAliasRange = 4,
    FlightUnbounded = 5,
    FlightHandle = 6,
    FlightRange = 7,
    FlightAliasUnbounded = 8,
    FlightAliasRange = 9,
}

pub(crate) const TAINT_SOURCE_KEYS: [&str; 10] = [
    "persistent_unbounded",
    "persistent_handle",
    "persistent_range",
    "persistent_alias_unbounded",
    "persistent_alias_range",
    "flight_unbounded",
    "flight_handle",
    "flight_range",
    "flight_alias_unbounded",
    "flight_alias_range",
];

impl TaintSource {
    fn of(persistent: bool, clause: TaintClause) -> Self {
        let at = match clause {
            TaintClause::Unbounded => 0,
            TaintClause::Handle => 1,
            TaintClause::Range => 2,
            TaintClause::AliasUnbounded => 3,
            TaintClause::AliasRange => 4,
        };
        Self::ALL[if persistent { at } else { at + 5 }]
    }

    const ALL: [Self; 10] = [
        Self::PersistentUnbounded,
        Self::PersistentHandle,
        Self::PersistentRange,
        Self::PersistentAliasUnbounded,
        Self::PersistentAliasRange,
        Self::FlightUnbounded,
        Self::FlightHandle,
        Self::FlightRange,
        Self::FlightAliasUnbounded,
        Self::FlightAliasRange,
    ];
}

/// Hybrid persistent + flight-bounded tracker of guest virtual address ranges
/// and Metal buffer handles writable by GPU operations (`CopyBuffer`,
/// `CopyTextureToBuffer`, `WriteBuffer`, `Rt`, buffer UAVs, root UAVs,
/// `SLOT_MEMORY` raw stores).
///
/// - `persistent`: one-shot descriptor-creation (`create_uav` / `create_placed_uav`),
///   slot-encode, command-list-record, and deferred-CPU-op taints. **NEVER** cleared
///   by `complete_flight` so reusable UAV descriptors and re-executable command lists
///   stay permanently tainted.
/// - `submission_current` + `open_cb` + `in_flight`: per-submission Phase 1 writes
///   (`CopyBuffer` / `WriteBuffer` / `CopyTextureToBuffer` / `Rt` / submission-level
///   raw stores). Sealed ONLY at the end of `submit_ops` under the serial of the
///   command buffer that accepted the submission's LAST op (or parked in `open_cb`
///   until that open CB commits — never stolen on mid-submission CB splits or prior
///   open-CB commits), and retired once that GPU flight completes.
#[derive(Default)]
pub(crate) struct GpuWriteTracker {
    /// Permanent taints (UAV creation, slot-encode, cmd-list record, deferred CPU ops).
    /// NEVER cleared by `complete_flight`.
    persistent: FlightWriteSet,
    /// Per-submission Phase 1 writes accumulated during the currently active `submit_ops`.
    submission_current: FlightWriteSet,
    /// Writes parked from `submit_ops` ending in `BufferEnd::Keep`, awaiting `OpenBuffer::commit`.
    open_cb: FlightWriteSet,
    /// Committed submissions still in flight on the GPU (ascending `serial`).
    in_flight: VecDeque<(u64, FlightWriteSet)>,
    /// Highest GPU submission serial confirmed completed.
    completed_serial: u64,
}

impl GpuWriteTracker {
    /// Records a persistent GPU-writable guest VA range (UAV creation, slot-encode,
    /// command-list record). Never retired by `complete_flight`.
    /// - `len == Some(0)`: 0-byte write (e.g. 0-byte copy or NULL root UAV); no-op.
    /// - `len == None`: genuinely unbounded GPU write (e.g. `SLOT_MEMORY` shader with stores).
    #[cfg(test)]
    pub(crate) fn record_range(&mut self, va: u64, len: Option<u64>) {
        self.persistent.record_range(va, len);
    }

    /// Records a persistent guest VA range plus all canonical `TitleRange::Alias`
    /// physical section spans (`aliases == None` sets `alias_unbounded` so only
    /// alias/remappable queries fail closed, not private `TitleRange::Direct` CBVs).
    pub(crate) fn record_range_with_aliases(
        &mut self,
        va: u64,
        len: Option<u64>,
        aliases: Option<&[(u64, u64)]>,
    ) {
        if aliases.is_none()
            && va != 0
            && len.is_some_and(|l| l > 0)
            && !self.persistent.unbounded
            && !self.persistent.alias_unbounded
        {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    va,
                    len = len.unwrap_or(0),
                    "[vm-tbdr-exact-draw] persistent alias_unbounded latched (alias spans not collected: range overflow or over MAX_ALIAS_SPANS): every alias-backed CBV stays cbv_gpu_tainted"
                );
            }
        }
        self.persistent.record_range(va, len);
        if va != 0 && len.is_some_and(|l| l > 0) {
            match aliases {
                Some(spans) => {
                    for &(a, l) in spans {
                        self.persistent.record_alias_range(a, l);
                    }
                }
                None => self.persistent.record_alias_unbounded(),
            }
        }
    }

    pub(crate) fn record_gpu_va_range(&mut self, gpu_va: u64, len: u64) {
        self.persistent.record_gpu_va_range(gpu_va, len);
    }

    pub(crate) fn record_unbounded(&mut self) {
        self.persistent.record_unbounded();
    }

    #[cfg(test)]
    pub(crate) fn record_handle(&mut self, handle: u64) {
        self.persistent.record_handle(handle);
    }

    /// Records a per-submission Phase 1 GPU-writable guest VA range (`WriteBuffer`,
    /// `CopyBuffer`, `CopyTextureToBuffer`, `Rt`). Retired once the submission's last
    /// command buffer completes on the GPU.
    #[cfg(test)]
    pub(crate) fn record_submission_range(&mut self, va: u64, len: Option<u64>) {
        self.submission_current.record_range(va, len);
    }

    /// Records a per-submission Phase 1 guest VA range plus canonical physical
    /// section spans (`aliases == None` sets submission `alias_unbounded`).
    pub(crate) fn record_submission_range_with_aliases(
        &mut self,
        va: u64,
        len: Option<u64>,
        aliases: Option<&[(u64, u64)]>,
    ) {
        self.submission_current.record_range(va, len);
        if va != 0 && len.is_some_and(|l| l > 0) {
            match aliases {
                Some(spans) => {
                    for &(a, l) in spans {
                        self.submission_current.record_alias_range(a, l);
                    }
                }
                None => self.submission_current.record_alias_unbounded(),
            }
        }
    }

    pub(crate) fn record_submission_gpu_va_range(&mut self, gpu_va: u64, len: u64) {
        self.submission_current.record_gpu_va_range(gpu_va, len);
    }

    pub(crate) fn record_submission_unbounded(&mut self) {
        self.submission_current.record_unbounded();
    }

    pub(crate) fn record_submission_handle(&mut self, handle: u64) {
        self.submission_current.record_handle(handle);
    }

    pub(crate) fn is_unbounded(&self) -> bool {
        self.persistent.unbounded
            || self.submission_current.unbounded
            || self.open_cb.unbounded
            || self.in_flight.iter().any(|(_, set)| set.unbounded)
    }

    pub(crate) fn is_alias_unbounded(&self) -> bool {
        self.persistent.alias_unbounded
            || self.submission_current.alias_unbounded
            || self.open_cb.alias_unbounded
            || self.in_flight.iter().any(|(_, set)| set.alias_unbounded)
    }

    pub(crate) fn has_any_alias_writes(&self) -> bool {
        self.persistent.has_alias_writes()
            || self.submission_current.has_alias_writes()
            || self.open_cb.has_alias_writes()
            || self.in_flight.iter().any(|(_, set)| set.has_alias_writes())
    }

    fn push_in_flight(&mut self, serial: u64, set: FlightWriteSet) {
        if serial <= self.completed_serial || set.is_empty() {
            return;
        }
        if let Some((last_serial, last_set)) = self.in_flight.back_mut()
            && *last_serial == serial
        {
            last_set.merge_from(set);
            return;
        }
        self.in_flight.push_back((serial, set));
    }

    /// Parks the active submission's writes into `open_cb` when `submit_ops` ends
    /// with `BufferEnd::Keep` (uncommitted open CB). They stay tainted until that
    /// open CB commits and completes on the GPU.
    pub(crate) fn park_submission_in_open_cb(&mut self) {
        let taken = std::mem::take(&mut self.submission_current);
        self.open_cb.merge_from(taken);
    }

    /// Seals ONLY the parked open CB's writes under its committed `serial` when
    /// `OpenBuffer::commit` runs. Never steals `submission_current` or `persistent`.
    pub(crate) fn seal_open_cb(&mut self, serial: u64) {
        let taken = std::mem::take(&mut self.open_cb);
        self.push_in_flight(serial, taken);
    }

    /// Seals the active submission's writes (plus any resumed `open_cb` writes) under
    /// `serial` at the END of `submit_ops` (`BufferEnd::Commit` / `BufferEnd::Discard`).
    /// Never touches `persistent`.
    pub(crate) fn seal_submission(&mut self, serial: u64) {
        let mut combined = std::mem::take(&mut self.open_cb);
        let current = std::mem::take(&mut self.submission_current);
        combined.merge_from(current);
        self.push_in_flight(serial, combined);
    }

    /// Retires per-submission GPU write taints from flights whose fence `<= serial`
    /// has completed on the GPU. Never clears `persistent`, `submission_current`,
    /// or `open_cb`.
    pub(crate) fn complete_flight(&mut self, serial: u64) {
        if serial > self.completed_serial {
            self.completed_serial = serial;
        }
        while self.in_flight.front().is_some_and(|&(s, _)| s <= self.completed_serial) {
            self.in_flight.pop_front();
        }
    }

    /// Taints the destination range of a deferred `CpuOp` (`Write` or `Copy`) in `self`.
    #[cfg(test)]
    pub(crate) fn record_deferred_cpu_op(&mut self, op: crate::queue::CpuOp) {
        match op {
            crate::queue::CpuOp::Write { address, bytes, .. } => {
                self.record_range(address, Some(bytes as u64));
            }
            crate::queue::CpuOp::Copy { dst, len, .. } => {
                self.record_range(dst as u64, Some(len as u64));
            }
        }
    }

    /// Taints the guest VA range(s) writable by a buffer UAV descriptor (`View::Unordered`
    /// or `View::Placed(true, ..)`), including any UAV counter buffer.
    #[cfg(test)]
    pub(crate) fn record_uav_view(
        &mut self,
        view: &crate::descriptor::View,
        named: Option<(u64, u64)>,
        counter_named: Option<(u64, u64)>,
        clamp: bool,
    ) {
        use super::metal_views::{NoRange, Request, buffer_request};
        use crate::descriptor::View;
        if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
            return;
        }
        let (req, _) = buffer_request(view, named, clamp);
        match req {
            Ok(Request::Range { va, bytes }) | Err(NoRange::Typed { va, bytes, .. }) => {
                self.record_range(va, Some(bytes));
            }
            Ok(Request::Null) => {}
            Err(NoRange::NotYet | NoRange::Unreadable) => {
                if let Some((va, bytes)) = named {
                    self.record_range(va, Some(bytes));
                }
            }
        }
        if let Some((cva, clen)) = counter_named {
            self.record_range(cva, Some(clen));
        }
    }

    #[cfg(test)]
    pub(crate) fn overlaps(&self, va: u64, len: u64, handle: u64) -> bool {
        self.overlaps_with_gpu_va(va, len, handle, 0)
    }

    pub(crate) fn overlaps_with_gpu_va(&self, va: u64, len: u64, handle: u64, gpu_va: u64) -> bool {
        if self.persistent.overlaps(va, len, handle, gpu_va)
            || self.submission_current.overlaps(va, len, handle, gpu_va)
            || self.open_cb.overlaps(va, len, handle, gpu_va)
        {
            return true;
        }
        self.in_flight
            .iter()
            .any(|(_, set)| set.overlaps(va, len, handle, gpu_va))
    }

    pub(crate) fn overlaps_alias_query(
        &self,
        aliases: Option<&[(u64, u64)]>,
        is_alias_or_remappable: bool,
    ) -> bool {
        if self.persistent.overlaps_alias_query(aliases, is_alias_or_remappable)
            || self.submission_current.overlaps_alias_query(aliases, is_alias_or_remappable)
            || self.open_cb.overlaps_alias_query(aliases, is_alias_or_remappable)
        {
            return true;
        }
        self.in_flight
            .iter()
            .any(|(_, set)| set.overlaps_alias_query(aliases, is_alias_or_remappable))
    }

    /// What [`Self::overlaps_full`] answers, naming the first bucket that taints the
    /// read (`persistent` before the flights) and its clause; `None` when clean.
    pub(crate) fn taint_source(
        &self,
        va: u64,
        len: u64,
        handle: u64,
        gpu_va: u64,
        aliases: Option<&[(u64, u64)]>,
        is_alias_or_remappable: bool,
    ) -> Option<TaintSource> {
        let clause = |set: &FlightWriteSet| set.taint_clause(va, len, handle, gpu_va, aliases, is_alias_or_remappable);
        if let Some(c) = clause(&self.persistent) {
            return Some(TaintSource::of(true, c));
        }
        [&self.submission_current, &self.open_cb]
            .into_iter()
            .chain(self.in_flight.iter().map(|(_, set)| set))
            .find_map(clause)
            .map(|c| TaintSource::of(false, c))
    }

    /// Checks guest VA, Metal buffer handle, exact Metal GPU VA byte range, AND
    /// canonical `TitleRange::Alias` physical section spans (`aliases == None`
    /// fails closed to `true`; `alias_unbounded` fails closed ONLY when
    /// `is_alias_or_remappable` or `!spans.is_empty()`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn overlaps_full(
        &self,
        va: u64,
        len: u64,
        handle: u64,
        gpu_va: u64,
        aliases: Option<&[(u64, u64)]>,
        is_alias_or_remappable: bool,
    ) -> bool {
        if self.overlaps_with_gpu_va(va, len, handle, gpu_va) {
            return true;
        }
        self.overlaps_alias_query(aliases, is_alias_or_remappable)
    }

    /// Checks guest VA, Metal buffer handle, AND canonical `TitleRange::Alias`
    /// physical section spans (`aliases == None` fails closed to `true`).
    #[cfg(test)]
    pub(crate) fn overlaps_with_aliases(
        &self,
        va: u64,
        len: u64,
        handle: u64,
        aliases: Option<&[(u64, u64)]>,
    ) -> bool {
        let is_alias = aliases.is_none_or(|spans| !spans.is_empty());
        self.overlaps_full(va, len, handle, 0, aliases, is_alias)
    }
}

/// Collects canonical `XMemMapPhysicalPages` section spans for `[va, va + len)`
/// WITHOUT holding `GPU_WRITES` lock (zero lock nesting with `title_memory::REGISTRY`).
#[cfg(windows)]
fn collect_alias_spans(va: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    if va == 0 || len == 0 {
        return Some(Vec::new());
    }
    let mut spans = Vec::new();
    let ok = super::title_memory::title_memory_alias_spans(va, len, |a, l| spans.push((a, l)));
    ok.then_some(spans)
}

#[cfg(not(windows))]
fn collect_alias_spans(_va: u64, _len: u64) -> Option<Vec<(u64, u64)>> {
    Some(Vec::new())
}

/// Collects canonical `XMemMapPhysicalPages` section spans for `[va, va + len)`
/// AND reports whether `[va, va + len)` is alias/remappable (`true`) vs
/// `TitleRange::Direct` (`false`). When `need_class == false`, skips the
/// `TitleRange` classification when no alias views exist (0 `REGISTRY.read()` locks!).
#[cfg(windows)]
pub(crate) fn collect_alias_query(va: u64, len: u64, need_class: bool) -> Option<(Vec<(u64, u64)>, bool)> {
    if va == 0 || len == 0 {
        return Some((Vec::new(), false));
    }
    let mut spans = Vec::new();
    if need_class {
        let is_alias = super::title_memory::title_memory_alias_query(va, len, |a, l| spans.push((a, l)))?;
        Some((spans, is_alias))
    } else {
        let ok = super::title_memory::title_memory_alias_spans(va, len, |a, l| spans.push((a, l)));
        let is_alias = !spans.is_empty();
        ok.then_some((spans, is_alias))
    }
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(crate) fn collect_alias_query(_va: u64, _len: u64, _need_class: bool) -> Option<(Vec<(u64, u64)>, bool)> {
    Some((Vec::new(), false))
}

static GPU_WRITES: OnceLock<RwLock<GpuWriteTracker>> = OnceLock::new();
/// Fast-path atomics kept in sync under `GPU_WRITES.write()` so `is_gpu_written`
/// skips `title_memory_alias_spans` (`0` `REGISTRY.read()` locks) whenever no
/// alias writes have been recorded.
static HAS_ALIAS_WRITES: AtomicBool = AtomicBool::new(false);
static HAS_ALIAS_UNBOUNDED: AtomicBool = AtomicBool::new(false);

fn sync_alias_flags(guard: &GpuWriteTracker) {
    HAS_ALIAS_WRITES.store(guard.has_any_alias_writes(), Ordering::Release);
    HAS_ALIAS_UNBOUNDED.store(guard.is_alias_unbounded(), Ordering::Release);
}

fn tracker() -> &'static RwLock<GpuWriteTracker> {
    GPU_WRITES.get_or_init(|| RwLock::new(GpuWriteTracker::default()))
}

/// True whenever GPU-write tainting must run: either `VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE`
/// or `VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS` is enabled (`1` or `shadow`).
#[inline]
pub(crate) fn tracking_enabled() -> bool {
    mode().enabled() || super::metal_tbdr_exact_slots::mode().enabled()
}

/// Records a GPU-writable guest VA range when CBV-immutable tracking is enabled.
/// `len == Some(0)` is a no-op; `len == None` marks an unbounded GPU write.
#[inline]
pub(crate) fn note_gpu_write_range(va: u64, len: Option<u64>) {
    note_gpu_write_range_with_gpu_va(va, len, 0);
}

/// Records a GPU-writable guest VA range AND optional exact Metal GPU VA range
/// `[gpu_va, gpu_va + len)` in one tracker lock acquisition.
#[inline]
pub(crate) fn note_gpu_write_range_with_gpu_va(va: u64, len: Option<u64>, gpu_va: u64) {
    if !tracking_enabled() {
        return;
    }
    if matches!(len, Some(0)) || (len.is_some() && va == 0 && gpu_va == 0) {
        return;
    }
    let aliases = match len {
        Some(l) if va != 0 => collect_alias_spans(va, l),
        _ => Some(Vec::new()),
    };
    if let Ok(mut guard) = tracker().write() {
        if va != 0 || len.is_none() {
            guard.record_range_with_aliases(va, len, aliases.as_deref());
        }
        if gpu_va != 0
            && let Some(l) = len
            && l > 0
        {
            guard.record_gpu_va_range(gpu_va, l);
        }
        sync_alias_flags(&guard);
    }
}

/// Records an unbounded GPU write (e.g. title-memory-by-address store via `SLOT_MEMORY`).
#[inline]
pub(crate) fn note_gpu_write_unbounded() {
    if !tracking_enabled() {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.record_unbounded();
    }
}

/// Taints the destination range of a deferred `CpuOp` when CBV-immutable tracking is enabled.
#[inline]
pub(crate) fn note_deferred_cpu_op(op: crate::queue::CpuOp) {
    if !tracking_enabled() {
        return;
    }
    let (va, len) = match op {
        crate::queue::CpuOp::Write { address, bytes, .. } => (address, if bytes == 4 { 4 } else { 8 }),
        crate::queue::CpuOp::Copy { dst, len, .. } => (dst as u64, len as u64),
    };
    let aliases = collect_alias_spans(va, len);
    if let Ok(mut guard) = tracker().write() {
        guard.record_range_with_aliases(va, Some(len), aliases.as_deref());
        sync_alias_flags(&guard);
    }
}

/// Taints any buffer UAV descriptor at creation time (`create_uav` / `create_placed_uav`)
/// so every heap buffer UAV is tracked regardless of which fast/pure/prepared encode path writes it.
#[cfg(windows)]
#[inline]
pub(crate) fn note_uav_view(view: &crate::descriptor::View) {
    use super::metal_views::{NoRange, Request, buffer_request};
    use crate::descriptor::View;
    if !tracking_enabled() || !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
        return;
    }
    let named = super::metal_heap::view_buffer(view);
    let counter_named = match view {
        View::Unordered(_, counter, _) if *counter != 0 => {
            crate::resource::buffer_bytes(*counter as crate::object::This)
                .map(|(data, width)| (data as u64, width))
        }
        _ => None,
    };
    let clamp = crate::descriptor::raw_view::clamp_enabled();
    let main_range = match buffer_request(view, named, clamp).0 {
        Ok(Request::Range { va, bytes }) | Err(NoRange::Typed { va, bytes, .. }) => Some((va, bytes)),
        Ok(Request::Null) => None,
        Err(NoRange::NotYet | NoRange::Unreadable) => named,
    };
    let main_aliases = main_range.map(|(va, len)| collect_alias_spans(va, len));
    let counter_aliases = counter_named.map(|(cva, clen)| collect_alias_spans(cva, clen));
    if let Ok(mut guard) = tracker().write() {
        if let (Some((va, bytes)), Some(aliases)) = (main_range, main_aliases) {
            guard.record_range_with_aliases(va, Some(bytes), aliases.as_deref());
        }
        if let (Some((cva, clen)), Some(aliases)) = (counter_named, counter_aliases) {
            guard.record_range_with_aliases(cva, Some(clen), aliases.as_deref());
        }
        sync_alias_flags(&guard);
    }
}

/// Records a per-submission Phase 1 GPU-writable guest VA range when tracking is enabled.
/// `len == Some(0)` is a no-op; `len == None` marks an unbounded per-submission GPU write.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_submission_gpu_write_range(va: u64, len: Option<u64>) {
    if !tracking_enabled() {
        return;
    }
    if matches!(len, Some(0)) || (len.is_some() && va == 0) {
        return;
    }
    let aliases = len.map_or(Some(Vec::new()), |l| collect_alias_spans(va, l));
    if let Ok(mut guard) = tracker().write() {
        guard.record_submission_range_with_aliases(va, len, aliases.as_deref());
        sync_alias_flags(&guard);
    }
}

/// Records an exact per-submission Phase 1 Metal GPU VA byte range `[gpu_va, gpu_va + len)`.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_submission_gpu_va_range(gpu_va: u64, len: u64) {
    if !tracking_enabled() || gpu_va == 0 || len == 0 {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.record_submission_gpu_va_range(gpu_va, len);
    }
}

/// Records an unbounded per-submission Phase 1 GPU write (e.g. `SLOT_MEMORY` raw store).
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_submission_gpu_write_unbounded() {
    if !tracking_enabled() {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.record_submission_unbounded();
    }
}

/// Records a per-submission Phase 1 GPU-written Metal buffer handle.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_submission_gpu_write_handle(handle: u64) {
    if !tracking_enabled() || handle == 0 {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.record_submission_handle(handle);
    }
}

/// Parks the active submission's Phase 1 taints into `open_cb` (`BufferEnd::Keep`).
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_submission_parked_open() {
    if !tracking_enabled() {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.park_submission_in_open_cb();
        sync_alias_flags(&guard);
    }
}

/// Seals ONLY the parked open CB's taints under its committed flight `serial`.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_open_cb_committed(serial: u64) {
    if !tracking_enabled() {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.seal_open_cb(serial);
        sync_alias_flags(&guard);
    }
}

/// Seals the active submission's Phase 1 taints (plus any resumed open CB taints)
/// under the committed flight `serial` at the end of `submit_ops`.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_submission_sealed(serial: u64) {
    if !tracking_enabled() {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.seal_submission(serial);
        sync_alias_flags(&guard);
    }
}

/// Retires GPU write taints from flights whose fence `<= serial` has completed.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn note_flight_completed(serial: u64) {
    if !tracking_enabled() {
        return;
    }
    if let Ok(mut guard) = tracker().write() {
        guard.complete_flight(serial);
        sync_alias_flags(&guard);
    }
}

pub(crate) fn is_gpu_written(va: u64, len: u64, handle: u64, gpu_va: u64) -> bool {
    let mut aliases: Option<Option<(Vec<(u64, u64)>, bool)>> = None;
    let mut checked_class = false;
    if HAS_ALIAS_WRITES.load(Ordering::Acquire) {
        let need_class = HAS_ALIAS_UNBOUNDED.load(Ordering::Acquire);
        aliases = Some(collect_alias_query(va, len, need_class));
        checked_class = need_class;
    }
    loop {
        let need_class = match tracker().read() {
            Ok(guard) => {
                if guard.overlaps_with_gpu_va(va, len, handle, gpu_va) {
                    return true;
                }
                if !guard.has_any_alias_writes() {
                    return false;
                }
                let alias_unbounded = guard.is_alias_unbounded();
                if let Some(ref collected) = aliases
                    && (!alias_unbounded || checked_class)
                {
                    return match collected {
                        Some((spans, is_alias_or_remappable)) => {
                            guard.overlaps_alias_query(Some(spans.as_slice()), *is_alias_or_remappable)
                        }
                        None => true,
                    };
                }
                alias_unbounded
            }
            Err(_) => return true,
        };
        // Raced with a concurrent alias write or alias_unbounded transition;
        // collect outside `GPU_WRITES` lock (zero lock nesting) and retry.
        aliases = Some(collect_alias_query(va, len, need_class));
        checked_class = need_class;
    }
}

/// After [`is_gpu_written`] answered `true`: which bucket and clause tainted the read
/// (`None` if a flight retired in between). Diagnostic only; costs one alias query.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn gpu_write_taint_source(va: u64, len: u64, handle: u64, gpu_va: u64) -> Option<TaintSource> {
    let query = collect_alias_query(va, len, true);
    let (spans, is_alias) = match &query {
        Some((spans, is_alias)) => (Some(spans.as_slice()), *is_alias),
        None => (None, true),
    };
    let guard = tracker().read().ok()?;
    guard.taint_source(va, len, handle, gpu_va, spans, is_alias)
}

/// W12-254b: whether the global GPU write tracker has latched `unbounded = true`
/// (used to classify `unk_unbounded` vs `unk_tainted_range` diagnostics).
pub(crate) fn is_gpu_write_unbounded() -> bool {
    match tracker().read() {
        Ok(guard) => guard.is_unbounded(),
        Err(_) => true,
    }
}

/// W12-254b: returns `true` iff `code` contains any raw-address memory store or
/// atomic (`Flat`/`Global` non-scratch, or non-buffer `Smem`) that could write
/// arbitrary title memory through `SLOT_MEMORY`. Fail-closed (`true`) if `code`
/// fails to decode. Read-only `SLOT_MEMORY` SRV shaders (`global_load_*` +
/// ordinary tracked `buffer_store_*`) return `false`.
pub(crate) fn shader_has_raw_memory_stores(code: &[u8]) -> bool {
    let Ok(insts) = decode(code) else {
        return true;
    };
    insts.into_iter().any(|inst| {
        let name = inst.name();
        match inst.encoding {
            Encoding::Flat | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Smem => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("buffer")
            }),
            _ => false,
        }
    })
}

/// Descriptor + Metal wrapper provenance for one CBV heap slot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CbvProvenance {
    pub(crate) va: u64,
    pub(crate) size: u32,
    pub(crate) entry_len: u64,
    pub(crate) entry_gpu_va: u64,
    pub(crate) buffer_handle: u64,
    pub(crate) buffer_gpu_va: u64,
    pub(crate) buffer_offset: u64,
    pub(crate) buffer_len: u64,
    pub(crate) span_live: bool,
}

/// Result of resolving one dynamic `image_store` PS draw's CBV write slots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ResolveOutcome {
    /// Every write slot was proven CPU-immutable and none names a shadow depth UAV.
    ResolvedNonDepth(Vec<u32>),
    /// Every write slot was proven CPU-immutable, and at least one names a shadow depth UAV.
    KeptDepthUav(Vec<u32>),
    /// Provenance, bounds, GPU-write check, or CPU read could not be proven; keep `writes = None`.
    KeptUnknown,
}

const MAX_CBV_BYTES: u32 = 64 << 10;

/// Resolves all CBV write queries for a draw command against a `GpuWriteTracker` and `DepthHeapViews`.
#[cfg(test)]
pub(super) fn resolve_queries<'a, V: DepthHeapView<'a>>(
    queries: &DrawCbvWriteQueries,
    views: &'a std::collections::BTreeMap<u32, V>,
    write_kinds: DepthWriteKinds,
    probe_cbv: impl FnMut(u32) -> Option<CbvProvenance>,
    overlaps_gpu_write: impl Fn(u64, u64, u64) -> bool,
    read_u32: impl Fn(u64) -> Option<u32>,
) -> ResolveOutcome {
    resolve_queries_with_obs(
        queries,
        views,
        write_kinds,
        probe_cbv,
        |va, len, handle, _gpu_va| overlaps_gpu_write(va, len, handle),
        read_u32,
        |_, _, _| {},
    )
}

/// Same as [`resolve_queries`], invoking `on_word(query, provenance, cpu_word)` for each
/// verified CBV dword read (used by `Mode::Shadow` to schedule real GPU readback checks).
pub(super) fn resolve_queries_with_obs<'a, V: DepthHeapView<'a>>(
    queries: &DrawCbvWriteQueries,
    views: &'a std::collections::BTreeMap<u32, V>,
    write_kinds: DepthWriteKinds,
    mut probe_cbv: impl FnMut(u32) -> Option<CbvProvenance>,
    mut overlaps_gpu_write: impl FnMut(u64, u64, u64, u64) -> bool,
    read_u32: impl Fn(u64) -> Option<u32>,
    mut on_word: impl FnMut(&CbvWriteQuery, &CbvProvenance, u32),
) -> ResolveOutcome {
    if queries.cbv_queries.is_empty() {
        note_unknown(UnknownReason::NoProbe);
        return ResolveOutcome::KeptUnknown;
    }
    let multi = queries.cbv_queries.len() > 1;
    let mut resolved = Vec::with_capacity(queries.static_slots.len() + queries.cbv_queries.len());
    resolved.extend_from_slice(&queries.static_slots);
    for q in &queries.cbv_queries {
        if q.cb_byte % 4 != 0 || q.cb_load_end < q.cb_byte.saturating_add(4) {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        }
        let Some(prov) = probe_cbv(q.cbv_heap_slot) else {
            note_unknown(UnknownReason::NoProbe);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        };
        let row_end = u64::from(q.cb_byte & !15) + 16;
        if prov.va == 0
            || prov.size > MAX_CBV_BYTES
            || u64::from(prov.size).min(prov.entry_len) < u64::from(q.cb_load_end).max(row_end)
            || prov.entry_gpu_va == 0
            || !prov.span_live
            || prov.buffer_gpu_va.checked_add(prov.buffer_offset) != Some(prov.entry_gpu_va)
        {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        }
        let Some(buf_end) = prov.buffer_offset.checked_add(u64::from(q.cb_load_end)) else {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        };
        if buf_end > prov.buffer_len {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        }
        let Some(read_va) = prov.va.checked_add(u64::from(q.cb_byte)) else {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        };
        let Some(read_gpu_va) = prov.entry_gpu_va.checked_add(u64::from(q.cb_byte)) else {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        };
        if overlaps_gpu_write(read_va, 4, prov.buffer_handle, read_gpu_va) {
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        }
        let Some(word) = read_u32(read_va) else {
            note_unknown(UnknownReason::Oob);
            if multi { note_unknown(UnknownReason::MultiQuery); }
            return ResolveOutcome::KeptUnknown;
        };
        on_word(q, &prov, word);
        let byte_off = word.wrapping_shl(u32::from(q.shift)).wrapping_add(q.dst_byte_offset);
        let slot = heap_slot(q.dst_base_byte.wrapping_add(byte_off), queries.heap_limit);
        resolved.push(slot);
    }
    resolved.sort_unstable();
    resolved.dedup();

    let hits_depth_uav = resolved.iter().any(|slot| {
        views
            .get(slot)
            .is_some_and(|v| v.shadow() && write_kinds.includes(v.write_kind()))
    });
    if hits_depth_uav {
        ResolveOutcome::KeptDepthUav(resolved)
    } else {
        ResolveOutcome::ResolvedNonDepth(resolved)
    }
}

/// Builds a narrowed `DepthImageSlots` when `outcome` proved zero shadow depth UAV writes.
/// For `KeptDepthUav` and `KeptUnknown`, returns `None` so `Mode::On` falls back to the
/// original `writes = None` binding (preserving `write_kinds` and `scope` identically to `Mode::Off`
/// and guaranteeing `Mode::On` never introduces a split that `Mode::Off` did not have).
pub(crate) fn narrowed_slots(base: &DepthImageSlots, outcome: &ResolveOutcome) -> Option<DepthImageSlots> {
    match outcome {
        ResolveOutcome::ResolvedNonDepth(_) => Some(DepthImageSlots {
            reads: base.reads.clone(),
            writes: Some(Vec::new()),
            write_kinds: base.write_kinds,
        }),
        ResolveOutcome::KeptDepthUav(_) | ResolveOutcome::KeptUnknown => None,
    }
}

/// W12-254b: diagnostic classification of why a draw was `KeptUnknown`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UnknownReason {
    Unbounded,
    TaintedRange,
    PendingCpu,
    NoProbe,
    Oob,
    MultiQuery,
}

/// Per-run telemetry counters for `[vm-tbdr-depth-uav]`.
static CHECKED: AtomicU64 = AtomicU64::new(0);
static RESOLVED_NON_DEPTH: AtomicU64 = AtomicU64::new(0);
static KEPT_DEPTH_UAV: AtomicU64 = AtomicU64::new(0);
static KEPT_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static SPLITS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SAVED_BYTES: AtomicU64 = AtomicU64::new(0);
static SHADOW_VERIFIED: AtomicU64 = AtomicU64::new(0);
static SHADOW_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static UNK_UNBOUNDED: AtomicU64 = AtomicU64::new(0);
static UNK_TAINTED_RANGE: AtomicU64 = AtomicU64::new(0);
static UNK_PENDING_CPU: AtomicU64 = AtomicU64::new(0);
static UNK_NO_PROBE: AtomicU64 = AtomicU64::new(0);
static UNK_OOB: AtomicU64 = AtomicU64::new(0);
static UNK_MULTI_QUERY: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_unknown(reason: UnknownReason) {
    let counter = match reason {
        UnknownReason::Unbounded => &UNK_UNBOUNDED,
        UnknownReason::TaintedRange => &UNK_TAINTED_RANGE,
        UnknownReason::PendingCpu => &UNK_PENDING_CPU,
        UnknownReason::NoProbe => &UNK_NO_PROBE,
        UnknownReason::Oob => &UNK_OOB,
        UnknownReason::MultiQuery => &UNK_MULTI_QUERY,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) checked: u64,
    pub(crate) resolved_non_depth: u64,
    pub(crate) kept_depth_uav: u64,
    pub(crate) kept_unknown: u64,
    pub(crate) splits_avoided: u64,
    pub(crate) saved_bytes: u64,
    pub(crate) shadow_verified: u64,
    pub(crate) shadow_mismatches: u64,
    pub(crate) unk_unbounded: u64,
    pub(crate) unk_tainted_range: u64,
    pub(crate) unk_pending_cpu: u64,
    pub(crate) unk_no_probe: u64,
    pub(crate) unk_oob: u64,
    pub(crate) unk_multi_query: u64,
}

impl TelemetrySnapshot {
    pub(crate) fn format_line(self, active_mode: Mode) -> String {
        let saved_mb = self.saved_bytes as f64 / (1024.0 * 1024.0);
        format!(
            "[vm-tbdr-depth-uav] mode={} checked={} resolved_non_depth={} kept_depth_uav={} kept_unknown={} splits_avoided={} saved_mb_est={:.2} shadow_verified={} shadow_mismatches={} unk_unbounded={} unk_tainted_range={} unk_pending_cpu={} unk_no_probe={} unk_oob={} unk_multi_query={}",
            active_mode.label(),
            self.checked,
            self.resolved_non_depth,
            self.kept_depth_uav,
            self.kept_unknown,
            self.splits_avoided,
            saved_mb,
            self.shadow_verified,
            self.shadow_mismatches,
            self.unk_unbounded,
            self.unk_tainted_range,
            self.unk_pending_cpu,
            self.unk_no_probe,
            self.unk_oob,
            self.unk_multi_query,
        )
    }
}

pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        checked: CHECKED.load(Ordering::Relaxed),
        resolved_non_depth: RESOLVED_NON_DEPTH.load(Ordering::Relaxed),
        kept_depth_uav: KEPT_DEPTH_UAV.load(Ordering::Relaxed),
        kept_unknown: KEPT_UNKNOWN.load(Ordering::Relaxed),
        splits_avoided: SPLITS_AVOIDED.load(Ordering::Relaxed),
        saved_bytes: SAVED_BYTES.load(Ordering::Relaxed),
        shadow_verified: SHADOW_VERIFIED.load(Ordering::Relaxed),
        shadow_mismatches: SHADOW_MISMATCHES.load(Ordering::Relaxed),
        unk_unbounded: UNK_UNBOUNDED.load(Ordering::Relaxed),
        unk_tainted_range: UNK_TAINTED_RANGE.load(Ordering::Relaxed),
        unk_pending_cpu: UNK_PENDING_CPU.load(Ordering::Relaxed),
        unk_no_probe: UNK_NO_PROBE.load(Ordering::Relaxed),
        unk_oob: UNK_OOB.load(Ordering::Relaxed),
        unk_multi_query: UNK_MULTI_QUERY.load(Ordering::Relaxed),
    }
}

fn should_log(count: u64) -> bool {
    count == 1 || (count >= 16 && count.is_power_of_two())
}

pub(crate) fn note_checked(outcome: &ResolveOutcome) {
    let checked = CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    match outcome {
        ResolveOutcome::ResolvedNonDepth(_) => {
            RESOLVED_NON_DEPTH.fetch_add(1, Ordering::Relaxed);
        }
        ResolveOutcome::KeptDepthUav(_) => {
            KEPT_DEPTH_UAV.fetch_add(1, Ordering::Relaxed);
        }
        ResolveOutcome::KeptUnknown => {
            KEPT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
        }
    }
    if should_log(checked) {
        tracing::info!("{}", telemetry_snapshot().format_line(mode()));
    }
}

pub(crate) fn note_split_avoided(pass_load_store_bytes: u64) {
    let avoided = SPLITS_AVOIDED.fetch_add(1, Ordering::Relaxed) + 1;
    SAVED_BYTES.fetch_add(pass_load_store_bytes, Ordering::Relaxed);
    if should_log(avoided) {
        tracing::info!("{}", telemetry_snapshot().format_line(mode()));
    }
}

/// Records the result of a real GPU-side readback comparison in `Mode::Shadow`.
pub(crate) fn note_shadow_verified(matched: bool) {
    let verified = SHADOW_VERIFIED.fetch_add(1, Ordering::Relaxed) + 1;
    if !matched {
        let mismatches = SHADOW_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        if mismatches <= 8 || mismatches.is_power_of_two() {
            tracing::warn!("{}", telemetry_snapshot().format_line(mode()));
        }
    } else if should_log(verified) {
        tracing::info!("{}", telemetry_snapshot().format_line(mode()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use super::super::metal_depth_access::{AttachedDepth, DepthBatch, DepthResolver, DepthTargetsOf};
    use super::super::metal_depth_sync::DepthSubresource;

    #[derive(Clone)]
    struct TestView {
        texture: u64,
        shadow: bool,
        plane: usize,
        kind: DepthWriteKinds,
    }

    impl<'a> DepthHeapView<'a> for TestView {
        type Target = u64;

        fn shadow(&self) -> bool {
            self.shadow
        }

        fn write_kind(&self) -> DepthWriteKinds {
            self.kind
        }

        fn add_targets(&'a self, targets: &mut DepthTargetsOf<Self::Target>) {
            targets.insert(
                DepthSubresource { texture: self.texture, level: 0, slice: 0, plane: self.plane },
                self.texture,
            );
        }
    }

    fn gbuffer_heap_with_depth_uav() -> BTreeMap<u32, TestView> {
        let mut heap = BTreeMap::new();
        // Slot 10: GBuffer D32S8 native SRV (plane 0)
        heap.insert(10, TestView { texture: 0xD320, shadow: false, plane: 0, kind: DepthWriteKinds::D2 });
        // Slot 11: GBuffer D32S8 shadow 2D UAV (plane 0)
        heap.insert(11, TestView { texture: 0xD320, shadow: true, plane: 0, kind: DepthWriteKinds::D2 });
        // Slot 12: Hi-Z D32 native SRV + Slot 13: Hi-Z D32 shadow 2D UAV
        heap.insert(12, TestView { texture: 0xB120, shadow: false, plane: 0, kind: DepthWriteKinds::D2 });
        heap.insert(13, TestView { texture: 0xB120, shadow: true, plane: 0, kind: DepthWriteKinds::D2 });
        heap
    }

    fn cbv_query_d4f7() -> DrawCbvWriteQueries {
        // Matches d4f7cbbbf181e452: dst=ResourceHeap@+0x0, shift=5, cbv=Table(1)@+0x140 -> slot 100, cb_byte=0x10, load=16B
        DrawCbvWriteQueries {
            static_slots: Vec::new(),
            cbv_queries: vec![CbvWriteQuery {
                cbv_heap_slot: 100,
                cb_byte: 0x10,
                cb_load_end: 0x20,
                dst_base_byte: 0,
                dst_byte_offset: 0,
                shift: 5,
            }],
            heap_limit: None,
        }
    }

    fn valid_cbv_prov(va: u64) -> CbvProvenance {
        CbvProvenance {
            va,
            size: 256,
            entry_len: 256,
            entry_gpu_va: 0x8000_0000,
            buffer_handle: 0xBEEF,
            buffer_gpu_va: 0x8000_0000,
            buffer_offset: 0,
            buffer_len: 4096,
            span_live: true,
        }
    }

    // RDNA2 instruction encoders for `extract_cbv_image_writes` tests.
    fn s_mov_b32(sdst: u32, ssrc: u32) -> u32 {
        0xBE80_0300 | (sdst << 16) | ssrc
    }

    fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        (2 << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    }

    fn smem(op: u32, sdata: u32, sbase: u32, soffset: u32, offset: u32) -> [u32; 2] {
        [
            0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | (offset & 0x001F_FFFF),
        ]
    }

    fn image_store(srsrc_group: u32) -> [u32; 2] {
        [0xF020_1700, (srsrc_group << 16) | 0x0D06]
    }

    fn ps_program(words: &[u32], layout: Vec<victory_shader::native::RootParam>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 256,
            layout,
            used: Vec::new(),
            io: victory_shader::native::StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        }
    }

    fn d4f7_layout() -> Vec<victory_shader::native::RootParam> {
        use victory_shader::native::RootParam;
        vec![
            // Table(0) at user_data s8 (dst heap/table)
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 8, slot: 0 },
            // Table(1) at user_data s9 (CBV table)
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 9, slot: 1 },
        ]
    }

    #[test]
    fn mode_parsing_defaults_off_and_supports_on_and_shadow() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("off")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("on")), Mode::On);
        assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
        assert_eq!(Mode::parse(Some("SHADOW")), Mode::Shadow);
    }

    #[test]
    fn gpu_write_tracker_merges_intervals_and_detects_overlaps() {
        let mut t = GpuWriteTracker::default();
        t.record_range(0x1000, Some(0x100));
        t.record_range(0x1080, Some(0x100)); // overlaps -> [0x1000, 0x1180)
        t.record_range(0x1180, Some(0x80));  // adjacent -> [0x1000, 0x1200)
        assert_eq!(t.persistent.ranges, vec![(0x1000, 0x1200)]);
        assert!(t.overlaps(0x1000, 4, 0));
        assert!(t.overlaps(0x11FC, 4, 0));
        assert!(!t.overlaps(0x0FFC, 4, 0));
        assert!(!t.overlaps(0x1200, 4, 0));

        // P3-2: 0-byte copy / NULL root UAV (`Some(0)`) writes 0 bytes and MUST NOT set unbounded!
        t.record_range(0x5000, Some(0));
        assert!(!t.overlaps(0x9000, 4, 0xBEEF));

        // Handle taint works even for disjoint VA
        t.record_handle(0xCAFE);
        assert!(t.overlaps(0x9000, 4, 0xCAFE));
        assert!(!t.overlaps(0x9000, 4, 0xBEEF));

        // Unbounded write (`None` / `record_unbounded`) taints everything
        t.record_range(0x5000, None);
        assert!(t.overlaps(0x9000, 4, 0xBEEF));
    }

    #[test]
    fn d4f7_gbuffer_non_depth_uav_merges_without_render_depth_conflict() {
        let heap = gbuffer_heap_with_depth_uav();
        let queries = cbv_query_d4f7();
        let tracker = GpuWriteTracker::default();
        let cb_va = 0x4000_1000u64;
        // CBV dword at +0x10 holds slot 42 (a non-depth color/feedback UAV, not in DepthHeapViews).
        let outcome = resolve_queries(
            &queries,
            &heap,
            DepthWriteKinds::D2,
            |slot| (slot == 100).then(|| valid_cbv_prov(cb_va)),
            |va, len, h| tracker.overlaps(va, len, h),
            |va| (va == cb_va + 0x10).then_some(42),
        );
        assert_eq!(outcome, ResolveOutcome::ResolvedNonDepth(vec![42]));

        let dsv = Some(AttachedDepth { texture: 0xD320, level: 0, slice: 0 });

        // Baseline (OFF: writes = None) -> MUST split with RenderDepthConflict!
        let mut res_off = DepthResolver::<u64>::default();
        let id0_off = res_off.resolve_scoped(Some((1, &heap)), None, None, DepthWriteKinds::D2, None::<&()>, |_, _| true);
        let id1_off = res_off.resolve_scoped(Some((1, &heap)), None, Some(&[]), DepthWriteKinds::NONE, None::<&()>, |_, _| true);
        let mut batch_off = DepthBatch::default();
        assert!(batch_off.try_extend(res_off.access(id0_off, dsv, None)));
        assert!(!batch_off.try_extend(res_off.access(id1_off, dsv, None)), "unscoped d4f7 must split on RenderDepthConflict");

        // Scoped (ON: writes = Some(&[])) -> 0 false RenderDepthConflict splits!
        let base_slots = DepthImageSlots { reads: None, writes: None, write_kinds: DepthWriteKinds::D2 };
        let narrowed = narrowed_slots(&base_slots, &outcome).unwrap();
        assert_eq!(narrowed.writes.as_deref(), Some(&[][..]));
        let mut res_on = DepthResolver::<u64>::default();
        let id0_on = res_on.resolve_scoped(
            Some((1, &heap)),
            narrowed.reads.as_deref(),
            narrowed.writes.as_deref(),
            narrowed.write_kinds,
            None::<&()>,
            |_, _| true,
        );
        let id1_on = res_on.resolve_scoped(Some((1, &heap)), None, Some(&[]), DepthWriteKinds::NONE, None::<&()>, |_, _| true);
        let mut batch_on = DepthBatch::default();
        assert!(batch_on.try_extend(res_on.access(id0_on, dsv, None)));
        assert!(batch_on.try_extend(res_on.access(id1_on, dsv, None)), "non-depth UAV must merge cleanly");
    }

    #[test]
    fn d4f7_depth_aliased_uav_must_still_split_render_depth_conflict() {
        let heap = gbuffer_heap_with_depth_uav();
        let queries = cbv_query_d4f7();
        let tracker = GpuWriteTracker::default();
        let cb_va = 0x4000_1000u64;
        // CBV dword points to slot 13 (Hi-Z depth-aliased shadow 2D UAV!).
        let outcome = resolve_queries(
            &queries,
            &heap,
            DepthWriteKinds::D2,
            |slot| (slot == 100).then(|| valid_cbv_prov(cb_va)),
            |va, len, h| tracker.overlaps(va, len, h),
            |va| (va == cb_va + 0x10).then_some(13),
        );
        assert_eq!(outcome, ResolveOutcome::KeptDepthUav(vec![13]));

        // P3-4: KeptDepthUav returns None from narrowed_slots so Mode::On uses the exact
        // same writes=None + write_kinds + scope path as Mode::Off and still splits!
        let base_slots = DepthImageSlots { reads: None, writes: None, write_kinds: DepthWriteKinds::D2 };
        assert!(narrowed_slots(&base_slots, &outcome).is_none());
        let dsv = Some(AttachedDepth { texture: 0xD320, level: 0, slice: 0 });
        let mut res = DepthResolver::<u64>::default();
        let id0 = res.resolve_scoped(Some((1, &heap)), None, None, DepthWriteKinds::D2, None::<&()>, |_, _| true);
        let id1 = res.resolve_scoped(Some((1, &heap)), None, Some(&[]), DepthWriteKinds::NONE, None::<&()>, |_, _| true);
        let mut batch = DepthBatch::default();
        assert!(batch.try_extend(res.access(id0, dsv, None)));
        assert!(!batch.try_extend(res.access(id1, dsv, None)), "depth-aliased UAV MUST still split");
    }

    #[test]
    fn gpu_written_cbv_or_stale_span_falls_back_to_kept_unknown() {
        let heap = gbuffer_heap_with_depth_uav();
        let queries = cbv_query_d4f7();
        let cb_va = 0x4000_1000u64;

        // Case 1: CBV byte range was GPU-written -> MUST fall back to KeptUnknown
        let mut tracker = GpuWriteTracker::default();
        tracker.record_range(cb_va + 0x10, Some(4));
        let outcome = resolve_queries(
            &queries,
            &heap,
            DepthWriteKinds::D2,
            |slot| (slot == 100).then(|| valid_cbv_prov(cb_va)),
            |va, len, h| tracker.overlaps(va, len, h),
            |va| (va == cb_va + 0x10).then_some(42),
        );
        assert_eq!(outcome, ResolveOutcome::KeptUnknown);

        // Case 2: Metal wrapper span invalidated (remapped) -> MUST fall back to KeptUnknown
        let clean = GpuWriteTracker::default();
        let outcome_stale = resolve_queries(
            &queries,
            &heap,
            DepthWriteKinds::D2,
            |slot| {
                (slot == 100).then(|| CbvProvenance { span_live: false, ..valid_cbv_prov(cb_va) })
            },
            |va, len, h| clean.overlaps(va, len, h),
            |va| (va == cb_va + 0x10).then_some(42),
        );
        assert_eq!(outcome_stale, ResolveOutcome::KeptUnknown);
    }

    #[test]
    fn provenance_bounds_alignment_wrap_and_static_slots_are_enforced() {
        let mut heap = gbuffer_heap_with_depth_uav();
        // Add a D2_ARRAY shadow depth UAV at slot 14 to test write_kinds filtering (P3-4).
        heap.insert(14, TestView { texture: 0xA100, shadow: true, plane: 0, kind: DepthWriteKinds::D2_ARRAY });
        let queries = cbv_query_d4f7();
        let clean = GpuWriteTracker::default();
        let cb_va = 0x4000_1000u64;

        // R04: gpu_va mismatch (buffer_gpu_va + buffer_offset != entry_gpu_va) -> KeptUnknown
        let r04 = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |_| Some(CbvProvenance { entry_gpu_va: 0x8000_0040, ..valid_cbv_prov(cb_va) }),
            |va, len, h| clean.overlaps(va, len, h),
            |_| Some(42),
        );
        assert_eq!(r04, ResolveOutcome::KeptUnknown, "R04: gpu_va mismatch must fall back");

        // R05: CBV size or entry_len smaller than cb_load_end (0x20) -> KeptUnknown
        let r05_size = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |_| Some(CbvProvenance { size: 0x18, ..valid_cbv_prov(cb_va) }),
            |va, len, h| clean.overlaps(va, len, h),
            |_| Some(42),
        );
        assert_eq!(r05_size, ResolveOutcome::KeptUnknown, "R05: prov.size < cb_load_end must fall back");
        let r05_entry = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |_| Some(CbvProvenance { entry_len: 0x18, ..valid_cbv_prov(cb_va) }),
            |va, len, h| clean.overlaps(va, len, h),
            |_| Some(42),
        );
        assert_eq!(r05_entry, ResolveOutcome::KeptUnknown, "R05: prov.entry_len < cb_load_end must fall back");

        // R06: Metal buffer length smaller than buffer_offset + cb_load_end -> KeptUnknown
        let r06 = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |_| Some(CbvProvenance { buffer_offset: 0xFF0, entry_gpu_va: 0x8000_0FF0, buffer_len: 0x1000, ..valid_cbv_prov(cb_va) }),
            |va, len, h| clean.overlaps(va, len, h),
            |_| Some(42),
        );
        assert_eq!(r06, ResolveOutcome::KeptUnknown, "R06: buffer_offset + cb_load_end > buffer_len must fall back");

        // R14: unaligned cb_byte or cb_load_end < cb_byte + 4 -> KeptUnknown
        let mut q_unaligned = cbv_query_d4f7();
        q_unaligned.cbv_queries[0].cb_byte = 0x12;
        assert_eq!(
            resolve_queries(&q_unaligned, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |_, _, _| false, |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "R14: unaligned cb_byte must fall back"
        );
        let mut q_short = cbv_query_d4f7();
        q_short.cbv_queries[0].cb_load_end = 0x12;
        assert_eq!(
            resolve_queries(&q_short, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |_, _, _| false, |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "R14: cb_load_end < cb_byte + 4 must fall back"
        );

        // R07 + USER_VIEW_COUNT clamp: wrap-before-clamp (0x0800_0003 << 5 wraps to 3 << 5 -> slot 3,
        // NOT clamped to limit=10 before shift!).
        assert_eq!(effective_heap_limit(0, None), None);
        assert_eq!(effective_heap_limit(0, Some(10)), Some(10));
        assert_eq!(effective_heap_limit(16, Some(10)), Some(10));
        assert_eq!(effective_heap_limit(8, Some(10)), Some(8));
        let mut q_wrap = cbv_query_d4f7();
        q_wrap.heap_limit = effective_heap_limit(0, Some(11)); // USER_VIEW_COUNT = 11 (slot 11 is shadow depth UAV!)
        let r07 = resolve_queries(
            &q_wrap, &heap, DepthWriteKinds::D2,
            |_| Some(valid_cbv_prov(cb_va)),
            |_, _, _| false,
            |_| Some(0x0800_0003), // wraps to slot 3 (non-depth); buggy clamp-before-wrap hits slot 11 (depth UAV)!
        );
        assert_eq!(r07, ResolveOutcome::ResolvedNonDepth(vec![3]), "R07: must wrap before clamping");

        // R09: static_slots hitting a shadow depth UAV MUST force KeptDepthUav even when CBV slot is non-depth!
        let mut q_static = cbv_query_d4f7();
        q_static.static_slots = vec![11];
        let r09 = resolve_queries(
            &q_static, &heap, DepthWriteKinds::D2,
            |_| Some(valid_cbv_prov(cb_va)),
            |_, _, _| false,
            |_| Some(42),
        );
        assert_eq!(r09, ResolveOutcome::KeptDepthUav(vec![11, 42]), "R09: static depth UAV slot must not be dropped");

        // P3-4: D2 shader resolving to D2_ARRAY depth UAV (slot 14) -> ResolvedNonDepth, and narrowed_slots
        // sets writes=Some([]) so Mode::On never introduces a split that Mode::Off didn't have!
        let d2_to_array = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |_| Some(valid_cbv_prov(cb_va)),
            |_, _, _| false,
            |_| Some(14),
        );
        assert_eq!(d2_to_array, ResolveOutcome::ResolvedNonDepth(vec![14]));
        let base_slots = DepthImageSlots { reads: None, writes: None, write_kinds: DepthWriteKinds::D2 };
        let narrowed = narrowed_slots(&base_slots, &d2_to_array).unwrap();
        assert_eq!(narrowed.writes.as_deref(), Some(&[][..]));
    }

    #[test]
    fn draw_cbv_write_queries_build_preserves_static_slots_cbv_offset_and_dst_base() {
        // Kills R13 (drop cbv_byte_offset), R19 (drop static slots), R20 (use cbv_base as dst_base).
        let primary_static = [(RootType::Table, 0, 0x40)];
        let pixel_cbv = CbvImageWrites {
            static_slots: vec![(RootType::ResourceHeap, 0, 0x160)], // slot 11
            cbv_slots: vec![CbvWriteSlot {
                dst_root: RootType::Table,
                dst_slot: 0,
                dst_byte_offset: 0x20,
                shift: 5,
                cbv_root: RootType::Table,
                cbv_slot: 1,
                cbv_byte_offset: 0x140,
                cb_byte: 0x18,
                cb_load_end: 0x20,
            }],
        };
        let built = DrawCbvWriteQueries::build(
            &primary_static,
            &pixel_cbv,
            Some(256),
            |root, slot| match (root, slot) {
                (RootType::Table, 0) => 0x200,  // dst base = 0x200 (slot 16)
                (RootType::Table, 1) => 0x1000, // cbv base = 0x1000 (slot 128)
                _ => 0,
            },
        );
        // R19: both primary_static (0x240 >> 5 = 18) and pixel_cbv.static_slots (0x160 >> 5 = 11) preserved
        assert_eq!(built.static_slots, vec![18, 11]);
        assert_eq!(built.cbv_queries.len(), 1);
        let q = &built.cbv_queries[0];
        // R13: cbv_heap_slot includes cbv_byte_offset: (0x1000 + 0x140) >> 5 = 138 (not 128!)
        assert_eq!(q.cbv_heap_slot, 138);
        // R20: dst_base_byte uses dst_base (0x200), NOT cbv_base (0x1000)!
        assert_eq!(q.dst_base_byte, 0x200);
        assert_eq!(q.dst_byte_offset, 0x20);
        assert_eq!(built.heap_limit, Some(256));
    }

    #[test]
    fn extract_cbv_image_writes_handles_d4f7_and_rejects_unsound_forms() {
        // Real RDNA2 d4f7-like stream with:
        // - Static CBV descriptor load: s_load_dwordx4 s[4:7], s[2:3], 0x140 (from Table(1) in s9)
        // - Multi-dword CBV load: s_buffer_load_dwordx4 s[12:15], s[4:7], 0x10 (soffset = NULL)
        // - Shift of lane 2 (s14 -> cb_byte = 0x18, cb_load_end = 0x20): s_lshl_b32 s10, s14, 5
        // - Dynamic UAV descriptor load: s_load_dwordx8 s[16:23], s[0:1], s10 + 0x40 (from Table(0) in s8)
        // - Dynamic image_store using s[16:23]
        // - PLUS a static image_store using s[24:31] loaded from Table(0) + 0x60 (preserved in static_slots!)
        let mut valid_words = vec![
            s_mov_b32(0, 8),   // s0 = s8 (Table(0))
            s_mov_b32(1, 128), // s1 = 0
            s_mov_b32(2, 9),   // s2 = s9 (Table(1))
            s_mov_b32(3, 128), // s3 = 0
        ];
        valid_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));    // s_load_dwordx4 s[4:7], s[2:3], 0x140
        valid_words.extend(smem(0x0a, 12, 4, 0x7d, 0x10));    // s_buffer_load_dwordx4 s[12:15], s[4:7], 0x10
        valid_words.push(sop2(0x1e, 10, 14, 128 + 5));        // s_lshl_b32 s10, s14, 5 (lane 2 -> +8B = 0x18!)
        valid_words.extend(smem(0x03, 16, 0, 10, 0x40));      // s_load_dwordx8 s[16:23], s[0:1], s10 + 0x40
        valid_words.extend(image_store(4));                   // image_store s[16:23]
        valid_words.extend(smem(0x03, 24, 0, 0x7d, 0x60));    // s_load_dwordx8 s[24:31], s[0:1], 0x60 (static)
        valid_words.extend(image_store(6));                   // image_store s[24:31]
        valid_words.push(0xBF81_0000);                        // s_endpgm

        let prog = ps_program(&valid_words, d4f7_layout());
        let extracted = extract_cbv_image_writes(&prog).expect("valid d4f7 + static write must extract");
        assert_eq!(extracted.static_slots, vec![(RootType::Table, 0, 0x60)]);
        assert_eq!(extracted.cbv_slots.len(), 1);
        let slot = &extracted.cbv_slots[0];
        assert_eq!(slot.dst_root, RootType::Table);
        assert_eq!(slot.dst_slot, 0);
        assert_eq!(slot.dst_byte_offset, 0x40);
        assert_eq!(slot.shift, 5);
        assert_eq!(slot.cbv_root, RootType::Table);
        assert_eq!(slot.cbv_slot, 1);
        assert_eq!(slot.cbv_byte_offset, 0x140);
        // R18: lane 2 of s_buffer_load_dwordx4 at offset 0x10 MUST be cb_byte = 0x18, cb_load_end = 0x20!
        assert_eq!(slot.cb_byte, 0x18, "R18: multi-dword lane index must multiply by 4");
        assert_eq!(slot.cb_load_end, 0x20);

        // R10: unaccounted second Mimg write site (same pattern as `depth_sync::missing_atomic_site`:
        // `decode(&code)` has 2 Mimg write sites, while `resources.descriptors` only tracks 1 ->
        // ONLY `!unresolved_write_sites.is_empty()` rejects it!) -> None!
        {
            let ir = ir::build(&prog.code, prog.wave64, prog.vgprs).unwrap();
            let lanes = structure::structure(&ir).unwrap();
            let mut resources = resource::track(&ir, &prog.layout, prog.stage, Some(&lanes)).unwrap();
            let decoded = decode(&prog.code).unwrap();
            let write_sites: std::collections::BTreeSet<usize> = decoded
                .iter()
                .filter(|inst| inst.encoding == Encoding::Mimg && inst.name().is_none_or(stores_image))
                .map(|inst| inst.offset)
                .collect();
            assert_eq!(write_sites.len(), 2);
            let drop_offset = *write_sites.iter().last().unwrap();
            resources.descriptors.retain(|d| {
                let (b, i) = d.site;
                ir.blocks[b].insts[i].machine.offset != drop_offset
            });
            assert!(
                extract_cbv_image_writes_tracked(&prog, &ir, &resources, write_sites).is_none(),
                "R10: unaccounted Mimg write must reject"
            );
        }

        // R11: dynamic term defined by s_lshr_b32 (op=0x1f) instead of s_lshl_b32 -> None!
        let mut r11_words = vec![s_mov_b32(0, 8), s_mov_b32(1, 128), s_mov_b32(2, 9), s_mov_b32(3, 128)];
        r11_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));
        r11_words.extend(smem(0x0a, 12, 4, 0x7d, 0x10));
        r11_words.push(sop2(0x1f, 10, 14, 128 + 5)); // s_lshr_b32 (NOT s_lshl_b32!)
        r11_words.extend(smem(0x03, 16, 0, 10, 0x40));
        r11_words.extend(image_store(4));
        r11_words.push(0xBF81_0000);
        assert!(extract_cbv_image_writes(&ps_program(&r11_words, d4f7_layout())).is_none(), "R11: non-lshl dynamic op must reject");

        // R12: dynamic CBV descriptor address (soffset = s11) -> None!
        let mut r12_words = vec![s_mov_b32(0, 8), s_mov_b32(1, 128), s_mov_b32(2, 9), s_mov_b32(3, 128)];
        r12_words.extend(smem(0x02, 4, 2, 11, 0x140)); // dynamic soffset s11 on CBV descriptor load!
        r12_words.extend(smem(0x0a, 12, 4, 0x7d, 0x10));
        r12_words.push(sop2(0x1e, 10, 14, 128 + 5));
        r12_words.extend(smem(0x03, 16, 0, 10, 0x40));
        r12_words.extend(image_store(4));
        r12_words.push(0xBF81_0000);
        assert!(extract_cbv_image_writes(&ps_program(&r12_words, d4f7_layout())).is_none(), "R12: dynamic CBV descriptor addr must reject");

        // R15: non-zero soffset on s_buffer_load_dwordx4 -> None!
        let mut r15_words = vec![s_mov_b32(0, 8), s_mov_b32(1, 128), s_mov_b32(2, 9), s_mov_b32(3, 128)];
        r15_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));
        r15_words.extend(smem(0x0a, 12, 4, 11, 0x10)); // non-zero soffset s11 on CBV load!
        r15_words.push(sop2(0x1e, 10, 14, 128 + 5));
        r15_words.extend(smem(0x03, 16, 0, 10, 0x40));
        r15_words.extend(image_store(4));
        r15_words.push(0xBF81_0000);
        assert!(extract_cbv_image_writes(&ps_program(&r15_words, d4f7_layout())).is_none(), "R15: non-zero soffset on CBV load must reject");
    }

    #[test]
    fn p1_1_deferred_cpu_copy_or_write_taints_cbv_and_forces_kept_unknown() {
        // Reproduces Fable 5.2's exact counterexample: deferred CopyMemory to CBV VA `R`
        // before draw reads `R + 0x10` MUST force KeptUnknown (via BOTH GpuWriteTracker and newest_user!).
        use crate::queue::{CpuOp, CpuWork, Written, newest_user};

        let heap = gbuffer_heap_with_depth_uav();
        let queries = cbv_query_d4f7();
        let cb_va = 0x4000_1000u64;

        // Path A: persistent taint via GpuWriteTracker::record_deferred_cpu_op (hooked in note_cpu_touch)
        let mut tracker = GpuWriteTracker::default();
        let copy_op = CpuOp::Copy { dst: cb_va as usize, src: 0x5000_0000, len: 0x40 };
        tracker.record_deferred_cpu_op(copy_op);
        let outcome_copy = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |slot| (slot == 100).then(|| valid_cbv_prov(cb_va)),
            |va, len, h| tracker.overlaps(va, len, h),
            |va| (va == cb_va + 0x10).then_some(42),
        );
        assert_eq!(outcome_copy, ResolveOutcome::KeptUnknown, "P1-1: deferred CopyMemory must force KeptUnknown");

        let mut tracker_w = GpuWriteTracker::default();
        let write_op = CpuOp::Write { address: cb_va + 0x10, what: Written::Value(11), bytes: 4 };
        tracker_w.record_deferred_cpu_op(write_op);
        let outcome_write = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |slot| (slot == 100).then(|| valid_cbv_prov(cb_va)),
            |va, len, h| tracker_w.overlaps(va, len, h),
            |va| (va == cb_va + 0x10).then_some(42),
        );
        assert_eq!(outcome_write, ResolveOutcome::KeptUnknown, "P1-1: deferred CpuOp::Write must force KeptUnknown");

        // Path B: live in-flight `newest_user` query before reading CBV dword
        let mut work = CpuWork::default();
        work.push(copy_op);
        let clean = GpuWriteTracker::default();
        let outcome_inflight = resolve_queries(
            &queries, &heap, DepthWriteKinds::D2,
            |slot| (slot == 100).then(|| valid_cbv_prov(cb_va)),
            |va, len, h| {
                clean.overlaps(va, len, h)
                    || newest_user([(1u64, &work)].into_iter(), va, va.saturating_add(len)).is_some()
            },
            |va| (va == cb_va + 0x10).then_some(42),
        );
        assert_eq!(outcome_inflight, ResolveOutcome::KeptUnknown, "P1-1: in-flight newest_user must force KeptUnknown");
    }

    #[test]
    fn p1_2_all_buffer_uav_and_rt_write_paths_taint_cbv_and_force_kept_unknown() {
        use crate::descriptor::View;

        let heap = gbuffer_heap_with_depth_uav();
        let queries = cbv_query_d4f7();
        let cb_va = 0x4000_1000u64;

        // 1. Heap buffer UAV (`View::Unordered`) created via `create_uav`
        let mut t_uav = GpuWriteTracker::default();
        let uav_desc = [0, 1, 0, 0, 64, 4, 0, 0, 0, 0]; // dim=1 (BUFFER), first=0, count=64, stride=4 -> 256B
        let view_uav = View::Unordered(0x1234, 0, Some(uav_desc));
        t_uav.record_uav_view(&view_uav, Some((cb_va, 256)), None, true);
        assert_eq!(
            resolve_queries(&queries, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |va, len, h| t_uav.overlaps(va, len, h), |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "P1-2: View::Unordered buffer UAV must taint CBV"
        );

        // 2. Placed buffer UAV (`View::Placed(true, ..)`) created via `create_placed_uav`
        let mut t_placed = GpuWriteTracker::default();
        let mut placed_desc = [0u32; 16];
        placed_desc[1] = 1; // BUFFER
        placed_desc[4] = 64; // count
        placed_desc[5] = 4;  // stride
        placed_desc[10] = cb_va as u32;
        placed_desc[11] = (cb_va >> 32) as u32;
        let view_placed = View::Placed(true, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], placed_desc);
        t_placed.record_uav_view(&view_placed, None, None, true);
        assert_eq!(
            resolve_queries(&queries, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |va, len, h| t_placed.overlaps(va, len, h), |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "P1-2: View::Placed(true) buffer UAV must taint CBV"
        );

        // 3. UAV counter buffer taint
        let mut t_counter = GpuWriteTracker::default();
        let view_counter = View::Unordered(0x1234, 0x5678, Some(uav_desc));
        t_counter.record_uav_view(&view_counter, Some((0x9000_0000, 256)), Some((cb_va, 64)), true);
        assert_eq!(
            resolve_queries(&queries, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |va, len, h| t_counter.overlaps(va, len, h), |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "P1-2: UAV counter buffer must taint CBV"
        );

        // 4. Memory-directory compute root UAV (`SLOT_MEMORY` + `stores`) -> unbounded taint
        let mut t_mem = GpuWriteTracker::default();
        t_mem.record_unbounded();
        assert_eq!(
            resolve_queries(&queries, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |va, len, h| t_mem.overlaps(va, len, h), |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "P1-2: memory-directory compute root UAV must taint CBV"
        );

        // 5. `MetalOp::Rt` destination window range/handle taint
        let mut t_rt = GpuWriteTracker::default();
        t_rt.record_range(cb_va, Some(0x100));
        t_rt.record_handle(0xBEEF);
        assert_eq!(
            resolve_queries(&queries, &heap, DepthWriteKinds::D2, |_| Some(valid_cbv_prov(cb_va)), |va, len, h| t_rt.overlaps(va, len, h), |_| Some(42)),
            ResolveOutcome::KeptUnknown,
            "P1-2: MetalOp::Rt destination window must taint CBV"
        );
    }

    #[test]
    fn p3_1_reexecuted_draw_after_copy_buffer_is_keyed_by_op_index_not_draw_ptr() {
        // Simulates a command list executed twice in one submission with an intervening CopyBuffer:
        // op 0: Draw A (CBV clean -> ResolvedNonDepth)
        // op 1: CopyBuffer into CBV VA
        // op 2: same Draw A (same Arc pointer!) -> MUST be KeptUnknown, while op 0 stays ResolvedNonDepth!
        let heap = gbuffer_heap_with_depth_uav();
        let draw_a = std::sync::Arc::new(cbv_query_d4f7());
        let cb_va = 0x4000_1000u64;
        let mut tracker = GpuWriteTracker::default();
        let mut resolved_by_op: std::collections::HashMap<usize, ResolveOutcome> = std::collections::HashMap::new();

        enum SimOp<'a> {
            Draw(&'a DrawCbvWriteQueries),
            CopyBuffer { dst: u64, len: u64 },
        }
        let ops = [
            SimOp::Draw(&draw_a),
            SimOp::CopyBuffer { dst: cb_va, len: 0x40 },
            SimOp::Draw(&draw_a),
        ];
        assert_eq!(
            std::ptr::from_ref(draw_a.as_ref()),
            match ops[2] { SimOp::Draw(d) => std::ptr::from_ref(d), _ => unreachable!() }
        );
        for (op_idx, op) in ops.iter().enumerate() {
            match *op {
                SimOp::CopyBuffer { dst, len } => tracker.record_range(dst, Some(len)),
                SimOp::Draw(q) => {
                    let out = resolve_queries(
                        q, &heap, DepthWriteKinds::D2,
                        |_| Some(valid_cbv_prov(cb_va)),
                        |va, len, h| tracker.overlaps(va, len, h),
                        |va| (va == cb_va + 0x10).then_some(42),
                    );
                    resolved_by_op.insert(op_idx, out);
                }
            }
        }
        assert_eq!(resolved_by_op.get(&0), Some(&ResolveOutcome::ResolvedNonDepth(vec![42])));
        assert_eq!(resolved_by_op.get(&2), Some(&ResolveOutcome::KeptUnknown));
    }

    #[test]
    fn telemetry_format_matches_expected_fields() {
        let snap = TelemetrySnapshot {
            checked: 10,
            resolved_non_depth: 8,
            kept_depth_uav: 1,
            kept_unknown: 1,
            splits_avoided: 8,
            saved_bytes: 90 * 1024 * 1024,
            shadow_verified: 7,
            shadow_mismatches: 0,
            unk_unbounded: 0,
            unk_tainted_range: 1,
            unk_pending_cpu: 0,
            unk_no_probe: 0,
            unk_oob: 0,
            unk_multi_query: 0,
        };
        assert_eq!(
            snap.format_line(Mode::On),
            "[vm-tbdr-depth-uav] mode=on checked=10 resolved_non_depth=8 kept_depth_uav=1 kept_unknown=1 splits_avoided=8 saved_mb_est=90.00 shadow_verified=7 shadow_mismatches=0 unk_unbounded=0 unk_tainted_range=1 unk_pending_cpu=0 unk_no_probe=0 unk_oob=0 unk_multi_query=0"
        );
    }

    #[test]
    fn w12_254b_raw_memory_stores_distinguishes_global_load_vs_store() {
        // GFX10 `s_endpgm` (0xbf810000): no raw memory stores.
        let s_endpgm = 0xbf81_0000u32.to_le_bytes();
        assert!(!shader_has_raw_memory_stores(&s_endpgm));

        // GFX10 `global_load_dword v0, v[0:1], off` (0xdc308000, 0x007f0000): read-only SLOT_MEMORY!
        let mut global_load = Vec::new();
        global_load.extend_from_slice(&0xdc30_8000u32.to_le_bytes());
        global_load.extend_from_slice(&0x007f_0000u32.to_le_bytes());
        global_load.extend_from_slice(&s_endpgm);
        assert!(
            !shader_has_raw_memory_stores(&global_load),
            "read-only global_load_dword must NOT mark raw_memory_stores"
        );

        // GFX10 `global_store_dword v[0:1], v2, off` (0xdc708000, 0x007f0200): real raw memory store!
        let mut global_store = Vec::new();
        global_store.extend_from_slice(&0xdc70_8000u32.to_le_bytes());
        global_store.extend_from_slice(&0x007f_0200u32.to_le_bytes());
        global_store.extend_from_slice(&s_endpgm);
        assert!(
            shader_has_raw_memory_stores(&global_store),
            "global_store_dword MUST mark raw_memory_stores"
        );

        // Truncated/undecodable bytecode fails closed (`true`).
        assert!(shader_has_raw_memory_stores(&[0xff, 0xff]));
    }

    #[test]
    fn gpu_write_tracker_flight_bounded_prevents_ring_buffer_poisoning() {
        let mut tracker = GpuWriteTracker::default();
        let ring_va = 0x7000_0000u64;

        // (a1) Per-submission GPU write in SAME (uncommitted) submission -> TAINTED (fails closed).
        tracker.record_submission_range(ring_va, Some(256));
        assert!(
            tracker.overlaps(ring_va + 16, 4, 0),
            "GPU write in same submission MUST taint CBV"
        );

        // (a2) Seal submission under flight #1 (still in-flight on GPU) -> STILL TAINTED (fails closed).
        tracker.seal_submission(1);
        assert!(
            tracker.overlaps(ring_va + 16, 4, 0),
            "GPU write in still-in-flight submission #1 MUST remain tainted"
        );

        // Seal submission under flight #2 writing a different range + handle (also in-flight).
        let ring_va_2 = 0x7001_0000u64;
        tracker.record_submission_range(ring_va_2, Some(128));
        tracker.record_submission_handle(0xBEEF);
        tracker.seal_submission(2);
        assert!(tracker.overlaps(ring_va + 16, 4, 0));
        assert!(tracker.overlaps(ring_va_2 + 8, 4, 0));
        assert!(tracker.overlaps(0x8000_0000, 4, 0xBEEF));

        // (b) Flight #1's GPU fence completes -> ring_va is UNTAINTED (CPU ring-buffer reuse
        //     for a fresh CBV now resolves cleanly!), while still-in-flight #2 stays TAINTED!
        tracker.complete_flight(1);
        assert!(
            !tracker.overlaps(ring_va + 16, 4, 0),
            "completed flight #1 MUST release VA taint so fresh CPU CBV reuse resolves cleanly"
        );
        assert!(
            tracker.overlaps(ring_va_2 + 8, 4, 0),
            "still-in-flight flight #2 MUST stay tainted"
        );
        assert!(
            tracker.overlaps(0x8000_0000, 4, 0xBEEF),
            "still-in-flight handle taint from flight #2 MUST stay tainted"
        );

        // Flight #2 completes -> ring_va_2 and handle 0xBEEF are now UNTAINTED.
        tracker.complete_flight(2);
        assert!(!tracker.overlaps(ring_va_2 + 8, 4, 0));
        assert!(!tracker.overlaps(0x8000_0000, 4, 0xBEEF));

        // Unbounded per-submission SLOT_MEMORY write in flight #3 taints while in-flight, clears once completed.
        tracker.record_submission_unbounded();
        assert!(tracker.is_unbounded());
        assert!(tracker.overlaps(ring_va + 16, 4, 0));
        tracker.seal_submission(3);
        assert!(tracker.is_unbounded());
        assert!(tracker.overlaps(ring_va + 16, 4, 0));
        tracker.complete_flight(3);
        assert!(!tracker.is_unbounded());
        assert!(!tracker.overlaps(ring_va + 16, 4, 0));
    }

    #[test]
    fn persistent_uav_taint_survives_flight_completion() {
        let mut tracker = GpuWriteTracker::default();
        let uav_va = 0x7100_0000u64;

        // UAV created once -> persistent taint (via record_uav_view / record_range).
        let uav = crate::descriptor::View::Unordered(1, 0, None);
        tracker.record_uav_view(&uav, Some((uav_va, 512)), None, false);
        assert!(tracker.overlaps(uav_va + 64, 4, 0));

        // Flight 1 commits and completes.
        tracker.seal_submission(1);
        tracker.complete_flight(1);

        // Flight 2 writes via that same reusable UAV -> MUST remain tainted!
        assert!(
            tracker.overlaps(uav_va + 64, 4, 0),
            "persistent UAV creation taint MUST survive flight completion"
        );
    }

    #[test]
    fn split_submission_taint_stays_live_until_tail_flight_completes() {
        let mut tracker = GpuWriteTracker::default();
        let copy_va = 0x7200_0000u64;

        // Prior open CB parked before this submission.
        let prior_va = 0x7201_0000u64;
        tracker.record_submission_range(prior_va, Some(64));
        tracker.park_submission_in_open_cb();

        // New submission Phase 1 marks CopyBuffer range.
        tracker.record_submission_range(copy_va, Some(256));
        assert!(tracker.overlaps(copy_va + 32, 4, 0));

        // Prior open CB commits as flight 6: MUST NOT steal current submission's CopyBuffer taint!
        tracker.seal_open_cb(6);
        tracker.complete_flight(6);
        assert!(!tracker.overlaps(prior_va + 8, 4, 0), "prior open CB taint retires after flight 6");
        assert!(
            tracker.overlaps(copy_va + 32, 4, 0),
            "prior open CB commit MUST NOT steal active submission's CopyBuffer taint"
        );

        // Mid-submission CB split commits flight 7 & completes flight 7 (no seal_submission called!).
        tracker.complete_flight(7);
        assert!(
            tracker.overlaps(copy_va + 32, 4, 0),
            "mid-submission commit/complete 7 MUST NOT retire CopyBuffer taint before tail flight 8"
        );

        // Tail op lands in flight 8 and submit_ops ends -> sealed under flight 8.
        tracker.seal_submission(8);
        assert!(
            tracker.overlaps(copy_va + 32, 4, 0),
            "CopyBuffer taint MUST stay live while tail flight 8 is in flight"
        );

        // Only after flight 8 completes does the CopyBuffer taint retire.
        tracker.complete_flight(8);
        assert!(
            !tracker.overlaps(copy_va + 32, 4, 0),
            "CopyBuffer taint MUST retire once tail flight 8 completes"
        );
    }

    #[test]
    fn park_submission_in_open_cb_kills_drop_noop_and_overwrite_mutants() {
        let mut tracker = GpuWriteTracker::default();
        let va1 = 0x7300_0000u64;
        let va2 = 0x7301_0000u64;
        let va3 = 0x7302_0000u64;
        let handle1 = 0xCAFE_0001u64;

        // First BufferEnd::Keep submission parks range + handle into open_cb.
        tracker.record_submission_range(va1, Some(128));
        tracker.record_submission_handle(handle1);
        tracker.park_submission_in_open_cb();

        // Kills drop/clear mutant: parked range + handle MUST stay tainted immediately.
        assert!(
            tracker.overlaps(va1 + 16, 4, 0),
            "parked open-CB VA range MUST stay tainted after BufferEnd::Keep"
        );
        assert!(
            tracker.overlaps(0x9000_0000, 4, handle1),
            "parked open-CB handle MUST stay tainted after BufferEnd::Keep"
        );

        // Kills premature-seal mutant: completing earlier flights MUST NOT retire open_cb.
        tracker.complete_flight(50);
        assert!(
            tracker.overlaps(va1 + 16, 4, 0),
            "completing earlier flight 50 MUST NOT retire uncommitted open_cb taint"
        );
        assert!(tracker.overlaps(0x9000_0000, 4, handle1));

        // Second BufferEnd::Keep submission coalesces into the SAME open CB:
        // kills overwrite-instead-of-merge mutant (both va1 and va2 must stay tainted).
        tracker.record_submission_range(va2, Some(64));
        tracker.park_submission_in_open_cb();
        assert!(
            tracker.overlaps(va1 + 16, 4, 0),
            "second BufferEnd::Keep MUST merge with, not overwrite, prior open_cb range"
        );
        assert!(tracker.overlaps(va2 + 8, 4, 0));

        // Next submission starts Phase 1 (va3 in submission_current), then open CB commits at 51.
        tracker.record_submission_range(va3, Some(64));
        tracker.seal_open_cb(51);
        // While flight 51 is still in flight, va1, va2, handle1, and va3 are all tainted.
        assert!(tracker.overlaps(va1 + 16, 4, 0));
        assert!(tracker.overlaps(va2 + 8, 4, 0));
        assert!(tracker.overlaps(0x9000_0000, 4, handle1));
        assert!(tracker.overlaps(va3 + 4, 4, 0));

        // Flight 51 completes: kills no-op park mutant (va1/va2/handle1 MUST have moved to open_cb
        // and sealed under 51 so they retire now, while active submission's va3 stays tainted!).
        tracker.complete_flight(51);
        assert!(
            !tracker.overlaps(va1 + 16, 4, 0),
            "parked va1 MUST retire once open-CB flight 51 completes (kills no-op park mutant)"
        );
        assert!(!tracker.overlaps(va2 + 8, 4, 0));
        assert!(!tracker.overlaps(0x9000_0000, 4, handle1));
        assert!(
            tracker.overlaps(va3 + 4, 4, 0),
            "active submission_current taint va3 MUST NOT be stolen by seal_open_cb(51)"
        );

        // Unbounded taint parked in open_cb also stays live until open_cb commits and completes.
        tracker.record_submission_unbounded();
        tracker.park_submission_in_open_cb();
        assert!(tracker.is_unbounded(), "parked unbounded taint MUST remain active");
        tracker.complete_flight(52);
        assert!(tracker.is_unbounded(), "uncommitted open_cb unbounded taint MUST survive flight 52");
        tracker.seal_open_cb(53);
        assert!(tracker.is_unbounded());
        tracker.complete_flight(53);
        assert!(!tracker.is_unbounded(), "parked unbounded taint MUST retire once flight 53 completes");
    }

    /// Live W12-325 smokes reject every draw that reaches the CBV taint check
    /// (`cbv_gpu_tainted`), so the counter must name the bucket and clause that fired.
    /// One record-time note whose alias spans could not be collected latches
    /// `persistent.alias_unbounded`: every aliased CBV stays tainted after all flights
    /// complete, while the same CBV in Direct memory resolves.
    #[test]
    fn taint_source_names_the_bucket_and_clause_that_rejects_a_cbv() {
        use super::TaintSource as S;
        const CBV: u64 = 0x4000_0000;
        const CBV_GPU: u64 = 0x10_0000_0000;
        const CBV_ALIAS: &[(u64, u64)] = &[(0x7_0000_0000, 4)];
        let source = |t: &GpuWriteTracker, aliases: Option<&[(u64, u64)]>, handle: u64| {
            let is_alias = aliases.is_none_or(|spans| !spans.is_empty());
            let got = t.taint_source(CBV, 4, handle, CBV_GPU, aliases, is_alias);
            assert_eq!(
                got.is_some(),
                t.overlaps_full(CBV, 4, handle, CBV_GPU, aliases, is_alias)
            );
            got
        };

        let clean = GpuWriteTracker::default();
        assert_eq!(source(&clean, Some(CBV_ALIAS), 7), None);

        let mut t = GpuWriteTracker::default();
        t.record_range_with_aliases(0x9000_0000, Some(0x1000), None);
        t.seal_submission(1);
        t.complete_flight(1);
        assert_eq!(
            source(&t, Some(CBV_ALIAS), 7),
            Some(S::PersistentAliasUnbounded)
        );
        assert_eq!(
            source(&t, Some(&[]), 7),
            None,
            "a Direct CBV is not aliased"
        );

        let mut t = GpuWriteTracker::default();
        t.record_range_with_aliases(CBV, Some(16), Some(&[]));
        assert_eq!(source(&t, Some(&[]), 7), Some(S::PersistentRange));
        let mut t = GpuWriteTracker::default();
        t.record_gpu_va_range(CBV_GPU, 16);
        assert_eq!(source(&t, Some(&[]), 7), Some(S::PersistentRange));
        let mut t = GpuWriteTracker::default();
        t.record_unbounded();
        assert_eq!(source(&t, Some(&[]), 7), Some(S::PersistentUnbounded));
        let mut t = GpuWriteTracker::default();
        t.record_range_with_aliases(0x9000_0000, Some(16), Some(&[(0x7_0000_0000, 16)]));
        assert_eq!(
            source(&t, Some(CBV_ALIAS), 7),
            Some(S::PersistentAliasRange)
        );

        let mut t = GpuWriteTracker::default();
        t.record_submission_range_with_aliases(CBV, Some(16), Some(&[]));
        assert_eq!(source(&t, Some(&[]), 7), Some(S::FlightRange));
        t.seal_submission(3);
        assert_eq!(source(&t, Some(&[]), 7), Some(S::FlightRange));
        t.complete_flight(3);
        assert_eq!(source(&t, Some(&[]), 7), None);

        let mut t = GpuWriteTracker::default();
        t.record_submission_handle(7);
        t.park_submission_in_open_cb();
        assert_eq!(source(&t, Some(&[]), 7), Some(S::FlightHandle));
        let mut t = GpuWriteTracker::default();
        t.record_submission_unbounded();
        assert_eq!(source(&t, Some(&[]), 7), Some(S::FlightUnbounded));
        let mut t = GpuWriteTracker::default();
        t.record_submission_range_with_aliases(0x9000_0000, Some(16), None);
        assert_eq!(
            source(&t, Some(CBV_ALIAS), 7),
            Some(S::FlightAliasUnbounded)
        );
        let mut t = GpuWriteTracker::default();
        t.record_submission_range_with_aliases(0x9000_0000, Some(16), Some(&[(0x7_0000_0000, 16)]));
        assert_eq!(source(&t, Some(CBV_ALIAS), 7), Some(S::FlightAliasRange));

        // Persistent wins over a flight that also overlaps.
        t.record_unbounded();
        assert_eq!(source(&t, Some(CBV_ALIAS), 7), Some(S::PersistentUnbounded));
    }
}
