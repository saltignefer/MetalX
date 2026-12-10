//! `VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS=0|shadow|1` (default OFF, runtime-only):
//! resolve each graphics draw's exact view-heap image read and write slots at
//! submit time — including static Table/ResourceHeap slots, root-constant indexed
//! slots, and CPU-immutable CBV-indexed slots (`ResourceDescriptorHeap[cb[k] << 5]`,
//! which accounts for 95.9% of unknown VS/MS/PS shaders) — so Apple TBDR
//! same-attachment merging (`VICTORY_METAL_SAME_ATTACH_MERGE=2|3` and default
//! `VICTORY_METAL_TBDR_MERGE_INDIRECT=3`) and render-pass depth batching
//! (`Split::RenderDepthConflict`) merge safe passes without false
//! `tbdr_dwr_unknown_heap_has_z` rejections while blocking 100% of real hazards.
//!
//! Soundness invariants:
//! 1. Every `Mimg` instruction across every active stage (VS/MS/PS/GS/HS/DS) of a
//!    draw must be accounted for (excluding `image_bvh*` buffer node tests). Any
//!    unnamed MIMG, untraced site, per-lane dynamic fetch, built descriptor, phi,
//!    or unrecognized index expression fails closed (`KeptUnknown`).
//! 2. Every CBV-indexed slot verifies full live descriptor + Metal wrapper
//!    provenance (`CbvProvenance`), bounds (`min(size, entry_len)` and
//!    `buffer_len`), zero overlapping prior/in-submission GPU writes
//!    (`GpuWriteTracker`), and zero overlapping pending CPU writes.
//! 3. Every resolved read and write slot is checked against EVERY active depth
//!    attachment AND EVERY active color attachment across texture handle,
//!    guest `resource_key`, placed `alias_address`, guest byte range `[lo, hi)`,
//!    and subresource `(mip, slice, plane)` overlap.
//! 4. Cross-check: any independently known explicit image slot (`depth_images.reads`,
//!    `depth_images.writes`) or exact `heap_slots` naming an attachment can NEVER
//!    be overridden; any disagreement between resolved slots and independently
//!    known slots fails closed and increments `tbdr_exact_hazard_mismatches`.
//! 5. `shadow` mode keeps the exact `Off` merge plan untouched while running
//!    exact merge eligibility alongside GPU CBV readback verification
//!    (`ShadowReadback`) and order-aware full-scan run verification, logging
//!    `tbdr_exact_merges`, `tbdr_exact_mb_saved`, `tbdr_exact_blocked_real_hazard`,
//!    and `tbdr_exact_hazard_mismatches` (MUST be 0).

#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::gfx10::{Encoding, Fields, NULL, Operand, decode};
use victory_shader::native::{ResourceType, RootParam, RootType, UsedResource};
use victory_shader::resource::{Resources, Role, Source};
use victory_shader::{HwStage, NativeProgram, ir, pieces, resource, structure};

use super::metal_depth_sync::DepthImageSlots;
use super::metal_depth_uav_scope::{CbvProvenance, TAINT_SOURCE_KEYS, TaintSource, heap_slot};

/// Runtime mode for `VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Mode {
    #[default]
    Off,
    /// Resolve + verify via GPU CBV readbacks and shadow merge plan; live plan unchanged.
    Shadow,
    /// Apply exact draw slots to merge planning and `join_draw_depth`.
    On,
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
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(
                mode = mode.label(),
                "Metal TBDR exact draw-slot resolution active (VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS)"
            );
        }
        mode
    })
}

/// Exact 32-bit scalar expression applied to a single source dword (a root
/// constant or a static-CBV `s_buffer_load_dword*` lane), evaluated in order
/// from source to final dynamic byte offset.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub(crate) enum ScalarOp {
    Shl(u8),
    Shr(u8),
    And(u32),
    Or(u32),
    Add(u32),
    Sub(u32),
    Mul(u32),
    Bfe { offset: u8, width: u8 },
}

impl ScalarOp {
    #[inline]
    pub(crate) fn apply(self, value: u32) -> u32 {
        match self {
            Self::Shl(k) => value.wrapping_shl(u32::from(k)),
            Self::Shr(k) => value.wrapping_shr(u32::from(k)),
            Self::And(mask) => value & mask,
            Self::Or(mask) => value | mask,
            Self::Add(imm) => value.wrapping_add(imm),
            Self::Sub(imm) => value.wrapping_sub(imm),
            Self::Mul(imm) => value.wrapping_mul(imm),
            Self::Bfe { offset, width } => {
                let shifted = value.wrapping_shr(u32::from(offset));
                if width == 0 {
                    0
                } else if width >= 32 {
                    shifted
                } else {
                    shifted & ((1u32 << width) - 1)
                }
            }
        }
    }
}

/// Bounded chain of up to 6 unary/constant-operand 32-bit scalar ops.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub(crate) struct ScalarExpr {
    pub(crate) len: u8,
    pub(crate) ops: [ScalarOp; 6],
}

impl Default for ScalarExpr {
    fn default() -> Self {
        Self { len: 0, ops: [ScalarOp::Shl(0); 6] }
    }
}

impl ScalarExpr {
    pub(crate) fn eval(self, mut word: u32) -> u32 {
        for op in &self.ops[..usize::from(self.len)] {
            word = op.apply(word);
        }
        word
    }

    fn push_front(&mut self, op: ScalarOp) -> bool {
        let len = usize::from(self.len);
        if len >= self.ops.len() {
            return false;
        }
        for i in (0..len).rev() {
            self.ops[i + 1] = self.ops[i];
        }
        self.ops[0] = op;
        self.len += 1;
        true
    }
}

/// `DescriptorEntry.metadata` bit identifying a typed buffer view (must fail closed).
pub(crate) const TYPED_BUFFER_FLAG: u64 = 1 << 63;

/// How `victory-shader` lowers an `s_buffer_load_dword*` instruction for a traced
/// scalar buffer source (`scalar_buffer.rs` + `lower.rs::used_kind` / `slot_word`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum ScalarLoadLowering {
    /// Lowered to `cbufferLoadLegacy` (16-byte row alignment + 64 KiB cap):
    /// `RootType::Table` where `used_kind` is `Cbv` / `None` / non-`Srv`, or
    /// `Source::Fetched` on `RootType::ResourceHeap`.
    #[default]
    Cbuffer,
    /// `RootType::Table` with `used_kind == ResourceType::Srv`: lowered to `rawBufferLoad`.
    TableSrv,
    /// `Source::Loaded` from `RootType::ResourceHeap`: shader branches on the host
    /// slot-stride word (`(stride & VIEW_STRIDE_BITS) != 0` -> `rawBufferLoad`,
    /// `== 0` -> `cbufferLoadLegacy`).
    ResourceHeap,
}

/// Descriptor + Metal wrapper provenance for one scalar-loaded buffer heap slot
/// (`View::Constant` CBV or plain untyped read-only `View::Shader` / `View::Placed(false)` buffer SRV).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScalarBufferProvenance {
    pub(crate) va: u64,
    pub(crate) size: u64,
    pub(crate) entry_len: u64,
    pub(crate) entry_gpu_va: u64,
    pub(crate) buffer_handle: u64,
    pub(crate) buffer_gpu_va: u64,
    pub(crate) buffer_offset: u64,
    pub(crate) buffer_len: u64,
    pub(crate) span_live: bool,
    /// `true` for `View::Constant` (always enforces D3D12 64 KiB cap + 16-byte DXIL row alignment);
    /// `false` for plain untyped read-only buffer SRVs (`View::Shader` / `View::Placed(false)`).
    pub(crate) is_constant: bool,
    /// `true` iff the host slot-stride word for this view has `(stride & VIEW_STRIDE_BITS) != 0`,
    /// causing `RootType::ResourceHeap` `scalar_buffer_heap` to take the `rawBufferLoad` branch
    /// rather than the `cbuffer_dword` (`cbufferLoadLegacy`) branch.
    pub(crate) has_nonzero_stride: bool,
}

impl From<CbvProvenance> for ScalarBufferProvenance {
    fn from(p: CbvProvenance) -> Self {
        Self {
            va: p.va,
            size: u64::from(p.size),
            entry_len: p.entry_len,
            entry_gpu_va: p.entry_gpu_va,
            buffer_handle: p.buffer_handle,
            buffer_gpu_va: p.buffer_gpu_va,
            buffer_offset: p.buffer_offset,
            buffer_len: p.buffer_len,
            span_live: p.span_live,
            is_constant: true,
            has_nonzero_stride: false,
        }
    }
}

/// Extracts `(va, bytes, is_constant, has_nonzero_stride)` for a descriptor view eligible
/// for uniform `s_buffer_load_dword*` probing: `View::Constant` or a plain untyped read-only
/// buffer SRV (`View::Shader` / `View::Placed(false, ..)`).
/// Rejects ALL UAVs (`View::Unordered`, `View::Placed(true, ..)`), typed buffers,
/// textures, samplers, null/empty views, and unreadable descriptors.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn extract_scalar_buffer_range(
    view: &crate::descriptor::View,
    named: Option<(u64, u64)>,
    clamp: bool,
) -> Option<(u64, u64, bool, bool)> {
    use crate::descriptor::View;
    const DIMENSION_BUFFER: u32 = 1;
    const FLAG_RAW: u32 = 1;
    match view {
        View::Constant(va, size) => (*va != 0 && *size > 0).then_some((*va, u64::from(*size), true, false)),
        View::Shader(_, desc) => {
            match super::metal_views::buffer_request(view, named, clamp).0 {
                Ok(super::metal_views::Request::Range { va, bytes }) if va != 0 && bytes > 0 => {
                    // Matches `descriptor/host.rs::view_elements` + `view_stride`:
                    // `View::Shader(_, None)` has stride 0 -> `cbuffer_dword` under `ResourceHeap`.
                    let stride = match desc {
                        Some(d) if d[1] == DIMENSION_BUFFER => {
                            if d[7] > 0 {
                                d[7]
                            } else if d[8] & FLAG_RAW != 0 {
                                1
                            } else {
                                0
                            }
                        }
                        _ => 0,
                    };
                    let has_nonzero_stride = (stride & victory_shader::emit::VIEW_STRIDE_BITS) != 0;
                    Some((va, bytes, false, has_nonzero_stride))
                }
                _ => None,
            }
        }
        View::Placed(false, res_desc, desc) => {
            match super::metal_views::buffer_request(view, named, clamp).0 {
                Ok(super::metal_views::Request::Range { va, bytes }) if va != 0 && bytes > 0 => {
                    // Matches `descriptor/host.rs::view_elements` + `view_stride`:
                    // `res_desc[0] != DIMENSION_BUFFER` has stride 0 even if `desc[1] == DIMENSION_BUFFER`.
                    let stride = if res_desc[0] == DIMENSION_BUFFER && desc[1] == DIMENSION_BUFFER {
                        if desc[7] > 0 {
                            desc[7]
                        } else if desc[8] & FLAG_RAW != 0 {
                            1
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let has_nonzero_stride = (stride & victory_shader::emit::VIEW_STRIDE_BITS) != 0;
                    Some((va, bytes, false, has_nonzero_stride))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Returns `true` iff a Metal `DescriptorEntry`'s raw fields represent a non-null,
/// plain (non-typed, non-texture) buffer entry.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn is_plain_buffer_entry(gpu_va: u64, texture_view_id: u64, metadata: u64) -> bool {
    gpu_va != 0 && texture_view_id == 0 && (metadata & TYPED_BUFFER_FLAG) == 0
}

/// Statically traced `soffset` for an `s_buffer_load_dword*` instruction
/// (bounded by `cbv_hops_left = 3`, i.e., at most 2 nested CBV/SRV soffset hops).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum CbvSoffset {
    /// Compile-time constant byte offset (including `NULL` = 0).
    Const(u32),
    /// Byte offset computed from a root constant dword via `expr`.
    RootConstant {
        const_slot: u8,
        const_dword: u32,
        expr: ScalarExpr,
    },
    /// Byte offset computed from an immutable CBV / read-only buffer SRV load via `expr`.
    Cbv {
        cbv_root: RootType,
        cbv_slot: u8,
        cbv_byte_offset: u32,
        cbv_lowering: ScalarLoadLowering,
        cb_offset: i32,
        cb_lane: u8,
        cb_load_dwords: u8,
        inner_soffset: Box<CbvSoffset>,
        expr: ScalarExpr,
    },
}

/// One image descriptor reference extracted from a graphics shader.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ImageSlotRef {
    /// Static offset in a root table or the resource heap (`dst_root == ResourceHeap`).
    Static {
        dst_root: RootType,
        dst_slot: u8,
        dst_byte_offset: u32,
        is_write: bool,
    },
    /// Offset computed from a root constant dword via `expr`.
    RootConstant {
        dst_root: RootType,
        dst_slot: u8,
        dst_byte_offset: u32,
        const_slot: u8,
        const_dword: u32,
        expr: ScalarExpr,
        is_write: bool,
    },
    /// Offset computed from a dword loaded out of a static-slot CBV or read-only
    /// buffer SRV (with traced `soffset`) via `expr`.
    CbvIndexed {
        dst_root: RootType,
        dst_slot: u8,
        dst_byte_offset: u32,
        cbv_root: RootType,
        cbv_slot: u8,
        cbv_byte_offset: u32,
        cbv_lowering: ScalarLoadLowering,
        cb_offset: i32,
        cb_lane: u8,
        cb_load_dwords: u8,
        cb_soffset: CbvSoffset,
        expr: ScalarExpr,
        is_write: bool,
    },
}

impl ImageSlotRef {
    #[inline]
    pub(crate) fn is_write(&self) -> bool {
        match self {
            Self::Static { is_write, .. }
            | Self::RootConstant { is_write, .. }
            | Self::CbvIndexed { is_write, .. } => *is_write,
        }
    }
}

/// Why a shader or draw fell back to conservative unknown slots.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub(crate) enum UnresolvedWhy {
    Decode = 0,
    Ir = 1,
    UnnamedMimg = 2,
    UntracedSite = 3,
    PerLaneDynamic = 4,
    NonCbvDynamic = 5,
    MissingUserData = 6,
    CbvNoProbe = 7,
    CbvOob = 8,
    CbvGpuTainted = 9,
    CbvPendingCpu = 10,
    HeapAbsent = 11,
    ViewsUntracked = 12,
    CrossCheckMismatch = 13,
    DuplicateDraw = 14,
}

pub(crate) const WHY_COUNT: usize = 15;

pub(crate) const WHY_KEYS: [&str; WHY_COUNT] = [
    "decode",
    "ir",
    "unnamed_mimg",
    "untraced_site",
    "per_lane_dynamic",
    "non_cbv_dynamic",
    "missing_user_data",
    "cbv_no_probe",
    "cbv_oob",
    "cbv_gpu_tainted",
    "cbv_pending_cpu",
    "heap_absent",
    "views_untracked",
    "crosscheck_mismatch",
    "duplicate_draw",
];

/// Complete statically extracted image references for one graphics shader stage.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ExactImageRefs {
    pub(crate) refs: Vec<ImageSlotRef>,
    pub(crate) has_cbv_refs: bool,
    pub(crate) has_writes: bool,
}

impl ExactImageRefs {
    pub(crate) fn empty() -> Self {
        Self::default()
    }
}

fn stores_image(name: &str) -> bool {
    name.starts_with("image_store") || name.starts_with("image_atomic")
}

fn ray_node_test(name: &str) -> bool {
    name.starts_with("image_bvh")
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
        Operand::Const(c) if (193..=208).contains(&c) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(k) => Some(k),
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        _ => None,
    }
}

fn eval_const_operand(ir: &ir::Program, inst: &ir::Inst, op: &Operand, depth: u8) -> Option<u32> {
    if let Some(c) = const_u32(op) {
        return Some(c);
    }
    if depth >= 4 {
        return None;
    }
    let Operand::Scalar { code, .. } = *op else {
        return None;
    };
    if code >= 106 {
        return None;
    }
    let val = inst.read(ir::Reg::S(code))?;
    eval_const_value(ir, val, depth + 1)
}

fn eval_const_value(ir: &ir::Program, value: ir::Value, depth: u8) -> Option<u32> {
    if depth > 4 {
        return None;
    }
    let (bi, ii) = find_def(ir, value)?;
    let def = &ir.blocks[bi].insts[ii];
    if def.writes.first().map(|w| w.1) != Some(value) {
        return None;
    }
    let Fields::Sop { dst, src, imm } = &def.fields else {
        return None;
    };
    match (def.name(), src.as_slice(), *imm) {
        ("s_mov_b32", [a], _) => eval_const_operand(ir, def, a, depth + 1),
        ("s_movk_i32", _, Some(k)) => Some(i32::from(k as i16) as u32),
        ("s_addk_i32", _, Some(k)) => {
            let d = dst.as_ref()?;
            let prev = eval_const_operand(ir, def, d, depth + 1)?;
            Some(prev.wrapping_add(i32::from(k as i16) as u32))
        }
        ("s_mulk_i32", _, Some(k)) => {
            let d = dst.as_ref()?;
            let prev = eval_const_operand(ir, def, d, depth + 1)?;
            Some(prev.wrapping_mul(i32::from(k as i16) as u32))
        }
        ("s_or_b32", [a, b], _) => {
            Some(eval_const_operand(ir, def, a, depth + 1)? | eval_const_operand(ir, def, b, depth + 1)?)
        }
        ("s_and_b32", [a, b], _) => {
            Some(eval_const_operand(ir, def, a, depth + 1)? & eval_const_operand(ir, def, b, depth + 1)?)
        }
        ("s_add_u32" | "s_add_i32", [a, b], _) => {
            Some(eval_const_operand(ir, def, a, depth + 1)?.wrapping_add(eval_const_operand(ir, def, b, depth + 1)?))
        }
        ("s_sub_u32" | "s_sub_i32", [a, b], _) => {
            Some(eval_const_operand(ir, def, a, depth + 1)?.wrapping_sub(eval_const_operand(ir, def, b, depth + 1)?))
        }
        ("s_mul_i32", [a, b], _) => {
            Some(eval_const_operand(ir, def, a, depth + 1)?.wrapping_mul(eval_const_operand(ir, def, b, depth + 1)?))
        }
        ("s_lshl_b32", [a, b], _) => {
            let shift = eval_const_operand(ir, def, b, depth + 1)?;
            (shift < 32).then(|| eval_const_operand(ir, def, a, depth + 1).map(|v| v.wrapping_shl(shift))).flatten()
        }
        ("s_lshr_b32", [a, b], _) => {
            let shift = eval_const_operand(ir, def, b, depth + 1)?;
            (shift < 32).then(|| eval_const_operand(ir, def, a, depth + 1).map(|v| v.wrapping_shr(shift))).flatten()
        }
        _ => None,
    }
}

fn smem_load_dwords(name: &str) -> Option<u8> {
    match name {
        "s_buffer_load_dword" => Some(1),
        "s_buffer_load_dwordx2" => Some(2),
        "s_buffer_load_dwordx4" => Some(4),
        "s_buffer_load_dwordx8" => Some(8),
        "s_buffer_load_dwordx16" => Some(16),
        _ => None,
    }
}

enum DynamicOrigin {
    Const(u32),
    RootConstant { slot: u8, dword: u32, expr: ScalarExpr },
    Cbv {
        cbv_root: RootType,
        cbv_slot: u8,
        cbv_byte_offset: u32,
        cbv_lowering: ScalarLoadLowering,
        cb_offset: i32,
        cb_lane: u8,
        cb_load_dwords: u8,
        cb_soffset: CbvSoffset,
        expr: ScalarExpr,
    },
}

fn trace_soffset(
    ir: &ir::Program,
    layout: &[RootParam],
    used: &[UsedResource],
    resources: &Resources,
    inst: &ir::Inst,
    soffset: &Operand,
    cbv_hops_left: u8,
) -> Result<CbvSoffset, UnresolvedWhy> {
    if let Some(c) = eval_const_operand(ir, inst, soffset, 0) {
        return Ok(CbvSoffset::Const(c));
    }
    let Operand::Scalar { code, .. } = *soffset else {
        return Err(UnresolvedWhy::NonCbvDynamic);
    };
    if code >= 106 {
        return Err(UnresolvedWhy::NonCbvDynamic);
    }
    let sv = inst.read(ir::Reg::S(code)).ok_or(UnresolvedWhy::NonCbvDynamic)?;
    match trace_dynamic_origin(ir, layout, used, resources, sv, cbv_hops_left)? {
        DynamicOrigin::Const(c) => Ok(CbvSoffset::Const(c)),
        DynamicOrigin::RootConstant { slot, dword, expr } => Ok(CbvSoffset::RootConstant {
            const_slot: slot,
            const_dword: dword,
            expr,
        }),
        DynamicOrigin::Cbv {
            cbv_root,
            cbv_slot,
            cbv_byte_offset,
            cbv_lowering,
            cb_offset,
            cb_lane,
            cb_load_dwords,
            cb_soffset,
            expr,
        } => Ok(CbvSoffset::Cbv {
            cbv_root,
            cbv_slot,
            cbv_byte_offset,
            cbv_lowering,
            cb_offset,
            cb_lane,
            cb_load_dwords,
            inner_soffset: Box::new(cb_soffset),
            expr,
        }),
    }
}

fn trace_dynamic_origin(
    ir: &ir::Program,
    layout: &[RootParam],
    used: &[UsedResource],
    resources: &Resources,
    mut value: ir::Value,
    cbv_hops_left: u8,
) -> Result<DynamicOrigin, UnresolvedWhy> {
    let mut expr = ScalarExpr::default();
    for _ in 0..16 {
        if let Some(c) = eval_const_value(ir, value, 0) {
            return Ok(DynamicOrigin::Const(expr.eval(c)));
        }
        if let Some(&(_, param, dword)) = resources.params.iter().find(|(v, _, _)| *v == value) {
            let root = layout.get(param).ok_or(UnresolvedWhy::NonCbvDynamic)?;
            if root.root != RootType::Constants {
                return Err(UnresolvedWhy::NonCbvDynamic);
            }
            return Ok(DynamicOrigin::RootConstant { slot: root.slot, dword, expr });
        }
        let Some((bi, ii)) = find_def(ir, value) else {
            // Fails closed on block phis (including loop-varying SGPRs) and undefs.
            return Err(UnresolvedWhy::NonCbvDynamic);
        };
        let inst = &ir.blocks[bi].insts[ii];
        match &inst.fields {
            Fields::Smem { offset, soffset, .. } => {
                if cbv_hops_left == 0 {
                    return Err(UnresolvedWhy::NonCbvDynamic);
                }
                let load_dwords = smem_load_dwords(inst.name()).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                let lane_idx = inst
                    .writes
                    .iter()
                    .position(|(_, w)| *w == value)
                    .and_then(|p| u8::try_from(p).ok())
                    .filter(|&p| p < load_dwords)
                    .ok_or(UnresolvedWhy::NonCbvDynamic)?;
                let cbv_desc = resources
                    .descriptors
                    .iter()
                    .find(|d| d.site == (bi, ii))
                    .ok_or(UnresolvedWhy::NonCbvDynamic)?;
                let (Source::Loaded { load: cload, first: cfirst } | Source::Fetched { load: cload, first: cfirst }) = &cbv_desc.source else {
                    return Err(UnresolvedWhy::NonCbvDynamic);
                };
                let cbv_addr = resources
                    .scalar
                    .iter()
                    .find(|(site, _)| site == cload)
                    .ok_or(UnresolvedWhy::NonCbvDynamic)?
                    .1;
                if cbv_addr.dynamic.is_some() {
                    return Err(UnresolvedWhy::NonCbvDynamic);
                }
                let cbv_root = layout.get(cbv_addr.param).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                if !matches!(cbv_root.root, RootType::Table | RootType::ResourceHeap) {
                    return Err(UnresolvedWhy::NonCbvDynamic);
                }
                let is_loaded = matches!(cbv_desc.source, Source::Loaded { .. });
                let cbv_lowering = match cbv_root.root {
                    RootType::ResourceHeap => {
                        if is_loaded {
                            ScalarLoadLowering::ResourceHeap
                        } else {
                            ScalarLoadLowering::Cbuffer
                        }
                    }
                    RootType::Table => {
                        let dword = (cbv_addr.offset / 4).wrapping_add(u32::from(*cfirst));
                        let is_srv = used
                            .iter()
                            .filter(|u| {
                                u.root == RootType::Table
                                    && u.user_data == cbv_root.user_data
                                    && u.table_offset_dwords <= dword
                            })
                            .max_by_key(|u| u.table_offset_dwords)
                            .is_some_and(|u| u.kind == ResourceType::Srv);
                        if is_srv {
                            ScalarLoadLowering::TableSrv
                        } else {
                            ScalarLoadLowering::Cbuffer
                        }
                    }
                    _ => ScalarLoadLowering::Cbuffer,
                };
                let cb_soffset = trace_soffset(ir, layout, used, resources, inst, soffset, cbv_hops_left - 1)?;
                let cbv_byte_offset = cbv_addr.offset.wrapping_add(u32::from(*cfirst) * 4);
                return Ok(DynamicOrigin::Cbv {
                    cbv_root: cbv_root.root,
                    cbv_slot: cbv_root.slot,
                    cbv_byte_offset,
                    cbv_lowering,
                    cb_offset: *offset,
                    cb_lane: lane_idx,
                    cb_load_dwords: load_dwords,
                    cb_soffset,
                    expr,
                });
            }
            Fields::Sop { dst, src, imm } => {
                if inst.writes.first().map(|w| w.1) != Some(value) {
                    return Err(UnresolvedWhy::NonCbvDynamic);
                }
                let scalar = |op: &Operand| match *op {
                    Operand::Scalar { code, .. } if code < 106 => inst.read(ir::Reg::S(code)),
                    _ => None,
                };
                let c_op = |op: &Operand| eval_const_operand(ir, inst, op, 0);
                // Strictly allowlist pure deterministic scalar ops; fail closed on
                // s_cselect_b32, s_cmov_b32, s_cmovk_i32, v_readfirstlane_b32, etc.
                match (inst.name(), src.as_slice(), *imm) {
                    ("s_mov_b32", [from], _) => {
                        if let Some(c) = c_op(from) {
                            return Ok(DynamicOrigin::Const(expr.eval(c)));
                        }
                        value = scalar(from).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                    }
                    ("s_movk_i32", _, Some(k)) => {
                        return Ok(DynamicOrigin::Const(expr.eval(i32::from(k as i16) as u32)));
                    }
                    ("s_addk_i32", _, Some(k)) => {
                        let d = dst.as_ref().ok_or(UnresolvedWhy::NonCbvDynamic)?;
                        if !expr.push_front(ScalarOp::Add(i32::from(k as i16) as u32)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = scalar(d).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                    }
                    ("s_mulk_i32", _, Some(k)) => {
                        let d = dst.as_ref().ok_or(UnresolvedWhy::NonCbvDynamic)?;
                        if !expr.push_front(ScalarOp::Mul(i32::from(k as i16) as u32)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = scalar(d).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                    }
                    ("s_lshl_b32", [from, by], _) => {
                        let k = c_op(by).filter(|&k| k < 32).ok_or(UnresolvedWhy::NonCbvDynamic)? as u8;
                        if !expr.push_front(ScalarOp::Shl(k)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = scalar(from).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                    }
                    ("s_lshr_b32", [from, by], _) => {
                        let k = c_op(by).filter(|&k| k < 32).ok_or(UnresolvedWhy::NonCbvDynamic)? as u8;
                        if !expr.push_front(ScalarOp::Shr(k)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = scalar(from).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                    }
                    ("s_and_b32", [a, b], _) => {
                        let (next, mask) = match (c_op(b), scalar(a), c_op(a), scalar(b)) {
                            (Some(m), Some(v), _, _) | (_, _, Some(m), Some(v)) => (v, m),
                            _ => return Err(UnresolvedWhy::NonCbvDynamic),
                        };
                        if !expr.push_front(ScalarOp::And(mask)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = next;
                    }
                    ("s_or_b32", [a, b], _) => {
                        let (next, mask) = match (c_op(b), scalar(a), c_op(a), scalar(b)) {
                            (Some(m), Some(v), _, _) | (_, _, Some(m), Some(v)) => (v, m),
                            _ => return Err(UnresolvedWhy::NonCbvDynamic),
                        };
                        if !expr.push_front(ScalarOp::Or(mask)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = next;
                    }
                    ("s_add_u32" | "s_add_i32", [a, b], _) => {
                        let (next, imm) = match (c_op(b), scalar(a), c_op(a), scalar(b)) {
                            (Some(m), Some(v), _, _) | (_, _, Some(m), Some(v)) => (v, m),
                            _ => return Err(UnresolvedWhy::NonCbvDynamic),
                        };
                        if !expr.push_front(ScalarOp::Add(imm)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = next;
                    }
                    ("s_sub_u32" | "s_sub_i32", [a, b], _) => {
                        let imm = c_op(b).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                        let next = scalar(a).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                        if !expr.push_front(ScalarOp::Sub(imm)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = next;
                    }
                    ("s_mul_i32", [a, b], _) => {
                        let (next, imm) = match (c_op(b), scalar(a), c_op(a), scalar(b)) {
                            (Some(m), Some(v), _, _) | (_, _, Some(m), Some(v)) => (v, m),
                            _ => return Err(UnresolvedWhy::NonCbvDynamic),
                        };
                        if !expr.push_front(ScalarOp::Mul(imm)) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = next;
                    }
                    ("s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32", [a, b], _) => {
                        let shift: u8 = match inst.name() {
                            "s_lshl1_add_u32" => 1,
                            "s_lshl2_add_u32" => 2,
                            "s_lshl3_add_u32" => 3,
                            _ => 4,
                        };
                        if let (Some(c), Some(v)) = (c_op(b), scalar(a)) {
                            if !expr.push_front(ScalarOp::Add(c)) || !expr.push_front(ScalarOp::Shl(shift)) {
                                return Err(UnresolvedWhy::NonCbvDynamic);
                            }
                            value = v;
                        } else if let (Some(c), Some(v)) = (c_op(a), scalar(b)) {
                            if !expr.push_front(ScalarOp::Add(c.wrapping_shl(u32::from(shift)))) {
                                return Err(UnresolvedWhy::NonCbvDynamic);
                            }
                            value = v;
                        } else {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                    }
                    ("s_bfe_u32", [from, spec], _) => {
                        let bits = c_op(spec).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                        let offset = (bits & 0x1f) as u8;
                        let width = ((bits >> 16) & 0x7f) as u8;
                        if !expr.push_front(ScalarOp::Bfe { offset, width }) {
                            return Err(UnresolvedWhy::NonCbvDynamic);
                        }
                        value = scalar(from).ok_or(UnresolvedWhy::NonCbvDynamic)?;
                    }
                    _ => return Err(UnresolvedWhy::NonCbvDynamic),
                }
            }
            _ => return Err(UnresolvedWhy::NonCbvDynamic),
        }
    }
    Err(UnresolvedWhy::NonCbvDynamic)
}

/// Extracts complete image read + write descriptor references for a graphics
/// `NativeProgram` (VS/MS/PS/GS/HS/DS). Fails closed with `Err(why)` unless
/// EVERY `Mimg` instruction is accounted for.
pub(crate) fn extract_exact_image_refs(program: &NativeProgram) -> Result<ExactImageRefs, UnresolvedWhy> {
    if program.stage == HwStage::Cs {
        return Err(UnresolvedWhy::NonCbvDynamic);
    }
    let code = program.patched_code();
    let decoded = decode(&code).map_err(|_| UnresolvedWhy::Decode)?;
    let mut sites: BTreeSet<usize> = BTreeSet::new();
    for inst in &decoded {
        if inst.encoding != Encoding::Mimg {
            continue;
        }
        let name = inst.name().ok_or(UnresolvedWhy::UnnamedMimg)?;
        if !ray_node_test(name) {
            sites.insert(inst.offset);
        }
    }
    if sites.is_empty() {
        return Ok(ExactImageRefs::empty());
    }
    let mut native = program.clone();
    let ir = ir::build(&code, native.wave64, native.vgprs).map_err(|_| UnresolvedWhy::Ir)?;
    let lanes = structure::structure(&ir).map_err(|_| UnresolvedWhy::Ir)?;
    let resources = match resource::track(&ir, &native.layout, native.stage, Some(&lanes)) {
        Ok(r) => r,
        Err(_) if pieces::place_heap(&mut native, &ir) => {
            resource::track(&ir, &native.layout, native.stage, Some(&lanes)).map_err(|_| UnresolvedWhy::Ir)?
        }
        Err(_) => return Err(UnresolvedWhy::Ir),
    };
    extract_exact_image_refs_tracked(&native.layout, &native.used, &ir, &resources, sites)
}

pub(crate) fn extract_exact_image_refs_tracked(
    layout: &[RootParam],
    used: &[UsedResource],
    ir: &ir::Program,
    resources: &Resources,
    mut unresolved_sites: BTreeSet<usize>,
) -> Result<ExactImageRefs, UnresolvedWhy> {
    let mut out = ExactImageRefs::default();
    for descriptor in resources.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let (block, inst_idx) = descriptor.site;
        let Some(instruction) = ir.blocks.get(block).and_then(|b| b.insts.get(inst_idx)) else {
            continue;
        };
        if !matches!(instruction.fields, Fields::Image { .. }) || ray_node_test(instruction.name()) {
            continue;
        }
        let is_write = instruction.machine.name().is_none_or(stores_image);
        let leaves = descriptor.source.leaves();
        if leaves.is_empty() {
            return Err(UnresolvedWhy::UntracedSite);
        }
        for leaf in leaves {
            let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
                return Err(UnresolvedWhy::UntracedSite);
            };
            let address = resources
                .scalar
                .iter()
                .find(|(site, _)| site == load)
                .ok_or(UnresolvedWhy::UntracedSite)?
                .1;
            let dst_root = layout.get(address.param).ok_or(UnresolvedWhy::UntracedSite)?;
            if !matches!(dst_root.root, RootType::Table | RootType::ResourceHeap) {
                return Err(UnresolvedWhy::UntracedSite);
            }
            let dst_byte_offset = address.offset.wrapping_add(u32::from(*first) * 4);
            let slot_ref = match address.dynamic {
                None => ImageSlotRef::Static {
                    dst_root: dst_root.root,
                    dst_slot: dst_root.slot,
                    dst_byte_offset,
                    is_write,
                },
                Some(_) if matches!(leaf, Source::Fetched { .. }) => {
                    return Err(UnresolvedWhy::PerLaneDynamic);
                }
                Some(dyn_val) => match trace_dynamic_origin(ir, layout, used, resources, dyn_val, 3)? {
                    DynamicOrigin::Const(c) => ImageSlotRef::Static {
                        dst_root: dst_root.root,
                        dst_slot: dst_root.slot,
                        dst_byte_offset: dst_byte_offset.wrapping_add(c),
                        is_write,
                    },
                    DynamicOrigin::RootConstant { slot, dword, expr } => ImageSlotRef::RootConstant {
                        dst_root: dst_root.root,
                        dst_slot: dst_root.slot,
                        dst_byte_offset,
                        const_slot: slot,
                        const_dword: dword,
                        expr,
                        is_write,
                    },
                    DynamicOrigin::Cbv {
                        cbv_root,
                        cbv_slot,
                        cbv_byte_offset,
                        cbv_lowering,
                        cb_offset,
                        cb_lane,
                        cb_load_dwords,
                        cb_soffset,
                        expr,
                    } => {
                        out.has_cbv_refs = true;
                        ImageSlotRef::CbvIndexed {
                            dst_root: dst_root.root,
                            dst_slot: dst_root.slot,
                            dst_byte_offset,
                            cbv_root,
                            cbv_slot,
                            cbv_byte_offset,
                            cbv_lowering,
                            cb_offset,
                            cb_lane,
                            cb_load_dwords,
                            cb_soffset,
                            expr,
                            is_write,
                        }
                    }
                },
            };
            out.has_writes |= is_write;
            if !out.refs.contains(&slot_ref) {
                out.refs.push(slot_ref);
            }
        }
        unresolved_sites.remove(&instruction.machine.offset);
    }
    if !unresolved_sites.is_empty() {
        return Err(UnresolvedWhy::UntracedSite);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Submit-time slot resolution from packed user-data (`top`) + CPU-immutable CBVs
// ---------------------------------------------------------------------------

const MAX_CBV_BYTES: u32 = 64 << 10;

/// Exact resolved image slots for one draw across all its active stages.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ResolvedDrawImageSlots {
    /// Complete deduplicated list of all view-heap slots read OR written by image ops.
    pub(crate) reads: Vec<u32>,
    /// Complete deduplicated list of all view-heap slots written by image_store/atomic.
    pub(crate) writes: Vec<u32>,
    /// Number of CBV-indexed references that were resolved via live CPU-immutable CBVs.
    pub(crate) cbv_resolved_count: u32,
}

impl ResolvedDrawImageSlots {
    /// Converts to a `DepthImageSlots` suitable for `resolve_depth` / `join_draw_depth`,
    /// preserving `write_kinds` and unioning any independently known static slots.
    pub(crate) fn to_depth_image_slots(&self, base: &DepthImageSlots) -> DepthImageSlots {
        let mut reads = self.reads.clone();
        if let Some(known) = base.reads.as_deref() {
            reads.extend_from_slice(known);
            reads.sort_unstable();
            reads.dedup();
        }
        let mut writes = self.writes.clone();
        if let Some(known) = base.writes.as_deref() {
            writes.extend_from_slice(known);
            writes.sort_unstable();
            writes.dedup();
        }
        DepthImageSlots {
            reads: Some(reads),
            writes: Some(writes),
            write_kinds: base.write_kinds,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_verified_cbv_word<P: Into<ScalarBufferProvenance>>(
    cbv_root: RootType,
    cbv_slot: u8,
    cbv_byte_offset: u32,
    cbv_lowering: ScalarLoadLowering,
    cb_offset: i32,
    cb_lane: u8,
    cb_load_dwords: u8,
    soff_val: u32,
    heap_limit: Option<u32>,
    user: &mut impl FnMut(RootType, u8, u32) -> Option<u32>,
    probe_cbv: &mut impl FnMut(u32) -> Option<P>,
    overlaps_gpu_write: &mut impl FnMut(u64, u64, u64, u64) -> Option<UnresolvedWhy>,
    read_u32: &impl Fn(u64) -> Option<u32>,
    on_cbv_word: &mut impl FnMut(u32, &ScalarBufferProvenance, u32, u32),
) -> Result<u32, UnresolvedWhy> {
    let base_off = (cb_offset as u32).wrapping_add(soff_val);
    let cb_byte = base_off
        .checked_add(u32::from(cb_lane).checked_mul(4).ok_or(UnresolvedWhy::CbvOob)?)
        .ok_or(UnresolvedWhy::CbvOob)?;
    let cb_load_end = base_off
        .checked_add(u32::from(cb_load_dwords).checked_mul(4).ok_or(UnresolvedWhy::CbvOob)?)
        .ok_or(UnresolvedWhy::CbvOob)?;
    if cb_byte % 4 != 0 || cb_load_end < cb_byte.saturating_add(4) {
        return Err(UnresolvedWhy::CbvOob);
    }
    let cbv_base = if cbv_root == RootType::ResourceHeap {
        0
    } else {
        user(cbv_root, cbv_slot, 0).ok_or(UnresolvedWhy::MissingUserData)?
    };
    let cbv_heap_slot = heap_slot(cbv_base.wrapping_add(cbv_byte_offset), heap_limit);
    let prov: ScalarBufferProvenance = probe_cbv(cbv_heap_slot)
        .ok_or(UnresolvedWhy::CbvNoProbe)?
        .into();
    // Enforce 16-byte DXIL row alignment (`row_end`) AND `MAX_CBV_BYTES` unless the
    // shader lowering is PROVEN `rawBufferLoad` (not `cbufferLoadLegacy` / `cbuffer_dword`).
    let proven_raw_load = match cbv_lowering {
        ScalarLoadLowering::TableSrv => !prov.is_constant,
        ScalarLoadLowering::ResourceHeap => !prov.is_constant && prov.has_nonzero_stride,
        ScalarLoadLowering::Cbuffer => false,
    };
    let min_required = if proven_raw_load {
        u64::from(cb_load_end)
    } else {
        let row_end = u64::from(cb_byte & !15) + 16;
        if prov.size > u64::from(MAX_CBV_BYTES) {
            return Err(UnresolvedWhy::CbvOob);
        }
        u64::from(cb_load_end).max(row_end)
    };
    if prov.va == 0
        || prov.size == 0
        || prov.size.min(prov.entry_len) < min_required
        || prov.entry_gpu_va == 0
        || !prov.span_live
        || prov.buffer_gpu_va.checked_add(prov.buffer_offset) != Some(prov.entry_gpu_va)
    {
        return Err(UnresolvedWhy::CbvOob);
    }
    let buf_end = prov
        .buffer_offset
        .checked_add(u64::from(cb_load_end))
        .ok_or(UnresolvedWhy::CbvOob)?;
    if buf_end > prov.buffer_len {
        return Err(UnresolvedWhy::CbvOob);
    }
    let read_va = prov
        .va
        .checked_add(u64::from(cb_byte))
        .ok_or(UnresolvedWhy::CbvOob)?;
    let read_gpu_va = prov
        .entry_gpu_va
        .checked_add(u64::from(cb_byte))
        .ok_or(UnresolvedWhy::CbvOob)?;
    if let Some(why) = overlaps_gpu_write(read_va, 4, prov.buffer_handle, read_gpu_va) {
        return Err(why);
    }
    let word = read_u32(read_va).ok_or(UnresolvedWhy::CbvOob)?;
    on_cbv_word(cbv_heap_slot, &prov, cb_byte, word);
    Ok(word)
}

#[allow(clippy::too_many_arguments)]
fn eval_cbv_soffset<P: Into<ScalarBufferProvenance>>(
    soffset: &CbvSoffset,
    depth_left: u8,
    heap_limit: Option<u32>,
    user: &mut impl FnMut(RootType, u8, u32) -> Option<u32>,
    probe_cbv: &mut impl FnMut(u32) -> Option<P>,
    overlaps_gpu_write: &mut impl FnMut(u64, u64, u64, u64) -> Option<UnresolvedWhy>,
    read_u32: &impl Fn(u64) -> Option<u32>,
    on_cbv_word: &mut impl FnMut(u32, &ScalarBufferProvenance, u32, u32),
) -> Result<u32, UnresolvedWhy> {
    match soffset {
        CbvSoffset::Const(k) => Ok(*k),
        CbvSoffset::RootConstant { const_slot, const_dword, expr } => {
            let c = user(RootType::Constants, *const_slot, *const_dword)
                .ok_or(UnresolvedWhy::MissingUserData)?;
            Ok(expr.eval(c))
        }
        CbvSoffset::Cbv {
            cbv_root,
            cbv_slot,
            cbv_byte_offset,
            cbv_lowering,
            cb_offset,
            cb_lane,
            cb_load_dwords,
            inner_soffset,
            expr,
        } => {
            if depth_left == 0 {
                return Err(UnresolvedWhy::NonCbvDynamic);
            }
            let inner_soff = eval_cbv_soffset(
                inner_soffset,
                depth_left - 1,
                heap_limit,
                user,
                probe_cbv,
                overlaps_gpu_write,
                read_u32,
                on_cbv_word,
            )?;
            let inner_word = read_verified_cbv_word(
                *cbv_root,
                *cbv_slot,
                *cbv_byte_offset,
                *cbv_lowering,
                *cb_offset,
                *cb_lane,
                *cb_load_dwords,
                inner_soff,
                heap_limit,
                user,
                probe_cbv,
                overlaps_gpu_write,
                read_u32,
                on_cbv_word,
            )?;
            Ok(expr.eval(inner_word))
        }
    }
}

/// Evaluates all `ImageSlotRef`s for one shader stage using packed user-data
/// lookup `user(root, slot, dword) -> Option<u32>`, effective `heap_limit`,
/// CBV / read-only buffer SRV provenance probe `probe_cbv`, GPU/CPU write taint
/// checker, and CPU read.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_stage_refs<P: Into<ScalarBufferProvenance>>(
    refs: &ExactImageRefs,
    heap_limit: Option<u32>,
    user: impl FnMut(RootType, u8, u32) -> Option<u32>,
    probe_cbv: impl FnMut(u32) -> Option<P>,
    overlaps_gpu_write: impl Fn(u64, u64, u64) -> Option<UnresolvedWhy>,
    read_u32: impl Fn(u64) -> Option<u32>,
    out_reads: &mut Vec<u32>,
    out_writes: &mut Vec<u32>,
) -> Result<u32, UnresolvedWhy> {
    resolve_stage_refs_with_obs(
        refs,
        heap_limit,
        user,
        probe_cbv,
        |va, len, h, _gpu_va| overlaps_gpu_write(va, len, h),
        read_u32,
        out_reads,
        out_writes,
        |_, _, _, _| {},
    )
}

/// Same as [`resolve_stage_refs`], invoking `on_cbv_word(cbv_heap_slot, &prov, cb_byte, cpu_word)`
/// for EVERY verified CBV/SRV dword read (all nested `soffset` hops and the final index load),
/// enabling real GPU-vs-CPU readback verification in `Mode::Shadow`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_stage_refs_with_obs<P: Into<ScalarBufferProvenance>>(
    refs: &ExactImageRefs,
    heap_limit: Option<u32>,
    mut user: impl FnMut(RootType, u8, u32) -> Option<u32>,
    mut probe_cbv: impl FnMut(u32) -> Option<P>,
    mut overlaps_gpu_write: impl FnMut(u64, u64, u64, u64) -> Option<UnresolvedWhy>,
    read_u32: impl Fn(u64) -> Option<u32>,
    out_reads: &mut Vec<u32>,
    out_writes: &mut Vec<u32>,
    mut on_cbv_word: impl FnMut(u32, &ScalarBufferProvenance, u32, u32),
) -> Result<u32, UnresolvedWhy> {
    let mut cbv_count = 0u32;
    for slot_ref in &refs.refs {
        let resolved_slot = match slot_ref {
            &ImageSlotRef::Static { dst_root, dst_slot, dst_byte_offset, .. } => {
                let base = if dst_root == RootType::ResourceHeap {
                    0
                } else {
                    user(dst_root, dst_slot, 0).ok_or(UnresolvedWhy::MissingUserData)?
                };
                heap_slot(base.wrapping_add(dst_byte_offset), heap_limit)
            }
            &ImageSlotRef::RootConstant {
                dst_root,
                dst_slot,
                dst_byte_offset,
                const_slot,
                const_dword,
                expr,
                ..
            } => {
                let base = if dst_root == RootType::ResourceHeap {
                    0
                } else {
                    user(dst_root, dst_slot, 0).ok_or(UnresolvedWhy::MissingUserData)?
                };
                let c = user(RootType::Constants, const_slot, const_dword)
                    .ok_or(UnresolvedWhy::MissingUserData)?;
                let dyn_off = expr.eval(c);
                heap_slot(base.wrapping_add(dst_byte_offset).wrapping_add(dyn_off), heap_limit)
            }
            ImageSlotRef::CbvIndexed {
                dst_root,
                dst_slot,
                dst_byte_offset,
                cbv_root,
                cbv_slot,
                cbv_byte_offset,
                cbv_lowering,
                cb_offset,
                cb_lane,
                cb_load_dwords,
                cb_soffset,
                expr,
                ..
            } => {
                let soff_val = eval_cbv_soffset(
                    cb_soffset,
                    2,
                    heap_limit,
                    &mut user,
                    &mut probe_cbv,
                    &mut overlaps_gpu_write,
                    &read_u32,
                    &mut on_cbv_word,
                )?;
                let word = read_verified_cbv_word(
                    *cbv_root,
                    *cbv_slot,
                    *cbv_byte_offset,
                    *cbv_lowering,
                    *cb_offset,
                    *cb_lane,
                    *cb_load_dwords,
                    soff_val,
                    heap_limit,
                    &mut user,
                    &mut probe_cbv,
                    &mut overlaps_gpu_write,
                    &read_u32,
                    &mut on_cbv_word,
                )?;
                let dst_base = if *dst_root == RootType::ResourceHeap {
                    0
                } else {
                    user(*dst_root, *dst_slot, 0).ok_or(UnresolvedWhy::MissingUserData)?
                };
                let dyn_off = expr.eval(word);
                cbv_count += 1;
                heap_slot(dst_base.wrapping_add(*dst_byte_offset).wrapping_add(dyn_off), heap_limit)
            }
        };
        out_reads.push(resolved_slot);
        if slot_ref.is_write() {
            out_writes.push(resolved_slot);
        }
    }
    Ok(cbv_count)
}

/// Per-submission index mapping pre-plan `op_idx` and `Arc<MetalDrawCmd>` pointers
/// to resolved exact draw entries, failing closed on any duplicated `Arc::as_ptr`
/// (e.g. `ExecuteCommandLists([CL1, CL1])`) so per-occurrence suppression and
/// post-reorder pointer lookups can never alias or leak stale slots.
pub(crate) struct ExactDrawTable<T> {
    by_index: Vec<Option<T>>,
    op_ptr: Vec<usize>,
    /// `Some(op_idx)` for a unique draw pointer; `None` when poisoned (duplicated
    /// across the submission or explicitly suppressed).
    by_draw_ptr: HashMap<usize, Option<usize>>,
}

impl<T> Default for ExactDrawTable<T> {
    fn default() -> Self {
        Self {
            by_index: Vec::new(),
            op_ptr: Vec::new(),
            by_draw_ptr: HashMap::new(),
        }
    }
}

impl<T> ExactDrawTable<T> {
    /// Scans every op in a submission upfront and poisons any `Arc<MetalDrawCmd>`
    /// pointer that appears more than once (regardless of whether each occurrence
    /// would resolve `Ok`, fail `Err`, or skip CBV probing).
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn new(op_count: usize, draw_ptrs: impl Iterator<Item = Option<usize>>) -> Self {
        let mut op_ptr = Vec::with_capacity(op_count);
        let mut seen: HashMap<usize, usize> = HashMap::new();
        let mut by_draw_ptr: HashMap<usize, Option<usize>> = HashMap::new();
        for maybe_ptr in draw_ptrs {
            let ptr = maybe_ptr.unwrap_or(0);
            op_ptr.push(ptr);
            if ptr != 0 {
                let count = seen.entry(ptr).or_insert(0);
                *count += 1;
                if *count >= 2 {
                    by_draw_ptr.insert(ptr, None);
                }
            }
        }
        debug_assert_eq!(op_ptr.len(), op_count);
        let mut by_index = Vec::with_capacity(op_count);
        by_index.resize_with(op_count, || None);
        Self {
            by_index,
            op_ptr,
            by_draw_ptr,
        }
    }

    /// True if `ptr` was observed multiple times in this submission (or suppressed)
    /// and MUST fail closed on every occurrence.
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn is_poisoned_ptr(&self, ptr: usize) -> bool {
        ptr == 0 || matches!(self.by_draw_ptr.get(&ptr), Some(None))
    }

    /// Inserts `entry` for `(op_idx, ptr)` unless `ptr` is poisoned or already
    /// associated with another `op_idx` (in which case BOTH occurrences are poisoned).
    /// Returns `true` iff `entry` was stored.
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn insert(&mut self, op_idx: usize, ptr: usize, entry: T) -> bool {
        if op_idx >= self.by_index.len() || self.is_poisoned_ptr(ptr) {
            return false;
        }
        if let Some(Some(prev_idx)) = self.by_draw_ptr.get(&ptr).copied()
            && prev_idx != op_idx
        {
            self.by_index[prev_idx] = None;
            self.by_index[op_idx] = None;
            self.by_draw_ptr.insert(ptr, None);
            return false;
        }
        self.op_ptr[op_idx] = ptr;
        self.by_draw_ptr.insert(ptr, Some(op_idx));
        self.by_index[op_idx] = Some(entry);
        true
    }

    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn entry_at(&self, op_idx: usize) -> Option<&T> {
        self.by_index.get(op_idx).and_then(Option::as_ref)
    }

    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn op_index_for_ptr(&self, ptr: usize) -> Option<usize> {
        let op_idx = (*self.by_draw_ptr.get(&ptr)?)?;
        self.by_index.get(op_idx).and_then(Option::as_ref).map(|_| op_idx)
    }

    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn entry_for_ptr(&self, ptr: usize) -> Option<&T> {
        let op_idx = self.op_index_for_ptr(ptr)?;
        self.entry_at(op_idx)
    }

    /// Suppresses exact slots for `op_idx` AND poisons its draw pointer so neither
    /// `entry_at(op_idx)` nor any pointer lookup can ever return it.
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn suppress(&mut self, op_idx: usize) {
        if let Some(slot) = self.by_index.get_mut(op_idx) {
            *slot = None;
        }
        if let Some(&ptr) = self.op_ptr.get(op_idx)
            && ptr != 0
        {
            self.by_draw_ptr.insert(ptr, None);
        }
    }
}

// ---------------------------------------------------------------------------
// Complete Attachment + Resource Footprint & Subresource/Byte-Range Aliasing
// ---------------------------------------------------------------------------

/// Subresource coverage of an attachment or a texture view (mip range, slice range, plane mask).
/// `plane_mask`: bit 0 = color/depth, bit 1 = stencil, `0b11` = both/all.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct SubresourceFootprint {
    pub(crate) first_mip: u32,
    pub(crate) mip_count: u32,
    pub(crate) first_slice: u32,
    pub(crate) slice_count: u32,
    pub(crate) plane_mask: u8,
}

impl SubresourceFootprint {
    pub(crate) fn single(mip: u32, slice: u32, plane_mask: u8) -> Self {
        Self {
            first_mip: mip,
            mip_count: 1,
            first_slice: slice,
            slice_count: 1,
            plane_mask,
        }
    }

    pub(crate) fn all_subresources() -> Self {
        Self {
            first_mip: 0,
            mip_count: u32::MAX,
            first_slice: 0,
            slice_count: u32::MAX,
            plane_mask: 0b11,
        }
    }

    #[inline]
    pub(crate) fn overlaps(self, other: Self) -> bool {
        if (self.plane_mask & other.plane_mask) == 0 {
            return false;
        }
        let a_mip_end = self.first_mip.saturating_add(self.mip_count);
        let b_mip_end = other.first_mip.saturating_add(other.mip_count);
        if self.first_mip >= b_mip_end || other.first_mip >= a_mip_end {
            return false;
        }
        let a_slice_end = self.first_slice.saturating_add(self.slice_count);
        let b_slice_end = other.first_slice.saturating_add(other.slice_count);
        self.first_slice < b_slice_end && other.first_slice < a_slice_end
    }
}

/// Memory and identity footprint of an active render-pass attachment (RT0..RT7 or DSV).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct AttachmentFootprint {
    pub(crate) texture_handle: u64,
    pub(crate) resource_key: usize,
    pub(crate) alias_address: Option<usize>,
    /// Guest/heap byte range `[lo, hi)` if known (`lo < hi`).
    pub(crate) byte_range: Option<(u64, u64)>,
    pub(crate) subresource: SubresourceFootprint,
    /// First guest mip allocated in this Metal texture wrapper (`0` = untrimmed full chain).
    pub(crate) alloc_first_mip: u32,
    pub(crate) is_depth: bool,
}

/// Memory and identity footprint of one view-heap descriptor slot (SRV or UAV).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct SlotFootprint {
    pub(crate) texture_handle: u64,
    pub(crate) resource_key: usize,
    pub(crate) alias_address: Option<usize>,
    pub(crate) byte_range: Option<(u64, u64)>,
    pub(crate) subresource: SubresourceFootprint,
    /// First guest mip allocated in the view's Metal texture wrapper (`0` = untrimmed full chain).
    pub(crate) alloc_first_mip: u32,
    pub(crate) is_uav: bool,
    /// True if the slot's identity cannot be proven disjoint (e.g. placed view with unknown span).
    pub(crate) conservative_alias_all: bool,
}

/// Backing memory and wrapper facts captured for a live `View::Shader` /
/// `View::Unordered` resource while the `VIEWS` lock keeps the resource alive.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ResourceFootprintInfo {
    pub(crate) alias_address: Option<usize>,
    pub(crate) byte_range: Option<(u64, u64)>,
    pub(crate) texture_handle: u64,
    /// True when the resource is not a dedicated committed allocation (placed heap,
    /// address-backed, or XMem-attributed): an unknown `byte_range` MUST fail closed.
    pub(crate) may_alias_memory: bool,
}

/// Builds a hazard-sound [`SlotFootprint`] for a `View::Shader(res, _)` or
/// `View::Unordered(res, _, _)` descriptor slot, preserving placed/address-backed
/// `alias_address`, `byte_range`, and `texture_handle`, and failing closed when
/// a placed/address-backed resource's span cannot be determined.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn slot_footprint_from_resource(
    resource_key: usize,
    info: ResourceFootprintInfo,
    is_uav: bool,
    entry_non_null: bool,
) -> SlotFootprint {
    if resource_key == 0 {
        return SlotFootprint {
            is_uav,
            conservative_alias_all: entry_non_null,
            ..Default::default()
        };
    }
    let byte_range = info.byte_range.filter(|&(lo, hi)| hi > lo);
    let conservative_alias_all = info.may_alias_memory && byte_range.is_none();
    SlotFootprint {
        texture_handle: info.texture_handle,
        resource_key,
        alias_address: info.alias_address.filter(|&a| a != 0),
        byte_range,
        subresource: SubresourceFootprint::all_subresources(),
        alloc_first_mip: 0,
        is_uav,
        conservative_alias_all,
    }
}

/// Builds a hazard-sound [`SlotFootprint`] for an untracked descriptor slot
/// (`view == None`). Only an all-zero `DescriptorEntry::NULL` aliases nothing;
/// ANY non-zero field (`gpu_va`, `texture_view_id`, or `metadata` — including
/// `DescriptorEntry::texture(id, 0.0, 0)`) fails closed (`conservative_alias_all = true`).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn slot_footprint_untracked(
    gpu_va: u64,
    texture_view_id: u64,
    metadata: u64,
) -> SlotFootprint {
    let non_null = gpu_va != 0 || texture_view_id != 0 || metadata != 0;
    SlotFootprint {
        conservative_alias_all: non_null,
        ..Default::default()
    }
}

#[inline]
pub(crate) fn ranges_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Exact hazard-sound alias test between an attachment and a view-heap slot.
///
/// Rules (100% lossless, never weaker than baseline):
/// - If `slot.conservative_alias_all` -> `true`.
/// - If both share the same `alias_address` (placed resource at same address): alias (`true`)
///   regardless of subresource because placed aliases can reinterpret layout/mips!
/// - If both have known `byte_range` and `[lo, hi)` overlaps: alias (`true`) regardless of
///   subresource because overlapping heap ranges can alias arbitrary subresources!
/// - If both share the same non-zero `resource_key` across different Metal wrappers (`!same_tex`):
///   unconditionally alias (`true`)!
/// - Subresource `(mip, slice, plane)` narrowing is allowed ONLY when both refer to the exact
///   same non-zero `texture_handle` (`same_tex`) AND both wrappers are untrimmed
///   (`att.alloc_first_mip == 0 && slot.alloc_first_mip == 0`).
pub(crate) fn slot_aliases_attachment(att: &AttachmentFootprint, slot: &SlotFootprint) -> bool {
    if slot.conservative_alias_all {
        return true;
    }
    if let (Some(a), Some(b)) = (att.alias_address, slot.alias_address)
        && a != 0
        && a == b
    {
        return true;
    }
    if let (Some(a), Some(b)) = (att.byte_range, slot.byte_range)
        && ranges_overlap(a, b)
    {
        return true;
    }
    let same_tex = att.texture_handle != 0 && slot.texture_handle == att.texture_handle;
    let same_res = att.resource_key != 0 && slot.resource_key == att.resource_key;
    if same_res && !same_tex {
        return true;
    }
    if same_tex {
        if att.alloc_first_mip == 0 && slot.alloc_first_mip == 0 {
            return att.subresource.overlaps(slot.subresource);
        }
        return true;
    }
    false
}

/// Depth-view helper matching `metal_render_merge` + placed-alias/byte-range checks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn depth_view_aliases_attachment(
    att: &AttachmentFootprint,
    view_tex_handle: u64,
    view_resource_key: usize,
    view_alias_address: Option<usize>,
    view_byte_range: Option<(u64, u64)>,
    view_alloc_first_mip: u32,
    view_plane: usize,
    view_levels: (u32, u32),
    view_slices: (u32, u32),
) -> bool {
    let plane_mask = match view_plane {
        0 => 0b01,
        1 => 0b10,
        _ => 0b11,
    };
    let slot = SlotFootprint {
        texture_handle: view_tex_handle,
        resource_key: view_resource_key,
        alias_address: view_alias_address,
        byte_range: view_byte_range,
        subresource: SubresourceFootprint {
            first_mip: view_levels.0,
            mip_count: view_levels.1,
            first_slice: view_slices.0,
            slice_count: view_slices.1,
            plane_mask,
        },
        alloc_first_mip: view_alloc_first_mip,
        is_uav: false,
        conservative_alias_all: false,
    };
    slot_aliases_attachment(att, &slot)
}

/// Core exact sample decision for a draw against its bound depth and color attachments.
///
/// Cross-checks ALL slot sources (`exact`, `known_reads`, `known_writes`, `heap_slots`):
/// - If `exact` is `None`: preserves the baseline conservative `base_samples_depth`.
/// - If `exact` is `Some(resolved)`:
///   - Verifies every independently known slot in `known_reads` / `known_writes` is present
///     in `resolved` (disagreement -> fail closed, `mismatch = true`).
///   - Checks every slot in `resolved` (plus `known_reads`/`known_writes`/`heap_slots`)
///     against the depth attachment (`depth_names`) and color attachments (`color_names`).
///   - Returns `ExactSampleVerdict`:
///     - `samples_depth`: whether any reachable slot aliases the depth attachment.
///     - `samples_color`: whether any reachable slot aliases any active color attachment.
///     - `disproved_depth_sample`: `base_samples_depth && !samples_depth && !samples_color`.
///     - `real_hazard`: exact slots proved a genuine depth or color attachment alias.
///     - `mismatch`: cross-check detected a disagreement (always fails closed!).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ExactSampleVerdict {
    pub(crate) samples_depth: bool,
    pub(crate) samples_color: bool,
    pub(crate) disproved_depth_sample: bool,
    pub(crate) real_hazard: bool,
    pub(crate) mismatch: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_exact_sample(
    mode: Mode,
    base_samples_depth: bool,
    views_known: bool,
    exact: Option<&ResolvedDrawImageSlots>,
    known_reads: Option<&[u32]>,
    known_writes: Option<&[u32]>,
    heap_slots: Option<&[u32]>,
    mut depth_names: impl FnMut(u32) -> bool,
    mut color_names: impl FnMut(u32) -> bool,
) -> ExactSampleVerdict {
    if mode == Mode::Off || !views_known {
        return ExactSampleVerdict {
            samples_depth: base_samples_depth,
            ..ExactSampleVerdict::default()
        };
    }
    let Some(resolved) = exact else {
        return ExactSampleVerdict {
            samples_depth: base_samples_depth,
            ..ExactSampleVerdict::default()
        };
    };

    // Soundness cross-check: every independently known explicit read/write slot
    // must be covered by `resolved.reads` (and writes by `resolved.writes`).
    let known_reads_hit = known_reads.is_some_and(|ks| ks.iter().copied().any(&mut depth_names));
    let known_writes_hit = known_writes.is_some_and(|ks| ks.iter().copied().any(&mut depth_names));
    let heap_slots_hit = heap_slots.is_some_and(|ks| ks.iter().copied().any(&mut depth_names));

    let exact_depth_hit = resolved.reads.iter().copied().any(&mut depth_names)
        || resolved.writes.iter().copied().any(&mut depth_names);

    let known_says_yes = known_reads_hit || known_writes_hit || heap_slots_hit;
    let missing_known_read = known_reads.is_some_and(|ks| {
        ks.iter().any(|s| resolved.reads.binary_search(s).is_err())
    });
    let missing_known_write = known_writes.is_some_and(|ks| {
        ks.iter().any(|s| resolved.writes.binary_search(s).is_err())
    });

    let mismatch = (known_says_yes && !exact_depth_hit) || missing_known_read || missing_known_write;
    if mismatch {
        return ExactSampleVerdict {
            samples_depth: true,
            samples_color: false,
            disproved_depth_sample: false,
            real_hazard: known_says_yes,
            mismatch: true,
        };
    }

    let exact_color_hit = resolved.reads.iter().copied().any(&mut color_names)
        || resolved.writes.iter().copied().any(&mut color_names)
        || known_reads.is_some_and(|ks| ks.iter().copied().any(&mut color_names))
        || known_writes.is_some_and(|ks| ks.iter().copied().any(&mut color_names));

    // Preserve mode `=3` legal-excuse: if baseline already proved `!base_samples_depth`
    // (e.g., via AttachmentLegal writable-DSV plane excuse), `=1` must never worsen
    // depth sampling and merge strictly fewer passes than `=0`.
    let samples_depth = base_samples_depth && exact_depth_hit;
    let samples_color = exact_color_hit;
    let real_hazard = samples_depth || samples_color;
    let disproved_depth_sample = base_samples_depth && !samples_depth && !samples_color;

    ExactSampleVerdict {
        samples_depth,
        samples_color,
        disproved_depth_sample,
        real_hazard,
        mismatch: false,
    }
}

// ---------------------------------------------------------------------------
// Ground-Truth Full-Scan Resource-Alias Oracle (for verifier & benchmark)
// ---------------------------------------------------------------------------

/// Modelled operation in a render-pass stream for ground-truth hazard checking
/// and the standalone property verifier/benchmark.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct OracleDraw {
    pub(crate) attachments: Vec<AttachmentFootprint>,
    pub(crate) depth_attachment: Option<AttachmentFootprint>,
    pub(crate) attachment_bytes: u64,
    pub(crate) writes_depth: bool,
    pub(crate) writes_color: bool,
    pub(crate) writes_buffer_uav: bool,
    pub(crate) writes_image_uav: bool,
    pub(crate) reads_indirect_args: bool,
    pub(crate) uav_boundary: bool,
    /// True if baseline (without exact draw-slot resolution) sees `reads = None`
    /// (CBV-indexed bindless texture), causing conservative `unknown_heap_has_z`.
    pub(crate) baseline_reads_unknown: bool,
    /// True if baseline sees `writes = None` (CBV-indexed dynamic image store).
    pub(crate) baseline_writes_unknown: bool,
    /// Ground-truth complete set of heap slots the draw actually reads on GPU.
    pub(crate) true_read_slots: Vec<u32>,
    /// Ground-truth complete set of heap slots the draw actually writes on GPU.
    pub(crate) true_write_slots: Vec<u32>,
    /// What our exact resolver was able to resolve (`None` = fell back to unknown,
    /// e.g. per-lane index or GPU-tainted CBV).
    pub(crate) exact_resolved: Option<ResolvedDrawImageSlots>,
}

#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) enum OracleOp {
    Draw(Box<OracleDraw>),
    /// Guest barrier: `any = true` blocks everything; otherwise `named_resources`
    /// lists resources explicitly transitioned/ordered by this barrier.
    Barrier {
        any: bool,
        named_resources: Vec<usize>,
        named_byte_ranges: Vec<(u64, u64)>,
    },
    /// Clear or resolve or copy touching an attachment / resource / byte range.
    ClearOrResolve {
        resource_key: usize,
        byte_range: Option<(u64, u64)>,
    },
    /// Unrelated compute/copy op that splits passes.
    OtherOp,
}

/// Complete heap state for ground-truth full-scan oracle verification.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct OracleHeap {
    /// All view-heap slots (color SRVs, color UAVs, depth native SRVs, depth shadow UAVs).
    pub(crate) slots: BTreeMap<u32, SlotFootprint>,
    /// Subset of slots that are depth views: `(is_shadow_uav, AttachmentFootprint-like SlotFootprint)`.
    pub(crate) depth_slots: BTreeMap<u32, (bool, SlotFootprint)>,
}

/// Result of checking a candidate merge across a barrier between a preceding
/// run of draws `prior_draws` and `next_draw`.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HazardVerdict {
    Safe,
    DifferentAttachments,
    AttachmentBarrier,
    UavBoundary,
    ImageStoreHazard,
    IndirectAfterStore,
    DepthWriteRead,
    ColorFeedback,
    UavAttachmentAlias,
    DepthShadowConflict,
    UnknownConservative,
}

/// Independent brute-force physical-memory/identity overlap check used ONLY by
/// the test oracle (`oracle_can_merge`). Deliberately does NOT call production
/// `slot_aliases_attachment`, `ranges_overlap`, or `SubresourceFootprint::overlaps`.
#[cfg(test)]
fn oracle_independent_aliases(att: &AttachmentFootprint, fp: &SlotFootprint) -> bool {
    if fp.conservative_alias_all {
        return true;
    }
    if let (Some(a), Some(b)) = (att.alias_address, fp.alias_address) {
        if a != 0 && a == b {
            return true;
        }
    }
    if let (Some((a0, a1)), Some((b0, b1))) = (att.byte_range, fp.byte_range) {
        if a0 < b1 && b0 < a1 {
            return true;
        }
    }
    let same_res = att.resource_key != 0 && fp.resource_key == att.resource_key;
    let same_tex = att.texture_handle != 0 && fp.texture_handle == att.texture_handle;
    if same_res && !same_tex {
        return true;
    }
    if same_tex {
        if att.alloc_first_mip != 0 || fp.alloc_first_mip != 0 {
            return true;
        }
        let plane_hit = (att.subresource.plane_mask & fp.subresource.plane_mask) != 0;
        let mip_lo = att.subresource.first_mip.max(fp.subresource.first_mip);
        let mip_hi = att
            .subresource
            .first_mip
            .saturating_add(att.subresource.mip_count)
            .min(fp.subresource.first_mip.saturating_add(fp.subresource.mip_count));
        let slice_lo = att.subresource.first_slice.max(fp.subresource.first_slice);
        let slice_hi = att
            .subresource
            .first_slice
            .saturating_add(att.subresource.slice_count)
            .min(fp.subresource.first_slice.saturating_add(fp.subresource.slice_count));
        return plane_hit && mip_lo < mip_hi && slice_lo < slice_hi;
    }
    false
}

/// Brute-force ground-truth full-scan oracle: checks EVERY attachment, EVERY
/// byte range, EVERY subresource (mip/slice/plane), EVERY heap slot actually
/// accessed by EVERY draw in `prior_draws` and `next_draw`, and EVERY barrier
/// in `barriers`. Never calls production alias helpers.
#[cfg(test)]
pub(crate) fn oracle_can_merge(
    heap: &OracleHeap,
    prior_draws: &[&OracleDraw],
    barriers: &[&OracleOp],
    next_draw: &OracleDraw,
    allow_buffer_writers: bool,
) -> HazardVerdict {
    let Some(&head) = prior_draws.first() else {
        return HazardVerdict::DifferentAttachments;
    };
    if head.attachments != next_draw.attachments || head.depth_attachment != next_draw.depth_attachment {
        return HazardVerdict::DifferentAttachments;
    }
    if head.uav_boundary || next_draw.uav_boundary {
        return HazardVerdict::UavBoundary;
    }

    // 1. Check all intervening ops/barriers.
    for &op in barriers {
        match op {
            OracleOp::Barrier { any, named_resources, named_byte_ranges } => {
                if *any {
                    return HazardVerdict::AttachmentBarrier;
                }
                for att in head.attachments.iter().chain(head.depth_attachment.iter()) {
                    if named_resources.contains(&att.resource_key) {
                        return HazardVerdict::AttachmentBarrier;
                    }
                    if let Some((a0, a1)) = att.byte_range
                        && named_byte_ranges.iter().any(|&(b0, b1)| a0 < b1 && b0 < a1)
                    {
                        return HazardVerdict::AttachmentBarrier;
                    }
                }
            }
            OracleOp::ClearOrResolve { .. } | OracleOp::OtherOp | OracleOp::Draw(_) => {
                return HazardVerdict::AttachmentBarrier;
            }
        }
    }

    // 2. Check image stores & buffer writers policy.
    let any_prior_stores = prior_draws.iter().any(|d| d.writes_buffer_uav || d.writes_image_uav);
    if !allow_buffer_writers && (any_prior_stores || next_draw.writes_buffer_uav || next_draw.writes_image_uav) {
        return HazardVerdict::ImageStoreHazard;
    }
    if prior_draws.iter().any(|d| d.writes_image_uav) || next_draw.writes_image_uav {
        return HazardVerdict::ImageStoreHazard;
    }

    // 3. Indirect-after-store check (conservative: any store before indirect, or exact range overlap).
    if next_draw.reads_indirect_args && any_prior_stores {
        return HazardVerdict::IndirectAfterStore;
    }

    // 4 & 5. Across barriers: full-scan depth RAW / WAR and color feedback checks.
    // Adjacent draws (`barriers.is_empty()`) share a pass in the encoder unless
    // `RenderDepthConflict` (shadow depth write -> native depth read) splits them.
    if !barriers.is_empty() {
        if let Some(ref depth_att) = head.depth_attachment {
            let draw_touches_depth = |d: &OracleDraw| -> bool {
                d.true_read_slots
                    .iter()
                    .chain(d.true_write_slots.iter())
                    .any(|s| heap.slots.get(s).is_some_and(|fp| oracle_independent_aliases(depth_att, fp)))
            };
            let prior_wrote_depth = prior_draws.iter().any(|d| d.writes_depth);
            let prior_sampled_depth = prior_draws.iter().any(|d| draw_touches_depth(d));
            let next_samples_depth = draw_touches_depth(next_draw);
            if (prior_wrote_depth && next_samples_depth) || (next_draw.writes_depth && prior_sampled_depth) {
                return HazardVerdict::DepthWriteRead;
            }
        }

        // Full-scan color-as-SRV feedback & color-as-UAV aliasing check across ALL color attachments.
        for color_att in &head.attachments {
            let draw_touches_color = |d: &OracleDraw| -> (bool, bool) {
                let mut read_hit = false;
                let mut write_hit = false;
                for s in &d.true_read_slots {
                    if heap.slots.get(s).is_some_and(|fp| oracle_independent_aliases(color_att, fp)) {
                        read_hit = true;
                    }
                }
                for s in &d.true_write_slots {
                    if heap.slots.get(s).is_some_and(|fp| oracle_independent_aliases(color_att, fp)) {
                        write_hit = true;
                    }
                }
                (read_hit, write_hit)
            };
            let prior_wrote_color = prior_draws.iter().any(|d| d.writes_color);
            let (next_r, next_w) = draw_touches_color(next_draw);
            if next_w || prior_draws.iter().any(|d| draw_touches_color(d).1) {
                return HazardVerdict::UavAttachmentAlias;
            }
            if (prior_wrote_color && next_r)
                || (next_draw.writes_color && prior_draws.iter().any(|d| draw_touches_color(d).0))
            {
                return HazardVerdict::ColorFeedback;
            }
        }
    }

    // 6. Full-scan depth shadow UAV write vs native depth SRV read conflict (`RenderDepthConflict`).
    let mut prior_shadow_writes: Vec<SlotFootprint> = Vec::new();
    for d in prior_draws {
        for s in &d.true_write_slots {
            if let Some(&(true, fp)) = heap.depth_slots.get(s) {
                prior_shadow_writes.push(fp);
            }
        }
    }
    if !prior_shadow_writes.is_empty() {
        for s in &next_draw.true_read_slots {
            if let Some(&(false, read_fp)) = heap.depth_slots.get(s) {
                for w_fp in &prior_shadow_writes {
                    let w_att = AttachmentFootprint {
                        texture_handle: w_fp.texture_handle,
                        resource_key: w_fp.resource_key,
                        alias_address: w_fp.alias_address,
                        byte_range: w_fp.byte_range,
                        subresource: w_fp.subresource,
                        alloc_first_mip: w_fp.alloc_first_mip,
                        is_depth: true,
                    };
                    if oracle_independent_aliases(&w_att, &read_fp) {
                        return HazardVerdict::DepthShadowConflict;
                    }
                }
            }
        }
    }

    HazardVerdict::Safe
}

/// Evaluates whether a candidate merge is allowed by either baseline (`exact = false`)
/// or our exact draw-slot engine (`exact = true`).
#[cfg(test)]
pub(crate) fn planner_can_merge(
    heap: &OracleHeap,
    prior_draws: &[&OracleDraw],
    barriers: &[&OracleOp],
    next_draw: &OracleDraw,
    allow_buffer_writers: bool,
    exact_mode: bool,
) -> HazardVerdict {
    let Some(&head) = prior_draws.first() else {
        return HazardVerdict::DifferentAttachments;
    };
    if head.attachments != next_draw.attachments || head.depth_attachment != next_draw.depth_attachment {
        return HazardVerdict::DifferentAttachments;
    }
    if head.uav_boundary || next_draw.uav_boundary {
        return HazardVerdict::UavBoundary;
    }
    for &op in barriers {
        match op {
            OracleOp::Barrier { any, named_resources, named_byte_ranges } => {
                if *any {
                    return HazardVerdict::AttachmentBarrier;
                }
                for att in head.attachments.iter().chain(head.depth_attachment.iter()) {
                    if named_resources.contains(&att.resource_key) {
                        return HazardVerdict::AttachmentBarrier;
                    }
                    if let Some(ar) = att.byte_range
                        && named_byte_ranges.iter().any(|&br| ranges_overlap(ar, br))
                    {
                        return HazardVerdict::AttachmentBarrier;
                    }
                }
            }
            _ => return HazardVerdict::AttachmentBarrier,
        }
    }
    let any_prior_stores = prior_draws.iter().any(|d| d.writes_buffer_uav || d.writes_image_uav);
    if !allow_buffer_writers && (any_prior_stores || next_draw.writes_buffer_uav || next_draw.writes_image_uav) {
        return HazardVerdict::ImageStoreHazard;
    }
    if prior_draws.iter().any(|d| d.writes_image_uav) || next_draw.writes_image_uav {
        return HazardVerdict::ImageStoreHazard;
    }
    if next_draw.reads_indirect_args && any_prior_stores {
        return HazardVerdict::IndirectAfterStore;
    }

    if !barriers.is_empty() {
        let draw_samples = |d: &OracleDraw| -> (bool, bool) {
            let base_depth = if let Some(ref depth_att) = head.depth_attachment {
                if d.baseline_reads_unknown {
                    // Conservative: any depth view of the attachment in the ENTIRE heap triggers unknown_heap_has_z!
                    heap.depth_slots
                        .values()
                        .any(|(_, fp)| slot_aliases_attachment(depth_att, fp))
                } else {
                    d.true_read_slots
                        .iter()
                        .chain(d.true_write_slots.iter())
                        .any(|s| heap.depth_slots.get(s).is_some_and(|(_, fp)| slot_aliases_attachment(depth_att, fp)))
                }
            } else {
                false
            };
            if !exact_mode {
                // Baseline has no exact draw-slot resolution for unknown reads.
                return (base_depth, false);
            }
            if d.exact_resolved.is_none() && d.baseline_reads_unknown {
                // Fail closed when exact resolution could not prove slots: check if heap holds
                // any slot aliasing depth OR any active color attachment!
                let heap_has_depth = head.depth_attachment.as_ref().is_some_and(|depth_att| {
                    heap.slots.values().any(|fp| slot_aliases_attachment(depth_att, fp))
                });
                let heap_has_color = head.attachments.iter().any(|color_att| {
                    heap.slots.values().any(|fp| slot_aliases_attachment(color_att, fp))
                });
                return (base_depth || heap_has_depth, heap_has_color);
            }
            let known_reads = (!d.baseline_reads_unknown).then_some(d.true_read_slots.as_slice());
            let known_writes = (!d.baseline_writes_unknown).then_some(d.true_write_slots.as_slice());
            let verdict = decide_exact_sample(
                Mode::On,
                base_depth,
                true,
                d.exact_resolved.as_ref(),
                known_reads,
                known_writes,
                None,
                |slot| {
                    head.depth_attachment.as_ref().is_some_and(|depth_att| {
                        heap.slots
                            .get(&slot)
                            .is_some_and(|fp| slot_aliases_attachment(depth_att, fp))
                    })
                },
                |slot| {
                    head.attachments.iter().any(|color_att| {
                        heap.slots
                            .get(&slot)
                            .is_some_and(|fp| slot_aliases_attachment(color_att, fp))
                    })
                },
            );
            (verdict.samples_depth, verdict.samples_color)
        };

        let (next_depth, next_color) = draw_samples(next_draw);
        if next_color {
            return HazardVerdict::ColorFeedback;
        }
        let prior_wrote_depth = prior_draws.iter().any(|d| d.writes_depth);
        let mut prior_sampled_depth = false;
        for d in prior_draws {
            let (pd, pc) = draw_samples(d);
            if pc {
                return HazardVerdict::ColorFeedback;
            }
            prior_sampled_depth |= pd;
        }
        if (prior_wrote_depth && next_depth) || (next_draw.writes_depth && prior_sampled_depth) {
            return HazardVerdict::DepthWriteRead;
        }
    }

    // Check RenderDepthConflict (shadow depth writes vs native depth reads).
    let mut prior_shadow_writes: Vec<SlotFootprint> = Vec::new();
    for d in prior_draws {
        let eff_writes: Option<&[u32]> = if exact_mode {
            d.exact_resolved
                .as_ref()
                .map(|r| r.writes.as_slice())
                .or_else(|| (!d.baseline_writes_unknown).then_some(d.true_write_slots.as_slice()))
        } else {
            (!d.baseline_writes_unknown).then_some(d.true_write_slots.as_slice())
        };
        match eff_writes {
            Some(ws) => {
                for s in ws {
                    if let Some(&(true, fp)) = heap.depth_slots.get(s) {
                        prior_shadow_writes.push(fp);
                    }
                }
            }
            None => {
                for &(is_shadow, fp) in heap.depth_slots.values() {
                    if is_shadow {
                        prior_shadow_writes.push(fp);
                    }
                }
            }
        }
    }
    if !prior_shadow_writes.is_empty() {
        let eff_reads: Option<&[u32]> = if exact_mode {
            next_draw
                .exact_resolved
                .as_ref()
                .map(|r| r.reads.as_slice())
                .or_else(|| (!next_draw.baseline_reads_unknown).then_some(next_draw.true_read_slots.as_slice()))
        } else {
            (!next_draw.baseline_reads_unknown).then_some(next_draw.true_read_slots.as_slice())
        };
        let conflict = match eff_reads {
            Some(rs) => rs.iter().any(|s| {
                heap.depth_slots.get(s).is_some_and(|&(is_shadow, read_fp)| {
                    !is_shadow
                        && prior_shadow_writes.iter().any(|w_fp| {
                            let w_att = AttachmentFootprint {
                                texture_handle: w_fp.texture_handle,
                                resource_key: w_fp.resource_key,
                                alias_address: w_fp.alias_address,
                                byte_range: w_fp.byte_range,
                                subresource: w_fp.subresource,
                                alloc_first_mip: w_fp.alloc_first_mip,
                                is_depth: true,
                            };
                            slot_aliases_attachment(&w_att, &read_fp)
                        })
                })
            }),
            None => heap.depth_slots.values().any(|&(is_shadow, read_fp)| {
                !is_shadow
                    && prior_shadow_writes.iter().any(|w_fp| {
                        let w_att = AttachmentFootprint {
                            texture_handle: w_fp.texture_handle,
                            resource_key: w_fp.resource_key,
                            alias_address: w_fp.alias_address,
                            byte_range: w_fp.byte_range,
                            subresource: w_fp.subresource,
                            alloc_first_mip: w_fp.alloc_first_mip,
                            is_depth: true,
                        };
                        slot_aliases_attachment(&w_att, &read_fp)
                    })
            }),
        };
        if conflict {
            return HazardVerdict::DepthShadowConflict;
        }
    }

    HazardVerdict::Safe
}

// ---------------------------------------------------------------------------
// Telemetry & Shadow Logging (`[vm-tbdr-exact-draw]`)
// ---------------------------------------------------------------------------

static EXACT_MERGES: AtomicU64 = AtomicU64::new(0);
static EXACT_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);
static EXACT_BLOCKED_REAL_HAZARD: AtomicU64 = AtomicU64::new(0);
static EXACT_HAZARD_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static DRAWS_CHECKED: AtomicU64 = AtomicU64::new(0);
static DRAWS_RESOLVED: AtomicU64 = AtomicU64::new(0);
static DRAWS_DISPROVED_DWR: AtomicU64 = AtomicU64::new(0);
static DRAWS_KEPT_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static DEPTH_CONFLICTS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static SHADOW_READBACK_CHECKED: AtomicU64 = AtomicU64::new(0);
static SHADOW_READBACK_SKIPPED: AtomicU64 = AtomicU64::new(0);
static WHY_TOTALS: [AtomicU64; WHY_COUNT] = [const { AtomicU64::new(0) }; WHY_COUNT];
static TAINT_TOTALS: [AtomicU64; TAINT_SOURCE_KEYS.len()] = [const { AtomicU64::new(0) }; TAINT_SOURCE_KEYS.len()];

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) tbdr_exact_merges: u64,
    pub(crate) tbdr_exact_bytes_saved: u64,
    pub(crate) tbdr_exact_blocked_real_hazard: u64,
    pub(crate) tbdr_exact_hazard_mismatches: u64,
    pub(crate) draws_checked: u64,
    pub(crate) draws_resolved: u64,
    pub(crate) draws_disproved_dwr: u64,
    pub(crate) draws_kept_unknown: u64,
    pub(crate) depth_conflicts_avoided: u64,
    pub(crate) shadow_readback_checked: u64,
    pub(crate) shadow_readback_skipped: u64,
    pub(crate) unknown_why: [u64; WHY_COUNT],
    /// `cbv_gpu_tainted` draws by the tracker bucket and clause that fired.
    pub(crate) cbv_taint: [u64; TAINT_SOURCE_KEYS.len()],
}

impl TelemetrySnapshot {
    pub(crate) fn format_line(self, active_mode: Mode) -> String {
        let mb_saved = self.tbdr_exact_bytes_saved as f64 / (1024.0 * 1024.0);
        let why: String = WHY_KEYS
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.unknown_why[i] != 0)
            .map(|(i, k)| format!("{k}:{}", self.unknown_why[i]))
            .collect::<Vec<_>>()
            .join(",");
        let why_str = if why.is_empty() { "none" } else { &why };
        let taint: String = TAINT_SOURCE_KEYS
            .iter()
            .zip(self.cbv_taint)
            .filter(|&(_, n)| n != 0)
            .map(|(k, n)| format!("{k}:{n}"))
            .collect::<Vec<_>>()
            .join(",");
        let taint_str = if taint.is_empty() { "none" } else { &taint };
        format!(
            "[vm-tbdr-exact-draw] mode={} tbdr_exact_merges={} tbdr_exact_mb_saved={:.2} \
             tbdr_exact_blocked_real_hazard={} tbdr_exact_hazard_mismatches={} \
             draws_checked={} draws_resolved={} draws_disproved_dwr={} draws_kept_unknown={} \
             depth_conflicts_avoided={} shadow_readback_checked={} shadow_readback_skipped={} \
             unknown_why={why_str} cbv_taint={taint_str}",
            active_mode.label(),
            self.tbdr_exact_merges,
            mb_saved,
            self.tbdr_exact_blocked_real_hazard,
            self.tbdr_exact_hazard_mismatches,
            self.draws_checked,
            self.draws_resolved,
            self.draws_disproved_dwr,
            self.draws_kept_unknown,
            self.depth_conflicts_avoided,
            self.shadow_readback_checked,
            self.shadow_readback_skipped,
        )
    }
}

pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        tbdr_exact_merges: EXACT_MERGES.load(Ordering::Relaxed),
        tbdr_exact_bytes_saved: EXACT_BYTES_SAVED.load(Ordering::Relaxed),
        tbdr_exact_blocked_real_hazard: EXACT_BLOCKED_REAL_HAZARD.load(Ordering::Relaxed),
        tbdr_exact_hazard_mismatches: EXACT_HAZARD_MISMATCHES.load(Ordering::Relaxed),
        draws_checked: DRAWS_CHECKED.load(Ordering::Relaxed),
        draws_resolved: DRAWS_RESOLVED.load(Ordering::Relaxed),
        draws_disproved_dwr: DRAWS_DISPROVED_DWR.load(Ordering::Relaxed),
        draws_kept_unknown: DRAWS_KEPT_UNKNOWN.load(Ordering::Relaxed),
        depth_conflicts_avoided: DEPTH_CONFLICTS_AVOIDED.load(Ordering::Relaxed),
        shadow_readback_checked: SHADOW_READBACK_CHECKED.load(Ordering::Relaxed),
        shadow_readback_skipped: SHADOW_READBACK_SKIPPED.load(Ordering::Relaxed),
        unknown_why: WHY_TOTALS.each_ref().map(|c| c.load(Ordering::Relaxed)),
        cbv_taint: TAINT_TOTALS.each_ref().map(|c| c.load(Ordering::Relaxed)),
    }
}

fn should_log(before: u64, after: u64) -> bool {
    after > before && (before + 1).next_power_of_two() <= after
}

pub(crate) fn note_unknown_why(why: UnresolvedWhy) {
    WHY_TOTALS[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// Counts a `cbv_gpu_tainted` draw under the tracker bucket and clause that tainted it.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_cbv_taint(source: TaintSource) {
    TAINT_TOTALS[source as usize].fetch_add(1, Ordering::Relaxed);
}

/// Records a `known ⊆ resolved` cross-check mismatch detected during
/// `SubmissionExactDrawSlots::build` (even when `options.level == 0`).
/// Rate-limited on powers of two via [`should_log`] to prevent log storms.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn note_build_cross_check_mismatch() {
    let before = EXACT_HAZARD_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    let after = before + 1;
    if should_log(before, after) {
        tracing::warn!("{}", telemetry_snapshot().format_line(mode()));
    }
}

/// Records the outcome of a real GPU-side CBV readback comparison in `Mode::Shadow`.
/// Any stale CBV word mismatch increments `tbdr_exact_hazard_mismatches`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_shadow_readback_verified(matched: bool) {
    let before = SHADOW_READBACK_CHECKED.fetch_add(1, Ordering::Relaxed);
    let after = before + 1;
    if !matched {
        let mm_before = EXACT_HAZARD_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        let mm_after = mm_before + 1;
        if should_log(mm_before, mm_after) {
            tracing::warn!("{}", telemetry_snapshot().format_line(mode()));
        }
    } else if should_log(before, after) {
        tracing::info!("{}", telemetry_snapshot().format_line(mode()));
    }
}

/// Records shadow CBV readback probes that could not be scheduled (e.g. cap, alignment,
/// or transient encoder/readback allocation failure).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_shadow_readback_skipped(count: u64) {
    if count != 0 {
        SHADOW_READBACK_SKIPPED.fetch_add(count, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SubmissionStats {
    pub(crate) merges: u64,
    pub(crate) bytes_saved: u64,
    pub(crate) blocked_real_hazard: u64,
    pub(crate) hazard_mismatches: u64,
    pub(crate) draws_checked: u64,
    pub(crate) draws_resolved: u64,
    pub(crate) draws_disproved_dwr: u64,
    pub(crate) draws_kept_unknown: u64,
    pub(crate) depth_conflicts_avoided: u64,
}

pub(crate) fn note_submission(stats: SubmissionStats) {
    if stats.draws_checked == 0 && stats.merges == 0 && stats.hazard_mismatches == 0 && stats.depth_conflicts_avoided == 0 {
        return;
    }
    let m_before = EXACT_MERGES.fetch_add(stats.merges, Ordering::Relaxed);
    let m_after = m_before + stats.merges;
    EXACT_BYTES_SAVED.fetch_add(stats.bytes_saved, Ordering::Relaxed);
    EXACT_BLOCKED_REAL_HAZARD.fetch_add(stats.blocked_real_hazard, Ordering::Relaxed);
    let mm_before = EXACT_HAZARD_MISMATCHES.fetch_add(stats.hazard_mismatches, Ordering::Relaxed);
    let mm_after = mm_before + stats.hazard_mismatches;
    let c_before = DRAWS_CHECKED.fetch_add(stats.draws_checked, Ordering::Relaxed);
    let c_after = c_before + stats.draws_checked;
    DRAWS_RESOLVED.fetch_add(stats.draws_resolved, Ordering::Relaxed);
    DRAWS_DISPROVED_DWR.fetch_add(stats.draws_disproved_dwr, Ordering::Relaxed);
    DRAWS_KEPT_UNKNOWN.fetch_add(stats.draws_kept_unknown, Ordering::Relaxed);
    DEPTH_CONFLICTS_AVOIDED.fetch_add(stats.depth_conflicts_avoided, Ordering::Relaxed);

    if stats.hazard_mismatches != 0 {
        tracing::warn!("{}", telemetry_snapshot().format_line(mode()));
    } else if should_log(m_before, m_after) || should_log(c_before, c_after) || mm_after != mm_before {
        tracing::info!("{}", telemetry_snapshot().format_line(mode()));
    }
}

#[cfg(test)]
mod tests;
