//! Texture value-type classification (Tier 0 / Tier 1 / Tier 2) and typed
//! float / uint / sint image load, gather, and store lowering.
//!
//! Xbox RDNA2 shader containers strip DXIL resource metadata (`RDEF`), so the
//! static ISA does not name a texture view's pixel format (`FLOAT` vs `UINT` vs
//! `SINT`). Metal requires the handle's component type (`0x409` / `0x405` /
//! `0x404`) to match the bound `MTLPixelFormat`:
//! - Tier 0 (`Float`): accesses whose values are float-consumed / float-produced
//!   by static dataflow (and not sharing a descriptor with any `image_atomic_*`)
//!   stay direct `.f32` (`0x409`) with zero `SLOT_STRIDES` reads and zero branches.
//! - Tier 1 (`DirectUint`): `image_load` / `image_store` sharing a descriptor
//!   with a 64-bit `image_atomic_umax` (`R32G32_UINT`) emit direct `.i32`
//!   (`0x405`) with zero branches.
//! - Tier 2 (`Dispatch`): all remaining non-float, integer, ambiguous, clear,
//!   and passthrough `image_load*`, `image_store`, and `image_gather4*` sites
//!   branch on `(SLOT_STRIDES[slot] & VIEW_INTEGER)` and `VIEW_SIGNED` to emit
//!   exact `FLOAT` (`0x409`), `UINT` (`0x405`), or `SINT` (`0x404`).

use crate::fxhash::{FxHashMap, FxHashSet};
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::shader::{VIEW_INTEGER, VIEW_SIGNED};
use super::{
    Address, Attr, Bin, Fields, Input, Inst, Lower, NULL, Operand, Parts, Program, Reg, Site,
    Source, Term, V, Val, Value, Why, flags, pred,
};

static FLOAT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FLOAT_FALLBACK_ONCE: Once = Once::new();

pub(super) fn note_float_fallback(reason: &'static str, site: Site) {
    // A translation made again only to print it as MSL counted its fallbacks the first time.
    if crate::emit::printer_hook::reprinting() {
        return;
    }
    FLOAT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    FLOAT_FALLBACK_ONCE.call_once(|| {
        eprintln!(
            "victory-shader: image Tier-2 float fallback ({reason}) at block {} inst {}",
            site.0, site.1
        );
    });
}

#[cfg(test)]
pub(super) fn float_fallback_count() -> u64 {
    FLOAT_FALLBACKS.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ImageValueTier {
    /// Proven float-only: emit direct `.f32` (`0x409`), zero `SLOT_STRIDES` reads.
    Float,
    /// Shares descriptor with a 64-bit `image_atomic_umax` (`R32G32_UINT`): emit direct `.i32` (`0x405`).
    DirectUint,
    /// Runtime ground-truth 3-way dispatch via `SLOT_STRIDES` (`0x409` / `0x405` / `0x404`).
    Dispatch,
}

#[derive(Default)]
pub(super) struct ImageAnalysis {
    tiers: FxHashMap<Site, ImageValueTier>,
}

#[derive(Clone, Copy)]
struct UseSite {
    block: usize,
    inst_idx: Option<usize>,
    phi_idx: Option<usize>,
    role: UseRole,
    op_idx: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UseRole {
    Phi,
    ValuSrc,
    ValuDstAcc,
    SopSrc,
    SopDstAcc,
    VintrpSrc,
    DsAddr,
    DsData,
    ImgAddr,
    Other,
}

fn collect_operand_values(inst: &Inst, op: &Operand) -> Vec<Value> {
    let mut out = Vec::new();
    match *op {
        Operand::Vector { reg, dwords } => {
            for k in 0..dwords {
                if let Some(v) = inst.read(Reg::V(reg.wrapping_add(k))) {
                    out.push(v);
                }
            }
        }
        Operand::Scalar { code, dwords } if code != NULL => {
            for k in 0..dwords {
                if let Some(v) = inst.read(Reg::S(code.wrapping_add(k))) {
                    out.push(v);
                }
            }
        }
        _ => {}
    }
    out
}

fn inline_const(c: u8) -> Option<u32> {
    match c {
        128..=192 => Some(u32::from(c - 128)),
        193..=208 => Some((-(i32::from(c) - 192)) as u32),
        240 => Some(0.5f32.to_bits()),
        241 => Some((-0.5f32).to_bits()),
        242 => Some(1.0f32.to_bits()),
        243 => Some((-1.0f32).to_bits()),
        244 => Some(2.0f32.to_bits()),
        245 => Some((-2.0f32).to_bits()),
        246 => Some(4.0f32.to_bits()),
        247 => Some((-4.0f32).to_bits()),
        248 => Some((1.0f32 / (2.0 * std::f32::consts::PI)).to_bits()),
        _ => None,
    }
}

fn op_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(x) => Some(x),
        Operand::Const(c) => inline_const(c),
        Operand::Scalar { code: NULL, .. } => Some(0),
        _ => None,
    }
}

fn is_inline_float_const(op: &Operand) -> bool {
    matches!(op, Operand::Const(240..=248))
}

fn is_non_dst_float_f32_consumer(name: &str, op_idx: usize) -> bool {
    // Reject integer-input conversions explicitly.
    if matches!(
        name,
        "v_cvt_f32_u32"
            | "v_cvt_f32_i32"
            | "v_cvt_f64_u32"
            | "v_cvt_f64_i32"
            | "v_cvt_f16_u16"
            | "v_cvt_f16_i16"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
            | "v_cvt_f32_f16"
            | "v_cvt_norm_i16_f16"
            | "v_cvt_norm_u16_f16"
    ) {
        return false;
    }
    if name == "v_ldexp_f32" || name == "v_cvt_pk_u8_f32" {
        return op_idx == 0;
    }
    if (name.starts_with("v_cmp") || name.starts_with("v_cmpx")) && name.contains("class") {
        return op_idx == 0 && (name.ends_with("_f32") || name.ends_with("_f64"));
    }
    if (name.starts_with("v_cmp") || name.starts_with("v_cmpx"))
        && (name.ends_with("_f32") || name.ends_with("_f64"))
    {
        return op_idx < 2;
    }
    matches!(
        name,
        "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_max_f32"
            | "v_min_f32"
            | "v_fma_f32"
            | "v_fmaak_f32"
            | "v_fmamk_f32"
            | "v_fmac_f32"
            | "v_mac_f32"
            | "v_mac_legacy_f32"
            | "v_mad_f32"
            | "v_madak_f32"
            | "v_madmk_f32"
            | "v_mad_legacy_f32"
            | "v_max3_f32"
            | "v_min3_f32"
            | "v_med3_f32"
            | "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_log_f32"
            | "v_exp_f32"
            | "v_fract_f32"
            | "v_trunc_f32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_rndne_f32"
            | "v_sin_f32"
            | "v_cos_f32"
            | "v_div_scale_f32"
            | "v_div_fmas_f32"
            | "v_div_fixup_f32"
            | "v_cubeid_f32"
            | "v_cubesc_f32"
            | "v_cubetc_f32"
            | "v_cubema_f32"
            | "v_frexp_mant_f32"
            | "v_frexp_exp_i32_f32"
            | "v_cvt_u32_f32"
            | "v_cvt_i32_f32"
            | "v_cvt_flr_i32_f32"
            | "v_cvt_rpi_i32_f32"
            | "v_cvt_f16_f32"
            | "v_cvt_f64_f32"
            | "v_cvt_pkrtz_f16_f32"
            | "v_cvt_pk_f16_f32"
            | "v_cvt_pknorm_i16_f32"
            | "v_cvt_pknorm_u16_f32"
            | "v_add_f64"
            | "v_mul_f64"
            | "v_fma_f64"
            | "v_max_f64"
            | "v_min_f64"
            | "v_rcp_f64"
            | "v_rsq_f64"
            | "v_sqrt_f64"
            | "v_cvt_f32_f64"
            | "v_cvt_i32_f64"
            | "v_cvt_u32_f64"
    )
}

fn is_f16_consumer(name: &str, op_idx: usize) -> bool {
    if matches!(
        name,
        "v_cvt_f16_u16" | "v_cvt_f16_i16" | "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16"
    ) {
        return false;
    }
    if name == "v_ldexp_f16" {
        return op_idx == 0;
    }
    if (name.starts_with("v_cmp") || name.starts_with("v_cmpx")) && name.contains("class") {
        return op_idx == 0 && name.ends_with("_f16");
    }
    if (name.starts_with("v_cmp") || name.starts_with("v_cmpx")) && name.ends_with("_f16") {
        return op_idx < 2;
    }
    matches!(
        name,
        "v_cvt_f32_f16"
            | "v_cvt_u16_f16"
            | "v_cvt_i16_f16"
            | "v_pack_b32_f16"
            | "v_add_f16"
            | "v_sub_f16"
            | "v_subrev_f16"
            | "v_mul_f16"
            | "v_max_f16"
            | "v_min_f16"
            | "v_fma_f16"
            | "v_fmac_f16"
            | "v_rcp_f16"
            | "v_rsq_f16"
            | "v_sqrt_f16"
            | "v_log_f16"
            | "v_exp_f16"
            | "v_fract_f16"
            | "v_trunc_f16"
            | "v_floor_f16"
            | "v_ceil_f16"
            | "v_rndne_f16"
            | "v_sin_f16"
            | "v_cos_f16"
            | "v_pk_add_f16"
            | "v_pk_mul_f16"
            | "v_pk_fma_f16"
            | "v_pk_max_f16"
            | "v_pk_min_f16"
            | "v_dot2_f32_f16"
            | "v_dot2_f16_f16"
    )
}

fn is_f32_producer_alu(name: &str) -> bool {
    if name.starts_with("v_cmp") || name.starts_with("v_cmpx") {
        return false;
    }
    if name.starts_with("v_cvt_f32_") {
        return true;
    }
    matches!(
        name,
        "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_max_f32"
            | "v_min_f32"
            | "v_fma_f32"
            | "v_fmaak_f32"
            | "v_fmamk_f32"
            | "v_fmac_f32"
            | "v_mac_f32"
            | "v_mac_legacy_f32"
            | "v_mad_f32"
            | "v_madak_f32"
            | "v_madmk_f32"
            | "v_mad_legacy_f32"
            | "v_max3_f32"
            | "v_min3_f32"
            | "v_med3_f32"
            | "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_log_f32"
            | "v_exp_f32"
            | "v_fract_f32"
            | "v_trunc_f32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_rndne_f32"
            | "v_sin_f32"
            | "v_cos_f32"
            | "v_div_scale_f32"
            | "v_div_fmas_f32"
            | "v_div_fixup_f32"
            | "v_ldexp_f32"
            | "v_frexp_mant_f32"
            | "v_cubeid_f32"
            | "v_cubesc_f32"
            | "v_cubetc_f32"
            | "v_cubema_f32"
            | "v_fma_mix_f32"
            | "v_dot2_f32_f16"
            | "v_dot2_f32_bf16"
    )
}

fn is_f16_producer_alu(name: &str) -> bool {
    if name.starts_with("v_cmp") || name.starts_with("v_cmpx") {
        return false;
    }
    matches!(
        name,
        "v_cvt_pkrtz_f16_f32"
            | "v_cvt_pk_f16_f32"
            | "v_pack_b32_f16"
            | "v_cvt_f16_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_add_f16"
            | "v_sub_f16"
            | "v_subrev_f16"
            | "v_mul_f16"
            | "v_max_f16"
            | "v_min_f16"
            | "v_fma_f16"
            | "v_fmac_f16"
            | "v_rcp_f16"
            | "v_rsq_f16"
            | "v_sqrt_f16"
            | "v_log_f16"
            | "v_exp_f16"
            | "v_fract_f16"
            | "v_trunc_f16"
            | "v_floor_f16"
            | "v_ceil_f16"
            | "v_rndne_f16"
            | "v_sin_f16"
            | "v_cos_f16"
            | "v_pk_add_f16"
            | "v_pk_mul_f16"
            | "v_pk_fma_f16"
            | "v_pk_max_f16"
            | "v_pk_min_f16"
            | "v_dot2_f16_f16"
    )
}

fn is_definite_int_or_bit_op(name: &str) -> bool {
    name.ends_with("_u32")
        || name.ends_with("_i32")
        || name.ends_with("_u64")
        || name.ends_with("_i64")
        || name.ends_with("_u16")
        || name.ends_with("_i16")
        || name.ends_with("_u24")
        || name.ends_with("_i24")
        || matches!(
            name,
            "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_not_b32"
                | "v_or3_b32"
                | "v_xnor_b32"
                | "v_lshrrev_b32"
                | "v_lshr_b32"
                | "v_lshlrev_b32"
                | "v_lshl_b32"
                | "v_alignbit_b32"
                | "v_bfi_b32"
                | "v_bitop3_b32"
                | "v_bfm_b32"
                | "v_perm_b32"
                | "v_lshl_or_b32"
                | "v_and_or_b32"
                | "v_cvt_f32_ubyte0"
                | "v_cvt_f32_ubyte1"
                | "v_cvt_f32_ubyte2"
                | "v_cvt_f32_ubyte3"
        )
}

fn build_def_use(
    p: &Program,
) -> (
    FxHashMap<Value, Vec<UseSite>>,
    FxHashMap<Value, Site>,
    FxHashMap<Value, (usize, usize)>,
) {
    let mut uses: FxHashMap<Value, Vec<UseSite>> = FxHashMap::default();
    let mut defs: FxHashMap<Value, Site> = FxHashMap::default();
    let mut phis: FxHashMap<Value, (usize, usize)> = FxHashMap::default();

    for (b, block) in p.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            phis.insert(phi.value, (b, pi));
            for (ai, &a) in phi.args.iter().enumerate() {
                uses.entry(a).or_default().push(UseSite {
                    block: b,
                    inst_idx: None,
                    phi_idx: Some(pi),
                    role: UseRole::Phi,
                    op_idx: ai,
                });
            }
        }
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.writes {
                if reg != Reg::Scc {
                    defs.insert(v, (b, ii));
                }
            }
            let mut add = |op: &Operand, role: UseRole, op_idx: usize| {
                for v in collect_operand_values(inst, op) {
                    uses.entry(v).or_default().push(UseSite {
                        block: b,
                        inst_idx: Some(ii),
                        phi_idx: None,
                        role,
                        op_idx,
                    });
                }
            };
            let name = inst.name();
            match &inst.fields {
                Fields::Valu(v) => {
                    for (idx, op) in v.src.iter().enumerate() {
                        add(op, UseRole::ValuSrc, idx);
                    }
                    if (name.contains("mac_") || name == "v_swap_b32")
                        && let Some(dst) = &v.dst
                    {
                        add(dst, UseRole::ValuDstAcc, 0);
                    }
                }
                Fields::Sop { dst, src, .. } => {
                    for (idx, op) in src.iter().enumerate() {
                        add(op, UseRole::SopSrc, idx);
                    }
                    if matches!(name, "s_addk_i32" | "s_mulk_i32" | "s_cmovk_i32")
                        && let Some(d) = dst
                    {
                        add(d, UseRole::SopDstAcc, 0);
                    }
                }
                Fields::Smem { data, base, soffset, .. } => {
                    add(base, UseRole::Other, 0);
                    add(soffset, UseRole::Other, 0);
                    if name.contains("_store_")
                        && let Some(d) = data
                    {
                        add(d, UseRole::Other, 0);
                    }
                }
                Fields::Vintrp { src, .. } => add(src, UseRole::VintrpSrc, 0),
                Fields::Ds { addr, data, .. } => {
                    if let Some(a) = addr {
                        add(a, UseRole::DsAddr, 0);
                    }
                    for (idx, d) in data.iter().enumerate() {
                        add(d, UseRole::DsData, idx);
                    }
                }
                Fields::Buffer { data, addr, rsrc, soffset, .. } => {
                    add(addr, UseRole::Other, 0);
                    add(rsrc, UseRole::Other, 0);
                    add(soffset, UseRole::Other, 0);
                    if (name.contains("_store_") || name.contains("_atomic_"))
                        && let Some(d) = data
                    {
                        add(d, UseRole::Other, 0);
                    }
                }
                Fields::Image { data, addr, rsrc, sampler, .. } => {
                    for (idx, a) in addr.iter().enumerate() {
                        add(a, UseRole::ImgAddr, idx);
                    }
                    add(rsrc, UseRole::Other, 0);
                    if let Some(s) = sampler {
                        add(s, UseRole::Other, 0);
                    }
                    if name.starts_with("image_store") || name.starts_with("image_atomic") {
                        add(data, UseRole::Other, 0);
                    }
                }
                Fields::Flat { addr, data, saddr, .. } => {
                    if let Some(a) = addr {
                        add(a, UseRole::Other, 0);
                    }
                    if let Some(sa) = saddr {
                        add(sa, UseRole::Other, 0);
                    }
                    if (name.contains("_store_") || name.contains("_atomic_"))
                        && let Some(d) = data
                    {
                        add(d, UseRole::Other, 0);
                    }
                }
                Fields::Exp { src, .. } => {
                    for (ch, s) in src.iter().enumerate() {
                        if let Some(op) = s {
                            add(op, UseRole::Other, ch);
                        }
                    }
                }
                Fields::Sopp { .. } => {}
            }
        }
    }
    (uses, defs, phis)
}

fn descriptor_entry(src: &Source, scalar: &FxHashMap<Site, Address>) -> Option<(usize, u32)> {
    let Source::Loaded { load, first } = src else {
        return None;
    };
    let a = scalar.get(load).filter(|a| a.dynamic.is_none())?;
    Some((a.param, a.offset.wrapping_add(4 * u32::from(*first))))
}

fn descriptors_match(a: &Source, b: &Source, scalar: &FxHashMap<Site, Address>) -> bool {
    if a == b {
        return true;
    }
    matches!(
        (descriptor_entry(a, scalar), descriptor_entry(b, scalar)),
        (Some(ea), Some(eb)) if ea == eb
    )
}

fn passthrough_outputs(inst: &Inst, role: UseRole, op_idx: usize) -> Option<Vec<Value>> {
    let name = inst.name();
    let dst_vals = || {
        inst.writes
            .iter()
            .filter(|(r, _)| *r != Reg::Scc)
            .map(|&(_, v)| v)
            .collect()
    };
    match name {
        "v_mov_b32" if role == UseRole::ValuSrc && op_idx == 0 => {
            if let Fields::Valu(v) = &inst.fields
                && v.sdwa.is_none()
                && !v.clamp
                && v.omod == 0
            {
                return Some(dst_vals());
            }
        }
        "v_cndmask_b32" if role == UseRole::ValuSrc && (op_idx == 0 || op_idx == 1) => {
            if let Fields::Valu(v) = &inst.fields
                && v.sdwa.is_none()
                && !v.clamp
                && v.omod == 0
            {
                return Some(dst_vals());
            }
        }
        "s_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32" | "v_writelane_b32"
            if op_idx == 0 && matches!(role, UseRole::ValuSrc | UseRole::SopSrc) =>
        {
            return Some(dst_vals());
        }
        "s_cselect_b32" | "s_cmov_b32"
            if role == UseRole::SopSrc && (op_idx == 0 || op_idx == 1) =>
        {
            return Some(dst_vals());
        }
        "v_permlane16_b32" | "v_permlanex16_b32"
            if role == UseRole::ValuSrc && op_idx == 0 =>
        {
            return Some(dst_vals());
        }
        "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32"
            if role == UseRole::DsData && op_idx == 0 =>
        {
            return Some(dst_vals());
        }
        "v_swap_b32" if matches!(role, UseRole::ValuSrc | UseRole::ValuDstAcc) => {
            return Some(dst_vals());
        }
        _ => {}
    }
    None
}

/// True iff every reachable use of `inst`'s loaded VGPRs is strictly a float
/// operation (or `v_and_b32(_, 0x7fff_ffff)` `fabs` without integer consumers).
fn load_uses_proven_float(
    p: &Program,
    uses: &FxHashMap<Value, Vec<UseSite>>,
    inst: &Inst,
    d16: bool,
) -> bool {
    let start_vals: Vec<Value> = inst
        .writes
        .iter()
        .filter(|(r, _)| matches!(r, Reg::V(_)))
        .map(|&(_, v)| v)
        .collect();
    if start_vals.is_empty()
        || start_vals
            .iter()
            .all(|v| uses.get(v).is_none_or(Vec::is_empty))
    {
        // Dead load with no consumers at all.
        return true;
    }

    let mut visited: FxHashSet<Value> = FxHashSet::default();
    let mut stack = start_vals;
    let mut saw_float = false;

    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        if visited.len() > 256 {
            return false;
        }
        let Some(ulist) = uses.get(&v) else {
            continue;
        };
        for &u in ulist {
            if let Some(pi) = u.phi_idx {
                stack.push(p.blocks[u.block].phis[pi].value);
                continue;
            }
            let Some(ii) = u.inst_idx else {
                return false;
            };
            let user = &p.blocks[u.block].insts[ii];
            let name = user.name();

            // Check passthrough copies / selects / lane shuffles first.
            if let Some(next) = passthrough_outputs(user, u.role, u.op_idx) {
                stack.extend(next);
                continue;
            }

            match u.role {
                UseRole::ValuSrc | UseRole::ValuDstAcc => {
                    let Fields::Valu(val) = &user.fields else {
                        return false;
                    };
                    if val.sdwa.is_some() {
                        return false;
                    }
                    // Float output modifiers (`clamp` or `omod`) on mov/cndmask force float semantics.
                    if matches!(name, "v_mov_b32" | "v_cndmask_b32")
                        && (val.clamp || val.omod != 0)
                        && u.op_idx < if name == "v_mov_b32" { 1 } else { 2 }
                    {
                        saw_float = true;
                        continue;
                    }
                    // Mixed-precision FMA: check whether this operand is read as f16 or f32.
                    if matches!(name, "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16") {
                        let as_f16 = (val.opsel_hi >> u.op_idx) & 1 != 0;
                        if as_f16 == d16 {
                            saw_float = true;
                            continue;
                        }
                        return false;
                    }
                    if !d16 && is_non_dst_float_f32_consumer(name, u.op_idx) {
                        saw_float = true;
                        continue;
                    }
                    if d16 && is_f16_consumer(name, u.op_idx) {
                        saw_float = true;
                        continue;
                    }
                    // BIT_FMASK_ONLY: `v_and_b32(x, 0x7fff_ffff)` is `fabs` on float textures
                    // (verified 100% float across all 617 sites in shaders.rpf). Reject if its
                    // result directly feeds an integer/bitwise instruction.
                    if !d16 && name == "v_and_b32" {
                        let other = val
                            .src
                            .iter()
                            .enumerate()
                            .find(|(idx, _)| *idx != u.op_idx)
                            .and_then(|(_, op)| op_const(op));
                        if other == Some(0x7fff_ffff) {
                            let dst_int = user
                                .writes
                                .iter()
                                .filter(|(r, _)| *r != Reg::Scc)
                                .any(|&(_, dv)| {
                                    uses.get(&dv).is_some_and(|dus| {
                                        dus.iter().any(|du| {
                                            du.inst_idx.is_some_and(|dii| {
                                                is_definite_int_or_bit_op(
                                                    p.blocks[du.block].insts[dii].name(),
                                                )
                                            })
                                        })
                                    })
                                });
                            if !dst_int {
                                saw_float = true;
                                continue;
                            }
                        }
                    }
                    // Packed d16 high-half extraction (`v_lshrrev_b32(..., 16)` -> f16 op).
                    if d16 && matches!(name, "v_lshrrev_b32" | "v_lshr_b32") {
                        let other = val
                            .src
                            .iter()
                            .enumerate()
                            .find(|(idx, _)| *idx != u.op_idx)
                            .and_then(|(_, op)| op_const(op));
                        if other == Some(16) {
                            let dst = user
                                .writes
                                .iter()
                                .find(|(r, _)| *r != Reg::Scc)
                                .map(|&(_, dv)| dv);
                            let all_f16 = dst.is_some_and(|dv| {
                                uses.get(&dv).is_some_and(|dus| {
                                    !dus.is_empty()
                                        && dus.iter().all(|du| {
                                            du.inst_idx.is_some_and(|dii| {
                                                let dname = p.blocks[du.block].insts[dii].name();
                                                is_f16_consumer(dname, du.op_idx)
                                            })
                                        })
                                })
                            });
                            if all_f16 {
                                saw_float = true;
                                continue;
                            }
                        }
                    }
                    return false;
                }
                UseRole::ImgAddr => {
                    // Sample / gather / LOD coordinates are floats (except the `_o` offset word 0).
                    if !d16
                        && (name.starts_with("image_sample")
                            || name.starts_with("image_gather4")
                            || name == "image_get_lod")
                        && (!name.ends_with("_o") || u.op_idx > 0)
                    {
                        saw_float = true;
                        continue;
                    }
                    return false;
                }
                UseRole::VintrpSrc => {
                    if !d16 && matches!(name, "v_interp_p1_f32" | "v_interp_p2_f32") {
                        saw_float = true;
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
    }
    saw_float
}

/// True iff every enabled channel of an `image_store` comes strictly from float
/// ALU or non-zero inline float constants (never `0`, never passthrough, never
/// integer/bitwise).
fn store_producers_proven_float(
    p: &Program,
    defs: &FxHashMap<Value, Site>,
    phis: &FxHashMap<Value, (usize, usize)>,
    inst: &Inst,
    dmask: u8,
    d16: bool,
) -> bool {
    let Fields::Image { data, .. } = &inst.fields else {
        return false;
    };
    let Operand::Vector { reg, .. } = *data else {
        return false;
    };
    let enabled = dmask.count_ones() as u8;
    if enabled == 0 {
        return false;
    }
    let n_regs = if d16 { enabled.div_ceil(2) } else { enabled };
    let mut stack = Vec::with_capacity(usize::from(n_regs));
    for r in 0..n_regs {
        let Some(v) = inst.read(Reg::V(reg + r)) else {
            return false;
        };
        stack.push(v);
    }

    let mut visited: FxHashSet<Value> = FxHashSet::default();
    let mut saw_float = false;

    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        if visited.len() > 128 {
            return false;
        }
        if let Some(&(b, pi)) = phis.get(&v) {
            for &a in &p.blocks[b].phis[pi].args {
                stack.push(a);
            }
            continue;
        }
        let Some(&(b, ii)) = defs.get(&v) else {
            // Shader input VGPR: format unknown.
            return false;
        };
        let def = &p.blocks[b].insts[ii];
        let name = def.name();

        match name {
            "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32"
            | "v_permlane16_b32" | "v_permlanex16_b32" => {
                if let Fields::Valu(val) = &def.fields {
                    if val.sdwa.is_some() {
                        return false;
                    }
                    if val.clamp || val.omod != 0 {
                        saw_float = true;
                        continue;
                    }
                }
                let op = match &def.fields {
                    Fields::Valu(val) => val.src.first(),
                    Fields::Sop { src, .. } => src.first(),
                    _ => None,
                };
                let Some(op) = op else {
                    return false;
                };
                if !d16 && is_inline_float_const(op) {
                    saw_float = true;
                    continue;
                }
                if op_const(op).is_some() {
                    // Constant 0 or integer/literal constant: ambiguous, use Tier 2.
                    return false;
                }
                let vals = collect_operand_values(def, op);
                if vals.is_empty() {
                    return false;
                }
                stack.extend(vals);
                continue;
            }
            "v_cndmask_b32" | "s_cselect_b32" => {
                if let Fields::Valu(val) = &def.fields {
                    if val.sdwa.is_some() {
                        return false;
                    }
                    if val.clamp || val.omod != 0 {
                        saw_float = true;
                        continue;
                    }
                }
                let srcs = match &def.fields {
                    Fields::Valu(val) => &val.src[..val.src.len().min(2)],
                    Fields::Sop { src, .. } => &src[..src.len().min(2)],
                    _ => &[],
                };
                if srcs.len() < 2 {
                    return false;
                }
                for op in srcs {
                    if !d16 && is_inline_float_const(op) {
                        saw_float = true;
                    } else if op_const(op).is_some() {
                        return false;
                    } else {
                        let vals = collect_operand_values(def, op);
                        if vals.is_empty() {
                            return false;
                        }
                        stack.extend(vals);
                    }
                }
                continue;
            }
            _ => {}
        }

        if !d16 {
            if name.starts_with("image_sample")
                || name == "image_get_lod"
                || matches!(
                    name,
                    "v_interp_p1_f32"
                        | "v_interp_p2_f32"
                        | "v_interp_p1ll_f16"
                        | "v_interp_p1lv_f16"
                        | "v_interp_p2_f16"
                )
                || is_f32_producer_alu(name)
            {
                saw_float = true;
                continue;
            }
            return false;
        } else {
            if is_f16_producer_alu(name) {
                saw_float = true;
                continue;
            }
            return false;
        }
    }
    saw_float
}

impl ImageAnalysis {
    pub(super) fn compute(
        x: &Parts,
        scalar: &FxHashMap<Site, Address>,
        descriptors: &FxHashMap<(Site, bool), &Source>,
    ) -> Self {
        let mut any_atomic_descs: Vec<&Source> = Vec::new();
        let mut umax64_descs: Vec<&Source> = Vec::new();
        let mut targets: Vec<(Site, bool, bool, u8, bool)> = Vec::new();

        for (b, block) in x.p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let Fields::Image { dmask, d16, a16, .. } = inst.fields else {
                    continue;
                };
                let site = (b, i);
                let name = inst.name();
                if name.starts_with("image_atomic_") {
                    if let Some(&src) = descriptors.get(&(site, false)) {
                        any_atomic_descs.push(src);
                        if name == "image_atomic_umax" && dmask == 3 && !d16 && !a16 {
                            umax64_descs.push(src);
                        }
                    }
                } else if matches!(name, "image_load" | "image_load_mip") {
                    let eff_dmask = if dmask == 0 { 1 } else { dmask };
                    targets.push((site, false, name == "image_load_mip", eff_dmask, d16));
                } else if name == "image_store" {
                    targets.push((site, true, false, dmask, d16));
                } else if name.starts_with("image_gather4") {
                    let eff_dmask = if dmask == 0 { 1 } else { dmask };
                    targets.push((site, false, true, eff_dmask, d16));
                }
            }
        }

        if targets.is_empty() {
            return Self::default();
        }

        let (uses, defs, phis) = build_def_use(x.p);
        let mut tiers = FxHashMap::with_capacity_and_hasher(targets.len(), Default::default());

        for (site, is_store, no_direct_uint, dmask, d16) in targets {
            let Some(&src) = descriptors.get(&(site, false)) else {
                continue;
            };
            let inst = &x.p.blocks[site.0].insts[site.1];
            let shares_umax64 = !no_direct_uint
                && !d16
                && umax64_descs
                    .iter()
                    .any(|&a| descriptors_match(src, a, scalar));
            let shares_any_atomic = any_atomic_descs
                .iter()
                .any(|&a| descriptors_match(src, a, scalar));

            let tier = if shares_umax64 {
                ImageValueTier::DirectUint
            } else if shares_any_atomic {
                ImageValueTier::Dispatch
            } else if is_store {
                if store_producers_proven_float(x.p, &defs, &phis, inst, dmask, d16) {
                    ImageValueTier::Float
                } else {
                    ImageValueTier::Dispatch
                }
            } else if load_uses_proven_float(x.p, &uses, inst, d16) {
                ImageValueTier::Float
            } else {
                ImageValueTier::Dispatch
            };
            tiers.insert(site, tier);
        }

        Self { tiers }
    }

    pub(super) fn tier(&self, site: Site) -> ImageValueTier {
        match self.tiers.get(&site) {
            Some(&tier) => tier,
            None => {
                note_float_fallback("image site missing from ImageAnalysis", site);
                ImageValueTier::Float
            }
        }
    }
}

impl<'a> Lower<'a> {
    pub(super) fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let sampler = self.descriptors.get(&((b, i), true)).copied();
        let Some(source @ Source::Phi { .. }) =
            sampler.filter(|s| Self::immediate_sampler_choice(s, 8))
        else {
            return self.image_with_sampler(inst, b, i, sampler);
        };

        // Sample with each static binding on the original lanes so implicit
        // derivatives agree. The SGPR joins select the texel after the reads.
        let mut choices = Vec::new();
        let selected = self.sampler_choice(source, &mut choices)?;
        let (first, rest) = choices
            .split_first()
            .ok_or("a sampler choice without samplers")?;
        self.image_with_sampler(inst, b, i, Some(first))?;
        for (index, choice) in rest.iter().enumerate() {
            let prior = inst
                .writes
                .iter()
                .map(|&(_, v)| self.i32_of(v))
                .collect::<Result<Vec<_>, _>>()?;
            self.image_with_sampler(inst, b, i, Some(choice))?;
            let index = self.s.m.i32(index as u32 + 1);
            let chosen = self.s.m.cmp(self.cur, pred::EQ, selected, index);
            for (&(_, v), prior) in inst.writes.iter().zip(prior) {
                let texel = self.i32_of(v)?;
                let result = self.s.m.select(self.cur, chosen, texel, prior);
                self.vals.insert(v, Val::I32(result));
            }
        }
        Ok(())
    }

    fn immediate_sampler_choice(src: &Source, depth: u8) -> bool {
        match src {
            Source::Constant(words) => words.len() == 4,
            Source::Phi { args, .. } if depth > 0 => {
                args.iter().all(|s| Self::immediate_sampler_choice(s, depth - 1))
            }
            _ => false,
        }
    }

    fn sampler_choice(&mut self, src: &'a Source, choices: &mut Vec<&'a Source>) -> Result<V, Why> {
        let Source::Phi { block, args } = src else {
            let index = choices.iter().position(|&s| s == src).unwrap_or_else(|| {
                choices.push(src);
                choices.len() - 1
            });
            return Ok(self.s.m.i32(index as u32));
        };
        const WHY: Why = "a sampler chosen by control flow";
        let mut incoming = Vec::new();
        for (&pred, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
            if self.block[pred].is_none() {
                continue;
            }
            let at = self
                .edges
                .get(&(pred, *block))
                .copied()
                .or(self.tail[pred])
                .ok_or(WHY)?;
            incoming.push((self.sampler_choice(arg, choices)?, at));
        }
        let join = self.block[*block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// Raster ordering serializes fragments at the same screen pixel.
    /// It can implement a texture atomic only when the texel is that pixel.
    pub(super) fn pixel_texel(&self, inst: &Inst, coords: &[u8]) -> bool {
        self.s.pixel && coords.len() == 2 && coords.iter().enumerate().all(|(axis, &reg)| {
            let Some(value) = inst.read(Reg::V(reg)) else { return false };
            let Some((block, index, def)) = self.x.p.blocks.iter().enumerate().find_map(|(b, block)| {
                block.insts.iter().enumerate().find(|(_, i)| i.write(Reg::V(reg)) == Some(value))
                    .map(|(i, inst)| (b, i, inst))
            }) else { return false };
            let Fields::Valu(op) = &def.fields else { return false };
            let [Operand::Vector { reg, .. }] = op.src.as_slice() else { return false };
            def.name() == "v_cvt_u32_f32"
                && self.x.st.guards[block][index].is_none()
                && op.abs == 0 && op.neg == 0 && !op.clamp && op.omod == 0
                && op.sdwa.is_none() && op.dpp.is_none()
                && self.x.io.inputs.iter().any(|&(v, input)| {
                    input == Input::Position(axis as u8) && def.read(Reg::V(*reg)) == Some(v)
                })
        })
    }

    /// Whether `inst` is a 64-bit `image_atomic_umax` into the 2D texel under the pixel: the
    /// one form [`Self::pixel_texel_umax64`] can serve. Every other image atomic is native.
    pub(super) fn screen_texel_umax64(&self, inst: &Inst) -> bool {
        let Fields::Image { addr, dmask: 3, dim: 1, a16: false, d16: false, .. } = &inst.fields else {
            return false;
        };
        let regs: Vec<u8> = addr.iter().flat_map(|a| match *a {
            Operand::Vector { reg, dwords } => (0..dwords).map(|k| reg + k).collect(),
            _ => Vec::new(),
        }).collect();
        inst.name() == "image_atomic_umax" && self.pixel_texel(inst, &regs)
    }

    /// Whether every screen-texel 64-bit max returning nothing takes the host's native 64-bit
    /// texture atomic instead of [`Self::pixel_texel_umax64`] (W12-35,
    /// [`super::super::apple9_atomic64_no_rov`]). The ordered read, compare and write is not
    /// atomic, so it must not share a program with a native atomic: any view may alias any
    /// other, and every other image atomic (a max into a neighbour's texel, an add, a compare
    /// exchange) is native. So the program goes native as a whole unless a screen-texel max
    /// returns its old value (Apple9's 64-bit texture max returns nothing, so that one keeps
    /// every screen-texel max ordered) or it is a POPS program (its handles carry raster order).
    /// Plain reads, writes and samples do not matter: outside POPS their handles are unordered
    /// against another fragment's max, as on the console, and one fragment keeps program order.
    pub(super) fn native_umax64(&self) -> bool {
        super::super::apple9_atomic64_no_rov()
            && !self.pops
            && !self.x.p.blocks.iter().flat_map(|block| &block.insts).any(|inst| {
                matches!(&inst.fields, Fields::Image { cache, .. } if cache.glc)
                    && self.screen_texel_umax64(inst)
            })
    }

    /// An RG32Uint rasterizer-ordered view keeps the read, compare and write
    /// together for each raster pixel. Return the bits from before the max.
    pub(super) fn pixel_texel_umax64(&mut self, h: V, coords: &[V], value: V) -> V {
        self.s.flags |= flags::INT64 | flags::TYPED_UAV_LOADS | flags::ROVS;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let u = self.s.m.undef(i32t);
        let res = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let mut load_args = vec![h, u];
        load_args.extend(coords);
        load_args.extend([u; 3]);
        let loaded = self.s.op(c, "textureLoad.i32", Attr::ReadOnly, res, 66, &load_args);
        let lo = self.s.m.extract(c, loaded, 0);
        let hi = self.s.m.extract(c, loaded, 1);
        let old = self.join64(lo, hi);
        let greater = self.s.m.cmp(c, pred::IUGT, value, old);
        let at = self.begin_guarded(Some(greater));
        let (lo, hi) = self.split64(value);
        let mut args = vec![h];
        args.extend(coords);
        let mask = self.s.m.i8(0xF);
        args.extend([lo, hi, lo, hi, mask]);
        self.s.op(self.cur, "textureStore.i32", Attr::NoUnwind, self.s.t.void, 67, &args);
        self.end_guarded(at, &[]);
        old
    }

    pub(super) fn image_tier(&mut self, site: Site) -> ImageValueTier {
        if self.image_tiers.is_none() {
            self.image_tiers = Some(ImageAnalysis::compute(
                self.x,
                &self.scalar,
                &self.descriptors,
            ));
        }
        self.image_tiers
            .as_ref()
            .expect("initialized")
            .tier(site)
    }

    /// Reads the [`super::shader::SLOT_STRIDES`] metadata word for `src` (at
    /// heap slot `index`), cached per IR block `ir_block` on its dominating
    /// top-level spine so repeated Tier-2 accesses or null checks on the same
    /// descriptor in one IR block emit a single scalar load across `join_bb`
    /// splits.
    pub(super) fn cached_view_word(&mut self, ir_block: usize, src: &Source, index: V) -> V {
        if let Some(&(_, _, word)) = self
            .view_words
            .iter()
            .find(|(blk, s, _)| *blk == ir_block && descriptors_match(s, src, &self.scalar))
        {
            return word;
        }
        let clamped = self.clamp_view_word_index(index);
        let word = self.view_word(clamped);
        self.view_words.push((ir_block, src.clone(), word));
        word
    }

    pub(super) fn source_is_nonuniform(&self, src: &Source) -> bool {
        match src {
            Source::Loaded { load, .. } => self.x.res.waterfall.loads.contains(load),
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => true,
            _ => false,
        }
    }

    pub(super) fn effective_image_props0(&self, props0: u32) -> u32 {
        if self.pops && props0 & 0x1000 != 0 {
            props0 | 0x2000
        } else {
            props0
        }
    }

    fn texture_typed_handle(
        &mut self,
        index: V,
        src: &Source,
        props0: u32,
        component: u32,
    ) -> V {
        let nonuniform = self.source_is_nonuniform(src);
        let eff_props0 = self.effective_image_props0(props0);
        self.s
            .heap_handle_typed(self.cur, index, nonuniform, (eff_props0, component))
    }

    /// Computes `(is_int, is_signed)` from `SLOT_STRIDES[index]` in `self.cur`,
    /// reusing the cached `SLOT_STRIDES` word for `(ir_block, src)`.
    fn view_int_flags(&mut self, ir_block: usize, src: &Source, index: V) -> (V, V) {
        let word = self.cached_view_word(ir_block, src, index);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let int_bit = self.s.m.i32(VIEW_INTEGER);
        let signed_bit = self.s.m.i32(VIEW_SIGNED);
        let int_m = self.s.m.bin(c, Bin::And, word, int_bit);
        let is_int = self.s.m.cmp(c, pred::NE, int_m, zero);
        let signed_m = self.s.m.bin(c, Bin::And, word, signed_bit);
        let is_signed = self.s.m.cmp(c, pred::NE, signed_m, zero);
        (is_int, is_signed)
    }

    /// Converts extracted channel values (`f32` when `!is_int`, `i32` when
    /// `is_int`) into packed `i32` VGPRs (`d16` packs two 16-bit halves per
    /// VGPR).
    pub(super) fn pack_image_results(
        &mut self,
        raw: &[V],
        d16: bool,
        is_int: bool,
    ) -> Vec<V> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let mask16 = d16.then(|| self.s.m.i32(0xFFFF));
        let mut xs: Vec<V> = raw
            .iter()
            .map(|&x| {
                if d16 {
                    if is_int {
                        self.s.m.bin(c, Bin::And, x, mask16.expect("mask16"))
                    } else {
                        self.s
                            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[x])
                    }
                } else if is_int {
                    x
                } else {
                    self.as_int(x)
                }
            })
            .collect();
        if d16 {
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        xs
    }

    /// Emits a `textureLoad.{f32,i32}` in `self.cur` and returns packed `i32` VGPR values.
    pub(super) fn emit_texture_load(
        &mut self,
        h: V,
        mip: V,
        cs: &[V],
        channels: &[u32],
        d16: bool,
        is_int: bool,
    ) -> Vec<V> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let iu = self.s.m.undef(i32t);
        let mut args = vec![h, mip];
        args.extend(cs);
        args.extend([iu, iu, iu]);
        let r = if is_int {
            let res = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            self.s
                .op(c, "textureLoad.i32", Attr::ReadOnly, res, 66, &args)
        } else {
            self.s
                .op(c, "textureLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 66, &args)
        };
        let raw: Vec<V> = channels
            .iter()
            .map(|&ch| self.s.m.extract(c, r, ch))
            .collect();
        self.pack_image_results(&raw, d16, is_int)
    }

    /// Emits four 2D `textureLoad.{f32,i32}` calls for explicit-mip gather
    /// (`image_gather4_l` / `image_gather4_l_o`) and returns 4 packed `i32` VGPR values.
    pub(super) fn emit_gather_level_loads(
        &mut self,
        h: V,
        mip: V,
        texels: [(V, V); 4],
        ch: u32,
        d16: bool,
        is_int: bool,
    ) -> Vec<V> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let iu = self.s.m.undef(i32t);
        let res_i32 = is_int.then(|| self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]));
        let mut raw = Vec::with_capacity(4);
        for (x, y) in texels {
            let r = if let Some(res) = res_i32 {
                self.s.op(
                    c,
                    "textureLoad.i32",
                    Attr::ReadOnly,
                    res,
                    66,
                    &[h, mip, x, y, iu, iu, iu, iu],
                )
            } else {
                self.s.op(
                    c,
                    "textureLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    66,
                    &[h, mip, x, y, iu, iu, iu, iu],
                )
            };
            raw.push(self.s.m.extract(c, r, ch));
        }
        self.pack_image_results(&raw, d16, is_int)
    }

    /// Emits `textureGather.{f32,i32}` (opcode 73) in `self.cur` and returns packed `i32` VGPR values.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_texture_gather(
        &mut self,
        h: V,
        sh: V,
        cs: &[V],
        os: &[V],
        ch: u32,
        d16: bool,
        is_int: bool,
    ) -> Vec<V> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let mut args = vec![h, sh];
        args.extend(cs);
        args.extend(&os[..2]);
        args.push(self.s.m.i32(ch));
        let r = if is_int {
            let res = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            self.s
                .op(c, "textureGather.i32", Attr::ReadOnly, res, 73, &args)
        } else {
            self.s
                .op(c, "textureGather.f32", Attr::ReadOnly, self.s.t.res_ret, 73, &args)
        };
        let raw: Vec<V> = (0..4u32).map(|k| self.s.m.extract(c, r, k)).collect();
        self.pack_image_results(&raw, d16, is_int)
    }

    /// 3-way `SLOT_STRIDES` dispatch (`FLOAT 0x409` / `UINT 0x405` / `SINT 0x404`)
    /// for Tier 2 `image_load*` and `image_gather4*`, merging the resulting
    /// `i32` VGPRs via PHI at `join`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_image_read<F>(
        &mut self,
        inst: &Inst,
        site: Site,
        reg: u8,
        guard: Option<V>,
        src: &Source,
        props0: u32,
        h_float: V,
        index: V,
        mut emit: F,
    ) where
        F: FnMut(&mut Self, V, bool) -> Vec<V>,
    {
        let (is_int, is_signed) = self.view_int_flags(site.0, src, index);
        let float_bb = self.s.m.new_block();
        let int_bb = self.s.m.new_block();
        let uint_bb = self.s.m.new_block();
        let sint_bb = self.s.m.new_block();
        let join_bb = self.s.m.new_block();

        self.s
            .m
            .terminate(self.cur, Term::CondBr(is_int, int_bb, float_bb));
        self.s
            .m
            .terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));

        self.cur = float_bb;
        let xs_float = emit(self, h_float, false);
        let float_end = self.cur;
        self.s.m.terminate(float_end, Term::Br(join_bb));

        self.cur = uint_bb;
        let h_uint = self.texture_typed_handle(index, src, props0, 0x405);
        let xs_uint = emit(self, h_uint, true);
        let uint_end = self.cur;
        self.s.m.terminate(uint_end, Term::Br(join_bb));

        self.cur = sint_bb;
        let h_sint = self.texture_typed_handle(index, src, props0, 0x404);
        let xs_sint = emit(self, h_sint, true);
        let sint_end = self.cur;
        self.s.m.terminate(sint_end, Term::Br(join_bb));

        self.cur = join_bb;
        let i32t = self.s.t.i32;
        for k in 0..xs_float.len() {
            let phi = self.s.m.phi(join_bb, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (xs_float[k], float_end),
                    (xs_uint[k], uint_end),
                    (xs_sint[k], sint_end),
                ],
            );
            self.write(inst, Reg::V(reg + k as u8), phi, guard);
        }
    }

    fn emit_float_store_values(
        &mut self,
        channels: &[Option<(Value, bool)>; 4],
        d16: bool,
    ) -> Result<Vec<V>, Why> {
        let mut vals = Vec::with_capacity(4);
        for slot in channels {
            let Some((v, high_half)) = *slot else {
                vals.push(self.s.m.f32(0));
                continue;
            };
            let value = if d16 {
                let mut x = self.i32_of(v)?;
                if high_half {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                }
                let f32t = self.s.t.f32;
                self.s
                    .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
            } else {
                self.float_of(v)?
            };
            vals.push(if super::super::nan_guard() {
                self.s.m.made_nan_to_zero_f32(self.cur, value)
            } else {
                value
            });
        }
        Ok(vals)
    }

    fn emit_int_store_values(
        &mut self,
        channels: &[Option<(Value, bool)>; 4],
        d16: bool,
        signed: bool,
    ) -> Result<Vec<V>, Why> {
        let c = self.cur;
        let mut vals = Vec::with_capacity(4);
        for slot in channels {
            let Some((v, high_half)) = *slot else {
                vals.push(self.s.m.i32(0));
                continue;
            };
            let mut x = self.i32_of(v)?;
            if d16 {
                let k16 = self.s.m.i32(16);
                if high_half {
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                if signed {
                    let sh = self.s.m.bin(c, Bin::Shl, x, k16);
                    x = self.s.m.bin(c, Bin::AShr, sh, k16);
                } else {
                    let mask = self.s.m.i32(0xFFFF);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                }
            }
            vals.push(x);
        }
        Ok(vals)
    }

    fn emit_texture_store_call(&mut self, h: V, cs: &[V], vals: &[V], is_int: bool) {
        let mut args = vec![h];
        args.extend(cs);
        args.extend(vals);
        args.push(self.s.m.i8(0xF));
        let void = self.s.t.void;
        let op = if is_int {
            "textureStore.i32"
        } else {
            "textureStore.f32"
        };
        self.s.op(self.cur, op, Attr::NoUnwind, void, 67, &args);
    }

    /// Lowers `image_store` using Tier 0 (direct `.f32`), Tier 1 (direct
    /// `UINT` `.i32`), or Tier 2 (3-way `SLOT_STRIDES` `FLOAT`/`UINT`/`SINT`
    /// dispatch). Supports all `dmask` `0x1..=0xF` with zero `nan_guard` on
    /// integer paths and `0` for disabled channels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_image_store(
        &mut self,
        inst: &Inst,
        site: Site,
        src: &Source,
        props: (u32, u32),
        data: &Operand,
        dmask: u8,
        d16: bool,
        cs: &[V],
        guard: Option<V>,
        tier: ImageValueTier,
    ) -> Result<(), Why> {
        let Operand::Vector { reg, .. } = *data else {
            return Err("image store data");
        };
        let mut channels: [Option<(Value, bool)>; 4] = [None; 4];
        let mut n = 0u8;
        for (k, slot) in channels.iter_mut().enumerate() {
            if (dmask >> k) & 1 == 0 {
                continue;
            }
            let r = if d16 { n / 2 } else { n };
            let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
            *slot = Some((v, d16 && (n % 2 == 1)));
            n += 1;
        }

        match tier {
            ImageValueTier::Float => {
                let vals = self.emit_float_store_values(&channels, d16)?;
                let h = self.handle(site, src, false, props)?;
                let at = self.begin_guarded(guard);
                self.emit_texture_store_call(h, cs, &vals, false);
                self.end_guarded(at, &[]);
                Ok(())
            }
            ImageValueTier::DirectUint => {
                let vals = self.emit_int_store_values(&channels, d16, false)?;
                let h = self.handle(site, src, false, (props.0, 0x405))?;
                let at = self.begin_guarded(guard);
                self.emit_texture_store_call(h, cs, &vals, true);
                self.end_guarded(at, &[]);
                Ok(())
            }
            ImageValueTier::Dispatch => {
                let h_float = self.handle(site, src, false, props)?;
                let Some(&index) = self.s.texture_index.get(&h_float) else {
                    note_float_fallback("image_store missing texture_index", site);
                    let vals = self.emit_float_store_values(&channels, d16)?;
                    let at = self.begin_guarded(guard);
                    self.emit_texture_store_call(h_float, cs, &vals, false);
                    self.end_guarded(at, &[]);
                    return Ok(());
                };
                let (is_int, is_signed) = self.view_int_flags(site.0, src, index);
                let at = self.begin_guarded(guard);

                let float_bb = self.s.m.new_block();
                let int_bb = self.s.m.new_block();
                let uint_bb = self.s.m.new_block();
                let sint_bb = self.s.m.new_block();
                let join_bb = self.s.m.new_block();

                self.s
                    .m
                    .terminate(self.cur, Term::CondBr(is_int, int_bb, float_bb));
                self.s
                    .m
                    .terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));

                self.cur = float_bb;
                let fvals = self.emit_float_store_values(&channels, d16)?;
                self.emit_texture_store_call(h_float, cs, &fvals, false);
                self.s.m.terminate(self.cur, Term::Br(join_bb));

                self.cur = uint_bb;
                let h_uint = self.texture_typed_handle(index, src, props.0, 0x405);
                let uvals = self.emit_int_store_values(&channels, d16, false)?;
                self.emit_texture_store_call(h_uint, cs, &uvals, true);
                self.s.m.terminate(self.cur, Term::Br(join_bb));

                self.cur = sint_bb;
                let h_sint = self.texture_typed_handle(index, src, props.0, 0x404);
                let svals = self.emit_int_store_values(&channels, d16, true)?;
                self.emit_texture_store_call(h_sint, cs, &svals, true);
                self.s.m.terminate(self.cur, Term::Br(join_bb));

                self.cur = join_bb;
                self.end_guarded(at, &[]);
                Ok(())
            }
        }
    }
}
