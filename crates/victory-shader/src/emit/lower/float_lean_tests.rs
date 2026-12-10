//! `VICTORY_FLOAT_LEAN` facts. The program tests are the Z3 counterexamples of
//! `ergo-wave/d-veha5-float-lean/formal/` (`out/float_lean.txt`): each one made the first port
//! (1c59edfd) drop a fixup that changes a result.

use super::*;
use crate::ir;

const S_ENDPGM: u32 = 0xBF81_0000;
const ZERO: u16 = 128;
const ONE: u16 = 242;
const MINUS_ONE: u16 = 243;
const MINUS_TWO: u16 = 245;
const VCC: u8 = 106;
const EXEC_LO: u8 = 126;
const LITERAL: u16 = 255;
const PLUS_INF: u32 = 0x7F80_0000;

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// VOP1 `op vdst, src0`.
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOPC `op vcc, src0, vsrc1`.
const fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (op as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `op vdst, src0, src1` with `abs`, `neg` (bit k: source k) and `clamp`.
const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, abs: u8, neg: u8, clamp: bool) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (clamp as u32) << 15 | (abs as u32 & 7) << 8 | vdst as u32,
        (neg as u32 & 7) << 29 | (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9,
    ]
}

/// SOP1 `op sdst, ssrc0`.
const fn sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | ssrc0 as u32
}

/// VOP3B `op vdst, sdst, src0, src1, src2` with `clamp`.
const fn vop3b(op: u16, vdst: u8, sdst: u8, src: [u16; 3], clamp: bool) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (clamp as u32) << 15 | (sdst as u32) << 8 | vdst as u32,
        (src[0] as u32 & 0x1FF) | (src[1] as u32 & 0x1FF) << 9 | (src[2] as u32 & 0x1FF) << 18,
    ]
}

const S_MOV_B32: u8 = 0x03;
const S_AND_SAVEEXEC_B32: u8 = 0x3C;
const V_MOV_B32: u16 = 0x01;
const V_CNDMASK_B32: u8 = 0x01;
const V_CVT_F16_F32: u16 = 0x0A;
const V_RSQ_F32: u16 = 0x2E;
const V_DIV_SCALE_F32: u16 = 0x16D;
const V_CVT_F32_I32: u16 = 0x05;
const V_CVT_I32_F32: u16 = 0x08;
const V_FLOOR_F32: u16 = 0x24;
const V_LOG_F32: u16 = 0x27;
const V_MUL_LEGACY_F32: u8 = 0x07;
const V_ADD_F32: u8 = 0x03;
const V_MIN_F32: u8 = 0x0F;
const V_MAX_F32: u8 = 0x10;
const V_CMP_GT_F32: u8 = 0x04;
const V_CMP_NEQ_F32: u8 = 0x0D;
const V_ADD_F64: u16 = 0x164;
/// `s_cmp_eq_u32 s0, 0`; `s_cselect_b32 vcc_lo, -1, 0`: a lane mask the emitter does not track
/// (`emit::tests::a_select_by_an_all_or_no_lanes_mask_is_the_scalar_test`).
const S_CMP_EQ_U32_S0_0: u32 = 0xBF06_8000;
const S_CSELECT_VCC_ALL_OR_NONE: u32 = 0x856A_80C1;
/// `global_store_dword v6, v4, s[2:3]`: a raw store of v4.
const GLOBAL_STORE_V4: [u32; 2] = [0xDC70_8000, 0x0002_0406];
const SMALLEST_SUBNORMAL: u32 = 0x0000_0001;

fn program(words: &[u32]) -> ir::Program {
    let code: Vec<u8> = words.iter().copied().chain([S_ENDPGM]).flat_map(u32::to_le_bytes).collect();
    ir::build(&code, false, 16).expect("ir::build")
}

/// The facts of `p` with the EXEC guards its structure gives, as `Lower` builds them.
fn facts(p: &ir::Program) -> Facts {
    let st = crate::structure::structure(p).expect("structure");
    Facts::of(p, &st.guards)
}

/// The facts of `p` with the rules of `VICTORY_FLOAT_LEAN=2`.
fn facts_v2(p: &ir::Program) -> Facts {
    let st = crate::structure::structure(p).expect("structure");
    Facts::of_mode(p, &st.guards, true)
}

/// Whether the `n`-th instruction named `name` runs under a narrowed EXEC.
fn guarded(p: &ir::Program, name: &str, n: usize) -> bool {
    let st = crate::structure::structure(p).expect("structure");
    p.blocks.iter().zip(&st.guards)
        .flat_map(|(b, g)| b.insts.iter().zip(g))
        .filter(|(i, _)| i.name() == name)
        .nth(n)
        .expect(name)
        .1
        .is_some()
}

/// The `n`-th instruction named `name`.
fn find<'p>(p: &'p ir::Program, name: &str, n: usize) -> &'p Inst {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == name).nth(n).expect(name)
}

#[test]
fn the_switch_reads_exact_all_or_off() {
    assert_eq!(parse(None), Mode::Exact3, "unset: the default");
    assert_eq!(parse(Some("")), Mode::Exact3, "empty: the default");
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("1")), Mode::Exact);
    assert_eq!(parse(Some("2")), Mode::Exact2);
    assert_eq!(parse(Some("all")), Mode::All);
    assert_eq!(parse(Some("yes")), Mode::Off);
}

#[test]
fn constants_carry_what_their_bits_prove() {
    let normal = Num(Num::NS | Num::NZ | Num::FIN);
    assert_eq!(Num::of_constant(&Operand::Const(128)), Some(Num(Num::NS | Num::FIN)), "0");
    assert_eq!(Num::of_constant(&Operand::Const(242)), Some(normal), "1.0");
    assert_eq!(Num::of_constant(&Operand::Literal(0x3f80_0000)), Some(normal), "1.0");
    assert_eq!(Num::of_constant(&Operand::Literal(0x8000_0000)), Some(Num(Num::NS | Num::FIN)), "-0");
    assert_eq!(Num::of_constant(&Operand::Literal(0x7f80_0000)), Some(Num(Num::NS | Num::NZ)), "inf");
    assert_eq!(Num::of_constant(&Operand::Literal(0x0000_0001)), Some(Num(Num::FIN)), "subnormal: a host may flush it to zero");
    assert_eq!(Num::of_constant(&Operand::Const(129)), Some(Num(0)), "integer 1: a subnormal as float bits");
}

#[test]
fn a_plain_product_needs_normal_factors_and_a_finite_partner_for_a_zero() {
    let normal = Num(Num::NS | Num::NZ | Num::FIN);
    let zero_or_normal = Num(Num::NS | Num::FIN);
    let log = Num(Num::NS);
    assert!(Num::plain_product(normal, log), "a constant exponent of a pow");
    assert!(Num::plain_product(zero_or_normal, zero_or_normal), "two converted integers");
    assert!(!Num::plain_product(zero_or_normal, log), "0 × -inf");
    assert!(!Num::plain_product(normal, Num(Num::NZ | Num::FIN)), "a subnormal factor reads as zero");
    assert!(!Num::plain_product(normal, Num(0)), "nothing known");
    // Z3 mutation M3 (`0 × inf`): the partner of a possible zero must be finite, not one-sided.
    assert!(!Num::plain_product(zero_or_normal, Num(Num::NS | Num::LB)), "0 × +inf");
}

/// Z3 L2: the bounds follow the source modifiers.
#[test]
fn source_modifiers_move_the_bounds() {
    let (ub, lb, fin) = (Num(Num::UB), Num(Num::LB), Num(Num::FIN));
    assert_eq!(lb.with_modifiers(false, true), ub, "-x of x > -inf is < +inf");
    assert_eq!(ub.with_modifiers(false, true), lb);
    assert_eq!(fin.with_modifiers(false, true), fin);
    assert_eq!(ub.with_modifiers(true, false), lb, "|x| of x = -inf is +inf");
    assert_eq!(lb.with_modifiers(true, false), lb);
    assert_eq!(fin.with_modifiers(true, false), fin);
    assert_eq!(Num(0).with_modifiers(true, false), Num(0), "|NaN| is NaN");
    assert_eq!(ub.with_modifiers(true, true), ub, "-|x| < +inf when x is no NaN");
    let normal = Num(Num::NS | Num::NZ);
    assert_eq!(normal.with_modifiers(true, true), normal);
    // Z3 L2: a subnormal never zero may flush to zero in the modifier's float operation.
    assert_eq!(Num(Num::NZ | Num::FIN).with_modifiers(false, true), fin);
    assert_eq!(Num(Num::NZ | Num::FIN).with_modifiers(false, false), Num(Num::NZ | Num::FIN));
}

#[test]
fn maximum_minimum_and_median_bounds() {
    let (ub, lb, fin) = (Num(Num::UB), Num(Num::LB), Num(Num::FIN));
    assert_eq!(Num::max_min(true, lb, Num(0)), lb, "max(x, NaN) = x");
    assert_eq!(Num::max_min(true, ub, Num(0)), Num(0), "max(x, +inf)");
    assert_eq!(Num::max_min(true, ub, fin), Num(Num::FIN));
    assert_eq!(Num::max_min(false, ub, Num(0)), ub);
    assert_eq!(Num::max_min(false, lb, fin), fin, "min(x > -inf, finite)");
    assert_eq!(Num::max_min(false, lb, Num(0)), Num(0), "min(x, -inf)");
    assert_eq!(Num::med3([fin, fin, Num(0)]), fin);
    assert_eq!(Num::med3([fin, lb, ub]), Num(0));
}

/// Z3 B-neg (the bug of 1c59edfd, `num_of_operand` without modifiers): with x = +inf and i = 0,
/// floor(min(-max(x, 0), 1.0)) is -inf, the legacy product +0 and a plain one NaN.
#[test]
fn a_negated_maximum_is_bounded_below_no_more() {
    let min = vop3(0x100 | V_MIN_F32 as u16, 2, vgpr(1), ONE, 0, 1, false);
    let p = program(&[
        vop2(V_MAX_F32, 1, ZERO, 0),
        min[0],
        min[1],
        vop1(V_FLOOR_F32, 3, vgpr(2)),
        vop1(V_CVT_F32_I32, 4, vgpr(5)),
        vop2(V_MUL_LEGACY_F32, 6, vgpr(3), 4),
        vopc(V_CMP_NEQ_F32, ZERO, 6),
    ]);
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let floor = mul.read(Reg::V(3)).unwrap();
    assert!(f.sign_free.contains(&mul.write(Reg::V(6)).unwrap()), "only a compare reads the product");
    assert_eq!(f.num[&floor], Num(Num::NS | Num::UB), "floor(-inf) is -inf");
    assert!(!f.lean_legacy_mul(mul));

    let x = f32::INFINITY;
    let floored = (-x.max(0.0)).min(1.0).floor();
    assert_eq!(floored, f32::NEG_INFINITY);
    assert!((floored * 0.0).is_nan(), "a plain product is NaN where the legacy one is +0");
}

/// Z3 M2 (`v_mov_b32` with clamp kept its source's facts): saturate(-2.0) is 0, and
/// 0 × rsq(0) = 0 × +inf.
#[test]
fn a_clamped_move_may_be_zero() {
    let mov = vop3(0x180 | V_MOV_B32, 1, vgpr(0), 0, 0, 0, true);
    let p = program(&[
        vop1(V_MOV_B32, 0, MINUS_TWO),
        mov[0],
        mov[1],
        vop1(V_RSQ_F32, 2, vgpr(7)),
        vop2(V_MUL_LEGACY_F32, 3, vgpr(1), 2),
        vopc(V_CMP_NEQ_F32, ZERO, 3),
    ]);
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(1)).unwrap()], Num(Num::FIN));
    assert!(!f.lean_legacy_mul(mul));

    // Without the clamp the move keeps -2.0: never zero, and the product is plain.
    let p = program(&[
        vop1(V_MOV_B32, 0, MINUS_TWO),
        vop1(V_MOV_B32, 1, vgpr(0)),
        vop1(V_RSQ_F32, 2, vgpr(7)),
        vop2(V_MUL_LEGACY_F32, 3, vgpr(1), 2),
        vopc(V_CMP_GT_F32, ZERO, 3),
    ]);
    assert!(facts(&p).lean_legacy_mul(find(&p, "v_mul_legacy_f32", 0)));
}

/// Z3 M5 (a conversion in place read as sign-free): lanes outside EXEC keep the maximum's bits
/// in v1, and the integer read of v1 tells -0 from +0.
#[test]
fn a_write_over_the_value_passes_it_on() {
    let p = program(&[
        vop2(V_MAX_F32, 1, ZERO, 0),
        vop1(V_CVT_I32_F32, 1, vgpr(1)),
        vop1(V_CVT_F32_I32, 2, vgpr(1)),
    ]);
    assert!(!facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));

    // Converted into another register: the maximum reaches only the conversion.
    let p = program(&[
        vop2(V_MAX_F32, 1, ZERO, 0),
        vop1(V_CVT_I32_F32, 2, vgpr(1)),
        vop1(V_CVT_F32_I32, 3, vgpr(2)),
    ]);
    assert!(facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));
}

/// Z3 M4 (`abs` on a 64-bit source read as sign-free): `abs` clears bit 63, and the maximum is
/// the low dword, whose bit 31 is a mantissa bit.
#[test]
fn abs_hides_the_sign_of_a_32_bit_source_only() {
    let add = vop3(V_ADD_F64, 4, vgpr(2), vgpr(6), 1, 0, false);
    let p = program(&[vop2(V_MAX_F32, 2, ZERO, 0), add[0], add[1]]);
    assert!(!facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));

    let add = vop3(0x100 | V_ADD_F32 as u16, 4, vgpr(2), vgpr(6), 1, 0, false);
    let p = program(&[vop2(V_MAX_F32, 2, ZERO, 0), add[0], add[1], vop1(V_CVT_F32_I32, 5, vgpr(4))]);
    assert!(facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));

    // The same sum without `abs` passes the zero's sign to an integer read, which tells.
    let add = vop3(0x100 | V_ADD_F32 as u16, 4, vgpr(2), vgpr(6), 0, 0, false);
    let p = program(&[vop2(V_MAX_F32, 2, ZERO, 0), add[0], add[1], vop1(V_CVT_F32_I32, 5, vgpr(4))]);
    assert!(!facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));
}

/// A float compare does not tell the zeros apart, and writes a mask, no VGPR.
#[test]
fn a_maximum_read_by_a_compare_drops_its_fixup() {
    let p = program(&[vop2(V_MAX_F32, 1, ZERO, 0), vopc(V_CMP_GT_F32, ONE, 1)]);
    assert!(facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));
    assert!(find(&p, "v_cmp_gt_f32", 0).write(Reg::S(VCC)).is_some());
}

/// Z3 M11 (`v_log_f32` claimed never subnormal): DXIL Log may be 2^-21 off near 1, where log2 is
/// ~1.7e-7, so a subnormal (or a flushed zero) can come back; with the exponent of a pow,
/// 0 x log2(x) stays legacy.
#[test]
fn a_logarithm_may_be_subnormal() {
    let p = program(&[
        vop1(V_LOG_F32, 2, vgpr(7)),
        vop2(V_MUL_LEGACY_F32, 3, ONE, 2),
        vopc(V_CMP_NEQ_F32, ZERO, 3),
    ]);
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(2)).unwrap()], Num(0));
    assert!(!f.lean_legacy_mul(mul));
}

/// Z3 M8 (a write under a narrowed EXEC given the new value's facts only): v1 = +inf, then
/// `v_cvt_f32_i32 v1, 0` in some lanes; the others keep +inf, and 0 x inf is NaN where the
/// legacy product is +0.
#[test]
fn a_guarded_write_keeps_the_old_value_in_other_lanes() {
    let program_with = |narrow: bool| {
        let mut words = vec![vop1(V_MOV_B32, 1, LITERAL), PLUS_INF, vopc(V_CMP_GT_F32, vgpr(0), 3)];
        if narrow {
            words.push(sop1(S_AND_SAVEEXEC_B32, 0, VCC));
        }
        words.push(vop1(V_CVT_F32_I32, 1, ZERO));
        if narrow {
            words.push(sop1(S_MOV_B32, EXEC_LO, 0));
        }
        words.extend([vop2(V_MUL_LEGACY_F32, 2, ZERO, 1), vopc(V_CMP_NEQ_F32, ZERO, 2)]);
        program(&words)
    };
    let p = program_with(true);
    assert!(guarded(&p, "v_cvt_f32_i32", 0), "the conversion runs in the compare's lanes only");
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(1)).unwrap()], Num(Num::NS), "0 or +inf: never subnormal only");
    assert!(!f.lean_legacy_mul(mul));

    // Under the full EXEC every lane takes the conversion: zero or normal, finite.
    let p = program_with(false);
    assert!(!guarded(&p, "v_cvt_f32_i32", 0));
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(1)).unwrap()], Num(Num::NS | Num::FIN));
    assert!(f.lean_legacy_mul(mul));
}

/// Z3 M9 (a 16-bit write over the value read as passing a zero's sign on): `v_cvt_f16_f32 v1`
/// keeps v1's high half, so the maximum's -0 or +0 leaves 0x80003C00 or 0x00003C00, two
/// non-zero floats of opposite signs, and the compare tells them apart.
#[test]
fn a_half_write_keeps_the_old_sign_bit() {
    let p = program(&[
        vop2(V_MAX_F32, 1, ZERO, 0),
        vop1(V_CVT_F16_F32, 1, vgpr(2)),
        vopc(V_CMP_GT_F32, ZERO, 1),
    ]);
    assert!(!facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));

    // Into another register the half write leaves the maximum to the compare alone.
    let p = program(&[
        vop2(V_MAX_F32, 1, ZERO, 0),
        vop1(V_CVT_F16_F32, 3, vgpr(2)),
        vopc(V_CMP_GT_F32, ZERO, 1),
    ]);
    assert!(facts(&p).lean_max_min(find(&p, "v_max_f32", 0)));

    assert!(keeps_part_of_the_dword("v_cvt_f16_f32"));
    assert!(keeps_part_of_the_dword("v_fma_mixlo_f16"));
    assert!(keeps_part_of_the_dword("v_mad_u16"));
    assert!(keeps_part_of_the_dword("v_sat_pk_u8_i16"));
    assert!(!keeps_part_of_the_dword("v_cvt_f32_f16"));
    assert!(!keeps_part_of_the_dword("v_mad_u32_u16"));
    assert!(!keeps_part_of_the_dword("v_pk_add_f16"));
    assert!(!keeps_part_of_the_dword("v_cvt_pkrtz_f16_f32"));
    assert!(!keeps_part_of_the_dword("v_mov_b32"));
    assert!(!keeps_part_of_the_dword("v_cvt_i32_f32"));
}

/// Z3 M10 (clamp facts given to every destination): a clamped `v_div_scale_f32` still writes
/// its carry mask, 0xFFFFFFFF (a NaN) when every lane sets it; floor(NaN) x 0 is NaN where the
/// legacy product is +0. Its float result in the VGPR is clamped: finite.
#[test]
fn a_clamped_carry_is_no_float() {
    let program_from = |src: u16| {
        let div = vop3b(V_DIV_SCALE_F32, 1, 0, [vgpr(2), vgpr(2), vgpr(3)], true);
        program(&[
            div[0],
            div[1],
            vop1(V_FLOOR_F32, 4, src),
            vop1(V_CVT_F32_I32, 5, vgpr(6)),
            vop2(V_MUL_LEGACY_F32, 7, vgpr(4), 5),
            vopc(V_CMP_NEQ_F32, ZERO, 7),
        ])
    };
    let p = program_from(0);
    assert!(find(&p, "v_div_scale_f32", 0).write(Reg::S(0)).is_some(), "the carry is s0");
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(4)).unwrap()], Num(Num::NS), "floor of a lane mask");
    assert!(!f.lean_legacy_mul(mul));

    let p = program_from(vgpr(1));
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(4)).unwrap()], Num(Num::NS | Num::FIN), "floor of the clamped quotient");
    assert!(f.lean_legacy_mul(mul));
}

/// Astra v2 P1-1: v1 = a select of 1.0 or 2.0 on a mask the emitter does not track, a value it
/// leaves `Val::Missing`; `v_mov_b32 v1, 1.0` under a narrowed EXEC; EXEC restored. Both values
/// are never zero, but `Lower::write_placed` keeps +0 in the other lanes where the old value is
/// missing, and `mul_legacy(+inf, v1)` is +0 there where a plain product is NaN: the compare
/// tells. With `VICTORY_FLOAT_LEAN=1` the product stays legacy (`lean_legacy_mul` is what
/// `Lower::legacy_mul_at` asks).
#[test]
fn a_guarded_write_over_a_missing_value_may_leave_plus_zero() {
    let program_with = |overwrite: bool| {
        let mut words = vec![
            S_CMP_EQ_U32_S0_0,
            S_CSELECT_VCC_ALL_OR_NONE,
            vop1(V_MOV_B32, 2, ONE),
            vop1(V_MOV_B32, 3, 244), // 2.0
            vop2(V_CNDMASK_B32, 1, vgpr(2), 3),
        ];
        if overwrite {
            words.extend([
                vopc(V_CMP_GT_F32, vgpr(0), 3),
                sop1(S_AND_SAVEEXEC_B32, 0, VCC),
                vop1(V_MOV_B32, 1, ONE),
                sop1(S_MOV_B32, EXEC_LO, 0),
            ]);
        }
        words.extend([vop2(V_MUL_LEGACY_F32, 6, LITERAL, 1), PLUS_INF, vopc(V_CMP_NEQ_F32, ZERO, 6)]);
        program(&words)
    };
    // The select alone: 1.0 or 2.0, never zero, and +inf × v1 is a plain product.
    let p = program_with(false);
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(f.num[&mul.read(Reg::V(1)).unwrap()], Num(Num::NS | Num::NZ | Num::FIN));
    assert!(f.lean_legacy_mul(mul));

    let p = program_with(true);
    assert!(guarded(&p, "v_mov_b32", 2), "the move of 1.0 runs in the compare's lanes only");
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert!(f.sign_free.contains(&mul.write(Reg::V(6)).unwrap()), "only a compare reads the product");
    assert_eq!(f.num[&mul.read(Reg::V(1)).unwrap()], Num(Num::NS | Num::FIN), "1.0, 2.0 or the emitter's +0");
    assert!(!f.lean_legacy_mul(mul));
    assert!((f32::INFINITY * 0.0).is_nan(), "a plain product is NaN where the legacy one is +0");
}

/// Astra v2 P1-2: v1 = an integer converted (0 in some lane), v2 = mul_legacy(-1.0, v1),
/// v3 = max(asfloat(1), v2), v4 = |v3| (a bitwise move), stored raw. A legacy product of 0 is +0
/// and a plain one -0; FMax may flush the subnormal for its comparison and not in its result,
/// and return either operand of the tie: 0x00000000 or 0x00000001, which `abs` keeps apart.
/// The maximum tells, the product is no longer sign-free and stays legacy.
#[test]
fn a_maximum_beside_a_subnormal_tells_the_zeros_apart() {
    let program_with = |partner: &[u32]| {
        let mov = vop3(0x180 | V_MOV_B32, 4, vgpr(3), 0, 1, 0, false);
        let mut words = vec![vop1(V_CVT_F32_I32, 1, vgpr(0)), vop2(V_MUL_LEGACY_F32, 2, MINUS_ONE, 1)];
        words.push(vop2(V_MAX_F32, 3, partner[0] as u16, 2));
        words.extend(&partner[1..]);
        words.extend([mov[0], mov[1], GLOBAL_STORE_V4[0], GLOBAL_STORE_V4[1]]);
        program(&words)
    };
    let p = program_with(&[LITERAL as u32, SMALLEST_SUBNORMAL]);
    assert!(find(&p, "global_store_dword", 0).read(Reg::V(4)).is_some());
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert!(!f.sign_free.contains(&mul.write(Reg::V(2)).unwrap()), "the maximum beside a subnormal tells");
    assert!(!f.lean_legacy_mul(mul));
    assert!(f.lean_max_min(find(&p, "v_max_f32", 0)), "the maximum's own value reaches |x| only");

    // Beside 1.0 (never subnormal) the comparison is exact: max(±0, 1.0) is 1.0, and the
    // product's zero sign reaches only the `abs`.
    let p = program_with(&[ONE as u32]);
    let f = facts(&p);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert!(f.sign_free.contains(&mul.write(Reg::V(2)).unwrap()));
    assert!(f.lean_legacy_mul(mul));

    // Beside an unknown register: nothing proves it never subnormal.
    let p = program_with(&[vgpr(7) as u32]);
    assert!(!facts(&p).lean_legacy_mul(find(&p, "v_mul_legacy_f32", 0)));
}

const V_MUL_LEGACY_F32_VOP3: u16 = 0x100 | V_MUL_LEGACY_F32 as u16;
const V_MAD_LEGACY_F32: u16 = 0x140;
const V_MAC_LEGACY_F32: u8 = 0x06;
const V_CVT_F32_U32: u16 = 0x06;
const FOUR: u16 = 246;
const MINUS_FOUR: u16 = 247;
const TWO: u16 = 244;

/// VOP3 `op vdst, src0, src1, src2`, no modifiers.
const fn vop3_3(op: u16, vdst: u8, src: [u16; 3]) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src[0] as u32 & 0x1FF) | (src[1] as u32 & 0x1FF) << 9 | (src[2] as u32 & 0x1FF) << 18,
    ]
}

/// `v4 = op`, then v4 stored raw: the product's zero sign tells.
fn stored(words: &[u32]) -> ir::Program {
    let mut all = words.to_vec();
    all.extend(GLOBAL_STORE_V4);
    program(&all)
}

/// `x × x`: a zero or subnormal x squares to +0 as the legacy rule gives; the stored product
/// is not sign-free and still drops both tests. `-x × x` and `|x| × x` are not squares.
#[test]
fn v2_a_square_is_a_plain_product() {
    let p = stored(&[vop2(V_MUL_LEGACY_F32, 4, vgpr(1), 1)]);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let f = facts_v2(&p);
    assert!(!f.sign_free.contains(&mul.write(Reg::V(4)).unwrap()), "the store tells");
    assert_eq!(f.legacy_mul_tests(mul), (false, false));
    assert!(!facts(&p).lean_legacy_mul(mul), "VICTORY_FLOAT_LEAN=1 keeps it legacy");

    for (abs, neg, square) in [(0, 1, false), (1, 0, false), (0, 2, false), (3, 0, true), (0, 3, true), (3, 3, true)] {
        let m = vop3(V_MUL_LEGACY_F32_VOP3, 4, vgpr(1), vgpr(1), abs, neg, false);
        let p = stored(&m);
        let tests = facts_v2(&p).legacy_mul_tests(find(&p, "v_mul_legacy_f32", 0));
        assert_eq!(tests == (false, false), square, "abs {abs} neg {neg}");
    }

    // Two registers holding different values are no square.
    let p = stored(&[vop2(V_MUL_LEGACY_F32, 4, vgpr(2), 1)]);
    assert_eq!(facts_v2(&p).legacy_mul_tests(find(&p, "v_mul_legacy_f32", 0)), (true, true));
}

/// A factor never zero and never subnormal (±4.0) never makes the product +0: only the other
/// factor keeps its zero test, whoever reads the product.
#[test]
fn v2_a_normal_factor_drops_its_own_test() {
    for k in [FOUR, MINUS_FOUR] {
        let p = stored(&[vop2(V_MUL_LEGACY_F32, 4, k, 1)]);
        let mul = find(&p, "v_mul_legacy_f32", 0);
        assert_eq!(facts_v2(&p).legacy_mul_tests(mul), (false, true));
        assert!(!facts(&p).lean_legacy_mul(mul));
    }
    // An unknown register tests both.
    let p = stored(&[vop2(V_MUL_LEGACY_F32, 4, vgpr(2), 1)]);
    assert_eq!(facts_v2(&p).legacy_mul_tests(find(&p, "v_mul_legacy_f32", 0)), (true, true));
}

/// rsq of a finite value is never zero (with `=2`): `x × rsq(dot)` keeps the test of x only.
#[test]
fn v2_rsq_of_a_value_never_inf_is_never_zero() {
    let program_from = |src: u16| {
        stored(&[vop1(V_CVT_F32_I32, 3, vgpr(0)), vop1(V_RSQ_F32, 2, src), vop2(V_MUL_LEGACY_F32, 4, vgpr(2), 1)])
    };
    let p = program_from(vgpr(3));
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let rsq = mul.read(Reg::V(2)).unwrap();
    let f = facts_v2(&p);
    assert_eq!(f.num[&rsq], Num(Num::NS | Num::NZ));
    assert_eq!(f.legacy_mul_tests(mul), (false, true));
    assert_eq!(facts(&p).num[&rsq], Num(Num::NS), "VICTORY_FLOAT_LEAN=1 claims never subnormal only");

    // rsq(+inf) is +0: of an unknown register, the test stays.
    let p = program_from(vgpr(7));
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let f = facts_v2(&p);
    assert_eq!(f.num[&mul.read(Reg::V(2)).unwrap()], Num(Num::NS));
    assert_eq!(f.legacy_mul_tests(mul), (true, true));
}

/// Two factors never negative, never subnormal and finite: a zero factor is +0 and so is the
/// product, as the legacy rule gives, whoever reads it. Signed integers converted need `abs`;
/// unsigned ones are never negative as they are.
#[test]
fn v2_factors_never_negative_keep_a_zero_product_plus() {
    let program_with = |cvt: u16, abs: u8| {
        let m = vop3(V_MUL_LEGACY_F32_VOP3, 4, vgpr(1), vgpr(2), abs, 0, false);
        stored(&[vop1(cvt, 1, vgpr(0)), vop1(cvt, 2, vgpr(3)), m[0], m[1]])
    };
    let tests = |p: &ir::Program| facts_v2(p).legacy_mul_tests(find(p, "v_mul_legacy_f32", 0));
    assert_eq!(tests(&program_with(V_CVT_F32_I32, 3)), (false, false), "|i| × |j|");
    assert_eq!(tests(&program_with(V_CVT_F32_I32, 0)), (true, true), "-0 × 5 is -0: the store tells");
    assert_eq!(tests(&program_with(V_CVT_F32_I32, 1)), (true, true), "|i| × j");
    assert_eq!(tests(&program_with(V_CVT_F32_U32, 0)), (false, false), "u × v");
    let p = program_with(V_CVT_F32_U32, 0);
    assert!(!facts(&p).lean_legacy_mul(find(&p, "v_mul_legacy_f32", 0)), "VICTORY_FLOAT_LEAN=1 keeps it legacy");

    // A negated source is not claimed never negative.
    let m = vop3(V_MUL_LEGACY_F32_VOP3, 4, vgpr(1), vgpr(2), 0, 1, false);
    let p = stored(&[vop1(V_CVT_F32_U32, 1, vgpr(0)), vop1(V_CVT_F32_U32, 2, vgpr(3)), m[0], m[1]]);
    assert_eq!(tests(&p), (true, true));
}

/// A legacy multiply-add flushes no factor, flushes an accumulator only where it may be
/// subnormal, and tests a factor only where it may be zero: `2.0 × x + i` tests x only.
#[test]
fn v2_a_legacy_multiply_add_keeps_what_its_sources_need() {
    let mad = vop3_3(V_MAD_LEGACY_F32, 4, [TWO, vgpr(5), vgpr(1)]);
    let p = stored(&[vop1(V_CVT_F32_I32, 1, vgpr(0)), mad[0], mad[1]]);
    let plan = facts_v2(&p).legacy_fmad_plan(find(&p, "v_mad_legacy_f32", 0));
    assert_eq!(plan, FmadPlan { flush_acc: false, test: [false, true] });

    // The accumulator of `v_mac_legacy_f32` is the destination's old value.
    let p = stored(&[vop1(V_CVT_F32_I32, 4, vgpr(0)), vop2(V_MAC_LEGACY_F32, 4, TWO, 5)]);
    let plan = facts_v2(&p).legacy_fmad_plan(find(&p, "v_mac_legacy_f32", 0));
    assert_eq!(plan, FmadPlan { flush_acc: false, test: [false, true] });

    // Nothing known: the accumulator's flush and both tests stay.
    let mad = vop3_3(V_MAD_LEGACY_F32, 4, [vgpr(6), vgpr(5), vgpr(7)]);
    let p = stored(&mad);
    let plan = facts_v2(&p).legacy_fmad_plan(find(&p, "v_mad_legacy_f32", 0));
    assert_eq!(plan, FmadPlan { flush_acc: true, test: [true; 2] });
}

// ---- VICTORY_FLOAT_LEAN=3: the interval lattice (float_range.rs) ----

use super::range::{self, EMPTY, Range};

const V_EXP_F32: u16 = 0x25;
const V_RCP_F32: u16 = 0x2A;
const V_CVT_F32_UBYTE0: u16 = 0x11;
const V_MUL_F32: u8 = 0x08;
const HALF: u16 = 240;
const S_MOV_S0_0: u32 = 0xBE80_0380;
const S_ADD_S0_1: u32 = 0x8000_8100;
const S_CMP_LG_S0_4: u32 = 0xBF07_8400;
/// `global_load_dword v1, v6, s[2:3]`.
const GLOBAL_LOAD_V1: [u32; 2] = [0xDC30_8000, 0x0102_0006];
const INF: f32 = f32::INFINITY;
const NEG_INF: f32 = f32::NEG_INFINITY;
const MIN_NORMAL: f32 = f32::MIN_POSITIVE;

/// The facts of `p` with the rules of `VICTORY_FLOAT_LEAN=3`.
fn facts_v3(p: &ir::Program) -> Facts {
    let st = crate::structure::structure(p).expect("structure");
    Facts::of_v3(p, &st)
}

fn ranges_of(p: &ir::Program) -> FxHashMap<Value, Range> {
    let st = crate::structure::structure(p).expect("structure");
    range::ranges(p, &st)
}

/// `v1 = 1.0; v3 = ubyte0(v0) (in [0, 255]); s0 = 0; do { body; s0 += 1 } while s0 != 4;
/// after`.
fn looped(body: &[u32], after: &[u32]) -> ir::Program {
    let mut words = vec![vop1(V_MOV_B32, 1, ONE), vop1(V_CVT_F32_UBYTE0, 3, vgpr(0)), S_MOV_S0_0];
    words.extend(body);
    words.extend([S_ADD_S0_1, S_CMP_LG_S0_4]);
    // `s_cbranch_scc1` back to the body: dwords from the next instruction.
    let back = -(body.len() as i32 + 3);
    words.push(0xBF85_0000 | (back as u32 & 0xFFFF));
    words.extend(after);
    program(&words)
}

/// The loop phi of `reg`.
fn phi_of(p: &ir::Program, reg: Reg) -> Value {
    p.blocks.iter().flat_map(|b| &b.phis).find(|phi| phi.reg == reg).expect("a loop phi").value
}

/// After the loop: `v5 = u32(v6)`, `v4 = mul_legacy(v5, v1)`, v4 stored raw (its zero sign tells).
fn after_legacy() -> Vec<u32> {
    let mut words = vec![vop1(V_CVT_F32_U32, 5, vgpr(6)), vop2(V_MUL_LEGACY_F32, 4, vgpr(5), 1)];
    words.extend(GLOBAL_STORE_V4);
    words
}

/// `v_exp_f32 v2, -v3` (clamped or not), then `T = op(T, v2)` in v1.
fn transmittance(clamp: bool, op: u8) -> Vec<u32> {
    let exp = vop3(0x180 | V_EXP_F32, 2, vgpr(3), 0, 0, 1, clamp);
    vec![exp[0], exp[1], vop2(op, 1, vgpr(1), 2)]
}

#[test]
fn v3_the_switch_reads_three() {
    assert_eq!(parse(Some("3")), Mode::Exact3);
    assert_eq!(parse(Some(" 3 ")), Mode::Exact3);
    // Unset and empty read as `3` (the default); the other values as before.
    assert_eq!(parse(None), Mode::Exact3);
    assert_eq!(parse(Some("")), Mode::Exact3);
    assert_eq!(parse(Some("1")), Mode::Exact);
    assert_eq!(parse(Some("2")), Mode::Exact2);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("all")), Mode::All);
    assert_eq!(parse(Some("4")), Mode::Off);
}

/// T = 1.0, then T × clamp(exp2(-x)) in a loop: T stays in [0, 1], finite and never negative,
/// so beside it a converted integer drops its zero test. `=2` knows nothing of the phi.
#[test]
fn v3_a_transmittance_product_stays_in_zero_one() {
    let p = looped(&transmittance(true, V_MUL_F32), &after_legacy());
    assert!(!guarded(&p, "v_exp_f32", 0), "a uniform loop runs every lane");
    let ranges = ranges_of(&p);
    let phi = ranges[&phi_of(&p, Reg::V(1))];
    assert_eq!((phi.lo, phi.hi), (0.0, 1.0), "{phi:?}");
    assert!(phi.finite() && phi.nonneg(), "{phi:?}");
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let t = ranges[&mul.read(Reg::V(1)).unwrap()];
    assert_eq!((t.lo, t.hi, t.nan, t.negz), (0.0, 1.0, false, false));
    let e = ranges[&find(&p, "v_mul_f32", 0).read(Reg::V(2)).unwrap()];
    assert_eq!((e.lo, e.hi, e.nan, e.negz), (0.0, 1.0, false, false), "clamp(exp2(x)) is never -0");

    let f = facts_v3(&p);
    assert_eq!(f.num[&mul.read(Reg::V(1)).unwrap()], Num(Num::FIN));
    assert!(f.nonneg.contains(&mul.read(Reg::V(1)).unwrap()));
    assert_eq!(f.legacy_mul_tests(mul), (false, true), "u32(v6) × T: v5's test goes, T's stays (T may be 0)");
    assert_eq!(facts_v2(&p).legacy_mul_tests(mul), (true, true), "VICTORY_FLOAT_LEAN=2 is unchanged");

    // A legacy product in the loop gives the same range.
    let p = looped(&transmittance(true, V_MUL_LEGACY_F32), &after_legacy());
    let phi = ranges_of(&p)[&phi_of(&p, Reg::V(1))];
    assert_eq!((phi.lo, phi.hi, phi.nan, phi.negz), (0.0, 1.0, false, false));
}

/// Without the clamp DXIL's Exp may be 2^-21 above 2^x, so exp2(x ≤ 0) may exceed 1.0 a little;
/// T × e then grows past any finite bound in enough iterations and widens to +inf. A plain
/// product is then `0 × inf`-prone (NaN), a legacy one is not, but neither is finite.
#[test]
fn v3_an_unclamped_exponential_widens_the_product() {
    let p = looped(&transmittance(false, V_MUL_F32), &after_legacy());
    let ranges = ranges_of(&p);
    let e = ranges[&find(&p, "v_mul_f32", 0).read(Reg::V(2)).unwrap()];
    assert_eq!(e.lo, 0.0);
    assert!(e.hi > 1.0 && e.hi < 1.0 + 1.0 / 262_144.0, "{e:?}");
    assert!(e.finite() && e.nonneg(), "exp2(x ≤ 0) is finite and never negative");
    let phi = ranges[&phi_of(&p, Reg::V(1))];
    assert_eq!((phi.lo, phi.hi), (0.0, INF), "{phi:?}");
    assert!(phi.nan, "+inf × 0 is NaN");
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(facts_v3(&p).legacy_mul_tests(mul), (true, true));

    let p = looped(&transmittance(false, V_MUL_LEGACY_F32), &after_legacy());
    let phi = ranges_of(&p)[&phi_of(&p, Reg::V(1))];
    assert_eq!((phi.lo, phi.hi, phi.nan), (0.0, INF, false), "a legacy product: 0, never NaN");
    assert!(phi.nonneg() && !phi.finite());
    assert_eq!(facts_v3(&p).legacy_mul_tests(find(&p, "v_mul_legacy_f32", 1)), (true, true), "T may be +inf");
}

/// T × v7 (a value nothing is known of) in a loop: anything.
#[test]
fn v3_an_unknown_factor_widens_to_anything() {
    let p = looped(&[vop2(V_MUL_F32, 1, vgpr(1), 7)], &after_legacy());
    let phi = ranges_of(&p)[&phi_of(&p, Reg::V(1))];
    assert_eq!((phi.lo, phi.hi, phi.nan, phi.negz), (NEG_INF, INF, true, true));
    assert_eq!(phi.num(), Num(0));
    assert!(!phi.nonneg());
}

/// Two loop-carried values feeding each other through a growing one: v3 += 1, v1 += v3 / 2.
/// The fixpoint ends (widening), the moving bounds go to +inf and the stable ones stay: both
/// never negative, never NaN.
#[test]
fn v3_cyclic_phis_end_with_stable_bounds() {
    let p = looped(
        &[vop2(V_ADD_F32, 3, ONE, 3), vop2(V_MUL_F32, 8, HALF, 3), vop2(V_ADD_F32, 1, vgpr(1), 8)],
        &after_legacy(),
    );
    let ranges = ranges_of(&p);
    assert!(!ranges.is_empty(), "the analysis ended before its pass limit");
    for reg in [Reg::V(1), Reg::V(3)] {
        let phi = ranges[&phi_of(&p, reg)];
        assert_eq!((phi.lo, phi.hi, phi.nan, phi.negz), (0.0, INF, false, false), "{reg:?}");
        assert!(phi.nonneg() && phi.num().has(Num::LB) && !phi.num().has(Num::UB));
    }
}

/// A loaded value may be anything (the view format is unknown), NaN and infinities too.
#[test]
fn v3_a_loaded_value_is_never_claimed() {
    let mut words = vec![GLOBAL_LOAD_V1[0], GLOBAL_LOAD_V1[1]];
    words.extend(after_legacy());
    let p = program(&words);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let loaded = find(&p, "global_load_dword", 0).write(Reg::V(1)).unwrap();
    assert_eq!(mul.read(Reg::V(1)), Some(loaded));
    assert_eq!(ranges_of(&p)[&loaded], Range::TOP);
    assert_eq!(facts_v3(&p).legacy_mul_tests(mul), (true, true));
}

/// 1/(ubyte + 1.0) is finite, at least 1/256, never negative: with `=3` a legacy product of it
/// and a converted integer is plain; `=2` claims nothing of a reciprocal. 1/ubyte may be +inf.
#[test]
fn v3_a_reciprocal_of_a_normal_value_is_finite() {
    let program_with = |offset: u16| {
        let mut words = vec![vop1(V_CVT_F32_UBYTE0, 3, vgpr(0)), vop2(V_ADD_F32, 2, offset, 3), vop1(V_RCP_F32, 1, vgpr(2))];
        words.extend(after_legacy());
        program(&words)
    };
    let p = program_with(ONE);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let rcp = ranges_of(&p)[&mul.read(Reg::V(1)).unwrap()];
    assert!(rcp.finite() && rcp.nonneg() && rcp.lo > 0.0039 && rcp.hi < 1.001, "{rcp:?}");
    assert_eq!(facts_v3(&p).num[&mul.read(Reg::V(1)).unwrap()], Num(Num::NS | Num::NZ | Num::FIN));
    assert_eq!(facts_v3(&p).legacy_mul_tests(mul), (false, false));
    assert_eq!(facts_v2(&p).legacy_mul_tests(mul), (true, true));

    let p = program_with(ZERO);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert!(!ranges_of(&p)[&mul.read(Reg::V(1)).unwrap()].finite(), "1/0 is +inf");
    assert_eq!(facts_v3(&p).legacy_mul_tests(mul), (true, true));
}

/// Z3 M-guard: a guarded write keeps the old value (+inf here) in other lanes; `=3` claims no
/// more than `=2` there.
#[test]
fn v3_a_guarded_write_joins_the_old_value() {
    let words = vec![
        vop1(V_MOV_B32, 1, LITERAL),
        PLUS_INF,
        vopc(V_CMP_GT_F32, vgpr(0), 3),
        sop1(S_AND_SAVEEXEC_B32, 0, VCC),
        vop1(V_CVT_F32_I32, 1, ZERO),
        sop1(S_MOV_B32, EXEC_LO, 0),
        vop2(V_MUL_LEGACY_F32, 2, ZERO, 1),
        vopc(V_CMP_NEQ_F32, ZERO, 2),
    ];
    let p = program(&words);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let v1 = mul.read(Reg::V(1)).unwrap();
    let r = ranges_of(&p)[&v1];
    assert_eq!((r.lo, r.hi, r.nan), (-2_147_483_648.0, INF, false), "an integer converted or +inf");
    assert!(!facts_v3(&p).num[&v1].has(Num::UB));
    assert_eq!(facts_v3(&p).legacy_mul_tests(mul), facts_v2(&p).legacy_mul_tests(mul));
}

#[test]
fn v3_converted_integers_are_finite() {
    let p = program(&[
        vop1(V_CVT_F32_UBYTE0, 1, vgpr(0)),
        vop1(V_CVT_F32_U32, 2, vgpr(0)),
        vop1(V_CVT_F32_I32, 3, vgpr(0)),
    ]);
    let r = ranges_of(&p);
    let of = |name: &str, reg: u8| r[&find(&p, name, 0).write(Reg::V(reg)).unwrap()];
    let ubyte = of("v_cvt_f32_ubyte0", 1);
    assert_eq!((ubyte.lo, ubyte.hi, ubyte.nan, ubyte.negz), (0.0, 255.0, false, false));
    let unsigned = of("v_cvt_f32_u32", 2);
    assert_eq!((unsigned.lo, unsigned.hi, unsigned.nan, unsigned.negz), (0.0, 4_294_967_296.0, false, false));
    let signed = of("v_cvt_f32_i32", 3);
    assert_eq!((signed.lo, signed.hi, signed.nan), (-2_147_483_648.0, 2_147_483_648.0, false));
    assert!(ubyte.finite() && unsigned.finite() && signed.finite());
    assert!(ubyte.nonneg() && unsigned.nonneg() && !signed.nonneg());
}

#[test]
fn v3_exp2_is_finite_up_to_127() {
    let below = range::exp2(Range::new(-1000.0, 127.0));
    assert!(below.finite() && below.nonneg(), "{below:?}");
    assert!(!range::exp2(Range::new(0.0, 128.0)).finite(), "2^128 overflows");
    let neg = range::exp2(Range::new(-255.0, 0.0));
    assert_eq!(neg.lo, 0.0);
    assert!(neg.hi > 1.0 && neg.finite() && neg.nonneg(), "DXIL Exp may be above 1.0: {neg:?}");
    let any = range::exp2(Range::TOP);
    assert!(any.nan && any.hi == INF && any.nonneg(), "exp2(+inf) = +inf, exp2(NaN) = NaN, never negative");
    assert_eq!(range::exp2(Range::of_bits(0xFF80_0000)), Range::of_bits(0), "exp2(-inf) = +0");
}

#[test]
fn v3_reciprocals_need_a_normal_source() {
    let r = range::rcp(Range::new(MIN_NORMAL, 1.0));
    assert!(r.finite() && r.nonneg() && r.hi >= 8.5e37, "1/2^-126 = 2^126: {r:?}");
    assert!(!range::rcp(Range::of_bits(0)).finite(), "1/0 = +inf");
    assert!(!range::rcp(Range::of_bits(0x8000_0000)).finite(), "1/-0 = -inf");
    let sub = Range::of_bits(1);
    assert_eq!((sub.lo, sub.hi), (0.0, f32::from_bits(1)), "a subnormal reads as possibly 0");
    assert!(!range::rcp(sub).finite(), "a flushed subnormal gives +inf");
    let n = range::rcp(Range::new(-4.0, -1.0));
    assert!(n.finite() && n.hi < 0.0 && n.lo >= -1.001, "{n:?}");
    assert!(range::rcp(Range::new(-1.0, 1.0)).num() == Num(0));
    assert!(range::rcp(Range { nan: true, ..Range::new(1.0, 2.0) }).nan, "1/NaN");

    let s = range::rsq(Range::new(MIN_NORMAL, INF));
    assert!(s.finite() && s.nonneg() && s.lo == 0.0 && s.hi < 1e19, "rsq ≤ 2^63, rsq(+inf) = 0: {s:?}");
    assert!(!range::rsq(Range::new(0.0, 1.0)).finite(), "rsq(0) = +inf");
    assert!(!range::rsq(Range::new(-1.0, 1.0)).finite());
}

#[test]
fn v3_minimum_maximum_and_median_of_finite_values_are_finite() {
    let (a, b, c) = (Range::new(0.0, 1.0), Range::new(-2.0, 3.0), Range::new(5.0, 6.0));
    let max3 = range::max_min(true, range::max_min(true, a, b), c);
    assert_eq!((max3.lo, max3.hi), (5.0, 6.0));
    let min3 = range::max_min(false, range::max_min(false, a, b), c);
    assert!(min3.finite() && min3.lo == -2.0 && min3.hi == 1.0, "{min3:?}");
    let med = range::med3(Range::new(0.0, 1.0), Range::new(2.0, 3.0), Range::new(4.0, 5.0));
    assert_eq!((med.lo, med.hi, med.nan), (2.0, 3.0, false));
    assert!(range::max_min(true, Range::new(1.0, 2.0), Range::new(0.0, 4.0)).nonneg(), "one operand near zero: exact compare");
    // A NaN operand is skipped: the others' bounds hold.
    let only_nan = Range::of_bits(0x7FC0_0000);
    assert!(range::med3(only_nan, a, c).finite());
    assert!(range::max_min(true, only_nan, a).finite());
    assert!(!range::max_min(true, Range::TOP, a).finite());
    // Two operands near zero: a host may flush both for the compare and return either, so
    // max(+0, x) of x in [-1, 1] may be a negative subnormal.
    let tie = range::max_min(true, Range::of_bits(0), Range::new(-1.0, 1.0));
    assert!(tie.lo < 0.0 && tie.lo >= -MIN_NORMAL && !tie.nonneg(), "{tie:?}");
}

#[test]
fn v3_widening_moves_only_the_moving_bound() {
    let old = Range::new(0.0, 1.0);
    let w = old.widen(Range::new(0.0, 1.5));
    assert_eq!((w.lo, w.hi, w.nan, w.negz), (0.0, INF, false, false));
    let w = old.widen(Range::new(-1.0, 1.0));
    assert_eq!((w.lo, w.hi), (NEG_INF, 1.0));
    assert_eq!(old.widen(Range::new(0.25, 0.5)), old, "nothing moved");
    assert_eq!(EMPTY.widen(old), old);
}

/// Every transfer function is monotone: a wider operand never narrows the result. With the
/// join of each update and the widening, the fixpoint is the least one reachable and ends.
#[test]
fn v3_transfer_functions_are_monotone() {
    let mut samples = vec![EMPTY, Range::of_bits(0x7FC0_0000), Range::TOP];
    let bounds = [
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (-4.0, -1.0),
        (MIN_NORMAL, 2.0),
        (0.0, INF),
        (NEG_INF, INF),
        (-2.0, 255.0),
        (1e-30, 1e30),
        (-3e38, 3e38),
        (INF, INF),
        (-130.0, 0.5),
    ];
    for (lo, hi) in bounds {
        for nan in [false, true] {
            for negz in [false, true] {
                samples.push(Range { lo, hi, nan, negz }.norm());
            }
        }
    }
    samples.dedup();
    let pairs: Vec<(Range, Range)> = samples.iter()
        .flat_map(|&a| samples.iter().map(move |&b| (a, b)))
        .filter(|(small, big)| big.contains(*small))
        .collect();
    type Unary = fn(Range) -> Range;
    let unary: [(&str, Unary); 13] = [
        ("exp2", range::exp2),
        ("rcp", range::rcp),
        ("rsq", range::rsq),
        ("sqrt", range::sqrt),
        ("floor", |x| range::rounded(x, f32::floor)),
        ("rndne", |x| range::rounded(x, f32::round_ties_even)),
        ("saturate", range::saturate),
        ("neg", Range::negated),
        ("abs", |x| x.with_modifiers(true, false)),
        ("-abs", |x| x.with_modifiers(true, true)),
        ("norm", Range::norm),
        ("phi", |x| x.join(Range::of_bits(0))),
        ("square", |x| range::mul(x, x, false)),
    ];
    for (name, f) in unary {
        for &(small, big) in &pairs {
            assert!(f(big).contains(f(small)), "{name}: {small:?} ⊑ {big:?} but {:?} ⋢ {:?}", f(small), f(big));
        }
    }
    type Binary = fn(Range, Range) -> Range;
    let binary: [(&str, Binary); 8] = [
        ("mul", |a, b| range::mul(a, b, false)),
        ("mul_legacy", |a, b| range::mul(a, b, true)),
        ("add", range::add),
        ("max", |a, b| range::max_min(true, a, b)),
        ("min", |a, b| range::max_min(false, a, b)),
        ("fma", |a, b| range::fma(a, b, b)),
        ("legacy_fma", |a, b| range::legacy_fma(a, b, a)),
        ("join", Range::join),
    ];
    for (name, f) in binary {
        for &(small, big) in &pairs {
            for &other in &samples {
                assert!(f(big, other).contains(f(small, other)), "{name} left: {small:?} ⊑ {big:?}, {other:?}");
                assert!(f(other, big).contains(f(other, small)), "{name} right: {small:?} ⊑ {big:?}, {other:?}");
            }
        }
    }
    for &(small, big) in &pairs {
        for &x in &samples[..samples.len().min(12)] {
            for &y in &samples[..samples.len().min(12)] {
                assert!(range::med3(big, x, y).contains(range::med3(small, x, y)), "med3: {small:?} ⊑ {big:?}");
            }
        }
    }
}

/// The ranges of every value are sound at a sample of points: each concrete result of the host
/// operation (no flush, plain IEEE f32 on this machine) lies in the claimed range.
#[test]
fn v3_transfers_hold_the_concrete_results() {
    let points: Vec<f32> = [
        0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 255.0, 1e-30, -1e-30, 3e38, -3e38, MIN_NORMAL, f32::from_bits(1), 127.0, -126.0,
        INF, NEG_INF, f32::NAN, 0.3, -7.25, 1.000_000_1, 0.999_999_9,
    ]
    .into();
    let point = |x: f32| Range::of_bits(x.to_bits());
    let holds = |r: Range, x: f32| r.contains(point(x));
    for &x in &points {
        for &y in &points {
            let (a, b) = (point(x), point(y));
            assert!(holds(range::mul(a, b, false), x * y), "{x} × {y}");
            assert!(holds(range::add(a, b), x + y), "{x} + {y}");
            assert!(holds(range::max_min(true, a, b), if x.is_nan() { y } else if y.is_nan() { x } else { x.max(y) }), "max {x} {y}");
            assert!(holds(range::fma(a, b, a), x.mul_add(y, x)), "fma {x} {y}");
            let legacy = if x == 0.0 || y == 0.0 || x.is_subnormal() || y.is_subnormal() { 0.0 } else { x * y };
            assert!(holds(range::mul(a, b, true), legacy), "legacy {x} × {y}");
        }
        let a = point(x);
        assert!(holds(range::rcp(a), 1.0 / x), "1/{x}");
        assert!(holds(range::rsq(a), 1.0 / x.sqrt()), "rsq {x}");
        assert!(holds(range::sqrt(a), x.sqrt()), "sqrt {x}");
        assert!(holds(range::exp2(a), x.exp2()), "exp2 {x}");
        assert!(holds(range::rounded(a, f32::floor), x.floor()), "floor {x}");
    }
}

const S_OR_SAVEEXEC_B32: u8 = 0x3D;
const ALL_LANES: u8 = 0xC1;

/// Astra's review of 56c15ac3: `v7 = bits; v1 = 0; s_or_saveexec s0, -1; v1 = op(identity, v7);
/// exec = s0; after`. The whole-wave section is not lowered as float arithmetic: the value leaving
/// it is the wave shape's, which forwards v7 past the identity (`+0 + -0` gives -0, `min(+inf,
/// NaN)` the NaN), so `=3` claims nothing of it.
fn whole_wave(op: u8, identity: u32, bits: u32, after: &[u32]) -> ir::Program {
    let mut words = vec![
        vop1(V_MOV_B32, 7, LITERAL),
        bits,
        vop1(V_MOV_B32, 1, ZERO),
        sop1(S_OR_SAVEEXEC_B32, 0, ALL_LANES),
        vop2(op, 1, LITERAL, 7),
        identity,
        sop1(S_MOV_B32, EXEC_LO, 0),
    ];
    words.extend(after);
    let p = program(&words);
    let sections: usize = (0..p.blocks.len()).map(|b| crate::emit::wave::sections(&p, b).len()).sum();
    assert_eq!(sections, 1, "the program has its whole-wave section");
    p
}

#[test]
fn v3_a_whole_wave_sum_is_never_claimed() {
    // v4 = mul_legacy(1.0, v1), stored raw: v1 is -0 on the host, its zero test stays.
    let mut after = vec![vop2(V_MUL_LEGACY_F32, 4, ONE, 1)];
    after.extend(GLOBAL_STORE_V4);
    let p = whole_wave(V_ADD_F32, 0, 0x8000_0000, &after);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let sum = mul.read(Reg::V(1)).unwrap();
    assert_eq!(sum, find(&p, "v_add_f32", 0).write(Reg::V(1)).unwrap());
    assert_eq!(ranges_of(&p)[&sum], Range::TOP, "no +0 claimed of +0 + -0 in a section");
    let f = facts_v3(&p);
    assert!(!f.num[&sum].has(Num::NS) && !f.nonneg.contains(&sum));
    assert_eq!(f.legacy_mul_tests(mul), (false, true), "1.0 needs no test, the sum keeps its own");
    assert_eq!(f.legacy_mul_tests(mul), facts_v2(&p).legacy_mul_tests(mul));
}

#[test]
fn v3_a_whole_wave_minimum_is_never_claimed() {
    // v2 = 1/v1; v4 = mul_legacy(+0, v2), stored raw: v1 is the NaN on the host, 1/v1 too.
    let mut after = vec![vop1(V_RCP_F32, 2, vgpr(1)), vop2(V_MUL_LEGACY_F32, 4, ZERO, 2)];
    after.extend(GLOBAL_STORE_V4);
    let p = whole_wave(V_MIN_F32, PLUS_INF, 0x7FC0_1234, &after);
    let min = find(&p, "v_min_f32", 0).write(Reg::V(1)).unwrap();
    let ranges = ranges_of(&p);
    assert_eq!(ranges[&min], Range::TOP, "no +inf claimed of min(+inf, NaN) in a section");
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let rcp = ranges[&mul.read(Reg::V(2)).unwrap()];
    assert!(!rcp.finite() && rcp.nan, "{rcp:?}");
    let f = facts_v3(&p);
    assert!(f.legacy_mul_tests(mul).0, "+0 beside a factor that may be NaN keeps its test");
    assert_eq!(f.legacy_mul_tests(mul), facts_v2(&p).legacy_mul_tests(mul));
}

/// Astra's review of 56c15ac3: a host Saturate may flush for the comparison only, so
/// `max(+0, 0x80000001)` may tie and return the negative subnormal; nothing claims it is never
/// subnormal or never negative.
#[test]
fn v3_a_clamp_keeps_negative_subnormals() {
    let sub = Range::of_bits(0x8000_0001);
    let s = range::saturate(sub);
    assert!(s.contains(sub), "Saturate(0x80000001) may be 0x80000001: {s:?}");
    assert!(!s.num().has(Num::NS) && !s.nonneg(), "{s:?}");
    for x in [Range::new(-1.0, 1.0), Range::TOP] {
        let s = range::saturate(x);
        assert!(s.lo < 0.0 && s.lo >= -MIN_NORMAL && s.hi == 1.0 && !s.nan && s.negz, "{x:?} -> {s:?}");
        assert!(!s.nonneg() && !s.num().has(Num::NS) && s.finite());
    }
    // Away from the band the clamp is exact; NaN gives +0.
    let s = range::saturate(Range::new(0.25, 4.0));
    assert_eq!((s.lo, s.hi, s.nan, s.negz), (0.25, 1.0, false, false));
    assert_eq!(range::saturate(Range::of_bits(0x7FC0_0000)), Range::of_bits(0));
    assert_eq!(range::saturate(EMPTY), EMPTY);

    // A clamped move of the literal: its Num has no never-subnormal fact.
    let mov = vop3(0x180 | V_MOV_B32, 1, vgpr(2), 0, 0, 0, true);
    let mut words = vec![vop1(V_MOV_B32, 2, LITERAL), 0x8000_0001, mov[0], mov[1]];
    words.extend(after_legacy());
    let p = program(&words);
    let v1 = find(&p, "v_mul_legacy_f32", 0).read(Reg::V(1)).unwrap();
    let r = ranges_of(&p)[&v1];
    assert!(r.lo < 0.0 && !r.nonneg(), "{r:?}");
    let f = facts_v3(&p);
    assert!(!f.num[&v1].has(Num::NS) && !f.nonneg.contains(&v1));
}

/// Astra's review of 89dcbff3: reading `EXEC_LO` as a number lowers to a ballot of active lanes,
/// which on a partial wave (e.g. `[1, 1, 1]` -> `0x0000_0001`, a subnormal) differs from the
/// literal written to `EXEC_LO` (`0x5555_5555`). Ballot-derived lane masks must stay unknown
/// (`Range::TOP` / `Num(0)`) through scalar copies and phis.
#[test]
fn v3_exec_ballot_is_never_claimed() {
    let mut words = vec![
        sop1(S_MOV_B32, EXEC_LO, LITERAL as u8),
        0x5555_5555,
        sop1(S_MOV_B32, 5, EXEC_LO),
        sop1(S_MOV_B32, EXEC_LO, ALL_LANES),
        vop1(V_MOV_B32, 2, ZERO),
        vop2(V_ADD_F32, 2, 5, 2),
        vop2(V_MUL_LEGACY_F32, 4, LITERAL, 2),
        PLUS_INF,
    ];
    words.extend(GLOBAL_STORE_V4);
    let p = program(&words);
    let mul = find(&p, "v_mul_legacy_f32", 0);
    let v2 = mul.read(Reg::V(2)).unwrap();
    let s5 = find(&p, "v_add_f32", 0).read(Reg::S(5)).unwrap();
    let r = ranges_of(&p);
    assert_eq!(r[&s5], Range::TOP, "s5 copied from EXEC_LO is a ballot, never a literal");
    assert_eq!(r[&v2], Range::TOP, "v2 = s5 + 0 must stay TOP");
    let f = facts_v3(&p);
    assert_eq!(f.num[&v2], Num(0));
    assert!(!f.nonneg.contains(&v2));
    assert_eq!(f.legacy_mul_tests(mul), (false, true), "+inf needs no test, v2 keeps its zero test");
    assert_eq!(f.legacy_mul_tests(mul), facts_v2(&p).legacy_mul_tests(mul));
}

/// Wave 9-6 (`VICTORY_SHADER_INT_OPT=1`): the facts of `=3` say which sources of a float compare
/// are never NaN: a converted byte and a constant are, a register nothing defines is not. With
/// the switch off, no compare source gets facts of its own.
#[test]
fn int_opt_compare_sources_never_nan() {
    let p = program(&[
        vop1(V_CVT_F32_UBYTE0, 1, vgpr(0)),
        vopc(V_CMP_GT_F32, vgpr(1), 2),
        vopc(V_CMP_GT_F32, ONE, 1),
    ]);
    let with = |on| {
        let old = crate::emit::TEST_INT_OPT.replace(Some(on));
        let f = facts_v3(&p);
        crate::emit::TEST_INT_OPT.set(old);
        f
    };
    let (first, second) = (find(&p, "v_cmp_gt_f32", 0), find(&p, "v_cmp_gt_f32", 1));
    let on = with(true);
    assert!(on.never_nan(first, 0), "a converted byte");
    assert!(!on.never_nan(first, 1), "v2: nothing defines it");
    assert!(on.never_nan(second, 0) && on.never_nan(second, 1), "1.0 and the converted byte");
    let off = with(false);
    assert!(!off.never_nan(first, 0), "no facts for compare sources with the switch off");
    assert!(off.never_nan(second, 0), "a constant needs no facts");
}

/// Modifiers keep "never NaN" (`|x|`, `-x` of a value never NaN), and a source with no bound
/// (a NaN literal) is not proven.
#[test]
fn int_opt_never_nan_follows_the_modifiers() {
    assert_ne!(Num(Num::FIN).with_modifiers(true, false).0 & Num::FIN, 0, "|x|");
    assert_ne!(Num(Num::FIN).with_modifiers(false, true).0 & Num::FIN, 0, "-x");
    assert_ne!(Num(Num::LB).with_modifiers(true, true).0 & Num::FIN, 0, "-|x| of a value never NaN");
    assert_eq!(Num::of_bits(0x7FC0_0000).0 & Num::FIN, 0, "a NaN literal");
    assert_eq!(Num::of_bits(0x7F80_0000).0 & Num::FIN, 0, "+inf: no bound claimed, so not proven");
}

// ---- W12-18: the never-NaN lattice (`VICTORY_SHADER_NAN_LATTICE=1`) ----

const V_CMP_U_F32: u8 = 0x08;

/// `f` with the lattice switched `on`.
fn with_lattice<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = TEST_NAN_LATTICE.replace(Some(on));
    let r = f();
    TEST_NAN_LATTICE.set(old);
    r
}

/// A range with no NaN keeps "never NaN" ([`Num::NN`]) when it reaches both infinities, by an
/// operation (1/[-1, 1]) or by widening; a range that may hold a NaN, and one never reached,
/// claim nothing. Off, the facts are those before.
#[test]
fn nan_lattice_keeps_never_nan_through_infinite_ranges() {
    let wide = range::rcp(Range::new(-1.0, 1.0));
    assert!(!wide.nan && wide.lo == f32::NEG_INFINITY && wide.hi == f32::INFINITY, "{wide:?}");
    assert_eq!(with_lattice(false, || wide.num()), Num(0), "off: no bound, nothing claimed");
    let on = with_lattice(true, || wide.num());
    assert!(on.never_nan() && on.has(Num::NN) && !on.has(Num::UB) && !on.has(Num::LB), "{on:?}");
    let widened = Range::new(0.0, 1.0).widen(Range::new(-2.0, 2.0));
    assert_eq!((widened.lo, widened.hi), (f32::NEG_INFINITY, f32::INFINITY));
    assert!(with_lattice(true, || widened.num()).never_nan(), "widened to the infinities");
    assert!(!with_lattice(false, || widened.num()).never_nan());
    assert!(!with_lattice(true, || Range::TOP.num()).never_nan(), "a NaN stays possible");
    assert!(!with_lattice(true, || range::EMPTY.num()).never_nan(), "never reached: nothing claimed");
    let half = Range::new(0.0, f32::INFINITY);
    assert_eq!(with_lattice(true, || half.num()).0 & !Num::NN, with_lattice(false, || half.num()).0, "only NN added");
}

/// Constants: a number or an infinity is never NaN, a NaN pattern (quiet or signalling, either
/// sign) is not; minimums, maximums and medians with one operand never NaN are never NaN (the
/// host's FMax and FMin skip a NaN: `max(x, +inf)` is +inf whatever `x` is); the modifiers keep
/// it. Off, every fact is the one before.
#[test]
fn nan_lattice_facts_of_constants_and_operations() {
    let inf = with_lattice(false, || Num::of_bits(0x7F80_0000));
    for (bits, never) in [
        (0u32, true), (0x8000_0000, true), (0x3F80_0000, true), (0x0000_0001, true),
        (0x7F80_0000, true), (0xFF80_0000, true),
        (0x7FC0_0000, false), (0xFFC0_0000, false), (0x7F80_0001, false), (0xFF80_0001, false),
    ] {
        let on = with_lattice(true, || Num::of_bits(bits));
        let off = with_lattice(false, || Num::of_bits(bits));
        assert_eq!(on.never_nan(), never, "{bits:#010x}");
        assert_eq!(on.0 & !Num::NN, off.0, "{bits:#010x}: only NN added");
        assert!(!off.has(Num::NN), "{bits:#010x}: off");
    }
    assert!(!inf.has(Num::NN), "off: +inf has no bound, so not proven");
    let inf_on = with_lattice(true, || Num::of_bits(0x7F80_0000));
    let neg_inf_on = with_lattice(true, || Num::of_bits(0xFF80_0000));
    assert!(with_lattice(true, || Num::max_min(true, Num(0), inf_on)).never_nan(), "max(x, +inf)");
    assert!(with_lattice(true, || Num::max_min(false, Num(0), neg_inf_on)).never_nan(), "min(x, -inf)");
    assert_eq!(with_lattice(false, || Num::max_min(true, Num(0), inf)), Num(0), "off: as before");
    assert!(!with_lattice(true, || Num::max_min(true, Num(0), Num(0))).never_nan(), "max(NaN, NaN)");
    assert!(with_lattice(true, || Num::med3([Num(0), Num(0), inf_on])).never_nan());
    assert!(!with_lattice(true, || Num::med3([Num(0), Num(0), Num(0)])).never_nan());
    for (abs, neg) in [(true, false), (false, true), (true, true)] {
        assert!(Num(Num::NN).with_modifiers(abs, neg).never_nan(), "abs {abs} neg {neg}");
    }
    assert!(with_lattice(true, || Num::of_constant(&Operand::Const(242))).is_some_and(|n| n.has(Num::NN)), "1.0");
    assert_eq!(with_lattice(false, || Num::of_constant(&Operand::Const(242))), Some(Num(Num::NS | Num::NZ | Num::FIN)));
}

/// `v1 = 1/float(v0)`: either infinity, never NaN. Then, with `guarded`, `v1 = <new>` in the
/// lanes of `v0 > v3` only (`new`: `1/float(v4)`, never NaN either, or `v5`, which nothing
/// defines); then `v_cmp_neq_f32 vcc, 0, v1`.
fn reciprocal_program(guarded: bool, new_proven: bool) -> ir::Program {
    let mut words = vec![
        vop1(V_CVT_F32_I32, 2, vgpr(0)),
        vop1(V_RCP_F32, 1, vgpr(2)),
        vop1(V_CVT_F32_I32, 4, vgpr(4)),
        vop1(V_RCP_F32, 4, vgpr(4)),
    ];
    if guarded {
        words.extend([
            vopc(V_CMP_GT_F32, vgpr(0), 3),
            sop1(S_AND_SAVEEXEC_B32, 0, VCC),
            vop1(V_MOV_B32, 1, vgpr(if new_proven { 4 } else { 5 })),
            sop1(S_MOV_B32, EXEC_LO, 0),
        ]);
    }
    words.push(vopc(V_CMP_NEQ_F32, ZERO, 1));
    program(&words)
}

/// W12-18 in the facts of a program (`VICTORY_FLOAT_LEAN=3`): a reciprocal that may be either
/// infinity keeps its NaN test only with the lattice off; a write under a narrowed EXEC keeps
/// "never NaN" when the new and the old value are both never NaN, and loses it when either may
/// be a NaN.
#[test]
fn nan_lattice_proves_infinite_reciprocals_and_guarded_writes() {
    let never_nan = |p: &ir::Program, on: bool| {
        with_lattice(on, || {
            let old = crate::emit::TEST_INT_OPT.replace(Some(false));
            let f = facts_v3(p);
            crate::emit::TEST_INT_OPT.set(old);
            f.never_nan(find(p, "v_cmp_neq_f32", 0), 1)
        })
    };
    let plain = reciprocal_program(false, true);
    assert!(never_nan(&plain, true), "1/x of a converted integer: ±inf, never NaN");
    assert!(!never_nan(&plain, false), "off: no bound, so not proven");
    let kept = reciprocal_program(true, true);
    assert!(guarded(&kept, "v_mov_b32", 0), "the move runs in the compare's lanes only");
    assert!(never_nan(&kept, true), "new and old value both never NaN");
    assert!(!never_nan(&kept, false));
    let lost = reciprocal_program(true, false);
    assert!(!never_nan(&lost, true), "the new value may be a NaN");
}

/// W12-18 review: with the lattice, `min(+inf, v7)` in a whole-wave section would be never NaN
/// (the host's FMin skips a NaN), but the section's value is the wave shape's, which forwards
/// the NaN in v7. Neither the minimum nor `1/min` is proven never NaN: the unordered compare
/// over them keeps its NaN tests.
#[test]
fn nan_lattice_claims_nothing_of_a_whole_wave_minimum() {
    let after = [vop1(V_RCP_F32, 2, vgpr(1)), vopc(V_CMP_U_F32, vgpr(1), 2)];
    let p = whole_wave(V_MIN_F32, PLUS_INF, 0x7FC0_1234, &after);
    let min = find(&p, "v_min_f32", 0).write(Reg::V(1)).unwrap();
    let cmp = find(&p, "v_cmp_u_f32", 0);
    assert_eq!(cmp.read(Reg::V(1)), Some(min), "the compare reads the section's minimum");
    let f = with_lattice(true, || {
        let old = crate::emit::TEST_INT_OPT.replace(Some(false));
        let f = facts_v3(&p);
        crate::emit::TEST_INT_OPT.set(old);
        f
    });
    assert!(!f.num[&min].never_nan(), "min(+inf, NaN) in a section: {:?}", f.num[&min]);
    assert!(!f.never_nan(cmp, 0), "the minimum keeps its NaN test");
    assert!(!f.never_nan(cmp, 1), "1/min keeps its NaN test");
}

/// W12-18 review (Astra P2): with the lattice off, `VICTORY_FLOAT_LEAN=2` facts are the ones
/// before it. `v1 = vcc ? 2.0 : 1.0` (a dynamic value, never zero, never subnormal), then 16
/// chained `v_rcp_f32` and `v_mul_legacy_f32 v4, rcp16, v1` stored raw. Visiting the
/// reciprocals' sources would reach v1 at the depth cutoff first and memoize nothing proven of
/// it, so its zero test would come back; off, the reciprocals are not visited.
#[test]
fn nan_lattice_off_keeps_the_v2_memo_past_reciprocal_chains() {
    let select = vop3_3(0x100 | V_CNDMASK_B32 as u16, 1, [ONE, TWO, VCC as u16]);
    let mut words = vec![select[0], select[1], vop1(V_RCP_F32, 2, vgpr(1))];
    words.extend([vop1(V_RCP_F32, 2, vgpr(2)); 15]);
    words.push(vop2(V_MUL_LEGACY_F32, 4, vgpr(2), 1));
    let p = stored(&words);
    let x = find(&p, "v_cndmask_b32", 0).write(Reg::V(1)).expect("the select writes v1");
    let mul = find(&p, "v_mul_legacy_f32", 0);
    assert_eq!(mul.read(Reg::V(1)), Some(x), "the product reads the select");
    assert_eq!(mul.read(Reg::V(2)), find(&p, "v_rcp_f32", 15).write(Reg::V(2)), "and the 16th reciprocal");
    let f = with_lattice(false, || facts_v2(&p));
    assert_eq!(f.num[&x], Num(Num::NS | Num::NZ | Num::FIN), "off: the select's memo is its own facts");
    assert_eq!(f.legacy_mul_tests(mul), (true, false), "off: no zero test of the select");
}
