use super::bitcode::view::OpView;
use super::bitcode::{Attr, Bin, Cast, Module, Term, V};
use super::{AgxFp16SatOpt, with_agx_fp16_sat_opt};
use crate::msl::{self, MathMode, Options};

#[test]
fn lever_parsing_and_ablation_modes() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("2"), Some("invalid")] {
        let m = AgxFp16SatOpt::parse(off);
        assert_eq!(m, AgxFp16SatOpt::Off, "{off:?}");
        assert!(!m.is_on() && !m.fp16() && !m.sat());
        assert_eq!(m.key(), None);
    }
    for all in ["1", "on", "ON", "all", " ALL "] {
        let m = AgxFp16SatOpt::parse(Some(all));
        assert_eq!(m, AgxFp16SatOpt::All, "{all:?}");
        assert!(m.is_on() && m.fp16() && m.sat());
        assert_eq!(m.key(), Some("all"));
    }
    for fp16 in ["fp16", "FP16", " fp16 "] {
        let m = AgxFp16SatOpt::parse(Some(fp16));
        assert_eq!(m, AgxFp16SatOpt::Fp16, "{fp16:?}");
        assert!(m.is_on() && m.fp16() && !m.sat());
        assert_eq!(m.key(), Some("fp16"));
    }
    for sat in ["sat", "SAT", " sat "] {
        let m = AgxFp16SatOpt::parse(Some(sat));
        assert_eq!(m, AgxFp16SatOpt::Sat, "{sat:?}");
        assert!(m.is_on() && !m.fp16() && m.sat());
        assert_eq!(m.key(), Some("sat"));
    }
}

fn minimal_cs() -> (Module, usize, V) {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let ltid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(ltid_ty);
    let ltid_fn = m.function("dx.op.threadIdInGroup.i32", ltid_ty, Some(Attr::ReadNone), false);
    let b = m.new_block();
    let k95 = m.i32(95);
    let k0 = m.i32(0);
    let tid = m.call(b, ltid_fn, vec![k95, k0]);
    (m, b, tid)
}

fn print_msl(m: &Module, mode: AgxFp16SatOpt) -> String {
    let opts = Options { agx_fp16_sat: mode, ..Options::DEFAULT };
    let k = msl::with_options(opts, || msl::print(m, [32, 1, 1], Some(32))).unwrap();
    k.source(&[], MathMode::Safe).unwrap()
}

#[test]
fn msl_ushort_native_ops_stop_widening_to_uint() {
    let (mut m, b, tid) = minimal_cs();
    let i16t = m.int(16);
    let i32t = m.int(32);
    let a = m.cast(b, Cast::Trunc, tid, i16t);
    let k7 = m.int_const(i16t, 7);
    let _add = m.bin(b, Bin::Add, a, k7);
    let _sub = m.bin(b, Bin::Sub, a, k7);
    let _mul = m.bin(b, Bin::Mul, a, k7);
    let _and = m.bin(b, Bin::And, a, k7);
    let _or = m.bin(b, Bin::Or, a, k7);
    let _xor = m.bin(b, Bin::Xor, a, k7);
    let _shl = m.bin(b, Bin::Shl, a, k7);
    let _shr = m.bin(b, Bin::LShr, a, k7);
    let imad_ty = m.func_ty(i16t, vec![i32t, i16t, i16t, i16t]);
    m.ptr(imad_ty);
    let imad_fn = m.function("dx.op.tertiary.i16", imad_ty, Some(Attr::ReadNone), false);
    let k48 = m.i32(48);
    let _imad = m.call(b, imad_fn, vec![k48, a, k7, a]);
    m.terminate(b, Term::Ret);

    let off = print_msl(&m, AgxFp16SatOpt::Off);
    let sat_only = print_msl(&m, AgxFp16SatOpt::Sat);
    let fp16 = print_msl(&m, AgxFp16SatOpt::Fp16);

    assert_eq!(off, sat_only, "sat-only must not change ushort ops");
    assert_eq!(off.matches("ushort(uint(").count(), 9, "baseline widens all 9 ushort ops:\n{off}");
    // +, -, &, |, ^ stay native ushort (zero int32 overflow UB);
    // *, <<, >>, imad keep the safe uint form (no int32 overflow UB, exact shift >= 16 semantics).
    assert_eq!(fp16.matches("ushort(uint(").count(), 4, "only *, <<, >>, imad keep uint form:\n{fp16}");
    assert!(fp16.contains("ushort(v1 + ushort(0x7))"), "native ushort add:\n{fp16}");
    assert!(fp16.contains("ushort(v1 - ushort(0x7))"), "native ushort sub:\n{fp16}");
    assert!(fp16.contains("ushort(v1 & ushort(0x7))"), "native ushort and:\n{fp16}");
    assert!(fp16.contains("ushort(v1 | ushort(0x7))"), "native ushort or:\n{fp16}");
    assert!(fp16.contains("ushort(v1 ^ ushort(0x7))"), "native ushort xor:\n{fp16}");
    assert!(fp16.contains("ushort(uint(v1) * uint(ushort(0x7)))"), "safe uint mul:\n{fp16}");
    assert!(fp16.contains("ushort(uint(v1) << uint(ushort(0x7)))"), "safe uint shl:\n{fp16}");
    assert!(fp16.contains("ushort(uint(v1) >> uint(ushort(0x7)))"), "safe uint lshr:\n{fp16}");
    assert!(fp16.contains("ushort(uint(v1) * uint(ushort(0x7)) + uint(v1))"), "safe uint imad:\n{fp16}");
    assert!(!fp16.contains("& 15u"), "must never apply & 15u shift mask:\n{fp16}");
}

#[test]
fn msl_half_neg_and_fmad_under_fp16() {
    let (mut m, b, tid) = minimal_cs();
    let i16t = m.int(16);
    let i32t = m.int(32);
    let f16t = m.half();
    let bits = m.cast(b, Cast::Trunc, tid, i16t);
    let h = m.cast(b, Cast::Bitcast, bits, f16t);
    let neg_zero = m.f16(0x8000);
    let pos_zero = m.f16(0x0000);
    let _neg = m.bin(b, Bin::Sub, neg_zero, h);
    let _pos_sub = m.bin(b, Bin::Sub, pos_zero, h);
    let fmad_ty = m.func_ty(f16t, vec![i32t, f16t, f16t, f16t]);
    m.ptr(fmad_ty);
    let fmad_fn = m.function("dx.op.tertiary.f16", fmad_ty, Some(Attr::ReadNone), false);
    let k46 = m.i32(46);
    let h1 = m.f16(0x3C00);
    let _fmad = m.call(b, fmad_fn, vec![k46, h, h1, h]);
    m.terminate(b, Term::Ret);

    let off = print_msl(&m, AgxFp16SatOpt::Off);
    let fp16 = print_msl(&m, AgxFp16SatOpt::Fp16);
    assert!(off.contains("as_type<half>(ushort(0x8000)) - "));
    assert!(!fp16.contains("0x8000"), "fp16 mode prints -h instead of -0.0h - h:\n{fp16}");
    assert_eq!(fp16.matches("= -v").count(), 1, "only -0.0h - h may become unary -h, never +0.0h - h:\n{fp16}");
    assert!(
        fp16.contains("as_type<half>(ushort(0x0000)) - v"),
        "+0.0h - h must stay subtraction to preserve +0.0 - (+0.0) == +0.0:\n{fp16}"
    );
    assert!(fp16.contains("fma(v"), "FMad.f16 prints as Metal fma:\n{fp16}");
}

#[test]
fn msl_saturate_fold_respects_nan_and_signed_zero_semantics() {
    let (mut m, b, tid) = minimal_cs();
    let i32t = m.int(32);
    let f32t = m.float();
    let f16t = m.half();
    let i16t = m.int(16);

    let bin32_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
    m.ptr(bin32_ty);
    let bin32 = m.function("dx.op.binary.f32", bin32_ty, Some(Attr::ReadNone), false);
    let bin16_ty = m.func_ty(f16t, vec![i32t, f16t, f16t]);
    m.ptr(bin16_ty);
    let bin16 = m.function("dx.op.binary.f16", bin16_ty, Some(Attr::ReadNone), false);

    let k35 = m.i32(35); // FMax
    let k36 = m.i32(36); // FMin
    let pzero = m.f32(0x0000_0000);
    let nzero = m.f32(0x8000_0000);
    let one = m.f32(0x3F80_0000);

    // 1. Unknown float (bitcast from tid: could be NaN) -> fmin(fmax(x, +0.0), 1.0): ALWAYS safe to fold.
    let maybe_nan = m.cast(b, Cast::Bitcast, tid, f32t);
    let mx1 = m.call(b, bin32, vec![k35, maybe_nan, pzero]);
    let _sat1 = m.call(b, bin32, vec![k36, mx1, one]);

    // 2. Unknown float -> fmax(fmin(x, 1.0), +0.0): NaN gives 1.0 != saturate(NaN)=0.0 -> MUST NOT fold!
    let mn2 = m.call(b, bin32, vec![k36, maybe_nan, one]);
    let _nosat2 = m.call(b, bin32, vec![k35, mn2, pzero]);

    // 3. Provably non-NaN float (UiToFp) -> fmax(fmin(x, 1.0), +0.0): SAFE to fold!
    let non_nan = m.cast(b, Cast::UiToFp, tid, f32t);
    let mn3 = m.call(b, bin32, vec![k36, non_nan, one]);
    let _sat3 = m.call(b, bin32, vec![k35, mn3, pzero]);

    // 4. Negative zero in fmax(x, -0.0): MUST NOT fold!
    let mx4 = m.call(b, bin32, vec![k35, maybe_nan, nzero]);
    let _nosat4 = m.call(b, bin32, vec![k36, mx4, one]);

    // 5. Half fmin(fmax(h, +0.0h), 1.0h): SAFE to fold to saturate(h)!
    let hbits = m.cast(b, Cast::Trunc, tid, i16t);
    let h = m.cast(b, Cast::Bitcast, hbits, f16t);
    let h0 = m.f16(0x0000);
    let h1 = m.f16(0x3C00);
    let hmx = m.call(b, bin16, vec![k35, h, h0]);
    let _hsat = m.call(b, bin16, vec![k36, hmx, h1]);

    m.terminate(b, Term::Ret);

    let off = print_msl(&m, AgxFp16SatOpt::Off);
    let fp16_only = print_msl(&m, AgxFp16SatOpt::Fp16);
    let sat = print_msl(&m, AgxFp16SatOpt::Sat);

    assert_eq!(off, fp16_only, "fp16-only must not fold saturate");
    assert!(!off.contains("saturate("));
    assert_eq!(sat.matches("fast::saturate(").count(), 2, "expected 2 f32 saturate folds:\n{sat}");
    assert_eq!(sat.matches("saturate(").count(), 3, "expected 2 f32 + 1 f16 saturate folds:\n{sat}");
    assert!(sat.contains("fast::fmax(") && sat.contains("fast::fmin("), "unsafe cases must not fold:\n{sat}");
}

#[test]
fn msl_is_known_not_nan_branches() {
    let (mut m, b, tid) = minimal_cs();
    let i32t = m.int(32);
    let f32t = m.float();
    let f16t = m.half();
    let i16t = m.int(16);

    let un32_ty = m.func_ty(f32t, vec![i32t, f32t]);
    m.ptr(un32_ty);
    let un32 = m.function("dx.op.unary.f32", un32_ty, Some(Attr::ReadNone), false);
    let bin32_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
    m.ptr(bin32_ty);
    let bin32 = m.function("dx.op.binary.f32", bin32_ty, Some(Attr::ReadNone), false);
    let bin16_ty = m.func_ty(f16t, vec![i32t, f16t, f16t]);
    m.ptr(bin16_ty);
    let bin16 = m.function("dx.op.binary.f16", bin16_ty, Some(Attr::ReadNone), false);

    let k6 = m.i32(6);   // FAbs
    let k7 = m.i32(7);   // Saturate
    let k26 = m.i32(26); // Round_ne
    let k35 = m.i32(35); // FMax
    let k36 = m.i32(36); // FMin
    let pzero = m.f32(0x0000_0000);
    let one = m.f32(0x3F80_0000);
    let two = m.f32(0x4000_0000);
    let nan32 = m.f32(0x7FC0_0000);
    let h0 = m.f16(0x0000);
    let h1 = m.f16(0x3C00);
    let h2 = m.f16(0x4000);
    let nan16 = m.f16(0x7E00);

    let maybe_nan = m.cast(b, Cast::Bitcast, tid, f32t);
    let sitofp = m.cast(b, Cast::SiToFp, tid, f32t);
    let sat_in = m.call(b, un32, vec![k7, maybe_nan]);
    let abs_safe = m.call(b, un32, vec![k6, sitofp]);
    let abs_unsafe = m.call(b, un32, vec![k6, maybe_nan]);
    let rne_safe = m.call(b, un32, vec![k26, sitofp]);
    let fmax_safe = m.call(b, bin32, vec![k35, maybe_nan, two]);
    let fmax_unsafe = m.call(b, bin32, vec![k35, maybe_nan, maybe_nan]);
    let hbits = m.cast(b, Cast::Trunc, tid, i16t);
    let h_maybe = m.cast(b, Cast::Bitcast, hbits, f16t);
    let hfmin_safe = m.call(b, bin16, vec![k36, h_maybe, h2]);

    // Safe fmax(fmin(x, 1.0), +0.0) cases (6 f32 + 2 f16 = 8 folds total):
    for x in [two, sitofp, sat_in, abs_safe, rne_safe, fmax_safe] {
        let mn = m.call(b, bin32, vec![k36, x, one]);
        let _ = m.call(b, bin32, vec![k35, mn, pzero]);
    }
    for h in [h2, hfmin_safe] {
        let mn = m.call(b, bin16, vec![k36, h, h1]);
        let _ = m.call(b, bin16, vec![k35, mn, h0]);
    }

    // Unsafe fmax(fmin(x, 1.0), +0.0) cases (3 f32 + 1 f16: must NOT fold):
    for x in [nan32, abs_unsafe, fmax_unsafe] {
        let mn = m.call(b, bin32, vec![k36, x, one]);
        let _ = m.call(b, bin32, vec![k35, mn, pzero]);
    }
    let hmn_nan = m.call(b, bin16, vec![k36, nan16, h1]);
    let _ = m.call(b, bin16, vec![k35, hmn_nan, h0]);

    m.terminate(b, Term::Ret);

    let sat = print_msl(&m, AgxFp16SatOpt::Sat);
    // 1 original unary saturate + 6 folded f32 saturates = 7 fast::saturate; + 2 folded f16 saturates = 9 total.
    assert_eq!(sat.matches("fast::saturate(").count(), 7, "expected 1 + 6 f32 saturates:\n{sat}");
    assert_eq!(sat.matches("saturate(").count(), 9, "expected 7 f32 + 2 f16 saturates:\n{sat}");
    // The 3 unsafe f32 + 1 unsafe f16 outer fmax(fmin(...), +0.0) remain unfolded:
    assert_eq!(sat.matches("= fast::fmax(").count(), 5, "expected 2 inner fmax + 3 unfolded f32 fmax:\n{sat}");
    assert_eq!(sat.matches("= fmax(").count(), 1, "expected 1 unfolded f16 fmax:\n{sat}");
}

#[test]
fn known_u24_and_i24_boundaries_and_mul24_shift_elision() {
    let build_mul24 = || {
        let (mut m, b, ltid) = minimal_cs();
        let i32t = m.int(32);
        let i16t = m.int(16);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let unknown = m.call(b, tid_fn, vec![k93, k0]); // SV_DispatchThreadID can exceed 2^24!

        let c_u24_max = m.i32(0x00FF_FFFF);
        let c_u24_over = m.i32(0x0100_0000);
        let c_i24_max = m.i32(0x007F_FFFF);
        let c_i24_min = m.i32((-0x0080_0000i32) as u32);
        let c_i24_over = m.i32(0x0080_0000);
        let c_i24_under = m.i32((-0x0080_0001i32) as u32);
        let k7 = m.i32(7);
        let k8 = m.i32(8);
        let k9 = m.i32(9);

        let trunc16 = m.cast(b, Cast::Trunc, unknown, i16t);
        let zext16 = m.cast(b, Cast::ZExt, trunc16, i32t);
        let sext16 = m.cast(b, Cast::SExt, trunc16, i32t);
        let lshr7 = m.bin(b, Bin::LShr, unknown, k7);
        let lshr8 = m.bin(b, Bin::LShr, unknown, k8);
        let lshr9 = m.bin(b, Bin::LShr, unknown, k9);
        let ashr7 = m.bin(b, Bin::AShr, unknown, k7);
        let ashr8 = m.bin(b, Bin::AShr, unknown, k8);
        let masked_u24 = m.bin(b, Bin::And, unknown, c_u24_max);
        let masked_i24 = m.bin(b, Bin::And, unknown, c_i24_max);
        let or_u24 = m.bin(b, Bin::Or, ltid, zext16);
        let or_bad = m.bin(b, Bin::Or, ltid, unknown);
        let xor_u24 = m.bin(b, Bin::Xor, ltid, masked_u24);
        let xor_bad = m.bin(b, Bin::Xor, ltid, unknown);
        let k_u24_bound = m.i32(1u32 << 24);
        let k_u24_bound_plus1 = m.i32((1u32 << 24) + 1);
        let urem_ok = m.bin(b, Bin::URem, unknown, k_u24_bound);
        let urem_bad = m.bin(b, Bin::URem, unknown, k_u24_bound_plus1);
        let urem_zero = m.bin(b, Bin::URem, unknown, k0);
        let k256 = m.i32(256);
        let k255 = m.i32(255);
        let udiv_ok = m.bin(b, Bin::UDiv, unknown, k256);
        let udiv_bad = m.bin(b, Bin::UDiv, unknown, k255);
        let cond = m.cmp(b, super::bitcode::pred::EQ, ltid, k0);
        let sel_u24_ok = m.select(b, cond, ltid, zext16);
        let sel_u24_bad = m.select(b, cond, ltid, unknown);
        let sel_i24_ok = m.select(b, cond, ltid, sext16);
        let sel_i24_bad = m.select(b, cond, sext16, unknown);
        let bin_i32_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_i32_ty);
        let bin_i32 = m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);
        let k37 = m.i32(37); // IMax
        let k38 = m.i32(38); // IMin
        let k39 = m.i32(39); // UMax
        let k40 = m.i32(40); // UMin
        let umax_ok = m.call(b, bin_i32, vec![k39, ltid, masked_u24]);
        let umax_bad = m.call(b, bin_i32, vec![k39, ltid, unknown]);
        let umin_ok = m.call(b, bin_i32, vec![k40, unknown, ltid]);
        let umin_bad = m.call(b, bin_i32, vec![k40, unknown, unknown]);
        let imax_ok = m.call(b, bin_i32, vec![k37, ltid, sext16]);
        let imax_bad = m.call(b, bin_i32, vec![k37, sext16, unknown]);
        let imin_ok = m.call(b, bin_i32, vec![k38, ltid, sext16]);
        let imin_bad = m.call(b, bin_i32, vec![k38, sext16, unknown]);

        // u24 checks
        assert!(m.known_u24(c_u24_max));
        assert!(!m.known_u24(c_u24_over));
        assert!(m.known_u24(ltid));
        assert!(!m.known_u24(unknown), "SV_DispatchThreadID can exceed 2^24");
        assert!(m.known_u24(zext16));
        assert!(!m.known_u24(sext16));
        assert!(!m.known_u24(lshr7));
        assert!(m.known_u24(lshr8));
        assert!(m.known_u24(masked_u24));
        assert!(m.known_u24(or_u24));
        assert!(!m.known_u24(or_bad));
        assert!(m.known_u24(xor_u24));
        assert!(!m.known_u24(xor_bad));
        assert!(m.known_u24(urem_ok));
        assert!(!m.known_u24(urem_bad));
        assert!(!m.known_u24(urem_zero));
        assert!(m.known_u24(udiv_ok));
        assert!(!m.known_u24(udiv_bad));
        assert!(m.known_u24(sel_u24_ok));
        assert!(!m.known_u24(sel_u24_bad));
        assert!(m.known_u24(umax_ok));
        assert!(!m.known_u24(umax_bad));
        assert!(m.known_u24(umin_ok));
        assert!(!m.known_u24(umin_bad));

        // i24 checks
        assert!(m.known_i24(c_i24_max));
        assert!(m.known_i24(c_i24_min));
        assert!(!m.known_i24(c_i24_over));
        assert!(!m.known_i24(c_i24_under));
        assert!(m.known_i24(ltid));
        assert!(!m.known_i24(unknown));
        assert!(m.known_i24(sext16));
        assert!(m.known_i24(zext16));
        assert!(!m.known_i24(ashr7));
        assert!(m.known_i24(ashr8));
        assert!(!m.known_i24(lshr8), "lshr 8 can have bit 23 = 1 while bits 31..24 = 0");
        assert!(m.known_i24(lshr9));
        assert!(m.known_i24(masked_i24));
        assert!(!m.known_i24(masked_u24));
        assert!(m.known_i24(sel_i24_ok));
        assert!(!m.known_i24(sel_i24_bad));
        assert!(m.known_i24(imax_ok));
        assert!(!m.known_i24(imax_bad));
        assert!(m.known_i24(imin_ok));
        assert!(!m.known_i24(imin_bad));

        let sh1 = m.bin(b, Bin::Shl, ltid, k8);
        let u24_pair = m.bin(b, Bin::LShr, sh1, k8);
        let sh2 = m.bin(b, Bin::Shl, sext16, k8);
        let i24_pair = m.bin(b, Bin::AShr, sh2, k8);
        let prod = m.bin(b, Bin::Mul, u24_pair, i24_pair);
        let void = m.void();
        let store_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(store_ty);
        let store_fn = m.function("dx.op.bufferStore.i32", store_ty, Some(Attr::NoUnwind), false);
        m.call(b, store_fn, vec![k0, prod]);
        m.terminate(b, Term::Ret);
        m
    };

    let mut m_off = build_mul24();
    with_agx_fp16_sat_opt(AgxFp16SatOpt::Off, || {
        m_off.optimise(super::bitcode::opt::DEAD | super::bitcode::opt::FOLD);
    });
    let mut m_sat = build_mul24();
    with_agx_fp16_sat_opt(AgxFp16SatOpt::Sat, || {
        m_sat.optimise(super::bitcode::opt::DEAD | super::bitcode::opt::FOLD);
    });

    let count_shifts = |module: &Module| {
        module
            .view_body(0)
            .iter()
            .filter(|&&i| {
                matches!(
                    module.view_inst(i).1,
                    OpView::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, _)
                )
            })
            .count()
    };
    assert_eq!(count_shifts(&m_off), 4, "baseline keeps the 4 shift ops");
    assert_eq!(count_shifts(&m_sat), 0, "sat mode elides both u24 and i24 shift pairs");
}
