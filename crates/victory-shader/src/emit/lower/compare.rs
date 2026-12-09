//! Lowering of `v_cmp*` / `v_cmpx*`: float, class, 64-bit and 32/16-bit
//! integer compares, written to the lanes' bits.

use super::{Bin, Fields, Inst, Lower, V, Why, pred};

impl Lower<'_> {
    pub(super) fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        if matches!(ty, "f32" | "f16")
            && op != "class"
            && let Some(r) = self.same_value_compare(inst, op, ty)?
        {
            self.lane_bits_for(inst, r);
            return Ok(());
        }
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == "f16";
                let x = if f16 {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let mut h = self.half_src(inst, 0)?;
                    if v.abs & 1 != 0 {
                        let m = self.s.m.i32(0x7FFF);
                        h = self.s.m.bin(c, Bin::And, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.s.m.i32(0x8000);
                        h = self.s.m.bin(c, Bin::Xor, h, s);
                    }
                    h
                } else {
                    self.sign_src(inst, 0)?
                };
                let mask = self.src(inst, 1)?;
                if !f16
                    && super::super::shader_opt() & super::super::bitcode::opt::SPILL_DIET_V2 != 0
                    && let Some(m) = self.s.m.int_value(mask)
                {
                    let r = self.class_const(x, m as u32);
                    self.lane_bits_for(inst, r);
                    return Ok(());
                }
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10, 15, 0x1F, 0x03FF, 0x0200)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (k_exp, k_sign, k_emax, mant, quiet) = (
                    k(self, exp_sh),
                    k(self, sign_sh),
                    k(self, exp_mask),
                    k(self, mant_mask),
                    k(self, quiet_bit),
                );
                let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                let e = self.s.m.bin(c, Bin::And, e, k_emax);
                let m = self.s.m.bin(c, Bin::And, x, mant);
                let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                let zero = k(self, 0);
                let (e0, emax) = (
                    self.s.m.cmp(c, pred::EQ, e, zero),
                    self.s.m.cmp(c, pred::EQ, e, k_emax),
                );
                let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                let q = self.s.m.bin(c, Bin::And, x, quiet);
                let q = self.s.m.cmp(c, pred::NE, q, zero);
                // Positive classes 6-9; negative ones are 11 minus those.
                let (normal, inf, zero_c, denorm) =
                    (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                let t = self.s.m.select(c, m0, zero_c, denorm);
                let t = self.s.m.select(c, e0, t, normal);
                let t = self.s.m.select(c, emax, inf, t);
                let eleven = k(self, 11);
                let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                let t = self.s.m.select(c, is_neg, mirrored, t);
                let (one, snan) = (k(self, 1), k(self, 0));
                let nan_class = self.s.m.select(c, q, one, snan);
                let yes = self.s.m.bool(true);
                let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                let nan = self.s.m.bin(c, Bin::And, nan, emax);
                let t = self.s.m.select(c, nan, nan_class, t);
                let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                self.s.m.cmp(c, pred::NE, bit, zero)
            }
            "f32" | "f16" => {
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                if super::super::native_fcmp() {
                    // MSC with DisableNanInfOptimization preserves IEEE NaN semantics.
                    let p = match op {
                        "f" => pred::FALSE,
                        "lt" => pred::OLT,
                        "eq" => pred::OEQ,
                        "le" => pred::OLE,
                        "gt" => pred::OGT,
                        "lg" => {
                            // `fcmp one` is unordered on some hosts.
                            let lt = self.s.m.cmp(c, pred::OLT, a, b);
                            let gt = self.s.m.cmp(c, pred::OGT, a, b);
                            let r = self.s.m.bin(c, Bin::Or, lt, gt);
                            self.lane_bits_for(inst, r);
                            return Ok(());
                        }
                        "ge" => pred::OGE,
                        "o" => pred::ORD,
                        "u" => pred::UNO,
                        "nge" => pred::ULT,
                        "nlg" => pred::UEQ,
                        "ngt" => pred::ULE,
                        "nle" => pred::UGT,
                        "neq" => pred::UNE,
                        "nlt" => pred::UGE,
                        "tru" => pred::TRUE,
                        _ => return Err(inst.name()),
                    };
                    self.s.m.cmp(c, p, a, b)
                } else if !matches!(op, "f" | "tru") {
                    // A NaN told by its bits ([`Self::is_nan_f32`]): the host
                    // compiler may build DXIL under fast math and fold the NaN
                    // case of an fcmp away, and the title's NaN guards are such
                    // compares (`v_cmp_u_f32 x, x`, `v_cmp_neq_f32 x, x`). An
                    // ordered compare is the ordered fcmp and no NaN, an
                    // unordered one the ordered fcmp of its sense or a NaN, so
                    // no fcmp is left whose NaN case decides the result (after
                    // ProjectLeonida/mandy a4fcebbf1, from voidopcode/vilocity
                    // 598050b, GPL-3.0-or-later). The halves came in as f32
                    // (`legacyF16ToF32` keeps a NaN one).
                    //
                    // `VICTORY_SHADER_INT_OPT=1`: a source `VICTORY_FLOAT_LEAN=3` proves never
                    // NaN has no test (its test is false); with neither tested, no NaN reaches
                    // the fcmp, whose ordered sense is then the compare's.
                    let free = if ty == "f32" { self.nan_free::<2>(inst) } else { [false; 2] };
                    let nan_a = (!free[0]).then(|| self.is_nan_f32(a));
                    let nan_b = (!free[1]).then(|| self.is_nan_f32(b));
                    let nan = match (nan_a, nan_b) {
                        (Some(x), Some(y)) => Some(self.s.m.bin(c, Bin::Or, x, y)),
                        (x, y) => x.or(y),
                    };
                    let no_nan = nan.map(|n| {
                        let yes = self.s.m.bool(true);
                        self.s.m.bin(c, Bin::Xor, n, yes)
                    });
                    let lg = |l: &mut Self| {
                        // `olt | ogt`: `fcmp one` is unordered on some hosts.
                        let lt = l.s.m.cmp(c, pred::OLT, a, b);
                        let gt = l.s.m.cmp(c, pred::OGT, a, b);
                        l.s.m.bin(c, Bin::Or, lt, gt)
                    };
                    let sense = |l: &mut Self, p| l.s.m.cmp(c, p, a, b);
                    match op {
                        "o" => no_nan.unwrap_or_else(|| self.s.m.bool(true)),
                        "u" => nan.unwrap_or_else(|| self.s.m.bool(false)),
                        "lt" | "eq" | "le" | "gt" | "ge" | "lg" => {
                            let ordered = match op {
                                "lt" => sense(self, pred::OLT),
                                "eq" => sense(self, pred::OEQ),
                                "le" => sense(self, pred::OLE),
                                "gt" => sense(self, pred::OGT),
                                "ge" => sense(self, pred::OGE),
                                _ => lg(self),
                            };
                            match no_nan {
                                Some(no_nan) => self.s.m.bin(c, Bin::And, ordered, no_nan),
                                None => ordered,
                            }
                        }
                        // not >=, not <>, not >, not <=, not ==, not <
                        "nge" | "nlg" | "ngt" | "nle" | "neq" | "nlt" => {
                            let ordered = match op {
                                "nge" => sense(self, pred::OLT),
                                "nlg" => sense(self, pred::OEQ),
                                "ngt" => sense(self, pred::OLE),
                                "nle" => sense(self, pred::OGT),
                                "neq" => lg(self),
                                _ => sense(self, pred::OGE),
                            };
                            match nan {
                                Some(nan) => self.s.m.bin(c, Bin::Or, ordered, nan),
                                None => ordered,
                            }
                        }
                        _ => return Err(inst.name()),
                    }
                } else {
                    let p = if op == "f" { pred::FALSE } else { pred::TRUE };
                    self.s.m.cmp(c, p, a, b)
                }
            }
            "u64" | "i64" => {
                let (a, b) = (self.src64(inst, 0)?, self.src64(inst, 1)?);
                let signed = ty == "i64";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    _ => return Err("a 64-bit compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                    if ty == "i16" {
                        let k16 = self.s.m.i32(16);
                        for x in [&mut a, &mut b] {
                            let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                            *x = self.s.m.bin(c, Bin::AShr, t, k16);
                        }
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    "f" | "t" => {
                        self.lane(inst, Some(op == "t"));
                        return Ok(());
                    }
                    _ => return Err("an integer compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    /// `VICTORY_SHADER_NAN_LATTICE=1`: a float compare of one value with itself (one register
    /// value or one constant under the same modifiers and half, no DPP or SDWA), answered by
    /// [`same_value_outcome`] with one NaN test of that value (none where it is proven never
    /// NaN, [`Lower::nan_free`]) and no fcmp. `None`: any other compare, or the lattice off.
    fn same_value_compare(&mut self, inst: &Inst, op: &str, ty: &str) -> Result<Option<V>, Why> {
        let Fields::Valu(v) = &inst.fields else { return Ok(None) };
        let half_alike = ty == "f32" || v.opsel & 1 == v.opsel >> 1 & 1;
        let one_value = v.dpp.is_none()
            && v.sdwa.is_none()
            && self.src0.is_none()
            && v.src.len() >= 2
            && half_alike
            && super::float_lean::same_source(inst, &v.src, v.abs, v.neg);
        let Some(outcome) = same_value_outcome(op).filter(|_| one_value && super::float_lean::nan_lattice()) else {
            return Ok(None);
        };
        let c = self.cur;
        let nan = |l: &mut Self| -> Result<Option<V>, Why> {
            let free = if ty == "f32" { l.nan_free::<2>(inst) } else { [false; 2] };
            if free[0] || free[1] {
                return Ok(None);
            }
            let a = if ty == "f16" { l.half_fsrc(inst, 0)? } else { l.fsrc(inst, 0)? };
            Ok(Some(l.is_nan_f32(a)))
        };
        let r = match outcome {
            SameValue::Never => self.s.m.bool(false),
            SameValue::Always => self.s.m.bool(true),
            SameValue::Nan => match nan(self)? {
                Some(n) => n,
                None => self.s.m.bool(false),
            },
            SameValue::NotNan => match nan(self)? {
                Some(n) => {
                    let yes = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, n, yes)
                }
                None => self.s.m.bool(true),
            },
        };
        Ok(Some(r))
    }
}

/// What a float compare `op` of a value `x` with itself gives (IEEE 754, NaNs unordered: signed
/// zeros, infinities and signalling NaNs alike).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SameValue {
    Never,
    Always,
    /// `x` is a NaN.
    Nan,
    /// `x` is not a NaN.
    NotNan,
}

/// [`SameValue`] of the compare `op` (`v_cmp_<op>_f32`); `None` for no float compare. `x < x`,
/// `x > x` and `x <> x` are false, NaN or not; `x == x`, `x <= x` and `x >= x` hold unless `x`
/// is a NaN; their negations swap; `f` and `tru` are constant.
pub(super) fn same_value_outcome(op: &str) -> Option<SameValue> {
    Some(match op {
        "f" | "lt" | "gt" | "lg" => SameValue::Never,
        "tru" | "nlt" | "ngt" | "nlg" => SameValue::Always,
        "u" | "nge" | "nle" | "neq" => SameValue::Nan,
        "o" | "eq" | "le" | "ge" => SameValue::NotNan,
        _ => return None,
    })
}
