//! Native `half` arithmetic for the console's own 16-bit float operations
//! (`VICTORY_SHADER_F16_PACKED=1`, off by default).
//!
//! Without it every `v_pk_{add,mul,min,max,fma}_f16` and every scalar
//! `v_{add,sub,subrev,mul,max,min}_f16` widens each half to f32
//! (`legacyF16ToF32`), computes in f32 and narrows again (`legacyF32ToF16`, or
//! the nearest-even bit sequence): the host GPU sees f32 arithmetic only, and
//! with native 16-bit operations on ([`super::native_f16_on`]) only `v_fma_f16`
//! reached a `half` instruction ([`Lower::fma16_native`]).
//!
//! With it, those operations compute on DXIL `half` values (`fadd`/`fsub`/`fmul
//! half`, `dx.op.binary.f16` FMax/FMin, `dx.op.unary.f16` Saturate). The results are the
//! console's: a sum, difference or product of two halves rounded once to nearest even is
//! what the f32 form gives rounded to nearest (f32 has the 2 x 11 + 2 bits that make the
//! double rounding harmless), and min/max order -0 below +0 as [`Lower::max_min`] does.
//!
//! `v_pk_fma_f16` stays on the f32 form unless `VICTORY_FLOAT_LEAN=all` or
//! `VICTORY_SHADER_AGX_FP16_SAT_OPT` enables `fp16`: DXIL has no fused half multiply-add
//! (`Fma`, opcode 47, is f64 only), and `FMad` (46) lets a non-fusing host compute the
//! product and the sum apart, each rounded to half, which is not the console's one rounding
//! (`0x3C01 * 0x3BFE + 0xBC00`: fused `0x8010`, apart `0x0000`). The f32 form does not
//! depend on the host fusing: a product of two halves is exact in f32. Under
//! `VICTORY_FLOAT_LEAN=all` (which gives up exactness already) or AGX `fp16` mode (where
//! Apple AGX `fmadd16` is single-rounding fused) it takes `FMad.f16`.
//!
//! Taken only where the shader's 16-bit rounding is known to be to nearest even: a MODE
//! write that sets it, or no such write and an entry FLOAT_MODE
//! ([`crate::emit::with_entry_float_mode`]) that rounds f16 to nearest and keeps f16
//! denormals. The entry FLOAT_MODE is in the program's `PGM_RSRC1`: a title's own container
//! does not hold it, and a container made from pieces holds it only under this switch
//! ([`crate::pieces::Draft::record_float_mode`]). Without one a program that writes no MODE
//! keeps the f32 form: one that starts rounding toward zero must not have `0x3C01 + 0x1000`
//! rounded to nearest. Native 16-bit operations must be on, which already
//! leaves out programs that write the denormal mode; an output modifier (omod) keeps the
//! f32 form.

use crate::gfx10::{Fields, Operand};
use crate::ir::Inst;

use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::{Lower, Why, float_lean, round16};

/// Whether `VICTORY_SHADER_F16_PACKED` is `1` ([`crate::emit::f16_packed_on`]) or
/// `VICTORY_SHADER_AGX_FP16_SAT_OPT` enables `fp16`.
pub(super) fn f16_packed_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_PACKED.get() {
        return on;
    }
    crate::emit::f16_packed_on() || crate::emit::agx_fp16_sat_opt().fp16()
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_packed_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_PACKED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`fma_half_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_FMA: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `v_pk_fma_f16` may take `FMad.f16`: `VICTORY_FLOAT_LEAN=all` (which gives up
/// exactness) or `VICTORY_SHADER_AGX_FP16_SAT_OPT` `fp16`/`all` (Apple AGX `fmadd16` is true
/// single-rounding fused multiply-add with denormals preserved, `ftz=False`).
fn fma_half_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_FMA.get() {
        return on;
    }
    float_lean::mode() == float_lean::Mode::All || crate::emit::agx_fp16_sat_opt().fp16()
}

/// Whether 16-bit float results round to nearest even (with f16 denormals kept) under
/// `mode`, the program's own MODE writes, and `entry`, the FLOAT_MODE it starts in where
/// known: a write that sets nearest even (`s_round_mode` leaves the denormal bits), only
/// with an entry known to keep f16 denormals; no write, only with an entry known to round
/// f16 to nearest and keep its denormals.
pub(super) fn rounds_to_nearest(mode: round16::Mode, entry: Option<u8>) -> bool {
    let keeps_denormals = |m: u8| m >> 6 & 3 == 3;
    match mode {
        round16::Mode::Explicit(0) => entry.is_some_and(keeps_denormals),
        round16::Mode::Default => entry.is_some_and(|m| m >> 2 & 3 == 0 && keeps_denormals(m)),
        _ => false,
    }
}

impl Lower<'_> {
    /// Whether this instruction's 16-bit float arithmetic may compute on `half`.
    fn half_native_here(&self, omod: u8) -> bool {
        self.native_f16
            && omod == 0
            && rounds_to_nearest(self.mode16, crate::emit::entry_float_mode())
            && f16_packed_on()
    }

    /// The low 16 bits of `bits` (an i32), with abs and neg applied to the sign bit, as a
    /// `half`.
    fn as_half(&mut self, bits: V, abs: bool, neg: bool) -> (V, V) {
        let c = self.cur;
        let (i16t, f16t) = (self.s.m.int(16), self.s.m.half());
        if crate::emit::agx_fp16_sat_opt().fp16() && (abs || neg) {
            let raw = self.s.m.cast(c, Cast::Trunc, bits, i16t);
            let mut h = self.s.m.cast(c, Cast::Bitcast, raw, f16t);
            if abs {
                h = self.s.op(c, "unary.f16", Attr::ReadNone, f16t, 6, &[h]);
            }
            if neg {
                let neg_zero = self.s.m.f16(0x8000);
                h = self.s.m.bin(c, Bin::Sub, neg_zero, h);
            }
            let x = self.s.m.cast(c, Cast::Bitcast, h, i16t);
            return (h, x);
        }
        let mut x = bits;
        if abs {
            let magnitude = self.s.m.i32(0x7FFF);
            x = self.s.m.bin(c, Bin::And, x, magnitude);
        }
        if neg {
            let sign = self.s.m.i32(0x8000);
            x = self.s.m.bin(c, Bin::Xor, x, sign);
        }
        let x = self.s.m.cast(c, Cast::Trunc, x, i16t);
        let h = self.s.m.cast(c, Cast::Bitcast, x, f16t);
        (h, x)
    }

    /// Mask an `i32` factor for `v_{mul,mad}_{u32_u24,i32_i24}` to 24 bits (unsigned or
    /// sign-extended). Under `VICTORY_SHADER_AGX_FP16_SAT_OPT` `sat`/`all`, elides the
    /// `shl 8` + `shr 8` pair whenever known-bits analysis proves the upper 8 bits already match.
    pub(super) fn mask24(&mut self, v: V, signed: bool) -> V {
        if crate::emit::agx_fp16_sat_opt().sat() {
            if signed && self.s.m.known_i24(v) {
                return v;
            }
            if !signed && self.s.m.known_u24(v) {
                return v;
            }
        }
        let c = self.cur;
        let sh = self.s.m.i32(8);
        let op = if signed { Bin::AShr } else { Bin::LShr };
        let t = self.s.m.bin(c, Bin::Shl, v, sh);
        self.s.m.bin(c, op, t, sh)
    }

    /// `h`'s bits in the low 16 bits of an i32, clamped to [0, 1] first with `clamp`.
    fn half_bits(&mut self, mut h: V, clamp: bool) -> V {
        let c = self.cur;
        let f16t = self.s.m.half();
        if clamp {
            h = self.s.op(c, "unary.f16", Attr::ReadNone, f16t, 7, &[h]);
        }
        let i16t = self.s.m.int(16);
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, bits, self.s.t.i32)
    }

    /// [`Lower::max_min`] on halves (`ia`, `ib` their i16 bits): FMax/FMin, then of two
    /// zeros +0 unless both are -0 (max), -0 unless neither is (min).
    fn half_max_min(&mut self, max: bool, (a, ia): (V, V), (b, ib): (V, V)) -> V {
        let c = self.cur;
        let f16t = self.s.m.half();
        let i16t = self.s.m.int(16);
        let r = self.s.op(c, "binary.f16", Attr::ReadNone, f16t, if max { 35 } else { 36 }, &[a, b]);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.int_const(i16t, 0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.int_const(i16t, 0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let sign = self.s.m.bin(c, if max { Bin::And } else { Bin::Or }, ia, ib);
        let signed = self.s.m.cast(c, Cast::Bitcast, sign, f16t);
        self.s.m.select(c, zeros, signed, r)
    }

    /// `v_{add,sub,subrev,mul,max,min}_f16` on `half`; `None` where the f32 form stays.
    pub(super) fn valu16_half(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Option<Result<(), Why>> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        if !self.half_native_here(v.omod) {
            return None;
        }
        let mut xs = Vec::with_capacity(2);
        for k in 0..2 {
            let bits = match self.half_src(inst, k) {
                Ok(bits) => bits,
                Err(why) => return Some(Err(why)),
            };
            xs.push(self.as_half(bits, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0));
        }
        let c = self.cur;
        let (a, b) = (xs[0], xs[1]);
        let r = match name {
            "v_add_f16" => self.s.m.bin(c, Bin::Add, a.0, b.0),
            "v_sub_f16" => self.s.m.bin(c, Bin::Sub, a.0, b.0),
            "v_subrev_f16" => self.s.m.bin(c, Bin::Sub, b.0, a.0),
            "v_mul_f16" => self.s.m.bin(c, Bin::Mul, a.0, b.0),
            "v_max_f16" => self.half_max_min(true, a, b),
            _ => self.half_max_min(false, a, b),
        };
        let bits = self.half_bits(r, v.clamp);
        Some(self.write_half(inst, bits, guard))
    }

    /// `v_pk_{add,mul,min,max}_f16` (and `v_pk_fma_f16` under `VICTORY_FLOAT_LEAN=all` or
    /// `VICTORY_SHADER_AGX_FP16_SAT_OPT` `fp16`/`all`) on `half`, both halves; `None` where
    /// the f32 form stays.
    pub(super) fn packed16_half(&mut self, inst: &Inst, op: &str, guard: Option<V>) -> Option<Result<(), Why>> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let n = match op {
            "fma_f16" if fma_half_on() => 3,
            "add_f16" | "mul_f16" | "min_f16" | "max_f16" => 2,
            _ => return None,
        };
        if !self.half_native_here(v.omod) {
            return None;
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Some(Err("a packed result outside a VGPR"));
        };
        let c = self.cur;
        let f16t = self.s.m.half();
        let mut halves = Vec::with_capacity(2);
        for high in [false, true] {
            let neg = if high { v.neg_hi } else { v.neg };
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let bits = match self.packed_src(inst, k, high, true) {
                    Ok(bits) => bits,
                    Err(why) => return Some(Err(why)),
                };
                xs.push(self.as_half(bits, false, neg >> k & 1 != 0));
            }
            let r = match op {
                "add_f16" => self.s.m.bin(c, Bin::Add, xs[0].0, xs[1].0),
                "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0].0, xs[1].0),
                "min_f16" => self.half_max_min(false, xs[0], xs[1]),
                "max_f16" => self.half_max_min(true, xs[0], xs[1]),
                // FMad: fused or not as the host likes (VICTORY_FLOAT_LEAN=all or AGX fp16 mode).
                _ => self.s.op(c, "tertiary.f16", Attr::ReadNone, f16t, 46, &[xs[0].0, xs[1].0, xs[2].0]),
            };
            halves.push(self.half_bits(r, v.clamp));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        self.write(inst, crate::ir::Reg::V(reg), r, guard);
        Some(Ok(()))
    }
}
