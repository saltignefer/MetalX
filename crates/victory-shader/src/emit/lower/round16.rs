use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, reverse_postorder};
use super::{Lower, Why};
use super::super::bitcode::{Attr, Bin, Cast, V, pred};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// No MODE write: retain the fork's existing adapter-dependent conversion.
    Default,
    Explicit(u8),
    Unknown,
}

pub(super) fn after(inst: &Inst, mode: Mode) -> Mode {
    match (inst.name(), &inst.fields) {
        ("s_round_mode", Fields::Sopp { imm }) => Mode::Explicit((imm >> 2 & 3) as u8),
        (
            "s_setreg_imm32_b32" | "s_setreg_b32",
            Fields::Sop {
                src, imm: Some(h), ..
            },
        ) => {
            let (id, off, size) = (h & 0x3f, h >> 6 & 0x1f, (h >> 11 & 0x1f) + 1);
            if id != 1 || off >= 4 || off + size <= 2 {
                return mode;
            }
            match src.first() {
                Some(&Operand::Literal(x)) if off <= 2 && off + size >= 4 => {
                    Mode::Explicit((x >> (2 - off) & 3) as u8)
                }
                _ => Mode::Unknown,
            }
        }
        _ => mode,
    }
}

pub(super) fn block_entries(p: &Program) -> Option<Vec<Mode>> {
    if !p
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .any(|inst| after(inst, Mode::Default) != Mode::Default)
    {
        return None;
    }
    let mut entries = vec![None; p.blocks.len()];
    entries[0] = Some(Mode::Default);
    let order = reverse_postorder(&p.blocks);
    loop {
        let mut changed = false;
        for &b in &order {
            let Some(mode) = entries[b] else { continue };
            let mode = p.blocks[b]
                .insts
                .iter()
                .fold(mode, |mode, inst| after(inst, mode));
            for s in p.blocks[b].exit.successors() {
                let next = match entries[s] {
                    None => mode,
                    Some(old) if old == mode => continue,
                    Some(_) => Mode::Unknown,
                };
                if entries[s] != Some(next) {
                    entries[s] = Some(next);
                    changed = true;
                }
            }
        }
        if !changed {
            return Some(
                entries
                    .into_iter()
                    .map(|mode| mode.unwrap_or(Mode::Unknown))
                    .collect(),
            );
        }
    }
}

/// Whether `VICTORY_SHADER_F16_NEAREST_NATIVE` is `1` (read once; default off,
/// [`crate::emit::f16_nearest_native_for`]): [`Lower::f16_nearest_native`] where the 16-bit
/// rounding is known to be to nearest even with denormals kept. The shader caches hash it.
pub(super) fn native_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NATIVE.get() {
        return on;
    }
    crate::emit::f16_nearest_native_on()
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`native_on`], for its thread only.
    pub(super) static TEST_NATIVE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl Lower<'_> {
    /// Whether [`Self::f16_nearest_native`] gives [`Self::f16_nearest_bits`]'s bits here: the
    /// switch on, no denormal-mode write in the program (`native_f16`: an `s_denorm_mode` or a
    /// MODE write over bits 6-7 can flush f16 denormals after entry) and the 16-bit rounding
    /// provably to nearest even with denormals kept ([`super::f16_packed::rounds_to_nearest`];
    /// an unknown entry mode or MODE write, or a rounding toward zero or an infinity, keeps the
    /// integer form).
    pub(super) fn f16_nearest_native_here(&self) -> bool {
        self.native_f16
            && native_on()
            && super::f16_packed::rounds_to_nearest(self.mode16, crate::emit::entry_float_mode())
    }

    /// [`Self::f16_nearest_bits`] as one `fptrunc float to half`: IEEE to nearest even, so
    /// ties to even, denormals in units of 2^-24, 65520 and up (and infinity) to infinity and
    /// signed zeros alike. Only a NaN's bits are the host's own, so a NaN takes the integer
    /// form's quiet NaN: the sign, the top ten payload bits and the quiet bit.
    pub(super) fn f16_nearest_native(&mut self, f: V) -> V {
        let c = self.cur;
        let (f16t, i16t, i32t) = (self.s.m.half(), self.s.m.int(16), self.s.t.i32);
        let h = self.s.m.cast(c, Cast::FpTrunc, f, f16t);
        let h = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        let h = self.s.m.cast(c, Cast::ZExt, h, i32t);
        let x = self.as_int(f);
        let k = |l: &mut Self, x| l.s.m.i32(x);
        let (magnitude, f32_inf, shift13, shift16) = (k(self, 0x7FFF_FFFF), k(self, 0x7F80_0000), k(self, 13), k(self, 16));
        let a = self.s.m.bin(c, Bin::And, x, magnitude);
        let nan = self.s.m.cmp(c, pred::IUGT, a, f32_inf);
        let (frac, quiet_nan, sign_mask) = (k(self, 0x3FF), k(self, 0x7E00), k(self, 0x8000));
        let payload = self.s.m.bin(c, Bin::LShr, x, shift13);
        let payload = self.s.m.bin(c, Bin::And, payload, frac);
        let payload = self.s.m.bin(c, Bin::Or, payload, quiet_nan);
        let sign = self.s.m.bin(c, Bin::LShr, x, shift16);
        let sign = self.s.m.bin(c, Bin::And, sign, sign_mask);
        let payload = self.s.m.bin(c, Bin::Or, payload, sign);
        self.s.m.select(c, nan, payload, h)
    }

    /// Round to nearest even, with denormals in units of 2^-24. Adding
    /// 0.5 rounds the denormal mantissa by the f32 addition itself
    /// (BareMetalVI #658).
    pub(super) fn f16_nearest_bits(&mut self, f: V) -> V {
        let c = self.cur;
        let x = self.as_int(f);
        let k = |l: &mut Self, x| l.s.m.i32(x);
        let (sign_mask, magnitude, shift16) = (k(self, 0x8000), k(self, 0x7FFF_FFFF), k(self, 16));
        let sign = self.s.m.bin(c, Bin::LShr, x, shift16);
        let sign = self.s.m.bin(c, Bin::And, sign, sign_mask);
        let a = self.s.m.bin(c, Bin::And, x, magnitude);
        let (bias, shift13, one, rounding) = (k(self, 0x3800_0000), k(self, 13), k(self, 1), k(self, 0xFFF));
        let rebased = self.s.m.bin(c, Bin::Sub, a, bias);
        let lsb = self.s.m.bin(c, Bin::LShr, rebased, shift13);
        let lsb = self.s.m.bin(c, Bin::And, lsb, one);
        let normal = self.s.m.bin(c, Bin::Add, rebased, rounding);
        let normal = self.s.m.bin(c, Bin::Add, normal, lsb);
        let normal = self.s.m.bin(c, Bin::LShr, normal, shift13);
        let inf = k(self, 0x7C00);
        let overflow = self.s.m.cmp(c, pred::IUGE, normal, inf);
        let normal = self.s.m.select(c, overflow, inf, normal);
        let magic_bits = k(self, 0x3F00_0000);
        let magic = self.s.m.f32(0x3F00_0000);
        let abs = self.as_float(a);
        let den = self.s.m.bin(c, Bin::Add, abs, magic);
        let den = self.as_int(den);
        let den = self.s.m.bin(c, Bin::Sub, den, magic_bits);
        let min_normal = k(self, 0x3880_0000);
        let small = self.s.m.cmp(c, pred::IULT, a, min_normal);
        let result = self.s.m.select(c, small, den, normal);
        let f32_inf = k(self, 0x7F80_0000);
        let nan = self.s.m.cmp(c, pred::IUGT, a, f32_inf);
        let payload = self.s.m.bin(c, Bin::LShr, a, shift13);
        let (frac, quiet_nan) = (k(self, 0x3FF), k(self, 0x7E00));
        let payload = self.s.m.bin(c, Bin::And, payload, frac);
        let payload = self.s.m.bin(c, Bin::Or, payload, quiet_nan);
        let result = self.s.m.select(c, nan, payload, result);
        self.s.m.bin(c, Bin::Or, result, sign)
    }

    /// A fused half multiply-add with the source modifiers applied to the
    /// sign bits. The native half result rounds once (BareMetalVI #759).
    pub(super) fn fma16_native(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let accumulates = matches!(name, "v_fmac_f16" | "v_mac_f16");
        let mut halves = [None; 3];
        for (k, half) in halves.iter_mut().enumerate() {
            let bits = if k == 2 && accumulates {
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                if v.opsel >> 3 & 1 != 0 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                }
            } else {
                let mut x = self.half_src(inst, k)?;
                if v.abs >> k & 1 != 0 {
                    let magnitude = self.s.m.i32(0x7FFF);
                    x = self.s.m.bin(c, Bin::And, x, magnitude);
                }
                if v.neg >> k & 1 != 0 {
                    let sign = self.s.m.i32(0x8000);
                    x = self.s.m.bin(c, Bin::Xor, x, sign);
                }
                x
            };
            let bits = self.s.m.cast(c, Cast::Trunc, bits, i16t);
            *half = Some(self.s.m.cast(c, Cast::Bitcast, bits, f16t));
        }
        let [Some(a), Some(b), Some(acc)] = halves else { unreachable!() };
        let mut r = self.s.op(c, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, acc]);
        if v.clamp {
            r = self.s.op(c, "unary.f16", Attr::ReadNone, f16t, 7, &[r]);
        }
        let bits = self.s.m.cast(c, Cast::Bitcast, r, i16t);
        let bits = self.s.m.cast(c, Cast::ZExt, bits, self.s.t.i32);
        self.write_half(inst, bits, guard)
    }
}
