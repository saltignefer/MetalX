//! `v_cvt_u32_f32` in six instructions (`VICTORY_SHADER_CVT_LEAN=1`, `emit::set_cvt_lean`;
//! off by default).
//!
//! The console's conversion saturates: NaN gives 0, `x >= 2^32` (and +inf) gives `0xffffffff`,
//! `x <= -1` (and -inf) gives 0, anything else its integer part. The general lowering
//! (`lower.rs`, shared with `v_cvt_i32_f32`) tests the bits of `x` three times, against each
//! edge and then for NaN, and selects after each: ten instructions.
//!
//! For the unsigned form one unsigned compare of the bits finds every `x` the conversion
//! itself cannot take, `out = bits >= 0x4f80_0000`: every `x` from 2^32 up, +inf and the
//! positive NaNs, and every pattern with bit 31 set (the negatives, -0 and the negative NaNs).
//! What is left, `0 ..= 0x4f7f_ffff`, is `+0 <= x < 2^32`, where `fptoui` is defined and is
//! the console's result. Of the lanes in `out` only `0x4f80_0000 ..= 0x7f80_0000` (2^32 up to
//! +inf) saturate high; every other one gives 0, negatives in `(-1, 0)` and -0 included, whose
//! integer part is 0 anyway. So:
//!
//! ```text
//! out  = bits u>= 0x4f80_0000
//! safe = select(out, 0.0, x)          ; what the conversion reads: always in range
//! r    = fptoui(safe)
//! high = bits u< 0x7f80_0001
//! top  = select(high, 0xffffffff, 0)
//! res  = select(out, top, r)
//! ```
//!
//! The result is the general lowering's for every one of the 2^32 inputs, bit for bit (Z3:
//! `scripts/formal/cvt_lean/check.py`; tested here at every edge and its neighbours, where
//! alone the answer can change). Only integer compares of the bits decide: no float compare,
//! so no host's handling of NaN, infinity or subnormals can change the result. The conversion
//! reads `select(out, 0.0, x)` with `out` an unsigned compare of `x`'s bits, the form
//! `bitcode::opt::POISON_EXACT` proves in range (`Module::bounded_conversion`), so EXEC-SSA
//! reads through what it fed as before.

use super::{Cast, Lower, V, pred};

/// The first bit pattern the conversion cannot take: 2^32, after it the positive non-finite
/// values and then every pattern with bit 31 set.
pub(super) const OUT_FROM: u32 = 0x4f80_0000;
/// One past +inf: of the patterns in [`OUT_FROM`]`..`, those below saturate to `u32::MAX`.
pub(super) const HIGH_BELOW: u32 = 0x7f80_0001;

impl Lower<'_> {
    /// `v_cvt_u32_f32` of the float `a` (see the module documentation).
    pub(super) fn cvt_u32_lean(&mut self, a: V) -> V {
        let c = self.cur;
        let bits = self.as_int(a);
        let from = self.s.m.i32(OUT_FROM);
        let out = self.s.m.cmp(c, pred::IUGE, bits, from);
        let zero = self.s.m.f32(0);
        let safe = self.s.m.select(c, out, zero, a);
        let r = self.s.m.cast(c, Cast::FpToUi, safe, self.s.t.i32);
        let below = self.s.m.i32(HIGH_BELOW);
        let high = self.s.m.cmp(c, pred::IULT, bits, below);
        let (top, bottom) = (self.s.m.i32(u32::MAX), self.s.m.i32(0));
        let top = self.s.m.select(c, high, top, bottom);
        self.s.m.select(c, out, top, r)
    }
}

/// The console's `v_cvt_u32_f32` of the bits `x`: the reference both lowerings are held to.
#[cfg(test)]
pub(super) fn console(x: u32) -> u32 {
    let f = f32::from_bits(x);
    if f.is_nan() {
        0
    } else if f >= 4_294_967_296.0 {
        u32::MAX
    } else if f <= 0.0 {
        0
    } else {
        f as u32
    }
}

/// The patterns where either lowering's answer can change, and their neighbours.
#[cfg(test)]
pub(super) fn edges() -> Vec<u32> {
    let mut xs = Vec::new();
    for e in [
        0u32,
        0x0000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x3f00_0000,
        0x3f80_0000,
        0x4b80_0000,
        OUT_FROM,
        0x7f7f_ffff,
        0x7f80_0000,
        HIGH_BELOW,
        0x7fc0_0000,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0xbf00_0000,
        0xbf80_0000,
        0xcf80_0000,
        0xff80_0000,
        0xff80_0001,
        0xffc0_0000,
        u32::MAX,
    ] {
        xs.extend([e.wrapping_sub(1), e, e.wrapping_add(1)]);
    }
    xs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formula of the module documentation on plain integers: what the six instructions
    /// compute, `fptoui` only where it is defined.
    fn lean(x: u32) -> u32 {
        let out = x >= OUT_FROM;
        let safe = if out { 0.0 } else { f32::from_bits(x) };
        let t = f64::from(safe).trunc();
        assert!(
            (0.0..=f64::from(u32::MAX)).contains(&t),
            "fptoui of {x:#010x} out of range"
        );
        let r = t as u32;
        let top = if x < HIGH_BELOW { u32::MAX } else { 0 };
        if out { top } else { r }
    }

    #[test]
    fn the_formula_is_the_console_conversion_at_every_edge_and_on_a_sweep() {
        let mut xs = edges();
        // Every 4099th pattern (prime, so every exponent and both signs are crossed).
        xs.extend((0..=u32::MAX / 4099).map(|k| k * 4099));
        for x in xs {
            assert_eq!(lean(x), console(x), "{x:#010x}");
        }
    }
}
