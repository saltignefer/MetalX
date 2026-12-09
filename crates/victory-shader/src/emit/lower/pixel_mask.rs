//! The masked form of a pixel program, for draws under the title's sample mask
//! (`emit::with_pixel_mask`).

use super::{Attr, Bin, Cast, Input, Lower, RootType, Val, Why, pred};

impl Lower<'_> {
    /// The masked form of a pixel program (`emit::with_pixel_mask`): at entry, the pixel whose
    /// bit of its 2x2 quad (x & 1 | (y & 1) << 1) is clear in the host's `USER_PIXEL_MASK` dword
    /// is discarded. Nothing for any other program.
    pub(super) fn discard_masked_pixels(&mut self) -> Result<(), Why> {
        if !self.s.pixel || !crate::emit::pixel_mask() {
            return Ok(());
        }
        let (Val::I32(x), Val::I32(y)) = (self.input(Input::Position(0)), self.input(Input::Position(1))) else {
            return Err("a masked pixel program without its position");
        };
        let mask = self.host_word(RootType::Other(crate::emit::USER_PIXEL_MASK), 0, 0);
        let (at, i32t, f32t) = (self.s.entry, self.s.t.i32, self.s.t.f32);
        let [x, y] = [x, y].map(|v| {
            let v = self.s.m.cast(at, Cast::Bitcast, v, f32t);
            self.s.m.cast(at, Cast::FpToUi, v, i32t)
        });
        let [zero, one] = [0, 1].map(|k| self.s.m.i32(k));
        let x = self.s.m.bin(at, Bin::And, x, one);
        let y = self.s.m.bin(at, Bin::And, y, one);
        let y = self.s.m.bin(at, Bin::Shl, y, one);
        let pixel = self.s.m.bin(at, Bin::Or, x, y);
        let kept = self.s.m.bin(at, Bin::LShr, mask, pixel);
        let kept = self.s.m.bin(at, Bin::And, kept, one);
        let left_out = self.s.m.cmp(at, pred::EQ, kept, zero);
        let void = self.s.t.void;
        self.s.op(at, "discard", Attr::NoUnwind, void, 82, &[left_out]);
        Ok(())
    }
}
