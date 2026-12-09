//! Multi-dword scalar reads of a raw view as loads of up to four dwords, taken only where
//! every dword lies inside the view (`VICTORY_SHADER_VEC_RAW_LOAD`, on by default since Wave 8;
//! `0` turns it off), a child
//! module so it shares the emitter's state.
//!
//! `s_buffer_load_dwordx2..x16` through a table-backed SRV is lowered as one `rawBufferLoad`
//! (mask 1) per dword at `O + 4k`. Unclassified `ResourceHeap` slots (where raw SRVs and raw
//! UAVs share stride 1) and `Source::Built` direct root SRVs (which carry no view length under
//! `VICTORY_ROOT_SRV_DIRECT=1`) stay on the per-dword path. With the switch on,
//! [`Lower::vec_raw_dwords`] reads the view's size `N` once (`getDimensions`, bytes for a raw
//! view) and branches on the same address the dwords use:
//!
//! - **every dword inside** (`fits` in the tests): `N ≥ 4n`, `O ≤ N − 4n` and
//!   `O mod 4 = 0`, all unsigned 32-bit. One load per four dwords at `O + 16j` (mask
//!   `0x3`/`0xF`, align 4).
//! - otherwise: the per-dword loads, exactly as with the switch off.
//!
//! The dwords' values join in phis. Off (unset, `0`, anything but `1`), nothing here runs and
//! the DXIL is byte-identical to before.
//!
//! # Soundness contract (Astra, DESIGN-WAVE7 §7 "Vector loads")
//!
//! Z3: four scalar words equal one four-component load when `O + 16 ≤ N` in widened
//! arithmetic (UNSAT), and the forms differ at `O = 0, N = 12` (a straddling vector zeroed
//! whole loses three valid words) and at `O = 0xfffffffc, N = 12` (a 32-bit end wraps).
//! Whether a host bounds check (Metal Shader Converter `BoundsCheck`, compat flags `0xd` by
//! default) clamps a vector per component or whole is not known, so the wide form is taken
//! only where no dword of it is out of bounds:
//!
//! 1. `N ≥ 4n ∧ O ≤ N − 4n` ⟺ `O + 4n ≤ N` over the integers, for `O, N < 2^32`, `4n ≤ 64`:
//!    `N − 4n` cannot wrap under `N ≥ 4n`, and `N < 4n` makes `O + 4n > N` for every `O`.
//!    So every component byte `O + 4k + 3 < N`: no dword is clamped by any check, per
//!    component or per vector, and none of `O + 4k` wraps in 32 bits (`O + 4n ≤ N < 2^32`),
//!    so the scalar addresses `(O + 4k) mod 2^32` equal the widened ones the vector reads.
//! 2. `O mod 4 = 0`: misaligned addresses keep the per-dword loads (as Astra asks), whatever
//!    a host does with the low bits.
//! 3. A null or missing view reports `N = 0`: never fits. A shortened view reports its own
//!    length, the one a bounds check compares against (both read the same descriptor).
//!    Assumption: `getDimensions` of a raw view gives the byte length the host's bounds check
//!    uses for that handle. A host whose size is smaller only takes the per-dword arm more.
//! 4. The wide load sits where the first per-dword load sat and nothing runs between the
//!    per-dword loads of one instruction: same memory snapshot, nothing speculated across a
//!    store, an atomic, a barrier or a divergent branch. SRV handles only (read-only views,
//!    handle class 11, not UAV); title memory (`MEMORY`, pages), the code table and
//!    constant buffers keep their own paths.
//! 5. Both arms contain only lane-local raw buffer loads and reconverge at the join before
//!    any SGPR write. Even if waterfall lowering substitutes a lane-local value into `soffset`,
//!    each lane evaluates its own guard and takes the arm valid for its own offset and view.
//!
//! A constant address that is misaligned or whose `O + 4n` overflows 32 bits can never fit:
//! the per-dword form is emitted alone, with no size read (as off).

use super::super::bitcode::{Attr, Bin, Term, V, pred};
use super::Lower;

/// Whether `VICTORY_SHADER_VEC_RAW_LOAD` is unset, empty or `1` (any other value, `0` say: off).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_ON.get() {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_SHADER_VEC_RAW_LOAD").ok().as_deref()))
}

fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1"))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// The fast-arm condition [`Lower::vec_raw_dwords`] emits, for `bytes = 4n` read at byte `at`
/// of a view `size` bytes long: `size ≥ bytes ∧ at ≤ size − bytes ∧ at mod 4 = 0`, unsigned
/// 32-bit. Equal to `at + bytes ≤ size` in widened arithmetic (and `at` aligned). The tests'
/// model of the emitted code.
#[cfg(test)]
pub(super) fn fits(at: u32, size: u32, bytes: u32) -> bool {
    size >= bytes && at <= size.wrapping_sub(bytes) && at.is_multiple_of(4)
}

/// Whether a constant address `at` could ever fit `bytes` bytes: aligned, and `at + bytes`
/// does not overflow 32 bits.
pub(super) fn may_fit(at: u32, bytes: u32) -> bool {
    at.is_multiple_of(4) && at.checked_add(bytes).is_some()
}

impl Lower<'_> {
    /// `n` dwords from byte `at` of the raw SRV `h`, as integers: one load per four dwords
    /// where all of them lie inside the view, a load per dword otherwise (the module doc).
    /// `None` (nothing emitted): the switch is off, `n < 2`, or `at` is a constant that never
    /// fits; the caller emits its per-dword loads.
    pub(super) fn vec_raw_dwords(&mut self, h: V, at: V, n: u32) -> Option<Vec<V>> {
        if !on() || n < 2 {
            return None;
        }
        let bytes = 4 * n;
        let constant = self.s.m.int_value(at).map(|x| x as u32);
        if constant.is_some_and(|o| !may_fit(o, bytes)) {
            return None;
        }
        let head = self.cur;
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        // A buffer has no level: undefined, as the descriptor reads ask.
        let level = self.s.m.undef(i32t);
        let d = self
            .s
            .op(head, "getDimensions", Attr::ReadOnly, dims, 72, &[h, level]);
        let size = self.s.m.extract(head, d, 0);
        let span = self.s.m.i32(bytes);
        let room = self.s.m.cmp(head, pred::IUGE, size, span);
        let last = self.s.m.bin(head, Bin::Sub, size, span);
        let inside = self.s.m.cmp(head, pred::IULE, at, last);
        let mut held = self.s.m.bin(head, Bin::And, room, inside);
        if constant.is_none() {
            let (three, zero) = (self.s.m.i32(3), self.s.m.i32(0));
            let low = self.s.m.bin(head, Bin::And, at, three);
            let aligned = self.s.m.cmp(head, pred::EQ, low, zero);
            held = self.s.m.bin(head, Bin::And, held, aligned);
        }
        let (wide, narrow, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(head, Term::CondBr(held, wide, narrow));
        self.cur = wide;
        let fast = self.wide_raw_dwords(h, at, n);
        let fast_end = self.cur;
        self.s.m.terminate(fast_end, Term::Br(join));
        self.cur = narrow;
        let slow = self.single_raw_dwords(h, at, n);
        let slow_end = self.cur;
        self.s.m.terminate(slow_end, Term::Br(join));
        self.cur = join;
        let joined = fast
            .into_iter()
            .zip(slow)
            .map(|(f, s)| {
                let ty = self.s.m.type_of(f);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(f, fast_end), (s, slow_end)]);
                phi
            })
            .collect();
        Some(joined)
    }

    /// One `rawBufferLoad` per four dwords at `at + 16j` (mask `0x1`..`0xF`, align 4).
    fn wide_raw_dwords(&mut self, h: V, at: V, n: u32) -> Vec<V> {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        let mut out = Vec::with_capacity(n as usize);
        for first in (0..n).step_by(4) {
            let w = (n - first).min(4);
            let byte = if first == 0 {
                at
            } else {
                let d = self.s.m.i32(4 * first);
                self.s.m.bin(c, Bin::Add, at, d)
            };
            let mask = self.s.m.i8((1u8 << w) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..w {
                let x = self.s.m.extract(c, r, k);
                out.push(self.as_int(x));
            }
        }
        out
    }

    /// One `rawBufferLoad` (mask 1, align 4) per dword at `at + 4k`: the switch-off form.
    fn single_raw_dwords(&mut self, h: V, at: V, n: u32) -> Vec<V> {
        let c = self.cur;
        let mut out = Vec::with_capacity(n as usize);
        for k in 0..n {
            let off = self.s.m.i32(4 * k);
            let a = self.s.m.bin(c, Bin::Add, at, off);
            let mask = self.s.m.i8(1);
            let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, a, u, mask, al],
            );
            let x = self.s.m.extract(c, r, 0);
            out.push(self.as_int(x));
        }
        out
    }
}

#[cfg(test)]
#[path = "vec_raw_load_tests.rs"]
mod tests;
