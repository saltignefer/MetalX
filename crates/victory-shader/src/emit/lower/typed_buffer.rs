//! 32-bit typed buffer loads and stores by the view's format class
//!
//! The console's code names no format for a typed buffer access, and its
//! containers carry no resource metadata, so such an access goes through a
//! float handle (`0x409`). The host makes the view in the view's own format
//! (on Metal a texture buffer of its pixel format), so an `R32_UINT` or
//! `R16_SINT` view is then read and written through a float resource: the
//! class of the integer image defect (hair tile classification, 51540db6).
//! A load or store branches on the host's word for the
//! view's heap slot ([`VIEW_INTEGER`], [`VIEW_SIGNED`] in `SLOT_STRIDES`) to
//! a `FLOAT` (`0x409`), `UINT` (`0x405`) or `SINT` (`0x404`) handle, as
//! image accesses of an unknown value type do (`image.rs`).
//!
//! Descriptors whose class is not known:
//! - a handle with no heap index ([`super::super::shader::Shader::texture_index`])
//!   goes through the float handle alone;
//! - a slot whose word does not say integer (no view, not a buffer view, a
//!   slot past the heap) takes the float branch.
//!
//! The float branch of a store keeps NaNs and infinities out
//! ([`super::super::nan_guard`]): it runs only for views the host does not
//! call integer. d16 accesses (`Lower::buffer`'s own integer-view
//! handling), accesses that move halves (`halves.rs`) and format loads
//! (`tbuffer_load_format_*`) keep their lowering.

use super::super::shader::{VIEW_INTEGER, VIEW_SIGNED};
use super::{Attr, Bin, Inst, Lower, Reg, Source, Term, V, pred};

/// Component types of a four-channel typed buffer handle (DXIL `ComponentType`).
const FLOAT: u32 = 0x409;
const UINT: u32 = 0x405;
const SINT: u32 = 0x404;

impl Lower<'_> {
    /// A typed load of `count` channels of element `index` through the float
    /// handle `h_float` of the view `src` names (`props0`: its resource kind
    /// and access bits), each channel's bits written to `v[reg + k]` under
    /// `guard`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn typed_buffer_load(
        &mut self,
        inst: &Inst,
        src: &Source,
        h_float: V,
        props0: u32,
        index: V,
        reg: u8,
        count: u32,
        guard: Option<V>,
    ) {
        let xs = match self.s.texture_index.get(&h_float).copied() {
            None => self.typed_load_call(h_float, index, count, FLOAT),
            Some(slot) => {
                let (is_int, is_signed) = self.view_class(slot);
                let arms = self.by_view_class(is_int, is_signed, |l, component| {
                    let h = l.class_handle(h_float, slot, src, props0, component);
                    l.typed_load_call(h, index, count, component)
                });
                let i32t = self.s.t.i32;
                (0..count as usize)
                    .map(|k| {
                        let phi = self.s.m.phi(self.cur, i32t);
                        self.s.m.set_phi(phi, arms.iter().map(|(xs, end)| (xs[k], *end)).collect());
                        phi
                    })
                    .collect()
            }
        };
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
    }

    /// A typed store of the dwords `vals` (one per channel) to element
    /// `index` through the float handle `h_float` of the view `src` names,
    /// in the lanes of `guard`; see [`Self::typed_buffer_load`].
    pub(super) fn typed_buffer_store(
        &mut self,
        src: &Source,
        h_float: V,
        props0: u32,
        index: V,
        vals: &[V],
        guard: Option<V>,
    ) {
        let class = self.s.texture_index.get(&h_float).copied().map(|slot| (slot, self.view_class(slot)));
        let at = self.begin_guarded(guard);
        match class {
            Some((slot, (is_int, is_signed))) => {
                self.by_view_class(is_int, is_signed, |l, component| {
                    let h = l.class_handle(h_float, slot, src, props0, component);
                    l.typed_store_call(h, index, vals, component, super::super::nan_guard());
                });
            }
            // The bits may be an integer's: stored as they are.
            None => self.typed_store_call(h_float, index, vals, FLOAT, false),
        }
        self.end_guarded(at, &[]);
    }

    /// Whether the view at heap slot `slot` is of an integer format, and
    /// whether a signed one: the host's word for the slot, read in the
    /// current block.
    fn view_class(&mut self, slot: V) -> (V, V) {
        let at = self.clamp_view_word_index(slot);
        let word = self.view_word(at);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [VIEW_INTEGER, VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        (int, signed)
    }

    /// Branches three ways on a view's class (`FLOAT`, `UINT`, `SINT`), runs
    /// `emit` with each arm's component type, and continues at the join.
    /// Returns each arm's result with the block the arm ends in.
    fn by_view_class<R>(
        &mut self,
        is_int: V,
        is_signed: V,
        mut emit: impl FnMut(&mut Self, u32) -> R,
    ) -> [(R, usize); 3] {
        let [float, int, uint, sint, join] = std::array::from_fn(|_| self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(is_int, int, float));
        self.s.m.terminate(int, Term::CondBr(is_signed, sint, uint));
        let arms = [(float, FLOAT), (uint, UINT), (sint, SINT)].map(|(block, component)| {
            self.cur = block;
            let r = emit(self, component);
            let end = self.cur;
            self.s.m.terminate(end, Term::Br(join));
            (r, end)
        });
        self.cur = join;
        arms
    }

    /// The handle of `component` for the view at heap slot `slot`: the float
    /// handle itself, or one more of the same view.
    fn class_handle(&mut self, h_float: V, slot: V, src: &Source, props0: u32, component: u32) -> V {
        if component == FLOAT {
            return h_float;
        }
        let nonuniform = self.source_is_nonuniform(src);
        let props0 = self.effective_image_props0(props0);
        self.s.heap_handle_typed(self.cur, slot, nonuniform, (props0, component))
    }

    /// `count` channels of element `index` through the typed buffer handle
    /// `h` of `component`, as dwords.
    fn typed_load_call(&mut self, h: V, index: V, count: u32, component: u32) -> Vec<V> {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let r = if component == FLOAT {
            self.s.op(c, "bufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 68, &[h, index, iu])
        } else {
            let i32t = self.s.t.i32;
            let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            self.s.op(c, "bufferLoad.i32", Attr::ReadOnly, ret, 68, &[h, index, iu])
        };
        (0..count)
            .map(|k| {
                let x = self.s.m.extract(c, r, k);
                if component == FLOAT { self.as_int(x) } else { x }
            })
            .collect()
    }

    /// Stores the dwords `vals` to element `index` through the typed buffer
    /// handle `h` of `component`; through a float one, the GPU's NaN
    /// becomes 0 with `nan_guard`. The console writes the
    /// channels past the last as zero; the view drops those it lacks.
    fn typed_store_call(&mut self, h: V, index: V, vals: &[V], component: u32, nan_guard: bool) {
        let c = self.cur;
        let float = component == FLOAT;
        let iu = self.s.m.undef(self.s.t.i32);
        let mut args = vec![h, index, iu];
        for &x in vals {
            args.push(if !float {
                x
            } else if nan_guard {
                let f = self.as_float(x);
                self.s.m.made_nan_to_zero_f32(c, f)
            } else {
                self.as_float(x)
            });
        }
        for _ in vals.len()..4 {
            args.push(if float { self.s.m.f32(0) } else { self.s.m.i32(0) });
        }
        args.push(self.s.m.i8(0xF));
        let name = if float { "bufferStore.f32" } else { "bufferStore.i32" };
        let void = self.s.t.void;
        self.s.op(c, name, Attr::NoUnwind, void, 69, &args);
    }
}
