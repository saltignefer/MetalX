//! Scalar buffer loads (`s_buffer_load_dword*`) through a descriptor the
//! program loads from a table or the view heap: the heap path, and the
//! constant windows that read some of them through root CBVs instead
//! ([`super::super::const_window`], W7-1).
//!
//! A window replaces the heap read of a load at a constant byte, through a
//! table's CBV or SRV or a heap slot of unknown kind, whose descriptor's
//! heap slot is a pure function of user data ([`Lower::window_index`]). The
//! root CBV reads the same bytes as the heap path's raw or constant-buffer
//! read: from the view's start plus the byte. A root CBV has no size, so the
//! host's [`USER_CONST_WINDOW_HEAP`] bit sends a window whose view is short
//! (or typed) back to the heap path, in a uniform branch beside the window's
//! unconditional read. What the host binds is `backend/metal_const_window.rs`'s.

use crate::fxhash::FxHashMap;

use super::super::const_window::{self as cw, Affine, MAX_BYTES, Mode};
use super::super::shader::{SLOT_CONST_WINDOW_FAULTS, USER_CONST_WINDOW_HEAP, USER_CONST_WINDOW_ROWS};
use super::{Attr, Bin, Cast, Fields, Inst, Lower, NULL, Operand, Reg, ResourceType, RootType, Site, Source, UsedResource, V, Value, Why, pred};

/// Definitions a window's index follows back from a descriptor load.
const WINDOW_DEPTH: u8 = 8;

impl<'a> Lower<'a> {
    /// The dwords of a scalar buffer load at `addr` (`constant`: the byte,
    /// when that is all of it) through the descriptor `src` names, `kind`
    /// its used-resource entry; `c` the block of the load.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scalar_buffer_dwords(
        &mut self,
        site: Site,
        src: &Source,
        kind: Option<&UsedResource>,
        c: usize,
        addr: V,
        constant: Option<u32>,
        count: u32,
    ) -> Result<Vec<V>, Why> {
        // `VICTORY_SHADER_CONST_WINDOW_BOUNDED`: a table CBV's load reads its
        // window alone, bounded by the rows the host says the view holds.
        let bounded = cw::bounded(self.window_mode) && kind.is_some_and(|u| u.kind == ResourceType::Cbv);
        let window = self.constant_window(src, kind, constant, count, bounded);
        let (Some(k), Some(byte)) = (window, constant) else {
            return self.scalar_buffer_heap(site, src, kind, c, addr, constant, count);
        };
        if bounded {
            return Ok(self.bounded_window_dwords(k, c, byte, count));
        }
        // Unconditional: the host binds a buffer at least the window's bytes
        // long at every window's root CBV, the slot's or its zero buffer.
        let window = self.window_dwords(k, c, byte, count);
        let heap_bit = self.window_heap_bit(k);
        if self.window_mode == Mode::Shadow {
            let heap = self.scalar_buffer_heap(site, src, kind, c, addr, constant, count)?;
            self.window_shadow(k, &window, &heap, heap_bit);
            return Ok(heap);
        }
        // The host's bit set (the view shorter than the window, or typed):
        // the heap path, as with the windows off.
        let zero = self.s.m.i32(0);
        let through_heap = self.s.m.cmp(self.cur, pred::NE, heap_bit, zero);
        let at = self.begin_guarded(Some(through_heap));
        let heap = self.scalar_buffer_heap(site, src, kind, self.cur, addr, constant, count)?;
        let both: Vec<(V, V)> = heap.into_iter().zip(window).collect();
        Ok(self.end_guarded(at, &both))
    }

    /// Window `k`'s bit of the host's [`USER_CONST_WINDOW_HEAP`] word (0:
    /// read through the window), computed in the current block.
    fn window_heap_bit(&mut self, k: usize) -> V {
        let mask = self.host_word(RootType::Other(USER_CONST_WINDOW_HEAP), 0, 0);
        let bit = self.s.m.i32(1u32 << k);
        self.s.m.bin(self.cur, Bin::And, mask, bit)
    }

    /// [`Self::scalar_buffer_dwords`] through the heap or table descriptor.
    #[allow(clippy::too_many_arguments)]
    fn scalar_buffer_heap(
        &mut self,
        site: Site,
        src: &Source,
        kind: Option<&UsedResource>,
        c: usize,
        addr: V,
        constant: Option<u32>,
        count: u32,
    ) -> Result<Vec<V>, Why> {
        // A buffer the program picks from the view heap by an index it
        // computes (`ResourceHeap`) has no used-resource entry, and the
        // heap holds a buffer view there, not a constant buffer: read as
        // raw bytes, as a table's SRV is below. Read as a constant buffer
        // (the host's validation: "Descriptor Type in Heap: SRV, Register
        // Type: CBV", heap index 17) the loads gave nothing:
        // the title's meshlet culling (BatchCullMeshlets,
        // BatchCullPreSkinnedMeshlets, BatchCullBatchCSMeshlets) reads its
        // batch records, mesh headers and instance transforms this way, so
        // it passed no meshlet and every indirect mesh draw ran empty.
        // The host's table of strides by heap slot tells a buffer view
        // (not 0) from anything else, which is still read as a constant
        // buffer; only the load that fits the slot runs.
        let picked = match kind {
            None => self.slot_stride(src)?,
            Some(_) => None,
        };
        if let Some(stride) = picked {
            let zero = self.s.m.i32(0);
            let is_buffer = self.s.m.cmp(self.cur, pred::NE, stride, zero);
            let at = self.begin_guarded(Some(is_buffer));
            let h = self.handle(site, src, false, (11, 0))?;
            let mut raw = Vec::new();
            for k in 0..count {
                let b = self.cur;
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(b, Bin::Add, addr, off);
                let mask = self.s.m.i8(1);
                let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
                let r = self.s.op(
                    b,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    139,
                    &[h, a, u, mask, al],
                );
                let x = self.s.m.extract(b, r, 0);
                let x = self.as_int(x);
                raw.push((x, zero));
            }
            let raw = self.end_guarded(at, &raw);
            let other = self.s.m.cmp(self.cur, pred::EQ, stride, zero);
            let at = self.begin_guarded(Some(other));
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let mut both = Vec::new();
            for (k, &r) in raw.iter().enumerate() {
                let b = self.cur;
                let off = self.s.m.i32(4 * k as u32);
                let a = self.s.m.bin(b, Bin::Add, addr, off);
                let x = self.cbuffer_dword(h, a);
                both.push((x, r));
            }
            return Ok(self.end_guarded(at, &both));
        }
        if matches!(kind, Some(u) if u.kind == ResourceType::Srv) {
            let h = self.handle(site, src, false, (11, 0))?;
            // `VICTORY_SHADER_VEC_RAW_LOAD`: four dwords a load where every leaf is a
            // table-backed SRV (bounded view size) and the view holds all dwords.
            if self.all_table_srv(src)
                && let Some(xs) = self.vec_raw_dwords(h, addr, count)
            {
                return Ok(xs);
            }
            let mut out = Vec::new();
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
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
            return Ok(out);
        }
        let h = self.handle(site, src, false, (13, 0x1_0000))?;
        let mut rows: FxHashMap<u32, V> = FxHashMap::default();
        let mut out = Vec::new();
        for k in 0..count {
            let x = match constant {
                Some(base) => {
                    let byte = base + 4 * k;
                    let row = match rows.get(&(byte >> 4)) {
                        Some(&r) => r,
                        None => {
                            let ri = self.s.m.i32(byte >> 4);
                            let r = self.s.op(
                                c,
                                "cbufferLoadLegacy.i32",
                                Attr::ReadOnly,
                                self.s.t.cbuf_ret,
                                59,
                                &[h, ri],
                            );
                            rows.insert(byte >> 4, r);
                            r
                        }
                    };
                    self.s.m.extract(c, row, (byte >> 2) & 3)
                }
                None => {
                    let off = self.s.m.i32(4 * k);
                    let a = self.s.m.bin(c, Bin::Add, addr, off);
                    self.cbuffer_dword(h, a)
                }
            };
            out.push(x);
        }
        Ok(out)
    }

    /// The window a load at byte `constant` (`count` dwords) through `src`
    /// reads, if it may have one: windows on, a byte known at translation, a
    /// CBV, SRV or heap slot of unknown kind (not a UAV, which the dispatch
    /// may write), a descriptor loaded once for the wave from a slot
    /// [`Self::window_index`] finds, and a window left or one with the same
    /// slot.
    fn constant_window(
        &mut self,
        src: &Source,
        kind: Option<&UsedResource>,
        constant: Option<u32>,
        count: u32,
        bounded: bool,
    ) -> Option<usize> {
        if self.window_mode == Mode::Off {
            return None;
        }
        let byte = constant.filter(|b| b % 4 == 0)?;
        if kind.is_some_and(|u| !matches!(u.kind, ResourceType::Cbv | ResourceType::Srv)) {
            return None;
        }
        let &Source::Loaded { load, first } = src else {
            return None;
        };
        let res = &self.x.res;
        if res.waterfall.loads.contains(&load) || res.lane_copied.contains(&load) {
            return None;
        }
        let end = byte.checked_add(4 * count).filter(|&end| end <= MAX_BYTES)?;
        let index = self.window_index(load, first)?;
        let x = self.x;
        let words = x.native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0);
        let views = x.native.layout.iter().filter(|e| e.root == RootType::Descriptor).count() as u32;
        if !cw::bounded(self.window_mode) {
            return cw::place(&mut self.windows, index, end, cw::window_cap(words, views));
        }
        let kinds: Vec<bool> = (0..self.windows.len()).map(|k| self.window_is_bounded(k)).collect();
        // A program without bounded windows keeps the cap it has with the
        // variable unset; the first bounded window takes the smaller one.
        let cap = if bounded || kinds.contains(&true) {
            cw::window_cap_bounded(words, views)
        } else {
            cw::window_cap(words, views)
        };
        cw::place_bounded(&mut self.windows, |k| kinds[k], index, end, cap, bounded)
    }

    /// Whether window `k` is bounded: the program reads its rows word
    /// ([`USER_CONST_WINDOW_ROWS`], slot `k`), which [`Self::bounded_window_dwords`]
    /// asks for as soon as the window is placed.
    fn window_is_bounded(&self, k: usize) -> bool {
        self.user_reads.values().any(|u| u.root == RootType::Other(USER_CONST_WINDOW_ROWS) && usize::from(u.slot) == k)
    }

    /// `count` dwords at `byte` of bounded window `k`, read in block `c`: row
    /// `r` where `r` is below the host's rows word for the window, else 0
    /// (the load then reads row 0, which the host's binding always holds).
    /// Constant-memory loads and uniform selects only: no heap path, no phi.
    ///
    /// The row is `ri & sext(inside)`, not `select(inside, ri, 0)`: the load's
    /// dwords are read only under `select(inside, x, 0)`, so the module's
    /// `GUARDS` pass (a constant buffer load is pure to it) would take such a
    /// select for its new value and read row `ri` past the rows the view holds.
    fn bounded_window_dwords(&mut self, k: usize, c: usize, byte: u32, count: u32) -> Vec<V> {
        let h = self.s.root_cbv_handle(self.windows[k].slot);
        let rows = self.host_word(RootType::Other(USER_CONST_WINDOW_ROWS), k as u8, 0);
        let zero = self.s.m.i32(0);
        let mut loaded: FxHashMap<u32, (V, V)> = FxHashMap::default();
        let mut out = Vec::new();
        for j in 0..count {
            let at = byte + 4 * j;
            let (row, inside) = match loaded.get(&(at >> 4)) {
                Some(&r) => r,
                None => {
                    let ri = self.s.m.i32(at >> 4);
                    // Integer `ult` (`IULT`): `pred::ULT` is the float `fcmp ult`, and
                    // an `icmp` with it is invalid IR Metal Shader Converter crashes on.
                    let inside = self.s.m.cmp(c, pred::IULT, ri, rows);
                    let keep = self.s.m.cast(c, Cast::SExt, inside, self.s.t.i32);
                    let index = self.s.m.bin(c, Bin::And, ri, keep);
                    let r = self.s.op(
                        c,
                        "cbufferLoadLegacy.i32",
                        Attr::ReadOnly,
                        self.s.t.cbuf_ret,
                        59,
                        &[h, index],
                    );
                    loaded.insert(at >> 4, (r, inside));
                    (r, inside)
                }
            };
            let x = self.s.m.extract(c, row, (at >> 2) & 3);
            out.push(self.s.m.select(c, inside, x, zero));
        }
        out
    }

    /// The heap slot's byte offset (before the shift by 5) of the descriptor
    /// at dword `first` of the load at `load`, as [`Self::heap_index`]
    /// computes it, when it is user data and constants alone.
    fn window_index(&mut self, load: Site, first: u8) -> Option<Affine> {
        let x = self.x;
        let a = *self.scalar.get(&load)?;
        if !matches!(x.native.layout.get(a.param)?.root, RootType::Table | RootType::ResourceHeap) {
            return None;
        }
        let li: &'a Inst = &x.p.blocks[load.0].insts[load.1];
        let Fields::Smem { base, offset, soffset, .. } = &li.fields else {
            return None;
        };
        let Operand::Scalar { code, .. } = *base else {
            return None;
        };
        let mut index = self.window_term(li.read(Reg::S(code))?, WINDOW_DEPTH)?;
        index = index.plus(Affine::constant((*offset as u32).wrapping_add(4 * u32::from(first))))?;
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            index = index.plus(self.window_operand(li, soffset, WINDOW_DEPTH)?)?;
        }
        Some(index)
    }

    /// `v` as user-data dwords and constants: a table's or root constants'
    /// dword (registered as user data), a heap's base (0), or moves, adds
    /// and constant left shifts of those, at most `depth` definitions deep.
    fn window_term(&mut self, v: Value, depth: u8) -> Option<Affine> {
        if let Some(&(param, dword)) = self.params.get(&v) {
            let rp = *self.x.native.layout.get(param)?;
            return match rp.root {
                RootType::ResourceHeap | RootType::SamplerHeap => Some(Affine::constant(0)),
                RootType::Constants | RootType::Table => {
                    // The host binds the dword the heap path would read.
                    self.get(v).ok()?;
                    Some(Affine::user(u32::from(rp.user_data) + dword - self.user_first()))
                }
                _ => None,
            };
        }
        let depth = depth.checked_sub(1)?;
        let x = self.x;
        let (b, i, inst) = self.def_site(v)?;
        if x.st.guards[b][i].is_some()
            || !inst.writes.iter().any(|&(reg, w)| w == v && matches!(reg, Reg::S(_)))
        {
            return None;
        }
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return None;
        };
        match inst.name() {
            "s_mov_b32" => self.window_operand(inst, src.first()?, depth),
            "s_movk_i32" => Some(Affine::constant(i32::from((*imm)? as i16) as u32)),
            "s_add_u32" | "s_add_i32" => {
                let a = self.window_operand(inst, src.first()?, depth)?;
                let b = self.window_operand(inst, src.get(1)?, depth)?;
                a.plus(b)
            }
            "s_lshl_b32" => {
                let k = self.window_operand(inst, src.get(1)?, depth)?.as_constant()?;
                self.window_operand(inst, src.first()?, depth)?.shifted(k & 31)
            }
            _ => None,
        }
    }

    fn window_operand(&mut self, inst: &Inst, op: &Operand, depth: u8) -> Option<Affine> {
        match *op {
            Operand::Const(code) => crate::resource::inline(code).map(Affine::constant),
            Operand::Literal(x) => Some(Affine::constant(x)),
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code))?;
                self.window_term(v, depth)
            }
            _ => None,
        }
    }

    /// `count` dwords at `byte` of window `k`'s root CBV, read in block `c`.
    fn window_dwords(&mut self, k: usize, c: usize, byte: u32, count: u32) -> Vec<V> {
        let h = self.s.root_cbv_handle(self.windows[k].slot);
        let mut rows: FxHashMap<u32, V> = FxHashMap::default();
        let mut out = Vec::new();
        for j in 0..count {
            let at = byte + 4 * j;
            let row = match rows.get(&(at >> 4)) {
                Some(&r) => r,
                None => {
                    let ri = self.s.m.i32(at >> 4);
                    let r = self.s.op(
                        c,
                        "cbufferLoadLegacy.i32",
                        Attr::ReadOnly,
                        self.s.t.cbuf_ret,
                        59,
                        &[h, ri],
                    );
                    rows.insert(at >> 4, r);
                    r
                }
            };
            out.push(self.s.m.extract(c, row, (at >> 2) & 3));
        }
        out
    }

    /// Shadow mode: where a window dword differs from the heap read and the
    /// host read the window (`heap_bit`, [`Self::window_heap_bit`], clear),
    /// counts the load at dword 0 of [`SLOT_CONST_WINDOW_FAULTS`] and sets
    /// bit `k` of dword 1.
    fn window_shadow(&mut self, k: usize, window: &[V], heap: &[V], heap_bit: V) {
        let c = self.cur;
        let mut differs = None;
        for (&w, &h) in window.iter().zip(heap) {
            let ne = self.s.m.cmp(c, pred::NE, w, h);
            differs = Some(match differs {
                Some(d) => self.s.m.bin(c, Bin::Or, d, ne),
                None => ne,
            });
        }
        let Some(differs) = differs else {
            return;
        };
        let zero = self.s.m.i32(0);
        let through_window = self.s.m.cmp(c, pred::EQ, heap_bit, zero);
        let differs = self.s.m.bin(c, Bin::And, differs, through_window);
        let at = self.begin_guarded(Some(differs));
        let faults = self.s.root_uav_handle(SLOT_CONST_WINDOW_FAULTS);
        let b = self.cur;
        let i32t = self.s.t.i32;
        let iu = self.s.m.undef(i32t);
        let (add, or) = (self.s.m.i32(0), self.s.m.i32(2));
        let (count_at, mask_at) = (self.s.m.i32(0), self.s.m.i32(4));
        let (one, bit) = (self.s.m.i32(1), self.s.m.i32(1u32 << k));
        self.s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[faults, add, count_at, iu, iu, one]);
        self.s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[faults, or, mask_at, iu, iu, bit]);
        self.end_guarded(at, &[]);
    }
}
