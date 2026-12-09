//! Code that depends on the lane layout: whole-wave sections, lane masks as data, wave
//! tickets, mesh lanes and LDS.

use super::*;

impl<'a> Lower<'a> {
    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    pub(super) fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                let diet_local = self.diet_local_reduction(w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own, diet_local)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    fn shape(&mut self, shape: super::super::wave::Shape, own: bool, diet_local: bool) -> Result<V, Why> {
        use super::super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::ActiveF64(lo, hi, mask, high) => {
                return self.active_f64_sum(lo, hi, mask, high);
            }
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let r = match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        };
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || diet_local || self.exchange.as_ref().is_some_and(|e| e.small) {
            // this host wave's own result (and prefix): each wave on its own, or a group of
            // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
            // missing half "gives" broke AND, MIN and signed MAX)
            r
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            // each thread walks the bits of this value and works only at its own, which the
            // host wave's OR holds: the same run as with the console wave's OR
            r
        } else if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            match prefix {
                Some(_) => {
                    // the upper half adds the lower half's total to its prefix
                    let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    let total = self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku]);
                    let tb = bits(self, total);
                    let c = self.cur;
                    let (lo, _) = self.exchange_halves(c, tb);
                    let lo = back(self, lo);
                    let cl = self.console_lane();
                    let k32 = self.s.m.i32(32);
                    let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                    let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
                    let add = self.s.m.select(c, upper, lo, zero);
                    self.s.m.bin(c, Bin::Add, r, add)
                }
                None => {
                    let rb = bits(self, r);
                    let c = self.cur;
                    let (lo, hi) = self.exchange_halves(c, rb);
                    let (lo, hi) = (back(self, lo), back(self, hi));
                    match op {
                        Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
                        Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
                        Op::And => self.s.m.bin(c, Bin::And, lo, hi),
                        Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
                        _ => {
                            // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                            let code = match op {
                                Op::MaxF => 35,
                                Op::MinF => 36,
                                Op::MinU => 40,
                                Op::MaxU => 39,
                                Op::MinI => 38,
                                _ => 37,
                            };
                            self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
                        }
                    }
                }
            }
        } else {
            r
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// `WaveActiveSum` of 64-bit floats (`f64(lo, hi)` in active lanes, `+0.0` elsewhere),
    /// returning the low (`!high`) or high (`high`) 32-bit word.
    fn active_f64_sum(
        &mut self,
        lo: Value,
        hi: Value,
        mask: Value,
        high: bool,
    ) -> Result<V, Why> {
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let lo = self.i32_of(lo)?;
        let hi = self.i32_of(hi)?;
        let z = self.s.m.i32(0);
        let lo = self.s.m.select(c, on, lo, z);
        let hi = self.s.m.select(c, on, hi, z);
        if !host_has_f64() {
            let fbits = self.f64_to_f32_bits(lo, hi);
            let fval = self.s.m.cast(c, Cast::Bitcast, fbits, self.s.t.f32);
            self.s.flags |= flags::WAVE_OPS;
            let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
            let mut sum = self.s.op(
                c,
                "waveActiveOp.f32",
                Attr::NoUnwind,
                self.s.t.f32,
                119,
                &[fval, k0, k0b],
            );
            if self.exchange.is_some() {
                if !self.all_lanes(self.cur_ir) {
                    need(self.cur_ir);
                    return Err("a wave reduction where not every lane runs");
                }
                let sum_bits = self.s.m.cast(c, Cast::Bitcast, sum, self.s.t.i32);
                let (b0, b1) = self.exchange_halves(self.cur, sum_bits);
                let c = self.cur;
                let f0 = self.s.m.cast(c, Cast::Bitcast, b0, self.s.t.f32);
                let f1 = self.s.m.cast(c, Cast::Bitcast, b1, self.s.t.f32);
                sum = self.s.m.bin(c, Bin::Add, f0, f1);
            }
            let (r_lo, r_hi) = self.f32_to_f64_bits(sum);
            return Ok(if high { r_hi } else { r_lo });
        }
        self.s.flags |= flags::WAVE_OPS | flags::DOUBLES;
        let f64t = self.s.m.double();
        let i32t = self.s.t.i32;
        let split_ty = self
            .s
            .m
            .named_struct("dx.types.splitdouble", vec![i32t, i32t]);
        let arg = self
            .s
            .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi]);
        let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
        let sum = self
            .s
            .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[arg, k0, k0b]);
        let split = self
            .s
            .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[sum]);
        let mut r_lo = self.s.m.extract(c, split, 0);
        let mut r_hi = self.s.m.extract(c, split, 1);
        if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let (lo0, lo1) = self.exchange_halves(self.cur, r_lo);
            let (hi0, hi1) = self.exchange_halves(self.cur, r_hi);
            let c = self.cur;
            let d0 = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo0, hi0]);
            let d1 = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo1, hi1]);
            let total = self.s.m.bin(c, Bin::Add, d0, d1);
            let split = self
                .s
                .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[total]);
            r_lo = self.s.m.extract(c, split, 0);
            r_hi = self.s.m.extract(c, split, 1);
        }
        Ok(if high { r_hi } else { r_lo })
    }

    /// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
    /// `v_add_f16` gives it: added in f32 and rounded to 16 bits, to nearest
    /// ([`Self::f16_nearest`]).
    fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let f = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_nearest(f)
    }

    /// The sum of the low halves of `x` over the lanes that run here, in
    /// single precision, as a half.
    fn half_sum_here(&mut self, x: V) -> V {
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        self.s.flags |= flags::WAVE_OPS;
        let low = self.s.m.i32(0xFFFF);
        let h = self.s.m.bin(c, Bin::And, x, low);
        let f = self.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
        let k = self.s.m.i8(0);
        let sum = self.s.op(c, "waveActiveOp.f32", Attr::NoUnwind, f32t, 119, &[f, k, k]);
        self.s.op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[sum])
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::super::wave::buddies`]). Each lane adds its partner's partial sum, read from the
    /// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
    /// their halves' sums for the last addition. The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    /// That needs every lane of a full wave there to be read: refused where not every lane
    /// runs, in a thread group that does not fill its waves, and for each half-wave on its
    /// own (half a sum is no sum).
    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self.s.threads.ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some(e), _) if !e.small => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            self.lanes.all_lane_blocks().is_some_and(|all| all.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every {
            if halves {
                need(self.cur_ir);
                return Err(WHERE);
            }
            // One host wave of 64, some of its lanes elsewhere: their terms
            // are +0 on the console, so the sum of the lanes here is the
            // sum.
            // shortcut: in single precision, rounded once; the console
            // rounds every addition to 16 bits. (the title's
            // neural networks, CS_TransposeVecMatMulAlignedOperation, in a
            // block only the lanes inside the matrix reach.)
            return Ok(self.half_sum_here(x));
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let mut sum = x;
        for step in 0..if halves { 5 } else { 6 } {
            let bit = self.s.m.i32(1 << step);
            let partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            let theirs = self.read_lane(sum, partner);
            sum = self.add_halves(sum, theirs);
        }
        let (high, low, zero) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(0));
        let first = self.read_lane(x, zero);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        let mine = self.s.m.bin(c, Bin::Or, first, sum);
        if !halves {
            return Ok(mine);
        }
        let (lo, hi) = self.exchange_halves(c, mine);
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        Ok(self.s.m.bin(c, Bin::Or, first, total))
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    pub(super) fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        if self.packed.is_some() {
            return self.p_mask_dword(lo, high, m);
        }
        // A mask that holds lanes outside EXEC where it is written (the complement of one,
        // say) is the ballot of the lanes that are there: all of them, where two exchanging
        // host waves know every lane runs that block.
        let made = self.def_block.get(&lo).copied();
        let whole = self.exchange.is_some() && !self.local && made.is_none_or(|b| self.all_lanes(b));
        if !self.x.st.active.contains(&lo) && !whole {
            if let Some(word) = self.packed_mask_word(v) {
                return Ok(word);
            }
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let bit = self.boolean(m, at);
                self.balloting.remove(&lo);
                let bit = bit?;
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self
                    .s
                    .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                self.s.flags |= flags::WAVE_OPS;
                let mut xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
                if self.exchange.is_some() {
                    // a host wave's ballot is its half's 32 bits: the halves exchange them
                    let b = self.def_block.get(&lo).copied();
                    if self.local {
                        if !self.local_ok && !self.local_any {
                            return Err("a lane mask read as data in a half-wave");
                        }
                    } else if !self.exchange.as_ref().is_some_and(|e| e.small) && !b.is_none_or(|b| self.all_lanes(b)) {
                        // (a group of 32 or fewer has no other half to exchange with)
                        need(b.unwrap_or(0));
                        return Err("a lane mask exchanged where not every lane runs");
                    }
                    xy = self.exchange_halves(at, xy.0);
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    pub(super) fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(v) if self.console_lanes => {
                let hi = match self.pair_high(v) {
                    Some(h) => Some(self.get(h)?),
                    None => None,
                };
                let lo = self.get(v)?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                self.lane_bit(at, lo, hi)
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                self.lane_bit(at, lo, Some(hi))
            }
            Atom::Opaque(_) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
            Atom::Dispatched => Ok(self.dispatched.expect("limited EXEC on entry")),
        }
    }

    /// The group's threads initialise the counter and meet before each wave reserves its IDs.
    /// The prologue is branch-free and runs before any lanes can diverge.
    pub(super) fn wave_base(&mut self) -> Option<(V, V)> {
        let slot = self.halves.or(self.ticket)?;
        if self.wave_base.is_some() {
            return self.wave_base;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        if self.scheduled.is_some() || self.ticket.is_some() {
            self.s.m.atomic(e, Rmw::Xchg, ptr, zero);
        } else {
            self.s.m.store(e, ptr, zero);
        }
        self.group_sync(e);
        let group = self.s.threads.expect("compute").iter().product::<u32>();
        if self.ticket.is_some() {
            let base = self.take_wave_ticket(ptr, group);
            self.counter_taken(e);
            self.wave_base = Some(base);
            return Some(base);
        }
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.m.cmp(e, pred::EQ, lane, zero);
        let k32 = self.s.m.i32(32);
        // Give the partial host wave the last slot regardless of arrival order.
        let partial = if self.scheduled.is_some() && !group.is_multiple_of(32) {
            let on = self.s.m.bool(true);
            let count = self.s.op(e, "waveAllOp", Attr::NoUnwind, i32t, 135, &[on]);
            Some(self.s.m.cmp(e, pred::NE, count, k32))
        } else {
            None
        };
        let takes_slot = if let Some(partial) = partial {
            let off = self.s.m.bool(false);
            let full = self.s.m.cmp(e, pred::EQ, partial, off);
            self.s.m.bin(e, Bin::And, first, full)
        } else {
            first
        };
        let add = self.s.m.select(e, takes_slot, k32, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let mut base = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        if let Some(partial) = partial {
            let last = self.s.m.i32(group & !31);
            base = self.s.m.select(e, partial, last, base);
        }
        self.s.flags |= flags::WAVE_OPS;
        self.counter_taken(e);
        self.wave_base = Some((base, lane));
        self.wave_base
    }

    /// Full waves reserve 32 IDs from the low half of the counter. Partial waves reserve
    /// IDs in the tail via the high half, so they cannot shift a full wave's base.
    fn take_wave_ticket(&mut self, ptr: V, group: u32) -> (V, V) {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let (zero, one, width) = (self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(32));
        let (sum, unsigned) = (self.s.m.i8(0), self.s.m.i8(1));
        let count = self.s.op(e, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[one, sum, unsigned]);
        let rank = self.s.op(e, "wavePrefixOp.i32", Attr::NoUnwind, i32t, 121, &[one, sum, unsigned]);
        let full = self.s.m.cmp(e, pred::EQ, count, width);
        let first = self.s.m.cmp(e, pred::EQ, rank, zero);
        let sixteen = self.s.m.i32(16);
        let high = self.s.m.bin(e, Bin::Shl, count, sixteen);
        let take = self.s.m.select(e, full, width, high);
        let add = self.s.m.select(e, first, take, zero);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let found = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        let low_mask = self.s.m.i32(0xffff);
        let low = self.s.m.bin(e, Bin::And, found, low_mask);
        let past = self.s.m.bin(e, Bin::LShr, found, sixteen);
        let tail_start = self.s.m.i32(group & !31);
        let tail = self.s.m.bin(e, Bin::Add, tail_start, past);
        self.s.flags |= flags::WAVE_OPS;
        (self.s.m.select(e, full, low, tail), rank)
    }

    /// The console's decision of the branch closing IR block `b`, which the wave takes
    /// together ([`Structured::wide`]): `when` is the lane's own bit, and the branch is taken
    /// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
    /// when every lane's does (`execz`, `vccz`, that SCC clear), [`Structured::wave_any`].
    /// Each host wave asks its lanes and the halves exchange the answers, so both go the
    /// same way and can meet again inside the branch.
    /// SCC of a mask operation as data ([`Structured::scc_some`]): whether some lane of the
    /// console wave has its bit of the result, asked where the operation stands. The lanes
    /// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
    /// the console's waves the host wave's answer is the console's; two host waves of 32
    /// exchange theirs, which needs every lane there.
    pub(super) fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        // (not for a console wave cut into host waves that do not exchange)
        if !self.console_lanes || self.local || self.exchange.is_none() && self.halves.is_some() {
            return Err(LANE_MASK);
        }
        let made = self.def_block.get(&scc).copied();
        let at = match made {
            None => self.s.entry,
            Some(b) if b == self.cur_ir => self.cur,
            Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        if self.packed.is_some() {
            return self.p_any(m, at);
        }
        let bit = self.boolean(m, at)?;
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        if !self.exchange.as_ref().is_some_and(|e| !e.small) {
            return Ok(some);
        }
        if !made.is_none_or(|b| self.all_lanes(b)) {
            need(made.unwrap_or(0));
            return Err("a lane mask exchanged where not every lane runs");
        }
        let some = self.s.m.cast(at, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(at, some);
        let both = self.s.m.bin(at, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(at, pred::NE, both, z))
    }

    pub(super) fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let st = self.x.st;
        let any = st.wave_any.get(b).copied().flatten().ok_or("a wave-wide branch on a scalar condition")?;
        if self.packed.is_some() {
            return self.p_wave_wide(when, any);
        }
        if st.wave_scc.contains(&b)
            && !st.host_wide.contains(&b)
            && self.exchange.is_none()
            && let Some(scc) = self.x.p.blocks[b].insts.last().and_then(|i| i.read(Reg::Scc))
            && let Some(&mask) = st.scc_some.get(&scc)
            && st.bools.meet(&[(mask, true), (st.reach[b], false)])
            && !self.lanes.all_lane_blocks().is_some_and(|all| all[b])
        {
            need(b);
            return Err(WHY);
        }
        if matches!(when, Bool::TRUE | Bool::FALSE) {
            return Ok(self.s.m.bool(when == Bool::TRUE));
        }
        let one_half = self.exchange.as_ref().is_some_and(|e| e.small);
        if st.host_wide.contains(&b)
            || !self.local && self.mask_data == MaskData::Console
                && (one_half || self.exchange.is_none() && self.halves.is_none() && self.console_lanes)
        {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            return Ok(self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]));
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.small) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let mine = self.boolean(when, c)?;
        // what the halves exchange is "some lane speaks against" either way (for `any`:
        // some lane's `when` holds; else: some lane's does not), so a half with no lane says
        // nothing
        let set = if any {
            mine
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, mine, t)
        };
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[set]);
        self.s.flags |= flags::WAVE_OPS;
        let some = self.s.m.cast(c, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(c, some);
        let c = self.cur;
        let both = self.s.m.bin(c, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(c, if any { pred::NE } else { pred::EQ }, both, z))
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64).
    pub(super) fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> Result<V, Why> {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.exchange.is_some() || self.halves.is_some() || self.packed.is_some() {
            self.console_lane()
        } else {
            // (in two host waves of 32 the host lane of the upper half is no console lane:
            // `lane < 32` would read `lo` there)
            if hi.is_some() && EXACT_LOOP.get() && self.s.wave_size != Some(64) {
                return Err(EXACT_MASK_NUMBER);
            }
            self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[])
        };
        Ok(self.mask_bit(at, lane, lo, hi))
    }

    fn mask_bit(&mut self, at: usize, lane: V, lo: V, hi: Option<V>) -> V {
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane first culls
    // its primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    pub(super) fn mesh_prologue(&mut self, mut mesh: super::super::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 and AGX cap the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use super::super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes, metal_mesh_output_bytes, pack_metal_mesh_outputs};
        let fits = |outputs: &[SigElement], prims: &[SigElement], m: super::super::shader::Mesh| {
            mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives) <= MESH_OUTPUT_LIMIT
                && metal_mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives)
                    <= MESH_OUTPUT_LIMIT
        };
        let (outputs, prims) = (&mut self.s.outputs, &mut self.s.prims);
        if !fits(outputs, prims, mesh) {
            pack_metal_mesh_outputs(outputs, true);
            pack_metal_mesh_outputs(prims, false);
            if !fits(outputs, prims, mesh) {
                mesh.max_vertices = mesh.max_vertices.min(threads);
                mesh.max_primitives = mesh.max_primitives.min(threads);
                if !fits(outputs, prims, mesh) {
                    return Err("a mesh shader whose outputs pass the host's 32 KiB");
                }
                self.s.mesh = Some(mesh);
            }
        }
        let e = self.s.entry;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
        Ok(())
    }

    /// Each host half publishes its first active lane and an EXEC flag to its console wave's slots.
    pub(super) fn mesh_first_lane(&mut self, x: V, guard: Option<V>, slot: u32) -> V {
        let c = self.cur;
        let (value, any) = self.first_lane(x, guard);
        let flat = self.mesh_thread();
        let (one, five, six, mask) = (self.s.m.i32(1), self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(31));
        let wave = self.s.m.bin(c, Bin::LShr, flat, six);
        let two = self.s.m.i32(2);
        let offset = self.s.m.bin(c, Bin::Shl, wave, two);
        let base = self.s.m.i32(slot);
        let base = self.s.m.bin(c, Bin::Add, base, offset);
        let half = self.s.m.bin(c, Bin::LShr, flat, five);
        let half = self.s.m.bin(c, Bin::And, half, one);
        let half = self.s.m.bin(c, Bin::Shl, half, one);
        let mine = self.s.m.bin(c, Bin::Add, base, half);
        let lane = self.s.m.bin(c, Bin::And, flat, mask);
        let zero = self.s.m.i32(0);
        let leader = self.s.m.cmp(c, pred::EQ, lane, zero);
        let lds = self.s.lds();
        let at = self.begin_guarded(Some(leader));
        let c = self.cur;
        let ptr = self.s.m.element(c, lds, mine);
        self.s.m.store(c, ptr, value);
        let flag = self.s.m.bin(c, Bin::Add, mine, one);
        let ptr = self.s.m.element(c, lds, flag);
        let any = self.s.m.cast(c, Cast::ZExt, any, self.s.t.i32);
        self.s.m.store(c, ptr, any);
        self.end_guarded(at, &[]);

        let c = self.cur;
        self.group_sync(c);
        let flag = self.s.m.bin(c, Bin::Add, base, one);
        let flag = self.s.m.element(c, lds, flag);
        let flag = self.s.m.load(c, flag);
        let lower_on = self.s.m.cmp(c, pred::NE, flag, zero);
        let upper = self.s.m.bin(c, Bin::Add, base, two);
        let [threads, _, _] = self.s.threads.expect("mesh group");
        let take_lower = if (1..=32).contains(&(threads % 64)) {
            // A trailing console wave can consist of just its lower half.
            let last = self.s.m.i32(slot + 4 * (threads / 64));
            let only_lower = self.s.m.cmp(c, pred::EQ, base, last);
            self.s.m.bin(c, Bin::Or, lower_on, only_lower)
        } else {
            lower_on
        };
        let selected = self.s.m.select(c, take_lower, base, upper);
        let ptr = self.s.m.element(c, lds, selected);
        let value = self.s.m.load(c, ptr);
        self.group_sync(c);
        value
    }

    /// Whether a shuffle's source is active, including lanes that reached
    /// a different host block. Pixel quads keep helper lanes.
    pub(super) fn source_lane_active(&mut self, src: V, guard: Option<V>) -> Option<V> {
        let c = self.cur;
        if self.s.pixel || self.s.mesh.is_some() {
            let g = guard?;
            let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
            let on = self.s.m.select(c, g, one, zero);
            let on = self.quad_pick(on, src);
            return Some(self.s.m.cmp(c, pred::NE, on, zero));
        }
        let on = guard.unwrap_or_else(|| self.s.m.bool(true));
        let four = self
            .s
            .m
            .named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
        let ballot = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
        let lo = self.s.m.extract(c, ballot, 0);
        let hi = (self.s.wave_size != Some(32)).then(|| self.s.m.extract(c, ballot, 1));
        let src = self.p_host_lane(src);
        Some(self.mask_bit(c, src, lo, hi))
    }

    /// Initialize LDS even when EXEC excludes the thread that normally does it.
    /// Place the stores before the existing barriers that order LDS accesses.
    fn lds_start(&mut self) {
        if !self.split_lds || std::mem::replace(&mut self.lds_started, true) || !lds_start_on() {
            return;
        }
        let StageIo::Cs(cs) = &self.x.native.io else {
            return;
        };
        if cs.threads.iter().product::<u32>() != 64 {
            return;
        }
        let own = cs.lds_bytes() / 4;
        let start = lds_start(self.x.p);
        if start.is_empty() {
            return;
        }
        let entry = self.s.entry;
        let lds = self.s.lds();
        self.s.m.prepend_body(entry, |m| {
            for (dword, value) in start.into_iter().filter(|&(dword, _)| dword < own) {
                let (index, value) = (m.i32(dword), m.i32(value));
                let ptr = m.element(entry, lds, index);
                m.store(entry, ptr, value);
            }
        });
    }

    /// Recognize the constant LDS stores guarded by a comparison for thread (0,0,0).
    /// Recreate their operands so the first thread can initialize LDS with its EXEC bit clear.
    fn first_thread_init(
        &mut self,
        b: usize,
        i: usize,
        addr: Option<&Operand>,
        data: &[Operand],
        elements: &[(u32, u32)],
    ) -> Option<(V, Vec<(u32, u32)>)> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| !std::env::var("VICTORY_LDS_FIRST_INIT").is_ok_and(|v| v.trim() == "0")) {
            return None;
        }
        let StageIo::Cs(cs) = self.x.native.io else { return None };
        let p = self.x.p;
        let insts = &p.blocks[b].insts;
        // the compare that left EXEC as it is at the write
        let j = (0..i).rev().find(|&j| {
            insts[j].write(Reg::S(EXEC)).is_some()
                || (p.wave64 && insts[j].write(Reg::S(EXEC + 1)).is_some())
        })?;
        let Fields::Valu(cmp) = &insts[j].fields else { return None };
        if insts[j].name() != "v_cmpx_eq_u32" || cmp.sdwa.is_some() || cmp.dpp.is_some() {
            return None;
        }
        let place = match cmp.src.as_slice() {
            [Operand::Const(128), Operand::Vector { reg, .. }] | [Operand::Vector { reg, .. }, Operand::Const(128)] => {
                insts[j].read(Reg::V(*reg))?
            }
            _ => return None,
        };
        // ... of the thread's place: its x, or x | y (| z), as the program entered with them
        let input = |v: Value| p.inputs.iter().find(|i| i.1 == v).and_then(|i| match i.0 {
            Reg::V(c) if c < cs.thread_id_vgprs() => Some(c),
            _ => None,
        });
        let mut parts: Vec<u8> = Vec::new();
        let mut open = vec![place];
        while let Some(v) = open.pop() {
            if let Some(c) = input(v) {
                parts.push(c);
                continue;
            }
            let made = p.blocks[*self.def_block.get(&v)?].insts.iter().find(|k| k.writes.iter().any(|w| w.1 == v))?;
            let Fields::Valu(or) = &made.fields else { return None };
            if made.name() != "v_or_b32" || or.sdwa.is_some() || or.dpp.is_some() {
                return None;
            }
            for op in &or.src {
                let Operand::Vector { reg, .. } = op else { return None };
                open.push(made.read(Reg::V(*reg))?);
            }
            if parts.len() + open.len() > 3 {
                return None;
            }
        }
        // (every dimension of the group that has more than one thread is tested)
        if (0..3u8).any(|c| cs.threads[usize::from(c)] > 1 && !parts.contains(&c)) {
            return None;
        }
        // the address and what is written: constants moved in since the compare
        let constant = |op: &Operand| -> Option<u32> {
            let Operand::Vector { reg, .. } = *op else { return None };
            let k = (j + 1..i).rev().find(|&k| insts[k].write(Reg::V(reg)).is_some())?;
            let Fields::Valu(mov) = &insts[k].fields else { return None };
            if insts[k].name() != "v_mov_b32" || mov.sdwa.is_some() || mov.dpp.is_some() {
                return None;
            }
            match mov.src.as_slice() {
                [Operand::Const(c)] => crate::resource::inline(*c),
                [Operand::Literal(x)] => Some(*x),
                _ => None,
            }
        };
        let at = constant(addr?)?;
        let mut out = Vec::new();
        for (e, &(off, w)) in elements.iter().enumerate() {
            if w != 1 {
                return None;
            }
            let bytes = at.checked_add(off)?;
            if bytes % 4 != 0 || bytes / 4 >= cs.lds_bytes() / 4 {
                return None;
            }
            out.push((bytes, constant(data.get(e)?)?));
        }
        // the first thread: every coordinate is 0, so its index in the group is
        let flat = if self.console_lanes && !PAIRED.get() {
            self.s.flags |= flags::WAVE_OPS;
            self.console_thread()
        } else {
            let (e, i32t) = (self.s.entry, self.s.t.i32);
            self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[])
        };
        let (c, zero) = (self.cur, self.s.m.i32(0));
        Some((self.s.m.cmp(c, pred::EQ, flat, zero), out))
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    pub(super) fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_permute_b32" {
            // Each active lane sends to (address + offset) / 4, modulo 32,
            // within its own half. A lane with no sender receives zero.
            self.cross_lane(false)?;
            let address = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let value = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let lane = self.lane_index();
            let [zero, two, k31, offset] = [0, 2, 31, offset].map(|x| self.s.m.i32(x));
            let target = self.s.m.bin(c, Bin::Add, address, offset);
            let target = self.s.m.bin(c, Bin::LShr, target, two);
            let target = self.s.m.bin(c, Bin::And, target, k31);
            let local = self.s.m.bin(c, Bin::And, lane, k31);
            let live = guard.unwrap_or_else(|| self.s.m.bool(true));
            let four = self.s.m.named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
            let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[live]);
            let low = self.s.m.extract(c, ballot, 0);
            let host_wave64 = self.s.wave_size == Some(64);
            let (word, half) = if host_wave64 {
                let high = self.s.m.extract(c, ballot, 1);
                let bit = self.s.m.i32(32);
                let half = self.s.m.bin(c, Bin::And, lane, bit);
                let upper = self.s.m.cmp(c, pred::NE, half, zero);
                (self.s.m.select(c, upper, high, low), half)
            } else {
                (low, zero)
            };
            let mut result = zero;
            for source in 0..32 {
                let bit = self.s.m.i32(1u32 << source);
                let on = self.s.m.bin(c, Bin::And, word, bit);
                let on = self.s.m.cmp(c, pred::NE, on, zero);
                let source = self.s.m.i32(source);
                let source = self.s.m.bin(c, Bin::Or, half, source);
                let safe = self.s.m.select(c, on, source, lane);
                let target = self.read_lane(target, safe);
                let value = self.read_lane(value, safe);
                let hit = self.s.m.cmp(c, pred::EQ, target, local);
                let hit = self.s.m.bin(c, Bin::And, on, hit);
                result = self.s.m.select(c, hit, value, result);
            }
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), result, guard);
            return Ok(());
        }
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = offset & 0x8000 != 0
                || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
            let use_quad = self.uses_quad_reads(quad);
            if !use_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let source_active = self.source_lane_active(src, guard);
            let r = if use_quad {
                let lanes = if offset & 0x8000 != 0 {
                    [0, 1, 2, 3].map(|i| (offset >> (2 * i) & 3) as u8)
                } else {
                    [0, 1, 2, 3].map(|i| ((i & offset | offset >> 5 & 3) ^ offset >> 10 & 3) as u8 & 3)
                };
                self.quad_read(x, lanes)
            } else {
                let src = source_active.map_or(src, |on| self.s.m.select(c, on, src, lane));
                self.read_lane(x, src)
            };
            let r = source_active.map_or(r, |on| {
                let zero = self.s.m.i32(0);
                self.s.m.select(c, on, r, zero)
            });
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4
            // within its 32-lane half; a source lane outside EXEC gives 0. (
            // the title's checkerboard shadow-mask generators read their
            // neighbours' samples with it; without them every shadowed light
            // was multiplied by an empty mask.)
            self.cross_lane(false)?;
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let last = self.s.m.i32(31);
            let src = self.s.m.bin(c, Bin::And, src, last);
            let src = if self.x.native.wave64 && self.s.wave_size != Some(32) {
                let lane = self.lane_index();
                let mask = self.s.m.i32(!31);
                let half = self.s.m.bin(c, Bin::And, lane, mask);
                self.s.m.bin(c, Bin::Or, half, src)
            } else {
                src
            };
            let active = self.source_lane_active(src, guard).expect("compute ballot");
            // WaveReadLaneAt may only read a lane present in the host wave.
            // Substitute this lane before reading an inactive source, then return zero.
            let lane = self.lane_index();
            let safe = self.s.m.select(c, active, src, lane);
            let r = self.read_lane(x, safe);
            let zero = self.s.m.i32(0);
            let r = self.s.m.select(c, active, r, zero);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        let lds_dwords = match &self.x.native.io {
            StageIo::Cs(cs) => cs.lds_bytes() / 4,
            StageIo::Ms(ms) => ms.lds_bytes.div_ceil(4),
            _ => 0,
        };
        if lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        self.lds_start();
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // Bound console accesses to the program's LDS. The host's allocation
        // can include extra dwords used to coordinate split waves.
        let bound = self.lds_bound(lds_dwords);
        let dword = |l: &mut Self, bytes: u32| {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let index = l.s.m.bin(c, Bin::LShr, at, two);
            let size = l.s.m.i32(bound);
            let inside = l.s.m.cmp(c, pred::IULT, index, size);
            let zero = l.s.m.i32(0);
            let index = l.s.m.select(c, inside, index, zero);
            let lds = l.s.lds();
            (l.s.m.element(c, lds, index), inside)
        };
        let read = |l: &mut Self, bytes| {
            let (p, inside) = dword(l, bytes);
            let zero = l.s.m.i32(0);
            if l.scheduled.is_some() {
                let active = guard.map_or(inside, |g| l.s.m.bin(l.cur, Bin::And, g, inside));
                let at = l.begin_guarded(Some(active));
                let value = l.s.m.load(l.cur, p);
                l.end_guarded(at, &[(value, zero)])[0]
            } else {
                let value = l.s.m.load(l.cur, p);
                l.s.m.select(l.cur, inside, value, zero)
            }
        };
        let write_guard = |l: &mut Self, inside| {
            Some(guard.map_or(inside, |g| l.s.m.bin(l.cur, Bin::And, g, inside)))
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = read(self, offset);
                let c = self.cur;
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use super::super::bitcode::Rmw;
                let (p, inside) = dword(self, offset);
                let active = write_guard(self, inside);
                let at = self.begin_guarded(active);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let x = read(self, off + 4 * k);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            if let Some((first, stores)) =
                self.first_thread_init(b, i, addr.as_ref(), data, &elements)
            {
                let at = self.begin_guarded(Some(first));
                let lds = self.s.lds();
                for (bytes, value) in stores {
                    let dword = self.s.m.i32(bytes / 4);
                    let ptr = self.s.m.element(self.cur, lds, dword);
                    let value = self.s.m.i32(value);
                    self.s.m.store(self.cur, ptr, value);
                }
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            for (off, x) in stores {
                let (p, inside) = dword(self, off);
                let active = write_guard(self, inside);
                let at = self.begin_guarded(active);
                self.s.m.store(self.cur, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let (p, inside) = dword(self, offset);
        let zero = self.s.m.i32(0);
        let outside = guard.map_or(zero, |g| self.s.m.select(c, g, zero, outside));
        let active = write_guard(self, inside);
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(active);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, outside)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(active);
        let r = match rmw {
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, outside)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }
}
