//! Control flow: exits, loop limits, branch edges and the constants a path proves.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn exit(&mut self, b: usize) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b]
            .insts
            .last()
            .map_or(self.x.p.blocks[b].offset, |i| i.machine.offset);
        let term = match self.x.st.exits[b] {
            LaneExit::Jump(t) if self.counters.contains_key(&t) && self.rpo[t] <= self.rpo[b] => {
                let ok = self.count_iteration(self.cur, t, pred::IULT, None);
                let stop = match self.limit_leaves_by_exit(b) {
                    Some(exit) => exit,
                    None => self.abort_block(),
                };
                Term::CondBr(ok, self.block[t].expect("reachable"), stop)
            }
            LaneExit::Jump(t) => {
                self.enter_loop(b, t, self.cur);
                Term::Br(self.block[t].expect("reachable"))
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                self.p_lane_branch(b, when).map_err(|w| unsupported(offset, w))?;
                // A negated condition branches the other way round.
                let (cond, taken, not_taken) = match self.x.st.bools.node(when) {
                    _ if self.x.st.is_wave_branch(b) => {
                        let c = self.wave_wide(b, when).map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                    Some((atom, Bool::TRUE, Bool::FALSE)) => {
                        let a = self
                            .atom(atom, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (a, not_taken, taken)
                    }
                    _ => {
                        let c = self
                            .boolean(when, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                };
                // A back edge is taken only below the iteration limit.
                let back =
                    |l: &Self, to: usize| l.counters.contains_key(&to) && l.rpo[to] <= l.rpo[b];
                if back(self, taken) && back(self, not_taken) {
                    let term = if taken == not_taken {
                        let ok = self.count_iteration(self.cur, taken, pred::IULT, None);
                        Term::CondBr(ok, self.block[taken].expect("reachable"), self.abort_block())
                    } else {
                        self.two_back_edges(b, cond, taken, not_taken)
                    };
                    self.s.m.terminate(self.cur, term);
                    return Ok(());
                }
                // (No `xor` of a compare: a loop exit testing one hung the
                // AMD driver.)
                let cond = if back(self, taken) {
                    let ok = self.count_iteration(self.cur, taken, pred::IULT, Some(cond));
                    self.s.m.bin(self.cur, Bin::And, cond, ok)
                } else if back(self, not_taken) {
                    let stop = self.count_iteration(self.cur, not_taken, pred::IUGE, Some(cond));
                    self.s.m.bin(self.cur, Bin::Or, cond, stop)
                } else {
                    cond
                };
                // Critical edges get a block of their own, so loops have
                // dedicated exits and preheaders as DXC emits them.
                let (t, f) = (self.edge(b, taken), self.edge(b, not_taken));
                for (to, via) in [(taken, t), (not_taken, f)] {
                    if !back(self, to) {
                        // From an edge block, or from here.
                        let from = if Some(via) == self.block[to] {
                            self.cur
                        } else {
                            via
                        };
                        self.enter_loop(b, to, from);
                    }
                }
                Term::CondBr(cond, t, f)
            }
            LaneExit::End => {
                if self.s.pixel && !self.exported[b] && !self.has_done_export(b) {
                    // A lane leaving without its final export was killed.
                    let t = self.s.m.bool(true);
                    self.s
                        .op(self.cur, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
                }
                Term::Ret
            }
            LaneExit::Indirect => return Err(unsupported(offset, "an indirect jump")),
        };
        let _ = Exit::End;
        self.s.m.terminate(self.cur, term);
        Ok(())
    }

    /// In [`with_exact_loop`], where a latch `b` that only jumps back is reached from one
    /// branch whose other edge leaves the loop: the DXIL block that edge takes, which a lane
    /// stopped by [`LOOP_LIMIT`] at `b` takes too, as if that branch had left, as at a counted
    /// branch. `b` only sets registers for the next round (the loop's EXEC, say), which the
    /// exit does not see: what the edge brings is the branch's. (A return there would leave
    /// the other host wave waiting at a group barrier after the loop.)
    fn limit_leaves_by_exit(&mut self, b: usize) -> Option<usize> {
        let p = self.x.p;
        let registers_only = |i: &Inst| match &i.fields {
            Fields::Valu(_) => true,
            Fields::Sop { .. } => !i.name().starts_with("s_setreg") && !i.name().starts_with("s_getreg"),
            _ => i.name() == "s_branch",
        };
        if (!EXACT_LOOP.get() && self.diet.plan.loop_exits.is_empty()) || !p.blocks[b].phis.is_empty() || !p.blocks[b].insts.iter().all(registers_only) {
            return None;
        }
        let [q] = p.blocks[b].preds.iter().copied().filter(|&q| self.block[q].is_some()).collect::<Vec<_>>()[..] else {
            return None;
        };
        let LaneExit::Branch { taken, not_taken, .. } = self.x.st.exits[q] else { return None };
        let leave = match (taken == b, not_taken == b) {
            (true, false) => not_taken,
            (false, true) => taken,
            _ => return None,
        };
        let LaneExit::Jump(t) = self.x.st.exits[b] else { return None };
        let in_loop = super::super::exact_loop::loop_blocks(p, t, |l| self.block[l].is_some() && self.rpo[l] >= self.rpo[t]);
        if self.rpo[leave] <= self.rpo[q] || in_loop[leave] {
            return None;
        }
        // (the edge's own block, made with `q`'s exit; else `leave` has `q` alone before it)
        if let Some(&e) = self.edges.get(&(q, leave)) {
            return Some(e);
        }
        if !p.blocks[leave].phis.is_empty() || self.loop_headers.contains(&leave) {
            return None;
        }
        self.block[leave]
    }

    /// A forward edge into loop header `to` (from DXIL block `via`) starts
    /// its count at 0.
    fn enter_loop(&mut self, _from: usize, to: usize, via: usize) {
        if let Some((_, incoming)) = self.counters.get_mut(&to) {
            let z = self.s.m.i32(0);
            incoming.push((z, via));
        }
    }

    /// A latch with no forward exit checks only the selected loop and
    /// leaves the shader if that edge exhausts either limit.
    fn two_back_edges(&mut self, from: usize, cond: V, taken: usize, not_taken: usize) -> Term {
        let abort = self.abort_block();
        let [yes, no] = [taken, not_taken].map(|to| {
            let check = self.s.m.new_block();
            let ok = self.count_iteration(check, to, pred::IULT, None);
            self.edges.insert((from, to), check);
            self.s.m.terminate(check, Term::CondBr(ok, self.block[to].expect("reachable"), abort));
            check
        });
        Term::CondBr(cond, yes, no)
    }

    /// Count a back edge to `to` in DXIL block `c` and test the loop and
    /// shader-wide limits (below both: go on; at or above either: stop).
    fn count_iteration(&mut self, c: usize, to: usize, p: u8, cond: Option<V>) -> V {
        let (phi, _) = self.counters[&to];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        self.s.m.tag(phi, Tag::Counter);
        self.s.m.tag(next, Tag::Counter);
        // Per stage unless the switch names one: a loop that never meets its
        // exit (a count read from a buffer the host has not got yet, say)
        // runs to the limit in every lane. A million iterations a pixel
        // hung the GPU for seconds a draw until Windows reset it
        // (PS_Textured_Eight, 2026-11-24, run 12).
        // shortcut: a pixel loop past 128 iterations, a vertex or mesh loop
        // past 256 or a compute loop past 4,096 is cut short. (They were
        // 1,024, 4,096 and 65,536: the opening cutscene then lost the card
        // 14-25 frames in, in a minimap or shadow mesh draw; with every
        // loop cut at 64 it ran 90 frames. Raise them again once shaders
        // stop reading data that is not there yet.)
        let limit = match super::super::loop_limit() {
            LOOP_LIMIT if self.s.pixel => 1 << 7,
            LOOP_LIMIT if self.s.mesh.is_some() || self.s.threads.is_none() => 1 << 8,
            LOOP_LIMIT => 1 << 12,
            named => named,
        };
        let limit = self.s.m.i32(limit);
        self.counters
            .get_mut(&to)
            .expect("header")
            .1
            .push((next, c));
        let over = self.s.m.cmp(c, p, next, limit);
        self.s.m.tag(over, Tag::Counter);
        // Nested loops can run for much longer than either loop limit.
        let budget = if self.s.pixel {
            1 << 10
        } else if self.s.mesh.is_some() || self.s.threads.is_none() {
            1 << 11
        } else {
            1 << 14
        };
        let total = self.diet_budget_alloca(to);
        let spent = self.s.m.load(c, total);
        let step = match cond {
            Some(cond) => {
                let zero = self.s.m.i32(0);
                let (yes, no) = if p == pred::IULT { (one, zero) } else { (zero, one) };
                self.s.m.select(c, cond, yes, no)
            }
            None => one,
        };
        let spent = self.s.m.bin(c, Bin::Add, spent, step);
        self.s.m.store(c, total, spent);
        let budget = self.s.m.i32(budget);
        let exhausted = self.s.m.cmp(c, p, spent, budget);
        let combine = if p == pred::IULT { Bin::And } else { Bin::Or };
        self.s.m.bin(c, combine, over, exhausted)
    }

    /// The block a lane stopped by [`LOOP_LIMIT`] leaves through.
    fn abort_block(&mut self) -> usize {
        if let Some(a) = self.abort {
            return a;
        }
        let a = self.s.m.new_block();
        if self.s.pixel {
            let t = self.s.m.bool(true);
            self.s
                .op(a, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
        }
        self.s.m.terminate(a, Term::Ret);
        self.abort = Some(a);
        a
    }

    /// The DXIL block a branch from IR block `from` to `to` goes to.
    fn edge(&mut self, from: usize, to: usize) -> usize {
        let target = self.block[to].expect("reachable");
        let preds = self.x.p.blocks[to]
            .preds
            .iter()
            .filter(|&&q| self.block[q].is_some())
            .count();
        // Back edges stay as they are: the exiting block is the latch.
        if preds < 2 || self.rpo[to] <= self.rpo[from] {
            return target;
        }
        let e = self.s.m.new_block();
        self.s.m.terminate(e, Term::Br(target));
        self.edges.insert((from, to), e);
        e
    }

    /// Whether no lane entering IR block `b` from its `n`th predecessor
    /// reads what `reg` holds there before something overwrites it. The
    /// lane is followed along its per-lane branches, with the phis it
    /// passes taking that path's values; a branch whose compares have
    /// constant operands on the path is followed one way. Scalar arithmetic
    /// on the value passes it on; any other read of it, or a branch or guard
    /// that depends on it, makes it live. Paths meeting at a block with the
    /// same registers holding it go on with what they agree on. This is the
    /// console compiler's flag after a join (`if (c) { x = load; f = .. }
    /// if (f) use(x)`, with `f` 0 on the other path), where the register
    /// that holds `x` holds a stale value, often a lane mask, on that path.
    pub(super) fn dead_on_edge(&self, b: usize, n: usize, reg: Reg) -> bool {
        let p = self.x.p;
        let st = self.x.st;
        // Values computed from the stale one on some path followed.
        let mut tainted = FxHashSet::default();
        let lane_branch = |b| matches!(st.exits[b], LaneExit::Branch { when, .. }
            if !st.is_wave_branch(b)
                && st.bools.support(when).iter().any(|atom| !matches!(atom, Atom::Uniform(_))));
        let pred = p.blocks[b].preds[n];
        let whole_wave = (!st.wide.is_empty() || !st.wave_scc.is_empty())
            && !lane_branch(pred)
            && self.lanes.all_lane_blocks().is_some_and(|all| all[pred]);
        let mut env = FxHashMap::default();
        // The taken edge of a whole-wave EXECZ skip carries zero in the exact EXEC
        // values it tested. The path's phi bindings pass that fact through a jump.
        let insts = &p.blocks[pred].insts;
        if st.is_wave_branch(pred)
            && matches!(p.blocks[pred].exit, Exit::Branch { taken, .. } if taken == b)
        {
            let tested = match insts.as_slice() {
                [.., branch] if branch.name() == "s_cbranch_execz" => Some(branch),
                [.., cmp, branch]
                    if branch.name() == "s_cbranch_scc1"
                        && matches!((cmp.name(), p.wave64), ("s_cmp_eq_u64", _) | ("s_cmp_eq_u32", false))
                        && cmp.write(Reg::Scc).is_some_and(|v| branch.read(Reg::Scc) == Some(v))
                        && matches!(&cmp.fields, Fields::Sop { src, .. } if matches!(src.as_slice(),
                            [Operand::Scalar { code: EXEC, .. }, Operand::Const(128) | Operand::Literal(0)])) =>
                {
                    Some(cmp)
                }
                _ => None,
            };
            if let Some(tested) = tested {
                env.extend((EXEC..=EXEC + 1).filter_map(|r| tested.read(Reg::S(r)).map(|v| (v, 0))));
            }
        }
        let mut work = vec![(b, n, env, BTreeSet::from([reg]), whole_wave)];
        // Per block reached and registers holding tainted values on entry:
        // the phi values known there, over the paths so far.
        let mut at: FxHashMap<_, FxHashMap<Value, u32>> = FxHashMap::default();
        let mut visits = 0;
        while let Some((b, n, mut env, mut regs, whole_wave)) = work.pop() {
            let block = &p.blocks[b];
            let known: Vec<_> = block
                .phis
                .iter()
                .map(|phi| (phi.value, self.konst(&env, phi.args[n], &mut 32)))
                .collect();
            for (v, k) in known {
                match k {
                    Some(k) => env.insert(v, k),
                    None => env.remove(&v),
                };
            }
            for phi in &block.phis {
                if regs.contains(&phi.reg) {
                    tainted.insert(phi.value);
                }
            }
            let key = (b, regs.clone(), whole_wave);
            if let Some(old) = at.get(&key) {
                let agreed: FxHashMap<Value, u32> = old
                    .iter()
                    .filter(|&(v, k)| env.get(v) == Some(k))
                    .map(|(&v, &k)| (v, k))
                    .collect();
                if agreed.len() == old.len() {
                    continue;
                }
                env = agreed;
            }
            at.insert(key, env.clone());
            visits += 1;
            if visits > 4 * p.blocks.len() + 64 {
                return false;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if regs.is_empty() {
                    break;
                }
                let guard = st.guards[b][i];
                if guard.is_some_and(|g| self.touches(g, &env, &tainted)) {
                    return false;
                }
                // The closing branch is the lane's exit, tested below.
                if inst.reads.iter().any(|r| regs.contains(&r.0))
                    && !inst.name().starts_with("s_cbranch")
                {
                    // Scalar arithmetic and compares into SGPRs can pass it on.
                    let pure = (matches!(inst.fields, Fields::Sop { .. })
                        && !inst.name().starts_with("s_setreg")
                        || inst.name().starts_with("v_cmp_"))
                        && inst.write(Reg::S(EXEC)).is_none()
                        && inst.writes.iter().all(|&(r, _)| !matches!(r, Reg::V(_)));
                    if !pure {
                        return false;
                    }
                    for &(r, w) in &inst.writes {
                        if self.konst(&env, w, &mut 32).is_some() {
                            regs.remove(&r);
                        } else {
                            regs.insert(r);
                            tainted.insert(w);
                        }
                    }
                } else {
                    // Only VGPR writes keep their old value under a lane guard;
                    // SGPR and SCC writes (e.g. `v_readfirstlane_b32`, `v_cmp_*`)
                    // always overwrite the register unconditionally.
                    for &(r, _) in &inst.writes {
                        if guard.is_none() || !matches!(r, Reg::V(_)) {
                            regs.remove(&r);
                        }
                    }
                }
            }
            if regs.is_empty() {
                continue;
            }
            let into = |t: usize| p.blocks[t].preds.iter().position(|&q| q == b);
            let mut go = |t: usize, env, regs: BTreeSet<Reg>| match into(t) {
                Some(n) if self.rpo[t] > self.rpo[b] => {
                    work.push((t, n, env, regs, whole_wave && !lane_branch(b)));
                    true
                }
                // Back to a loop's head: scalar liveness can prove that
                // every path overwrites a register before reading it.
                // A guarded VGPR write may leave some lanes untouched.
                Some(_) => {
                    let live = self.live_in.get_or_init(|| crate::ir::LiveIn::of(&p.blocks));
                    regs.iter().all(|&r| !matches!(r, Reg::V(_)) && !live.contains(t, r))
                }
                None => false,
            };
            let ok = match st.exits[b] {
                LaneExit::End => true,
                LaneExit::Indirect => false,
                LaneExit::Jump(t) => go(t, env, regs),
                LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } => {
                    let (mut no, mut yes) = self.can_be(when, &env, &mut FxHashMap::default());
                    // On a wave-wide branch, other lanes can still take an
                    // edge even when this lane's own bit cannot take it.
                    if st.is_wave_branch(b) && !whole_wave {
                        let any = st.wave_any[b].expect("wave-wide mask branch");
                        if any {
                            yes = true;
                        } else {
                            no = true;
                        }
                    }
                    !(no && yes && self.touches(when, &env, &tainted))
                        && (!yes || go(taken, env.clone(), regs.clone()))
                        && (!no || go(not_taken, env, regs))
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// Whether deciding `b`, given the values in `env`, may test an atom
    /// of a `tainted` value.
    fn touches(&self, b: Bool, env: &FxHashMap<Value, u32>, tainted: &FxHashSet<Value>) -> bool {
        let mut stack = vec![b];
        let mut seen = FxHashSet::default();
        while let Some(b) = stack.pop() {
            let Some((atom, lo, hi)) = self.x.st.bools.node(b) else {
                continue;
            };
            if !seen.insert(b) {
                continue;
            }
            let v = match atom {
                Atom::Lane(v)
                | Atom::Uniform(v)
                | Atom::Phi(v)
                | Atom::Quad(v)
                | Atom::Opaque(v) => Some(v),
                Atom::Constant(_) | Atom::Dispatched => None,
            };
            if v.is_some_and(|v| tainted.contains(&v)) {
                return true;
            }
            match self.known_atom(env, atom) {
                Some(true) => stack.push(hi),
                Some(false) => stack.push(lo),
                None => stack.extend([lo, hi]),
            }
        }
        false
    }

    /// Whether `b` can be false, and true, given the values in `env`.
    fn can_be(
        &self,
        b: Bool,
        env: &FxHashMap<Value, u32>,
        memo: &mut FxHashMap<Bool, (bool, bool)>,
    ) -> (bool, bool) {
        if b == Bool::TRUE || b == Bool::FALSE {
            return (b == Bool::FALSE, b == Bool::TRUE);
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let r = match self.known_atom(env, atom) {
            Some(true) => self.can_be(hi, env, memo),
            Some(false) => self.can_be(lo, env, memo),
            None => {
                let (a, c) = self.can_be(lo, env, memo);
                let (d, e) = self.can_be(hi, env, memo);
                (a || d, c || e)
            }
        };
        memo.insert(b, r);
        r
    }

    fn known_atom(&self, env: &FxHashMap<Value, u32>, atom: Atom) -> Option<bool> {
        let v = match atom {
            Atom::Lane(v) | Atom::Uniform(v) => return self.compared(env, v),
            Atom::Phi(v) => v,
            _ => return None,
        };
        let &(block, index) = self.phi_at.get(&v)?;
        let phis = &self.x.p.blocks[block].phis;
        let Reg::S(reg) = phis[index].reg else { return None };
        let low = *env.get(&v)?;
        let high = if self.x.p.wave64 {
            if reg % 2 != 0 {
                return None;
            }
            let pair = phis.iter().find(|p| p.reg == Reg::S(reg + 1))?;
            *env.get(&pair.value)?
        } else {
            low
        };
        match (low, high) {
            (0, 0) => Some(false),
            (u32::MAX, u32::MAX) => Some(true),
            _ => None,
        }
    }

    /// The constant `v` holds on this path, within a fixed walk of its definitions.
    fn konst(&self, env: &FxHashMap<Value, u32>, v: Value, budget: &mut u8) -> Option<u32> {
        if let Some(&k) = env.get(&v) {
            return Some(k);
        }
        *budget = budget.checked_sub(1)?;
        let (b, i, inst) = self.def_site(v)?;
        if self.x.st.guards[b][i].is_some() {
            return None;
        }
        let op = match &inst.fields {
            Fields::Valu(w)
                if inst.name() == "v_mov_b32"
                    && w.sdwa.is_none()
                    && w.dpp.is_none()
                    && w.abs == 0
                    && w.neg == 0
                    && !w.clamp
                    && w.omod == 0 =>
            {
                w.src.first()?
            }
            Fields::Sop { src, .. } if inst.name() == "s_mov_b32" => src.first()?,
            Fields::Sop { src, .. } if inst.name() == "s_mov_b64" => {
                let Operand::Const(code @ 128..=208) = *src.first()? else { return None };
                let low = crate::resource::inline(code)?;
                let (_, first) = inst.writes.first()?;
                return Some(if *first == v { low } else { ((low as i32) >> 31) as u32 });
            }
            Fields::Sop { dst: Some(Operand::Scalar { code: dst, .. }), src, .. }
                if matches!(inst.name(), "s_and_b32" | "s_and_b64" | "s_nand_b32" | "s_nand_b64" | "s_orn2_b32" | "s_orn2_b64") =>
            {
                let name = inst.name();
                let wide = name.ends_with("64");
                let &(reg, _) = inst.writes.iter().find(|&&(_, w)| w == v)?;
                let words: &[u8] = match reg {
                    Reg::Scc if wide => &[0, 1],
                    Reg::Scc => &[0],
                    Reg::S(c) if c == *dst => &[0],
                    Reg::S(c) if wide && c == dst + 1 => &[1],
                    _ => return None,
                };
                let mut zero = |op: &Operand, k| match *op {
                    Operand::Const(code) => crate::resource::inline(code) == Some(0),
                    Operand::Scalar { code, .. } if code != NULL => inst
                        .read(Reg::S(code + k))
                        .is_some_and(|x| self.konst(env, x, budget) == Some(0)),
                    _ => false,
                };
                let orn = name.starts_with("s_orn2");
                let masked = words.iter().copied().all(|k| {
                    src.iter().skip(usize::from(orn)).any(|op| zero(op, k))
                });
                let all_ones = orn || name.starts_with("s_nand");
                return masked.then_some(match (all_ones, reg) {
                    (false, _) => 0,
                    (true, Reg::Scc) => 1,
                    (true, _) => u32::MAX,
                });
            }
            Fields::Sop { imm, .. } if inst.name() == "s_movk_i32" => {
                return Some(i32::from((*imm)? as i16) as u32);
            }
            _ => return None,
        };
        self.konst_operand(env, inst, op, budget)
    }

    pub(super) fn konst_operand(
        &self,
        env: &FxHashMap<Value, u32>,
        inst: &Inst,
        op: &Operand,
        budget: &mut u8,
    ) -> Option<u32> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            Operand::Scalar { code, .. } if code != NULL => {
                self.konst(env, inst.read(Reg::S(code))?, budget)
            }
            Operand::Vector { reg, .. } => self.konst(env, inst.read(Reg::V(reg))?, budget),
            _ => None,
        }
    }

    /// The lane's bit of the 32-bit integer compare writing `v` (a VALU
    /// result before EXEC masking, or SCC), when its operands are constants.
    fn compared(&self, env: &FxHashMap<Value, u32>, v: Value) -> Option<bool> {
        let (_, _, inst) = self.def_site(v)?;
        let name = inst.name();
        let rest = ["v_cmpx_", "v_cmp_", "s_cmp_"]
            .iter()
            .find_map(|p| name.strip_prefix(p))?;
        let (op, ty) = rest.rsplit_once('_')?;
        let (a, b) = match &inst.fields {
            Fields::Valu(w)
                if w.sdwa.is_none() && w.dpp.is_none() && w.neg == 0 && w.abs == 0 =>
            {
                (w.src.first()?, w.src.get(1)?)
            }
            Fields::Sop { src, .. } => (src.first()?, src.get(1)?),
            _ => return None,
        };
        let (a, b) = (
            self.konst_operand(env, inst, a, &mut 32)?,
            self.konst_operand(env, inst, b, &mut 32)?,
        );
        let (sa, sb) = (a as i32, b as i32);
        Some(match (op, ty) {
            ("f", _) => false,
            ("t", _) => true,
            ("eq", "u32" | "i32") => a == b,
            ("ne" | "lg", "u32" | "i32") => a != b,
            ("lt", "u32") => a < b,
            ("le", "u32") => a <= b,
            ("gt", "u32") => a > b,
            ("ge", "u32") => a >= b,
            ("lt", "i32") => sa < sb,
            ("le", "i32") => sa <= sb,
            ("gt", "i32") => sa > sb,
            ("ge", "i32") => sa >= sb,
            _ => return None,
        })
    }
}
