//! Run one piece of each console wave's control flow per round. A piece
//! ends at a console basic-block exit or a split-wave memory fence. The
//! two SIMD groups of a console wave share a PC, but other waves in the
//! threadgroup can be at different PCs. All threads meet outside the
//! dispatcher. A console s_barrier parks its wave there until all live
//! waves have arrived; a split-wave fence never parks a wave.

use std::collections::VecDeque;
use crate::fxhash::{FxHashMap, FxHashSet};

use super::{Attr, Bin, Const, Module, Op, Term, TypeDef, V, opt, pred, successors};
use crate::emit::SlotDiet;

const WAIT: u32 = 1 << 31;
const WROTE: u32 = 1 << 30;
const END: u32 = 0;
/// Large schedules can promote thousands of spill slots into phis with
/// thousands of inputs at a common join. Keep those spills in memory.
const LARGE_SPILL_COUNT: usize = 256;
/// Slot diet part `colour`: at most this many coloured slots are left to the driver's
/// promotion to SSA (a few join values around the dispatcher); more stay in private memory.
pub(crate) const PROMOTE_MAX: usize = 32;
/// Slot diet part `remat`: a value made again at its use has at most this many instructions
/// of at most [`REMAT_DEPTH`] levels.
const REMAT_SIZE: u32 = 8;
const REMAT_DEPTH: u32 = 4;

pub(crate) struct WaveSchedule<'a> {
    pub body: usize,
    pub entries: &'a [usize],
    pub console_barriers: &'a FxHashSet<V>,
    pub status_index: V,
    pub leader: V,
    pub waves: u32,
    pub device_fence: bool,
}

#[derive(Clone, Copy)]
struct Piece {
    entry: usize,
    exit: usize,
    waits: bool,
}

/// Private spill slots for SSA values that survive a trip around the
/// dispatcher. Resource handles and LDS pointers are recreated at the
/// use from their saved inputs.
struct State {
    piece: Vec<usize>,
    defs: Vec<usize>,
    slots: FxHashMap<u32, V>,
    diet: SlotDiet,
    /// The program writes memory a buffer read could see (slot diet part `remat`).
    writes: bool,
    /// What a block already has of a value of another piece (a slot read or a value made
    /// again), by (block, value). `body`: made for one of the block's instructions, before
    /// it, so before every later instruction and the block's end. `tail`: made at the
    /// block's end (for a successor's phi, an edge copy or the branch), which only the
    /// block's other end-of-block uses may share: a successor's phi can be rewritten before
    /// the block's own instructions are.
    body: FxHashMap<(usize, u32), V>,
    tail: FxHashMap<(usize, u32), V>,
    /// Whether the operands being rewritten are read at the block's end.
    at_tail: bool,
}

impl State {
    fn slot(&mut self, m: &mut Module, id: u32) -> Result<V, &'static str> {
        if let Some(&ptr) = self.slots.get(&id) {
            return Ok(ptr);
        }
        let ty = m.insts[id as usize].ty;
        if !matches!(
            m.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Double
        ) {
            return Err("a non-scalar value carried by split-wave control flow");
        }
        let ptr = m.alloca(0, ty);
        self.slots.insert(id, ptr);
        Ok(ptr)
    }

    fn operand(&mut self, m: &mut Module, b: usize, v: V) -> Result<V, &'static str> {
        let V::Inst(id) = v else { return Ok(v) };
        let Some(&def) = self.defs.get(id as usize) else {
            return Ok(v);
        };
        if def == 0 || self.piece[def] == self.piece[b] {
            return Ok(v);
        }
        if let Some(v) = self.made(b, id) {
            return Ok(v);
        }
        if self.diet.remat && self.rematerializable(m, id) {
            return Ok(self.make_again(m, b, id));
        }
        let mut op = m.insts[id as usize].op.clone();
        let rematerialize = match &op {
            Op::Gep(..) => true,
            Op::Call(f, _) => matches!(
                m.funcs[*f as usize].name.as_str(),
                "dx.op.createHandleFromHeap"
                    | "dx.op.createHandleFromBinding"
                    | "dx.op.annotateHandle"
            ),
            _ => false,
        };
        let v = if rematerialize {
            self.operands(m, b, &mut op)?;
            m.push(b, m.insts[id as usize].ty, op)
        } else {
            let ptr = self.slot(m, id)?;
            m.load(b, ptr)
        };
        if self.diet.load {
            self.remember(b, id, v);
        }
        Ok(v)
    }

    /// What `b` already has of `id` where the operand being rewritten is read.
    fn made(&self, b: usize, id: u32) -> Option<V> {
        self.body
            .get(&(b, id))
            .or_else(|| if self.at_tail { self.tail.get(&(b, id)) } else { None })
            .copied()
    }

    fn remember(&mut self, b: usize, id: u32, v: V) {
        if self.at_tail {
            self.tail.insert((b, id), v);
        } else {
            self.body.insert((b, id), v);
        }
    }

    fn rematerializable(&self, m: &Module, id: u32) -> bool {
        let mut budget = REMAT_SIZE;
        self.stable(m, id, REMAT_DEPTH, &mut budget)
    }

    /// Slot diet part `remat`: whether `id` can be made again anywhere from values every
    /// block has (constants, values of the entry block, which runs before the dispatcher)
    /// with at most `depth` levels and `budget` instructions: pure operations, and reads of
    /// memory that cannot change while the dispatch runs (`lower::sched_lean`'s rule: a
    /// constant buffer, a read-only view, or any memory when the program writes none). The
    /// value made again is the value the slot would hold: the same operation of the same
    /// inputs.
    fn stable(&self, m: &Module, id: u32, depth: u32, budget: &mut u32) -> bool {
        let Some(&def) = self.defs.get(id as usize) else {
            return false;
        };
        if def == 0 {
            return true;
        }
        if depth == 0 || *budget == 0 {
            return false;
        }
        *budget -= 1;
        let op = &m.insts[id as usize].op;
        let pure = match op {
            Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => {
                true
            }
            Op::Call(f, args) => match opt::effect(&m.funcs[*f as usize]) {
                // (a derivative reads its quad's other lanes: made again under divergence it
                // reads lanes that no longer hold the value)
                opt::Effect::Pure => !m.reads_quad(*f, args),
                opt::Effect::Reads => unchanging_read(m, &m.funcs[*f as usize].name, args, self.writes),
                _ => false,
            },
            _ => false,
        };
        let mut all = pure;
        if pure {
            super::for_each_operand(op, |v| {
                if all && let V::Inst(i) = v {
                    all = self.stable(m, i, depth - 1, &mut *budget);
                }
            });
        }
        all
    }

    /// `id` (see [`State::stable`]) made again in `b`, once per block.
    fn make_again(&mut self, m: &mut Module, b: usize, id: u32) -> V {
        if self.defs.get(id as usize) == Some(&0) {
            return V::Inst(id);
        }
        if let Some(v) = self.made(b, id) {
            return v;
        }
        let mut op = m.insts[id as usize].op.clone();
        opt::map_operands(&mut op, |v| match v {
            V::Inst(i) => self.make_again(m, b, i),
            v => v,
        });
        let v = m.push(b, m.insts[id as usize].ty, op);
        self.remember(b, id, v);
        v
    }

    fn operands(&mut self, m: &mut Module, b: usize, op: &mut Op) -> Result<(), &'static str> {
        let mut result = Ok(());
        opt::map_operands(op, |v| match self.operand(m, b, v) {
            Ok(v) => v,
            Err(e) => {
                result = Err(e);
                v
            }
        });
        result
    }
}

/// Whether the read call `name` with `args` reads memory no store of the dispatch changes:
/// a buffer or texture load through a view that is not a UAV, or any when the program
/// `writes` no memory.
pub(super) fn unchanging_read(m: &Module, name: &str, args: &[V], writes: bool) -> bool {
    let load = ["dx.op.rawBufferLoad.", "dx.op.bufferLoad.", "dx.op.textureLoad."]
        .iter()
        .any(|p| name.starts_with(p));
    load && (!writes || args.get(1).is_some_and(|&h| read_only_view(m, h)))
}

/// Whether the handle `h` is a bound view (`createHandleFromBinding`: a root SRV) annotated
/// as not a UAV (resource properties word 0, bit 12: `IsUAV`; `ShaderState::annotate`).
/// A descriptor heap handle is never one: the lowering annotates a load from a heap
/// descriptor it does not know with `IsUAV` clear and a store to the same descriptor with it
/// set, so the bit proves nothing about what the heap slot holds.
pub(super) fn read_only_view(m: &Module, h: V) -> bool {
    let V::Inst(i) = h else { return false };
    let Op::Call(f, args) = &m.insts[i as usize].op else { return false };
    if m.funcs[*f as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let bound = match args.get(1) {
        Some(&V::Inst(s)) => matches!(&m.insts[s as usize].op,
            Op::Call(g, _) if m.funcs[*g as usize].name == "dx.op.createHandleFromBinding"),
        _ => false,
    };
    if !bound {
        return false;
    }
    let Some(&V::Const(props)) = args.get(2) else { return false };
    let Const::Aggregate(fields) = &m.consts[props as usize].1 else { return false };
    fields
        .first()
        .and_then(|&w| m.int_value(V::Const(w)))
        .is_some_and(|w| w & 0x1000 == 0)
}

impl Module {
    /// Whether the program writes memory a buffer read could see: a store or atomic call,
    /// or an atomic or store through a pointer that is not private or groupshared.
    pub(super) fn writes_memory(&self) -> bool {
        self.blocks.iter().flat_map(|b| &b.body).any(|&id| match &self.insts[id as usize].op {
            Op::Call(f, _) => {
                let name = &self.funcs[*f as usize].name;
                name.contains("Store") || name.starts_with("dx.op.atomic")
            }
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                !matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 0 | 3))
            }
            _ => false,
        })
    }

    pub(crate) fn schedule_wave64(&mut self, s: WaveSchedule<'_>) -> Result<(), &'static str> {
        // Avoid carrying dead register writes across pieces.
        self.drop_dead(&[s.status_index, s.leader]);
        let i32t = self.int(32);
        let status_ty = self.array(s.waves, i32t);
        let status = self.global("wave_status", status_ty, 3);
        let (pieces, mut state) = self.wave_pieces(&s)?;
        let diet = state.diet;
        state.writes = diet.remat && self.writes_memory();
        let write_fence = s.device_fence
            && crate::emit::xcl_wave_opt().fence
            && pieces.len() < WROTE as usize;
        let mut wrote = vec![false; pieces.len()];
        if write_fence {
            for (b, block) in self.blocks.iter().enumerate() {
                let p = state.piece[b];
                if p != usize::MAX && block.body.iter().any(|&id| {
                    matches!(&self.insts[id as usize].op, Op::Call(f, _)
                        if self.funcs[*f as usize].name.contains("Store")
                            || self.funcs[*f as usize].name.starts_with("dx.op.atomic"))
                }) {
                    wrote[p] = true;
                }
            }
        }
        let header = self.new_block();
        let idle = self.new_block();
        let meet = self.new_block();
        let launch = self.i32(state.piece[s.body] as u32 + 1);
        let pc = self.phi(header, i32t);
        self.terminate(0, Term::Br(header));
        let mut incoming = vec![(pc, idle)];

        let mut edge_phis = FxHashMap::<(usize, usize), Vec<(V, V)>>::default();
        let mut entry_phis = FxHashSet::default();
        for &Piece { entry, .. } in &pieces {
            let phis = std::mem::take(&mut self.blocks[entry].phis);
            let n = phis.len();
            for id in phis {
                let ptr = state.slot(self, id)?;
                let Op::Phi(args) =
                    std::mem::replace(&mut self.insts[id as usize].op, Op::Load(ptr))
                else {
                    unreachable!();
                };
                for (v, from) in args {
                    edge_phis.entry((from, entry)).or_default().push((ptr, v));
                }
                entry_phis.insert(id);
                self.blocks[entry].body.push(id);
            }
            self.blocks[entry].body.rotate_right(n);
        }

        for b in 1..state.piece.len() {
            if state.piece[b] == usize::MAX {
                continue;
            }
            // (a phi's inputs are read at the end of their blocks)
            state.at_tail = true;
            for id in self.blocks[b].phis.clone() {
                let Op::Phi(mut args) = self.insts[id as usize].op.clone() else {
                    unreachable!()
                };
                for (v, from) in &mut args {
                    *v = state.operand(self, *from, *v)?;
                }
                self.insts[id as usize].op = Op::Phi(args);
            }
            state.at_tail = false;
            for id in std::mem::take(&mut self.blocks[b].body) {
                let mut op = self.insts[id as usize].op.clone();
                state.operands(self, b, &mut op)?;
                self.insts[id as usize].op = op;
                self.blocks[b].body.push(id);
            }
            state.at_tail = true;
            if let Some(Term::CondBr(v, t, f)) = self.blocks[b].term {
                let v = state.operand(self, b, v)?;
                self.terminate(b, Term::CondBr(v, t, f));
            }
        }
        state.at_tail = true;
        // (piece, edge block, the block it resumes at)
        let mut exits = Vec::new();
        let mut resume = FxHashMap::default();
        for (p, &Piece { exit, waits, .. }) in pieces.iter().enumerate() {
            let write = if wrote[p] { WROTE } else { 0 };
            let mut edge = |m: &mut Self, to: usize| -> Result<usize, &'static str> {
                // Read all sources before writing their destinations (parallel phi copies).
                let mut copies = edge_phis.remove(&(exit, to)).unwrap_or_default();
                let b = m.new_block();
                for (_, v) in &mut copies {
                    *v = state.operand(m, exit, *v)?;
                }
                for (ptr, v) in copies {
                    m.store(b, ptr, v);
                }
                let next = state.piece[to] as u32 + 1;
                let next = m.i32((if waits { WAIT | next } else { next }) | write);
                incoming.push((next, b));
                resume.insert(b, Some(to));
                exits.push((p, b, to));
                m.terminate(b, Term::Br(meet));
                Ok(b)
            };
            let term = match self.blocks[exit].term.unwrap() {
                Term::Br(to) => Term::Br(edge(self, to)?),
                Term::CondBr(_, t, f) if t == f => Term::Br(edge(self, t)?),
                Term::CondBr(v, t, f) => Term::CondBr(v, edge(self, t)?, edge(self, f)?),
                Term::Ret => {
                    incoming.push((self.i32(END | write), exit));
                    resume.insert(exit, None);
                    Term::Br(meet)
                }
            };
            self.terminate(exit, term);
        }
        if !edge_phis.is_empty() {
            return Err("a split-wave piece with an internal edge to its entry");
        }

        // Slot diet part `exit`: the values saved on their pieces' exit edges instead.
        let on_exits = if diet.exit {
            self.save_on_exits(&pieces, &state, &entry_phis, &exits)
        } else {
            FxHashSet::default()
        };

        // Save values after their definitions, including internal phis.
        for b in 1..state.piece.len() {
            if state.piece[b] == usize::MAX {
                continue;
            }
            let save = |m: &mut Self, id| {
                if let Some(&ptr) = state.slots.get(&id)
                    && !entry_phis.contains(&id)
                    && !on_exits.contains(&id)
                {
                    m.store(b, ptr, V::Inst(id));
                }
            };
            let body = std::mem::take(&mut self.blocks[b].body);
            for id in self.blocks[b].phis.clone() {
                save(self, id);
            }
            for id in body {
                self.blocks[b].body.push(id);
                save(self, id);
            }
        }

        if state.slots.len() >= LARGE_SPILL_COUNT || (diet.colour && !state.slots.is_empty()) {
            let agx_spill = crate::emit::agx_spill_uniform().spill();
            self.compact_wave_spills(
                s.body,
                &resume,
                &state.slots,
                diet.colour.then_some(PROMOTE_MAX),
                agx_spill,
            );
        }

        self.terminate(idle, Term::Br(meet));
        let next = self.phi(meet, i32t);
        self.set_phi(next, incoming);
        let publish = self.new_block();
        let sync = self.new_block();
        self.terminate(meet, Term::CondBr(s.leader, publish, sync));
        let ptr = self.element(publish, status, s.status_index);
        self.store(publish, ptr, next);
        self.terminate(publish, Term::Br(sync));

        self.wave_group_barrier(sync, 1 | 8);
        let zero = self.i32(END);
        let wait = self.i32(WAIT);
        let mut all_dead = self.bool(true);
        let mut all_waiting = self.bool(true);
        let mut any_wrote = write_fence.then(|| self.bool(false));
        for wave in 0..s.waves {
            let index = self.i32(wave);
            let ptr = self.element(sync, status, index);
            let other = self.load(sync, ptr);
            let other = if write_fence {
                let bit = self.i32(WROTE);
                let written = self.bin(sync, Bin::And, other, bit);
                let written = self.cmp(sync, pred::NE, written, zero);
                any_wrote = Some(self.bin(sync, Bin::Or, any_wrote.unwrap(), written));
                let clean = self.i32(!WROTE);
                self.bin(sync, Bin::And, other, clean)
            } else {
                other
            };
            let dead = self.cmp(sync, pred::EQ, other, zero);
            let waiting = self.cmp(sync, pred::IUGE, other, wait);
            let idle = self.bin(sync, Bin::Or, dead, waiting);
            all_dead = self.bin(sync, Bin::And, all_dead, dead);
            all_waiting = self.bin(sync, Bin::And, all_waiting, idle);
        }
        // Every thread reads the status before any wave can publish again.
        // On release this also orders the title's UAV accesses if needed.
        let (sync, next) = if write_fence {
            let device = self.new_block();
            let shared = self.new_block();
            let join = self.new_block();
            self.terminate(sync, Term::CondBr(any_wrote.unwrap(), device, shared));
            self.wave_group_barrier(device, 1 | 8 | 2);
            self.wave_group_barrier(shared, 1 | 8);
            self.terminate(device, Term::Br(join));
            self.terminate(shared, Term::Br(join));
            let mask = self.i32(!WROTE);
            (join, self.bin(join, Bin::And, next, mask))
        } else {
            self.wave_group_barrier(sync, 1 | 8 | if s.device_fence { 2 } else { 0 });
            (sync, next)
        };
        let mask = self.i32(!WAIT);
        let ready = self.bin(sync, Bin::And, next, mask);
        let next = self.select(sync, all_waiting, ready, next);
        let done = self.new_block();
        self.terminate(sync, Term::CondBr(all_dead, done, header));
        self.terminate(done, Term::Ret);
        self.set_phi(pc, vec![(launch, 0), (next, sync)]);

        let start = self.new_block();
        let valid = self.cmp(header, pred::NE, pc, zero);
        let runnable = self.cmp(header, pred::IULT, pc, wait);
        let runnable = self.bin(header, Bin::And, valid, runnable);
        self.terminate(header, Term::CondBr(runnable, start, idle));
        self.wave_dispatch(start, pc, 1, &pieces);
        Ok(())
    }

    /// Slot diet part `exit` (S1.3): each slotted value (not an entry phi) that its piece
    /// defines on every way from the piece's entry to its exit is stored once on each of the
    /// piece's exit edges (`exits`: piece, edge block, block resumed) into a piece that may
    /// read the slot before the value's next definition, and nowhere else. Gives those
    /// values, whose stores after their definitions are left out.
    ///
    /// Exact: a slot is read only in other pieces, and only after a resume edge. On every
    /// such path the last store before the read is now the exit-edge store of the round that
    /// defined the value last, which stores the value the definition made last in that round
    /// (it dominates the exit), as the store after the definition did. A piece that may run
    /// without defining the value does not end its liveness, so every edge before it still
    /// stores.
    fn save_on_exits(
        &mut self,
        pieces: &[Piece],
        state: &State,
        entry_phis: &FxHashSet<u32>,
        exits: &[(usize, usize, usize)],
    ) -> FxHashSet<u32> {
        let n = pieces.len();
        let value_of: FxHashMap<V, u32> = state.slots.iter().map(|(&id, &ptr)| (ptr, id)).collect();
        // The values whose slots each piece reads.
        let mut reads = vec![FxHashSet::default(); n];
        for (b, &p) in state.piece.iter().enumerate() {
            if p == usize::MAX {
                continue;
            }
            for &i in &self.blocks[b].body {
                if let Op::Load(ptr) = self.insts[i as usize].op
                    && let Some(&id) = value_of.get(&ptr)
                {
                    reads[p].insert(id);
                }
            }
        }
        // The values each piece defines on every way through it.
        let mut defines = vec![FxHashSet::default(); n];
        let mut every_way = FxHashMap::default();
        for &id in state.slots.keys() {
            if entry_phis.contains(&id) {
                continue;
            }
            let d = state.defs[id as usize];
            let p = state.piece[d];
            if p == usize::MAX {
                continue;
            }
            if *every_way.entry(d).or_insert_with(|| self.runs_every_way(&state.piece, pieces[p], d)) {
                defines[p].insert(id);
            }
        }
        let mut next = vec![Vec::new(); n];
        for &(p, _, to) in exits {
            next[p].push(state.piece[to]);
        }
        // Live at each piece's entry: read in it, or live after it and not defined on every
        // way through it (a piece reads only values of other pieces).
        let live = LiveAtEntries::new(state.slots.keys().copied(), &reads, &defines, &next);
        for &(p, edge, to) in exits {
            let mut saved: Vec<u32> =
                defines[p].iter().copied().filter(|&id| live.has(state.piece[to], id)).collect();
            // (in value order, so a translation does not depend on the hash tables' seeds)
            saved.sort_unstable();
            for id in saved {
                self.store(edge, state.slots[&id], V::Inst(id));
            }
        }
        defines.into_iter().flatten().collect()
    }

    /// Whether block `d` of `piece` runs on every way from the piece's entry to its exit
    /// (`piece_of`: each block's piece).
    fn runs_every_way(&self, piece_of: &[usize], piece: Piece, d: usize) -> bool {
        if d == piece.entry || d == piece.exit {
            return true;
        }
        let p = piece_of[piece.entry];
        let mut seen = FxHashSet::from_iter([piece.entry]);
        let mut stack = vec![piece.entry];
        while let Some(b) = stack.pop() {
            for &to in successors(self.blocks[b].term).iter() {
                if to != d && piece_of.get(to) == Some(&p) && seen.insert(to) {
                    stack.push(to);
                }
            }
        }
        !seen.contains(&piece.exit)
    }

    /// Keep generated lane-guarded branches and their join in the same
    /// piece. If a fence ever ends up inside such a guard, refuse it.
    fn wave_pieces(&mut self, s: &WaveSchedule<'_>) -> Result<(Vec<Piece>, State), &'static str> {
        let reached = self.reached();
        let mut entries: Vec<_> = s.entries.iter().copied().filter(|&b| reached[b]).collect();
        let mut waits = FxHashSet::default();
        let mut resumes = FxHashSet::default();
        let mut moved = vec![0; reached.len()];
        let barrier = self.func_ids.get("dx.op.barrier").copied();
        for (b, &reachable) in reached.iter().enumerate().skip(1) {
            if !reachable {
                continue;
            }
            let mut b_next = b;
            let term = self.blocks[b].term.take().unwrap();
            for id in std::mem::take(&mut self.blocks[b].body) {
                if matches!(self.insts[id as usize].op, Op::Call(f, _) if Some(f) == barrier) {
                    let resume = self.new_block();
                    self.terminate(b_next, Term::Br(resume));
                    if s.console_barriers.contains(&V::Inst(id)) {
                        waits.insert(b_next);
                    }
                    entries.push(resume);
                    resumes.insert(resume);
                    b_next = resume;
                } else {
                    self.blocks[b_next].body.push(id);
                }
            }
            moved[b] = b_next;
            self.terminate(b_next, term);
        }
        let (mut pieces, mut piece) = self.build_pieces(&entries, &waits).map_err(|(why, _)| why)?;
        if crate::emit::scheduled_lean().pieces {
            let mut starts = resumes;
            starts.insert(s.body);
            (pieces, piece) = self.merged_pieces(&starts, &entries, &pieces, &piece, &waits);
        }
        let mut defs = vec![0; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                defs[id as usize] = b;
            }
            for &id in &blk.phis {
                let Op::Phi(args) = &mut self.insts[id as usize].op else {
                    unreachable!()
                };
                for (_, from) in args {
                    if *from != 0 {
                        *from = moved[*from];
                    }
                }
            }
        }
        Ok((
            pieces,
            State {
                piece,
                defs,
                slots: FxHashMap::default(),
                diet: crate::emit::slot_diet(),
                writes: false,
                body: FxHashMap::default(),
                tail: FxHashMap::default(),
                at_tail: false,
            },
        ))
    }

    /// The pieces that start at `entries`, and each block's piece. A conflict names the
    /// blocks whose pieces would have to start pieces of their own.
    fn build_pieces(
        &self,
        entries: &[usize],
        waits: &FxHashSet<usize>,
    ) -> Result<(Vec<Piece>, Vec<usize>), (&'static str, Vec<usize>)> {
        let mut piece = vec![usize::MAX; self.blocks.len()];
        for (n, &entry) in entries.iter().enumerate() {
            piece[entry] = n;
        }
        let entry_set: FxHashSet<_> = entries.iter().copied().collect();
        let mut pieces = Vec::with_capacity(entries.len());
        for (n, &entry) in entries.iter().enumerate() {
            let mut stack = vec![entry];
            let mut exit = None;
            while let Some(b) = stack.pop() {
                let targets = successors(self.blocks[b].term);
                let leaves = targets.is_empty() || targets.iter().any(|t| entry_set.contains(t));
                if leaves {
                    let inside: Vec<usize> =
                        targets.iter().copied().filter(|t| !entry_set.contains(t)).collect();
                    if !inside.is_empty() {
                        return Err(("a split-wave fence inside lane-divergent host code", inside));
                    }
                    if let Some(other) = exit.replace(b) {
                        return Err(("a split-wave fence inside lane-divergent host code", vec![other, b]));
                    }
                    continue;
                }
                for &to in targets.iter() {
                    if piece[to] == usize::MAX {
                        piece[to] = n;
                        stack.push(to);
                    } else if piece[to] != n {
                        return Err(("overlapping split-wave control-flow pieces", vec![to]));
                    }
                }
            }
            let exit = exit.ok_or(("a split-wave control-flow piece without an exit", Vec::new()))?;
            pieces.push(Piece {
                entry,
                exit,
                waits: waits.contains(&exit),
            });
        }
        Ok((pieces, piece))
    }

    /// `VICTORY_WAVE64_SCHEDULED_LEAN` part `pieces`: fewer, larger pieces, so a console wave
    /// runs from one group meeting to the next in one round of the dispatcher instead of one
    /// round per console block. Pieces start at `starts` (the body and every block after a
    /// group barrier, where a wave must stop) and where control flow needs it: a block two
    /// pieces reach, a piece with two ways out. Every entry is one of `all` (the pieces one
    /// per console block), so each piece is a union of those and keeps a single exit. Falls
    /// back to `all` unchanged.
    fn merged_pieces(
        &self,
        starts: &FxHashSet<usize>,
        all: &[usize],
        all_pieces: &[Piece],
        all_piece: &[usize],
        waits: &FxHashSet<usize>,
    ) -> (Vec<Piece>, Vec<usize>) {
        let mut chosen = starts.clone();
        loop {
            let entries: Vec<usize> = all.iter().copied().filter(|b| chosen.contains(b)).collect();
            match self.build_pieces(&entries, waits) {
                Ok(built) => return built,
                Err((_, blocks)) => {
                    let before = chosen.len();
                    for b in blocks {
                        match all_piece.get(b).and_then(|&n| all_pieces.get(n)) {
                            Some(p) => chosen.insert(p.entry),
                            None => return (all_pieces.to_vec(), all_piece.to_vec()),
                        };
                    }
                    if chosen.len() == before {
                        return (all_pieces.to_vec(), all_piece.to_vec());
                    }
                }
            }
        }
    }

    fn wave_dispatch(&mut self, at: usize, pc: V, first: u32, pieces: &[Piece]) {
        if let [only] = pieces {
            self.terminate(at, Term::Br(only.entry));
            return;
        }
        let mid = pieces.len() / 2;
        let (left, right) = pieces.split_at(mid);
        let split = first + mid as u32;
        let key = self.i32(split);
        let before = self.cmp(at, pred::IULT, pc, key);
        let lo = self.new_block();
        let hi = self.new_block();
        self.terminate(at, Term::CondBr(before, lo, hi));
        self.wave_dispatch(lo, pc, first, left);
        self.wave_dispatch(hi, pc, split, right);
    }

    fn wave_group_barrier(&mut self, b: usize, mode: u32) {
        let int = self.int(32);
        let void = self.void();
        let ty = self.func_ty(void, vec![int, int]);
        self.ptr(ty);
        let f = self.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
        let opcode = self.i32(80);
        let mode = self.i32(mode);
        self.call(b, f, vec![opcode, mode]);
    }
}

/// The values live at each piece's entry ([`live_at_entries`]), one bit per value.
struct LiveAtEntries {
    /// The bit of each value.
    index: FxHashMap<u32, usize>,
    /// The words of one piece's row.
    words: usize,
    rows: Vec<u64>,
}

impl LiveAtEntries {
    /// `ids`: every value `reads` and `defines` hold, each once.
    fn new(
        ids: impl Iterator<Item = u32>,
        reads: &[FxHashSet<u32>],
        defines: &[FxHashSet<u32>],
        next: &[Vec<usize>],
    ) -> Self {
        let index: FxHashMap<u32, usize> = ids.enumerate().map(|(k, id)| (id, k)).collect();
        let words = index.len().div_ceil(64);
        let bits = |sets: &[FxHashSet<u32>]| {
            let mut m = vec![0u64; sets.len() * words];
            for (p, set) in sets.iter().enumerate() {
                for id in set {
                    let k = index[id];
                    m[p * words + k / 64] |= 1 << (k % 64);
                }
            }
            m
        };
        let rows = live_at_entries(words, bits(reads), &bits(defines), next);
        Self { index, words, rows }
    }

    /// Whether value `id` is live at the entry of piece `p`.
    fn has(&self, p: usize, id: u32) -> bool {
        let k = self.index[&id];
        self.rows[p * self.words + k / 64] >> (k % 64) & 1 != 0
    }
}

/// The least fixed point of `live[p] = reads[p] ∪ ⋃ (live[q] ∖ defines[p])` over the
/// successors `q` in `next[p]`: one row of `words` words per piece, `reads` the start. A
/// piece is visited again only after the row of one of its successors grew.
fn live_at_entries(
    words: usize,
    mut live: Vec<u64>,
    defines: &[u64],
    next: &[Vec<usize>],
) -> Vec<u64> {
    let n = next.len();
    let mut preds = vec![Vec::new(); n];
    for (p, qs) in next.iter().enumerate() {
        for &q in qs {
            preds[q].push(p);
        }
    }
    let mut queued = vec![true; n];
    let mut todo: VecDeque<usize> = (0..n).rev().collect();
    while let Some(p) = todo.pop_front() {
        queued[p] = false;
        let mut grew = false;
        for &q in &next[p] {
            for w in 0..words {
                let add = live[q * words + w] & !defines[p * words + w] & !live[p * words + w];
                live[p * words + w] |= add;
                grew |= add != 0;
            }
        }
        if grew {
            for &r in &preds[p] {
                if !queued[r] {
                    queued[r] = true;
                    todo.push_back(r);
                }
            }
        }
    }
    live
}

#[cfg(test)]
mod tests {
    use crate::fxhash::FxHashSet;

    /// The rounds over every piece until nothing changed that `save_on_exits` ran before
    /// [`super::live_at_entries`].
    fn live_by_rounds(
        reads: &[FxHashSet<u32>],
        defines: &[FxHashSet<u32>],
        next: &[Vec<usize>],
    ) -> Vec<FxHashSet<u32>> {
        let mut live = reads.to_vec();
        let mut changed = true;
        while changed {
            changed = false;
            for p in (0..reads.len()).rev() {
                let mut now = reads[p].clone();
                for &q in &next[p] {
                    now.extend(live[q].iter().filter(|id| !defines[p].contains(*id)));
                }
                if now != live[p] {
                    live[p] = now;
                    changed = true;
                }
            }
        }
        live
    }

    #[test]
    fn live_at_entries_is_the_fixed_point_of_the_rounds() {
        let mut rng = crate::ir::random::Rng::new(0x5a7e);
        let mut nonempty = 0;
        for _ in 0..3000 {
            let n = 1 + rng.below(12);
            let slots = 1 + rng.below(150);
            // (value ids that are not their bits, handed over in no order)
            let id = |k: usize| k as u32 * 7 + 3;
            let set = |rng: &mut crate::ir::random::Rng, dense: usize| -> FxHashSet<u32> {
                (0..slots).filter(|_| rng.below(dense) == 0).map(id).collect()
            };
            let reads: Vec<FxHashSet<u32>> = (0..n).map(|_| set(&mut rng, 12)).collect();
            let defines: Vec<FxHashSet<u32>> = (0..n).map(|_| set(&mut rng, 3)).collect();
            let next: Vec<Vec<usize>> =
                (0..n).map(|_| (0..rng.below(4)).map(|_| rng.below(n)).collect()).collect();
            let mut ids: Vec<u32> = (0..slots).map(id).collect();
            for k in (1..slots).rev() {
                ids.swap(k, rng.below(k + 1));
            }
            let want = live_by_rounds(&reads, &defines, &next);
            let live = super::LiveAtEntries::new(ids.iter().copied(), &reads, &defines, &next);
            for (p, want) in want.iter().enumerate() {
                for &v in &ids {
                    assert_eq!(live.has(p, v), want.contains(&v), "value {v} at piece {p}");
                }
            }
            nonempty += want.iter().zip(&reads).filter(|(l, r)| l.len() > r.len()).count();
        }
        // (liveness flows across pieces often enough to compare)
        assert!(nonempty > 3000, "{nonempty} pieces with more live than read");
    }

    #[test]
    fn a_long_schedule_keeps_one_slot_for_successive_values() {
        use super::*;

        let mut module = Module::default();
        let entry = module.new_block();
        let pieces: Vec<_> = (0..LARGE_SPILL_COUNT + 1).map(|_| module.new_block()).collect();
        let int = module.int(32);
        let output_ty = module.array(1, int);
        let output = module.global("output", output_ty, 3);
        let zero = module.i32(0);
        let one = module.i32(1);
        let mut value = zero;
        for pair in pieces.windows(2) {
            value = module.bin(pair[0], Bin::Add, value, one);
            module.terminate(pair[0], Term::Br(pair[1]));
        }
        let last = *pieces.last().unwrap();
        let dst = module.element(last, output, zero);
        module.store(last, dst, value);
        module.terminate(last, Term::Ret);
        module.terminate(entry, Term::Br(pieces[0]));
        let leader = module.bool(true);

        // (one piece per block, as by default: merged pieces would carry nothing; no slot
        // diet, whose `remat` part makes these constant sums again instead of keeping a slot)
        let lean = crate::emit::TEST_SCHEDULED_LEAN.replace(Some(Default::default()));
        let diet = crate::emit::TEST_SLOT_DIET.replace(Some(Default::default()));
        module.schedule_wave64(WaveSchedule {
            body: pieces[0],
            entries: &pieces,
            console_barriers: &FxHashSet::default(),
            leader,
            status_index: zero,
            waves: 2,
            device_fence: false,
        }).unwrap();
        crate::emit::TEST_SLOT_DIET.set(diet);
        crate::emit::TEST_SCHEDULED_LEAN.set(lean);

        assert_eq!(module.wave_spill_slots.len(), 1);
        let mut slots = module.blocks[entry].body.iter().filter_map(|&i| {
            matches!(module.insts[i as usize].op, Op::Alloca(..)).then_some(V::Inst(i))
        });
        assert_eq!(slots.next(), module.wave_spill_slots.iter().copied().next());
        assert_eq!(slots.next(), None);
    }

    /// The dispatcher's `@wave_status` (one dword per console wave) is a threadgroup global
    /// of its own beside `@lds`: beside a full 32 KiB array it gives the sizes AGX refused for
    /// the face programs (`LDS_PAST_HEADER`) in groups of 128, 256, 512 and 1024 threads.
    /// A constant table (address space 0) is not threadgroup memory.
    #[test]
    fn the_wave_status_is_threadgroup_memory_beside_the_lds_array() {
        use super::*;

        for (waves, bytes) in [(2, 32_776), (4, 32_784), (8, 32_800), (16, 32_832)] {
            let mut module = Module::default();
            let int = module.int(32);
            let full = module.array(8192, int);
            module.global("lds", full, 3);
            let seven = module.i32(7);
            module.constant_global("table", seven);
            assert_eq!(module.threadgroup_bytes(), 32_768);
            let entry = module.new_block();
            let pieces: Vec<_> = (0..2).map(|_| module.new_block()).collect();
            module.terminate(pieces[0], Term::Br(pieces[1]));
            module.terminate(pieces[1], Term::Ret);
            module.terminate(entry, Term::Br(pieces[0]));
            let zero = module.i32(0);
            let leader = module.bool(true);
            let lean = crate::emit::TEST_SCHEDULED_LEAN.replace(Some(Default::default()));
            let scheduled = module.schedule_wave64(WaveSchedule {
                body: pieces[0],
                entries: &pieces,
                console_barriers: &FxHashSet::default(),
                leader,
                status_index: zero,
                waves,
                device_fence: false,
            });
            crate::emit::TEST_SCHEDULED_LEAN.set(lean);
            scheduled.unwrap();
            assert_eq!(module.threadgroup_bytes(), bytes, "{waves} waves");
        }
    }

    /// Schedules `module` (each of `entries` its own piece) with the slot diet `diet`.
    fn schedule(module: &mut super::Module, entries: &[usize], diet: crate::emit::SlotDiet) {
        use super::*;
        let zero = module.i32(0);
        let leader = module.bool(true);
        let lean = crate::emit::TEST_SCHEDULED_LEAN.replace(Some(Default::default()));
        let before = crate::emit::TEST_SLOT_DIET.replace(Some(diet));
        let result = module.schedule_wave64(WaveSchedule {
            body: entries[0],
            entries,
            console_barriers: &FxHashSet::default(),
            leader,
            status_index: zero,
            waves: 2,
            device_fence: false,
        });
        crate::emit::TEST_SLOT_DIET.set(before);
        crate::emit::TEST_SCHEDULED_LEAN.set(lean);
        result.unwrap();
    }

    /// The private slots of `module` (in its entry block).
    fn slots(module: &super::Module) -> Vec<super::V> {
        use super::*;
        module.blocks[0]
            .body
            .iter()
            .filter(|&&i| matches!(module.insts[i as usize].op, Op::Alloca(..)))
            .map(|&i| V::Inst(i))
            .collect()
    }

    /// The loads and stores of `slot` in block `b`.
    fn accesses(module: &super::Module, b: usize, slot: super::V) -> (usize, usize) {
        use super::*;
        let mut counts = (0, 0);
        for &i in &module.blocks[b].body {
            match module.insts[i as usize].op {
                Op::Load(p) if p == slot => counts.0 += 1,
                Op::Store(p, _) if p == slot => counts.1 += 1,
                _ => {}
            }
        }
        counts
    }

    /// Slot diet part `load` (S1.1).
    #[test]
    fn a_value_read_three_times_in_a_block_loads_its_slot_once() {
        use super::*;
        for (diet, loads) in [
            (SlotDiet::default(), 3),
            (SlotDiet { load: true, ..Default::default() }, 1),
        ] {
            let mut m = Module::default();
            let entry = m.new_block();
            let (a, b) = (m.new_block(), m.new_block());
            let int = m.int(32);
            let ty = m.array(1, int);
            let lds = m.global("lds", ty, 3);
            let zero = m.i32(0);
            // (a load of groupshared memory: never made again)
            let at = m.element(a, lds, zero);
            let v = m.load(a, at);
            m.terminate(a, Term::Br(b));
            let sum = m.bin(b, Bin::Add, v, v);
            let sum = m.bin(b, Bin::Add, sum, v);
            let at = m.element(b, lds, zero);
            m.store(b, at, sum);
            m.terminate(b, Term::Ret);
            m.terminate(entry, Term::Br(a));
            schedule(&mut m, &[a, b], diet);
            let slots = slots(&m);
            assert_eq!(slots.len(), 1);
            assert_eq!(accesses(&m, b, slots[0]).0, loads, "{diet:?}");
        }
    }

    /// Slot diet part `exit` (S1.3): a value defined in a loop inside its piece is stored
    /// once, on the exit edge into the piece that reads it, and not on the exit edge into
    /// the piece that does not.
    #[test]
    fn a_value_defined_in_a_loop_of_its_piece_is_saved_on_the_edge_that_needs_it() {
        use super::*;
        for exit in [false, true] {
            let mut m = Module::default();
            let entry = m.new_block();
            let (a, lp, out, reads, skips) =
                (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
            let int = m.int(32);
            let ty = m.array(1, int);
            let lds = m.global("lds", ty, 3);
            let zero = m.i32(0);
            let go = m.bool(true);
            m.terminate(a, Term::Br(lp));
            let at = m.element(lp, lds, zero);
            let v = m.load(lp, at);
            m.terminate(lp, Term::CondBr(go, lp, out));
            m.terminate(out, Term::CondBr(go, reads, skips));
            let one = m.i32(1);
            let sum = m.bin(reads, Bin::Add, v, one);
            let at = m.element(reads, lds, zero);
            m.store(reads, at, sum);
            m.terminate(reads, Term::Ret);
            m.terminate(skips, Term::Ret);
            m.terminate(entry, Term::Br(a));
            schedule(&mut m, &[a, reads, skips], SlotDiet { exit, ..Default::default() });
            let slots = slots(&m);
            assert_eq!(slots.len(), 1);
            let stores: Vec<usize> =
                (0..m.blocks.len()).filter(|&b| accesses(&m, b, slots[0]).1 > 0).collect();
            assert_eq!(stores.len(), 1);
            assert_eq!(accesses(&m, stores[0], slots[0]).1, 1);
            if exit {
                // in the edge block made for `out -> reads`, which the scheduler added
                assert!(stores[0] > skips);
                assert!(matches!(m.blocks[stores[0]].term, Some(Term::Br(_))));
            } else {
                assert_eq!(stores, [lp]);
            }
        }
    }

    /// Slot diet part `colour` (S1.2): a schedule of fewer than `LARGE_SPILL_COUNT` slots is
    /// coloured too, and a few colours are left to the driver's promotion.
    #[test]
    fn a_short_schedule_colours_its_slots_and_leaves_few_colours_to_promotion() {
        use super::*;
        const PIECES: usize = 40;
        for colour in [false, true] {
            let mut module = Module::default();
            let entry = module.new_block();
            let pieces: Vec<_> = (0..PIECES).map(|_| module.new_block()).collect();
            let int = module.int(32);
            let output_ty = module.array(1, int);
            let output = module.global("output", output_ty, 3);
            let zero = module.i32(0);
            let one = module.i32(1);
            let mut value = zero;
            for pair in pieces.windows(2) {
                value = module.bin(pair[0], Bin::Add, value, one);
                module.terminate(pair[0], Term::Br(pair[1]));
            }
            let last = *pieces.last().unwrap();
            let dst = module.element(last, output, zero);
            module.store(last, dst, value);
            module.terminate(last, Term::Ret);
            module.terminate(entry, Term::Br(pieces[0]));
            schedule(&mut module, &pieces, SlotDiet { colour, ..Default::default() });
            // one value crosses each edge between pieces
            assert_eq!(slots(&module).len(), if colour { 1 } else { PIECES - 1 });
            // (one colour is below PROMOTE_MAX; uncoloured slots were never kept private)
            assert!(module.wave_spill_slots.is_empty());
        }
    }

    /// W12-284: `schedule_wave64` passes `agx_spill_uniform().spill()` into `compact_wave_spills`,
    /// unifying non-interfering `i32` and `f32` spill slots into one 32-bit slot with bitcast.
    #[test]
    fn wave_schedule_forwards_agx_spill_to_compaction() {
        use super::*;
        use crate::emit::bitcode::Cast;
        use crate::emit::{AgxSpillUniform, with_agx_spill_uniform};

        let run = |mode: AgxSpillUniform| {
            with_agx_spill_uniform(mode, || {
                let mut module = Module::default();
                let entry = module.new_block();
                let p0 = module.new_block();
                let p1 = module.new_block();
                let p2 = module.new_block();
                let int = module.int(32);
                let flt = module.float();
                let output_ty = module.array(1, int);
                let output = module.global("output", output_ty, 3);
                let zero = module.i32(0);
                let one = module.i32(1);
                let flt_one = module.f32(1.0f32.to_bits());

                // p0 -> p1 carries an i32; p1 consumes it and produces an f32 for p2.
                let iv = module.bin(p0, Bin::Add, zero, one);
                module.terminate(p0, Term::Br(p1));
                let iv_f = module.cast(p1, Cast::Bitcast, iv, flt);
                let fv = module.bin(p1, Bin::Add, iv_f, flt_one);
                module.terminate(p1, Term::Br(p2));
                let out_i = module.cast(p2, Cast::Bitcast, fv, int);
                let dst = module.element(p2, output, zero);
                module.store(p2, dst, out_i);
                module.terminate(p2, Term::Ret);
                module.terminate(entry, Term::Br(p0));

                schedule(&mut module, &[p0, p1, p2], SlotDiet { colour: true, ..Default::default() });
                slots(&module).len()
            })
        };

        assert_eq!(run(AgxSpillUniform::Off), 2, "off keeps separate i32 and f32 spill slots");
        assert_eq!(run(AgxSpillUniform::Spill), 1, "spill unifies non-interfering i32/f32 slots");
    }

    /// Slot diet part `remat` (S1.4): a value read through a read-only view is read again
    /// where it is used; a value read through a UAV the program writes keeps its slot.
    #[test]
    fn values_of_read_only_views_are_read_again_but_uav_reads_keep_their_slots() {
        use super::*;
        use super::super::Ty;
        for remat in [false, true] {
            let mut m = Module::default();
            let entry = m.new_block();
            let (a, b) = (m.new_block(), m.new_block());
            let int = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![int, int]);
            let ret = m.named_struct("dx.types.ResRet.i32", vec![int, int, int, int, int]);
            let declare = |m: &mut Module, name: &str, ret: Ty, params: Vec<Ty>, attr| {
                let ty = m.func_ty(ret, params);
                m.ptr(ty);
                m.function(name, ty, Some(attr), false)
            };
            let bind = declare(&mut m, "dx.op.createHandleFromBinding", handle, vec![int, int], Attr::ReadNone);
            let annotate =
                declare(&mut m, "dx.op.annotateHandle", handle, vec![int, handle, props], Attr::ReadNone);
            let load = declare(&mut m, "dx.op.rawBufferLoad.i32", ret, vec![int, handle, int], Attr::ReadOnly);
            let store =
                declare(&mut m, "dx.op.rawBufferStore.i32", void, vec![int, handle, int, int], Attr::NoUnwind);
            let zero = m.i32(0);
            let view = |m: &mut Module, n: u32, kind: u32| {
                let (opcode, index) = (m.i32(217), m.i32(n));
                let h = m.call(a, bind, vec![opcode, index]);
                let fields = [m.i32(kind), m.i32(0)];
                let p = m.aggregate(props, &fields);
                let opcode = m.i32(216);
                m.call(a, annotate, vec![opcode, h, p])
            };
            let srv = view(&mut m, 0, 11);
            let uav = view(&mut m, 1, 11 | 0x1000);
            let opcode = m.i32(139);
            let r = m.call(a, load, vec![opcode, srv, zero]);
            let srv_value = m.extract(a, r, 0);
            let r = m.call(a, load, vec![opcode, uav, zero]);
            let uav_value = m.extract(a, r, 0);
            m.terminate(a, Term::Br(b));
            let sum = m.bin(b, Bin::Add, srv_value, uav_value);
            let opcode = m.i32(140);
            m.call(b, store, vec![opcode, uav, zero, sum]);
            m.terminate(b, Term::Ret);
            m.terminate(entry, Term::Br(a));
            schedule(&mut m, &[a, b], SlotDiet { remat, ..Default::default() });
            // (handles are made again in either case)
            assert_eq!(slots(&m).len(), if remat { 1 } else { 2 });
            let V::Func(load) = load else { unreachable!() };
            let reads_in_b = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if f == load))
                .count();
            assert_eq!(reads_in_b, usize::from(remat));
        }
    }

    /// `blocks` chained, one block per console block, with a group barrier in `fence`.
    fn chain(module: &mut super::Module, blocks: usize, fence: usize) -> (usize, Vec<usize>) {
        use super::*;
        let entry = module.new_block();
        let chain: Vec<_> = (0..blocks).map(|_| module.new_block()).collect();
        for pair in chain.windows(2) {
            module.terminate(pair[0], Term::Br(pair[1]));
        }
        module.wave_group_barrier(chain[fence], 9);
        module.terminate(*chain.last().unwrap(), Term::Ret);
        module.terminate(entry, Term::Br(chain[0]));
        (entry, chain)
    }

    fn pieces_with(lean: crate::emit::ScheduledLean, blocks: usize, fence: usize) -> Vec<super::Piece> {
        use super::*;
        let mut module = Module::default();
        let (_, chain) = chain(&mut module, blocks, fence);
        let zero = module.i32(0);
        let leader = module.bool(true);
        let previous = crate::emit::TEST_SCHEDULED_LEAN.replace(Some(lean));
        let pieces = module.wave_pieces(&WaveSchedule {
            body: chain[0],
            entries: &chain,
            console_barriers: &FxHashSet::default(),
            leader,
            status_index: zero,
            waves: 2,
            device_fence: false,
        }).map(|(pieces, _)| pieces);
        crate::emit::TEST_SCHEDULED_LEAN.set(previous);
        pieces.unwrap()
    }

    #[test]
    fn merged_pieces_run_from_one_group_meeting_to_the_next() {
        let off = pieces_with(Default::default(), 6, 2);
        // one piece per console block, and one more after the barrier
        assert_eq!(off.len(), 7);
        let lean = crate::emit::ScheduledLean { pieces: true, ..Default::default() };
        let merged = pieces_with(lean, 6, 2);
        assert_eq!(merged.len(), 2);
        // the first piece ends at the barrier, the second at the program's end
        assert_ne!(merged[0].exit, merged[1].exit);
    }

    #[test]
    fn merged_pieces_split_where_control_flow_needs_it() {
        use super::*;

        // body -> (fenced | plain) -> join -> end: the join is reached from the piece after
        // the barrier and from the body's, so it starts a piece of its own, and the body's
        // piece then has one way out.
        let mut module = Module::default();
        let entry = module.new_block();
        let body = module.new_block();
        let fenced = module.new_block();
        let plain = module.new_block();
        let join = module.new_block();
        let condition = module.bool(true);
        let zero = module.i32(0);
        module.terminate(entry, Term::Br(body));
        module.terminate(body, Term::CondBr(condition, fenced, plain));
        module.wave_group_barrier(fenced, 9);
        module.terminate(fenced, Term::Br(join));
        module.terminate(plain, Term::Br(join));
        module.terminate(join, Term::Ret);
        let previous = crate::emit::TEST_SCHEDULED_LEAN
            .replace(Some(crate::emit::ScheduledLean { pieces: true, ..Default::default() }));
        let built = module.wave_pieces(&WaveSchedule {
            body,
            entries: &[body, fenced, plain, join],
            console_barriers: &FxHashSet::default(),
            leader: condition,
            status_index: zero,
            waves: 2,
            device_fence: false,
        });
        crate::emit::TEST_SCHEDULED_LEAN.set(previous);
        let (pieces, state) = built.unwrap();
        let entries: FxHashSet<_> = pieces.iter().map(|p| p.entry).collect();
        assert!(entries.contains(&body) && entries.contains(&join));
        // every block of a piece reaches other pieces only through the piece's exit
        for (n, p) in pieces.iter().enumerate() {
            for (b, &k) in state.piece.iter().enumerate() {
                if k == n && b != p.exit {
                    assert!(successors(module.blocks[b].term).iter().all(|t| !entries.contains(t)));
                }
            }
        }
    }

    #[test]
    fn refuses_a_fence_inside_a_lane_guard() {
        use super::*;

        let mut module = Module::default();
        let entry = module.new_block();
        let body = module.new_block();
        let guarded = module.new_block();
        let join = module.new_block();
        let condition = module.bool(true);
        let zero = module.i32(0);
        module.terminate(entry, Term::Br(body));
        module.terminate(body, Term::CondBr(condition, guarded, join));
        module.wave_group_barrier(guarded, 9);
        module.terminate(guarded, Term::Br(join));
        module.terminate(join, Term::Ret);

        let result = module.schedule_wave64(WaveSchedule {
            body,
            entries: &[body],
            console_barriers: &FxHashSet::default(),
            leader: condition,
            status_index: zero,
            waves: 2,
            device_fence: false,
        });
        assert_eq!(
            result,
            Err("a split-wave fence inside lane-divergent host code")
        );
    }
}
