//! Optional optimisations of the scheduled split-wave64 form before dispatch.
use std::collections::VecDeque;
use crate::fxhash::{FxHashMap, FxHashSet};

use super::{Const, Module, Op, TypeDef, V, successors};

/// Parts of `VICTORY_SHADER_XCL_WAVE_OPT` (unset: all), individually selectable for A/B.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XclWaveOpt {
    pub lds: bool,
    pub batch: bool,
    pub fence: bool,
    pub dead: bool,
}

pub fn xcl_wave_opt() -> XclWaveOpt {
    #[cfg(test)]
    if let Some(parts) = TEST_XCL_WAVE_OPT.get() {
        return parts;
    }
    static OPT: std::sync::OnceLock<XclWaveOpt> = std::sync::OnceLock::new();
    *OPT.get_or_init(|| {
        // On by default (every part); `0` or empty turns it off, a list of parts picks them.
        let Ok(value) = std::env::var("VICTORY_SHADER_XCL_WAVE_OPT") else {
            return XclWaveOpt { lds: true, batch: true, fence: true, dead: true };
        };
        let mut parts = XclWaveOpt::default();
        for part in value.split(',').map(str::trim) {
            match part {
                "1" | "all" => parts = XclWaveOpt { lds: true, batch: true, fence: true, dead: true },
                "lds" => parts.lds = true,
                "batch" => parts.batch = true,
                "fence" => parts.fence = true,
                "dead" => parts.dead = true,
                _ => {}
            }
        }
        parts
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_XCL_WAVE_OPT: std::cell::Cell<Option<XclWaveOpt>> = const { std::cell::Cell::new(None) };
}

#[derive(Clone, Copy)]
pub(crate) struct LdsBarrier {
    pub id: V,
    pub read: bool,
}

/// The accesses since the last synchronising LDS barrier, joined by taking
/// the most restrictive state across all incoming paths.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Access {
    Clean,
    Read,
    Write,
}

/// What the dead and batch passes made of the recorded exchanges, by index: the exchanges
/// removed, and the batches formed (two or more, sharing the first's publication and the
/// last's completion).
#[derive(Clone, Debug, Default)]
pub(crate) struct XclOutcome {
    pub dead: FxHashSet<usize>,
    pub batches: Vec<Vec<usize>>,
}

impl Module {
    pub(crate) fn xcl_wave_opt(
        &mut self,
        exchanges: &[ExchangeSite],
        lds: &[LdsBarrier],
        group: u32,
        parts: XclWaveOpt,
    ) -> XclOutcome {
        let mut outcome = XclOutcome::default();
        if parts.dead {
            outcome.dead = self.elide_dead_exchanges(exchanges);
        }
        if parts.lds {
            self.elide_split_lds(lds);
        }
        if parts.batch {
            outcome.batches = self.batch_exchanges(exchanges, group);
        }
        outcome
    }

    pub(crate) fn elide_split_lds(&mut self, sites: &[LdsBarrier]) {
        if sites.is_empty() {
            return;
        }
        let sites: FxHashMap<_, _> = sites.iter().map(|s| (s.id, s.read)).collect();
        let reached = self.reached();
        let barrier = self.func_ids.get("dx.op.barrier").copied();
        let walk = |b: usize, mut state: Access, mut remove: Option<&mut Vec<u32>>| {
            for &id in &self.blocks[b].body {
                let op = &self.insts[id as usize].op;
                if let Op::Call(f, args) = op
                    && Some(*f) == barrier
                {
                    let sync = matches!(args.get(1), Some(V::Const(c))
                        if matches!(self.consts[*c as usize].1, Const::Int(mode) if mode & 9 == 9));
                    if let Some(&read) = sites.get(&V::Inst(id)) {
                        let access = if read { Access::Read } else { Access::Write };
                        if sync {
                            if (state == Access::Clean || state == Access::Read && read)
                                && let Some(ids) = remove.as_deref_mut()
                            {
                                ids.push(id);
                            }
                            state = access;
                        } else {
                            state = state.max(access);
                        }
                    } else if sync {
                        state = Access::Clean;
                    }
                } else {
                    // Include any LDS access that the lowering did not mark,
                    // including those in lane-guarded blocks and scratch exchanges.
                    let ptr_access = match op {
                        Op::Load(p) => Some((*p, Access::Read)),
                        Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => Some((*p, Access::Write)),
                        _ => None,
                    };
                    if let Some((ptr, access)) = ptr_access
                        && matches!(self.types[self.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3))
                    {
                        state = state.max(access);
                    }
                }
            }
            state
        };
        let mut incoming = vec![Access::Clean; self.blocks.len()];
        incoming[0] = Access::Write;
        let mut queue: VecDeque<_> = (0..self.blocks.len()).filter(|&b| reached[b]).collect();
        while let Some(b) = queue.pop_front() {
            let out = walk(b, incoming[b], None);
            for &to in successors(self.blocks[b].term).iter() {
                if out > incoming[to] {
                    incoming[to] = out;
                    queue.push_back(to);
                }
            }
        }
        let mut removed = Vec::new();
        for (b, &state) in incoming.iter().enumerate() {
            if reached[b] {
                walk(b, state, Some(&mut removed));
            }
        }
        let removed: FxHashSet<_> = removed.into_iter().collect();
        for block in &mut self.blocks {
            block.body.retain(|id| !removed.contains(id));
        }
    }
}

#[cfg(test)]
#[path = "../wave_xcl_tests.rs"]
mod tests;

/// One unborrowed, per-lane exchange in a scheduled host block.
#[derive(Clone, Copy)]
pub(crate) struct ExchangeSite {
    pub at: usize,
    pub start: u32,
    pub end: u32,
    pub mine: V,
    pub lo: V,
    pub hi: V,
    pub lane: V,
    pub store: u32,
    pub publish: u32,
    pub read_done: u32,
    pub lo_ptr: V,
    pub hi_ptr: V,
}

struct Batch<'a> {
    members: Vec<&'a ExchangeSite>,
    hoist: FxHashSet<u32>,
}

impl Module {
    pub(crate) fn inst_count(&self) -> u32 {
        self.insts.len() as u32
    }

    pub(crate) fn elide_dead_exchanges(&mut self, sites: &[ExchangeSite]) -> FxHashSet<usize> {
        use super::opt::Effect;
        if sites.is_empty() {
            return FxHashSet::default();
        }
        let stores: FxHashSet<_> = sites.iter().map(|s| s.store).collect();
        let sources: FxHashMap<_, _> = sites.iter()
            .flat_map(|s| [(s.lo, s.mine), (s.hi, s.mine)])
            .collect();
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &block.body {
                let root = match &self.insts[id as usize].op {
                    Op::Store(..) => !stores.contains(&id),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                };
                if root {
                    work.push(V::Inst(id));
                }
            }
            if let Some(super::Term::CondBr(when, ..)) = block.term {
                work.push(when);
            }
        }
        while let Some(v) = work.pop() {
            if let V::Inst(id) = v
                && !live[id as usize]
            {
                live[id as usize] = true;
                super::for_each_operand(&self.insts[id as usize].op, |operand| work.push(operand));
                // The LDS load has an implicit dependence on the value the
                // other half stored, which is absent from the SSA operands.
                if let Some(&mine) = sources.get(&v) {
                    work.push(mine);
                }
            }
        }
        let is_live = |v| matches!(v, V::Inst(id) if live[id as usize]);
        let dead: FxHashSet<usize> = (0..sites.len())
            .filter(|&n| !is_live(sites[n].lo) && !is_live(sites[n].hi))
            .collect();
        let remove: FxHashSet<_> = dead.iter()
            .flat_map(|&n| [sites[n].store, sites[n].publish, sites[n].read_done])
            .collect();
        for block in &mut self.blocks {
            block.body.retain(|id| !remove.contains(id));
        }
        dead
    }

    pub(super) fn is_private_ptr(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Ptr(_, 0))
    }

    pub(super) fn alloca_root(&self, mut v: V) -> Option<u32> {
        for _ in 0..32 {
            let V::Inst(id) = v else { return None };
            match &self.insts[id as usize].op {
                Op::Alloca(..) => return Some(id),
                Op::Gep(_, base, _) | Op::Cast(_, base) => v = *base,
                _ => return None,
            }
        }
        None
    }

    pub(crate) fn batch_exchanges(&mut self, sites: &[ExchangeSite], group: u32) -> Vec<Vec<usize>> {
        use super::opt::Effect;
        let mut formed = Vec::new();
        if sites.len() < 2 {
            return formed;
        }
        let v2 = crate::emit::wave64_opt_v2();
        let barrier = self.func_ids.get("dx.op.barrier").copied();
        let index: FxHashMap<u32, usize> = sites.iter().enumerate().map(|(n, s)| (s.store, n)).collect();
        let mut by_block = vec![Vec::new(); self.blocks.len()];
        for site in sites {
            by_block[site.at].push(site);
        }
        let effects = self.effects();
        let scalar = |m: &Module, id: u32| {
            matches!(m.types[m.insts[id as usize].ty.0 as usize],
                TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Double)
        };
        let rematerialized = |m: &Module, id: u32| match &m.insts[id as usize].op {
            Op::Gep(..) => true,
            Op::Call(f, _) => matches!(
                m.funcs[*f as usize].name.as_str(),
                "dx.op.createHandleFromHeap" | "dx.op.createHandleFromBinding" | "dx.op.annotateHandle"
            ),
            _ => false,
        };
        let mut aggregate_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for block in &self.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                super::for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(def) = v
                        && !scalar(self, def) && !rematerialized(self, def)
                    {
                        aggregate_users.entry(def).or_default().push(id);
                    }
                });
            }
        }
        let partial = group % 64;
        let fits = |count: u32| count <= 32
            && !(1..count).contains(&partial) && !(33..32 + count).contains(&partial);
        for (b, sites) in by_block.into_iter().enumerate() {
            if sites.len() < 2 {
                continue;
            }
            let body = &self.blocks[b].body;
            let pos: FxHashMap<_, _> = body.iter().enumerate().map(|(p, &id)| (id, p)).collect();
            let mut sites: Vec<_> = sites.into_iter().filter(|s| pos.contains_key(&s.store)).collect();
            sites.sort_by_key(|s| pos[&s.store]);
            let first = |s: &ExchangeSite| (s.start..s.end).filter_map(|id| pos.get(&id).copied()).min().unwrap();
            let mut batches: Vec<Batch<'_>> = Vec::new();
            for site in sites {
                let candidate = batches.last().and_then(|batch| {
                    if !fits(batch.members.len() as u32 + 1) {
                        return None;
                    }
                    let last = pos[&batch.members.last().unwrap().read_done];
                    let next = first(site);
                    if next <= last || body[last + 1..next].iter().any(|&id| match &self.insts[id as usize].op {
                        Op::Store(p, _) => {
                            !(v2 && self.is_private_ptr(*p) && self.alloca_root(*p).is_some())
                        }
                        Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                        _ => false,
                    }) {
                        return None;
                    }
                    // The values to publish must be available before the first
                    // store, without moving a memory read (other than a non-clobbered
                    // thread-private `alloca` load under `wave64_opt_v2`) or another exchange.
                    let start = pos[&batch.members[0].store];
                    let mut work = vec![site.mine];
                    let mut cone = FxHashSet::default();
                    while let Some(V::Inst(id)) = work.pop() {
                        if !pos.get(&id).is_some_and(|&p| p >= start) || !cone.insert(id) {
                            continue;
                        }
                        if batch.members.iter().any(|s| (s.start..s.end).contains(&id)) {
                            return None;
                        }
                        match &self.insts[id as usize].op {
                            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)
                            | Op::Extract(..) | Op::Gep(..) => {}
                            Op::Call(f, _) if matches!(effects[*f as usize], Effect::Pure | Effect::Lanes) => {}
                            Op::Load(p) if v2 && self.is_private_ptr(*p) => {
                                let root = self.alloca_root(*p)?;
                                let load_pos = pos[&id];
                                if body[start..load_pos].iter().any(|&mid| match &self.insts[mid as usize].op {
                                    Op::Store(sp, _) if self.is_private_ptr(*sp) => {
                                        self.alloca_root(*sp).is_none_or(|r| r == root)
                                    }
                                    Op::AtomicRmw(_, sp, _) | Op::CmpXchg(sp, ..)
                                        if self.is_private_ptr(*sp) =>
                                    {
                                        true
                                    }
                                    Op::Call(f, _) => {
                                        effects[*f as usize] == Effect::Writes
                                            && Some(*f) != barrier
                                    }
                                    _ => false,
                                }) {
                                    return None;
                                }
                            }
                            _ => return None,
                        }
                        super::for_each_operand(&self.insts[id as usize].op, |v| {
                            if matches!(v, V::Inst(_)) {
                                work.push(v);
                            }
                        });
                    }
                    // S2 carries only scalars over a round. If a hoisted
                    // aggregate (e.g. a constant-buffer load) has sibling
                    // extracts in this piece, hoist those too; otherwise
                    // refuse the batch.
                    let aggregates: Vec<_> = cone.iter().copied()
                        .filter(|id| aggregate_users.contains_key(id)).collect();
                    for id in aggregates {
                        for &user in &aggregate_users[&id] {
                            if cone.contains(&user) || batch.hoist.contains(&user) {
                                continue;
                            }
                            if !pos.get(&user).is_some_and(|&p| p >= start && p < pos[&site.store])
                                || !scalar(self, user)
                                || !matches!(self.insts[user as usize].op, Op::Extract(V::Inst(def), _) if def == id)
                            {
                                return None;
                            }
                            cone.insert(user);
                        }
                    }
                    Some(cone)
                });
                if let Some(cone) = candidate {
                    let batch = batches.last_mut().unwrap();
                    batch.members.push(site);
                    batch.hoist.extend(cone);
                } else {
                    batches.push(Batch { members: vec![site], hoist: Default::default() });
                }
            }
            let batches: Vec<_> = batches.into_iter().filter(|batch| batch.members.len() > 1).collect();
            if batches.is_empty() {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut insert = FxHashMap::default();
            let mut remove = FxHashSet::default();
            for batch in batches {
                formed.push(batch.members.iter().map(|s| index[&s.store]).collect());
                let first = batch.members[0];
                let mut before: Vec<_> = batch.hoist.into_iter().collect();
                before.sort_unstable_by_key(|id| pos[id]);
                remove.extend(before.iter().copied());
                let mask = self.i32(31);
                let lane = self.bin(b, super::Bin::And, first.lane, mask);
                let mut value = first.mine;
                for (offset, site) in batch.members.iter().enumerate().skip(1) {
                    let index = self.i32(offset as u32);
                    let choose = self.cmp(b, super::pred::EQ, lane, index);
                    value = self.select(b, choose, site.mine, value);
                }
                before.append(&mut self.blocks[b].body);
                insert.insert(first.store, before);
                let Op::Store(_, stored) = &mut self.insts[first.store as usize].op else { unreachable!() };
                *stored = value;
                for (offset, site) in batch.members.iter().enumerate().skip(1) {
                    remove.extend([site.store, site.publish, batch.members[offset - 1].read_done]);
                    for ptr in [site.lo_ptr, site.hi_ptr] {
                        let V::Inst(id) = ptr else { unreachable!() };
                        let Op::Gep(_, _, indexes) = &self.insts[id as usize].op else { unreachable!() };
                        let index = *indexes.last().unwrap();
                        let offset = self.i32(offset as u32);
                        let index = self.bin(b, super::Bin::Add, index, offset);
                        let Op::Gep(_, _, indexes) = &mut self.insts[id as usize].op else { unreachable!() };
                        *indexes.last_mut().unwrap() = index;
                        insert.insert(id, std::mem::take(&mut self.blocks[b].body));
                    }
                }
            }
            for id in body {
                if let Some(mut before) = insert.remove(&id) {
                    self.blocks[b].body.append(&mut before);
                }
                if !remove.contains(&id) {
                    self.blocks[b].body.push(id);
                }
            }
        }
        formed
    }
}
