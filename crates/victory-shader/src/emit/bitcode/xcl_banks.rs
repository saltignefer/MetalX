//! `VICTORY_SHADER_EXCHANGE_BANKS` (off by default; `1` for [`DEFAULT_BANKS`], `2`..`4`):
//! the halves of one console wave exchange through several scratch banks in turn.
//! An exchange's completion barrier (the second barrier of `exchange_halves` in
//! `emit/lower/exchange.rs`) protects its reads from the next write to the same scratch.
//! When the next exchange writes *another* bank, its own publication barrier lies after
//! these reads and before any later write of this bank. A chain of `N` exchanges then
//! needs `N` publications and a completion only where the certificate below finds no such
//! meeting: `2N` barriers become `N` to `N + 1`.
//!
//! Banks are chosen by colouring which exchange's write each exchange's reads reach next.
//! Three banks also separate an exchange, a conditional one, and the one after the join.
//!
//! The pass runs on the final host module of a one-console-wave program (64 threads, no
//! dispatcher), after the scheduled-wave dead and batch passes. It is exact by construction:
//! - The banks are disjoint ranges reserved past the title's LDS, and are never borrowed.
//!   Each bank has one dword per lane: lane `l` alone writes dword `l` of a bank, and the
//!   reads are of dwords 0 and 32 (one writer each, the model the proof and the test oracle
//!   run).
//! - A lane read through the first exchange dword (`Lower::lane_through_scratch`: a store by
//!   the lane asked for, a meeting, a load of that dword, a meeting) reads its own store. Its
//!   accesses count as a read and a write of every bank, and its meetings stay. That one
//!   store and that one load are the only uses of its pointers.
//! - Any other LDS store that cannot be shown outside the banks is a write of every bank. Any
//!   other LDS load or read-modify-write there gives up: what it reads would depend on the
//!   banks.
//! - A completion goes only when every path from its reads to the next write of their bank
//!   crosses a group barrier with a shared-memory fence (mode bits 1 and 8). This is a
//!   forward fixed point over the CFG, back edges included, and it is re-run after each
//!   completion it keeps.
//! - Between a publication and its completion, nothing but the exchange's own reads and
//!   side-effect-free arithmetic may run. The completion orders nothing else.
//! - Any surprise (a read that does not see its own publication, an unknown read, a changed
//!   shape) leaves the module untouched. The lowering is then made again without the banks
//!   (`Stop::Unbank`), as it is where no completion goes.
use std::collections::{BTreeSet, VecDeque};
use crate::fxhash::{FxHashMap, FxHashSet};

use super::opt::Effect;
use super::wave_xcl::{ExchangeSite, XclOutcome};
use super::{Bin, Const, Module, Op, TypeDef, V, pred, successors};

pub(crate) mod compact;

/// How many scratch banks the exchanges take turns in (0: the switch is off). `1` means
/// [`DEFAULT_BANKS`]; `2` to `4` that many. Part of the shader cache key.
pub fn exchange_banks() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_EXCHANGE_BANKS.get() {
        return n;
    }
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| parse_banks(std::env::var("VICTORY_SHADER_EXCHANGE_BANKS").ok().as_deref()))
}

/// The banks `VICTORY_SHADER_EXCHANGE_BANKS=1` gives: three, so an exchange, a conditional
/// one and the one after the join each take their own bank.
pub const DEFAULT_BANKS: u32 = 3;

fn parse_banks(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        Some("1") => DEFAULT_BANKS,
        Some(n) => n.parse().ok().filter(|n| (2..=4).contains(n)).unwrap_or(0),
        None => 0,
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_EXCHANGE_BANKS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Where the banks are: the LDS array, the first dword of bank 0, the size of each bank
/// (bank `k` starts `k * stride` after bank 0), and how many.
///
/// With `compact: Some(m)` (`VICTORY_SHADER_WAVE32_LDS_V2`, [`compact`]), `base` is the
/// exchange's own 64 dwords, which stay where they are, and the `count` banks of `stride`
/// (`2 * m`) dwords follow them: only an exchange's publishing lanes write there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Banks {
    pub lds: V,
    pub base: u32,
    pub stride: u32,
    pub count: u32,
    pub compact: Option<u32>,
}

impl Banks {
    /// The banks the analysis tracks: with [`compact`], one more for the exchange's own
    /// dwords (where its groups of more than `m` exchanges stay).
    fn slots(&self) -> usize {
        self.count as usize + usize::from(self.compact.is_some())
    }

    /// The dword past the last one the banks (and, compact, the exchange's own dwords) take.
    fn end(&self) -> u32 {
        match self.compact {
            None => self.base + self.count * self.stride,
            Some(_) => compact::first(self) + self.count * self.stride,
        }
    }
}

/// What [`Module::bank_exchanges`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Banked {
    /// Exchanges (or batches of them) placed in a bank.
    pub groups: usize,
    /// Completion barriers removed.
    pub removed: usize,
}

/// One publication with its reads: a lone exchange or a batch of them.
struct Group {
    bank: usize,
    /// The exchanges batched into it.
    members: usize,
    store: u32,
    store_gep: u32,
    reads: Vec<u32>,
    publish: u32,
    finish: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Writer {
    Nobody,
    Group(usize),
    /// An access the pass does not know, or different writers on different paths.
    Unknown,
}

/// Facts at a program point, per bank.
#[derive(Clone, PartialEq, Eq, Debug)]
struct State {
    /// Groups whose reads may not yet be followed by a meeting.
    pending: Vec<BTreeSet<usize>>,
    /// An unknown LDS read may not yet be followed by a meeting.
    unknown_read: Vec<bool>,
    /// The last writer on every path.
    writer: Vec<Writer>,
    /// A meeting followed the last write on every path.
    published: Vec<bool>,
}

impl State {
    fn entry(banks: usize) -> Self {
        State {
            pending: vec![BTreeSet::new(); banks],
            unknown_read: vec![false; banks],
            writer: vec![Writer::Nobody; banks],
            published: vec![true; banks],
        }
    }

    fn meet(&mut self) {
        let banks = self.pending.len();
        self.pending = vec![BTreeSet::new(); banks];
        self.unknown_read = vec![false; banks];
        self.published = vec![true; banks];
    }

    fn join(&mut self, other: &State) -> bool {
        let before = self.clone();
        for b in 0..self.pending.len() {
            self.pending[b].extend(other.pending[b].iter().copied());
            self.unknown_read[b] |= other.unknown_read[b];
            if self.writer[b] != other.writer[b] {
                self.writer[b] = Writer::Unknown;
            }
            self.published[b] &= other.published[b];
        }
        *self != before
    }
}

/// What an LDS access touches.
enum Access {
    /// Outside both banks, or another global.
    Outside,
    /// A group's own publication store.
    Store(usize),
    /// A group's read.
    Read(usize),
    /// A lane read's store or load (a write or read of every bank).
    Client,
    /// Anything else, maybe in a bank.
    Unknown,
}

/// A write [`Plan::walk`] does not attribute to a group.
const UNKNOWN: usize = usize::MAX;

struct Plan<'a> {
    m: &'a Module,
    banks: Banks,
    groups: Vec<Group>,
    store_gep: FxHashMap<u32, usize>,
    read_gep: FxHashMap<u32, usize>,
    /// The reads of exchanges the dead pass removed: unused, so they order nothing.
    dead_gep: FxHashSet<u32>,
    /// The pointers of lane reads through the first exchange dword.
    client_gep: FxHashSet<u32>,
    /// Each lane read's one store and one load, as (pointer, instruction): no other
    /// instruction may use a lane read's pointer.
    client_use: FxHashSet<(u32, u32)>,
    finish: FxHashMap<u32, usize>,
    barrier: Option<u32>,
}

impl Plan<'_> {
    fn access(&self, ptr: V, store: bool) -> Access {
        let V::Inst(id) = ptr else {
            return if ptr == self.banks.lds { Access::Unknown } else { Access::Outside };
        };
        if store && let Some(&g) = self.store_gep.get(&id) {
            return Access::Store(g);
        }
        if !store && let Some(&g) = self.read_gep.get(&id) {
            return Access::Read(g);
        }
        if !store && self.dead_gep.contains(&id) {
            return Access::Outside;
        }
        if self.client_gep.contains(&id) {
            return Access::Client;
        }
        match &self.m.insts[id as usize].op {
            Op::Gep(_, base, _) if *base != self.banks.lds => {
                if matches!(base, V::Global(_)) { Access::Outside } else { Access::Unknown }
            }
            Op::Gep(_, _, idx) if idx.len() == 2 && self.outside(idx[1]) => Access::Outside,
            _ => Access::Unknown,
        }
    }

    /// Whether the dword `index` is surely outside both banks: a constant, or the title's
    /// bounded address `select(i < K, i, 0)` with `K` and 0 below the banks (`K` unsigned:
    /// an i32 constant is kept sign-extended, so 0xffffffff is -1 here and not a bound).
    fn outside(&self, index: V) -> bool {
        let (lo, hi) = (i64::from(self.banks.base), i64::from(self.banks.end()));
        let int = |v: V| match v {
            V::Const(c) => match self.m.consts[c as usize].1 {
                Const::Int(n) => Some(n),
                _ => None,
            },
            _ => None,
        };
        if let Some(n) = int(index) {
            return n < lo || n >= hi;
        }
        let V::Inst(id) = index else { return false };
        let Op::Select(cond, x, zero) = self.m.insts[id as usize].op else { return false };
        let V::Inst(c) = cond else { return false };
        matches!(self.m.insts[c as usize].op, Op::Cmp(pred::IULT, y, k)
            if y == x && int(k).and_then(|k| u32::try_from(k).ok()).is_some_and(|k| i64::from(k) <= lo))
            && int(zero) == Some(0)
            && lo > 0
    }

    fn mode(&self, op: &Op) -> Option<i64> {
        let Op::Call(f, args) = op else { return None };
        if Some(*f) != self.barrier {
            return None;
        }
        match args.get(1) {
            Some(V::Const(c)) => match self.m.consts[*c as usize].1 {
                Const::Int(mode) => Some(mode),
                _ => Some(0),
            },
            _ => Some(0),
        }
    }

    /// `state` through block `b`; completions in `kept` are present, other group completions
    /// are gone. Records each write of a bank that pending reads of it reach, as (reading
    /// group, writing group or [`UNKNOWN`]): the reading group needs its completion, or the
    /// two need different banks. `None`: the module surprises.
    fn walk(&self, b: usize, mut st: State, kept: &FxHashSet<usize>, need: &mut BTreeSet<(usize, usize)>) -> Option<State> {
        for &id in &self.m.blocks[b].body {
            let op = &self.m.insts[id as usize].op;
            if let Some(mode) = self.mode(op) {
                let gone = self.finish.get(&id).is_some_and(|g| !kept.contains(g));
                if !gone && mode & 9 == 9 {
                    st.meet();
                }
                continue;
            }
            let (ptr, store) = match op {
                Op::Load(p) => (*p, false),
                Op::Store(p, _) => (*p, true),
                Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                    // a read and a write: only outside the banks
                    if matches!(self.m.types[self.m.type_of(*p).0 as usize], TypeDef::Ptr(_, 3))
                        && !matches!(self.access(*p, false), Access::Outside)
                    {
                        return None;
                    }
                    continue;
                }
                _ => continue,
            };
            if !matches!(self.m.types[self.m.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3)) {
                continue;
            }
            match self.access(ptr, store) {
                Access::Outside => {}
                Access::Store(g) => {
                    for bank in (0..st.pending.len()).filter(|&bank| self.writes(g, bank)) {
                        if st.unknown_read[bank] {
                            return None;
                        }
                        need.extend(std::mem::take(&mut st.pending[bank]).into_iter().map(|x| (x, g)));
                        st.writer[bank] = Writer::Group(g);
                        st.published[bank] = false;
                    }
                }
                Access::Read(g) => {
                    let bank = self.groups[g].bank;
                    if st.writer[bank] != Writer::Group(g) || !st.published[bank] {
                        return None;
                    }
                    st.pending[bank].insert(g);
                }
                Access::Unknown | Access::Client if store => {
                    for bank in 0..st.pending.len() {
                        if st.unknown_read[bank] {
                            return None;
                        }
                        need.extend(std::mem::take(&mut st.pending[bank]).into_iter().map(|x| (x, UNKNOWN)));
                        st.writer[bank] = Writer::Unknown;
                        st.published[bank] = false;
                    }
                }
                Access::Client => st.unknown_read.iter_mut().for_each(|u| *u = true),
                Access::Unknown => return None,
            }
        }
        Some(st)
    }

    /// Whether group `g`'s publication store writes bank `bank`: its own; with [`compact`],
    /// a compact group's lanes that do not publish also write the exchange's own dwords.
    fn writes(&self, g: usize, bank: usize) -> bool {
        let own = self.groups[g].bank;
        own == bank || self.banks.compact.is_some() && bank == self.banks.count as usize
    }

    /// What [`Plan::walk`] records over the whole CFG, given the completions already kept;
    /// `None` to give up. (Ordered, so the colouring and the module are the same every run.)
    fn needed(&self, kept: &FxHashSet<usize>) -> Option<BTreeSet<(usize, usize)>> {
        let reached = self.m.reached();
        let n = self.m.blocks.len();
        let mut incoming: Vec<Option<State>> = vec![None; n];
        incoming[0] = Some(State::entry(self.banks.slots()));
        let mut queue: VecDeque<usize> = VecDeque::from([0]);
        let mut scratch = BTreeSet::new();
        while let Some(b) = queue.pop_front() {
            let out = self.walk(b, incoming[b].clone()?, kept, &mut scratch)?;
            for &to in successors(self.m.blocks[b].term).iter() {
                let changed = match &mut incoming[to] {
                    Some(st) => st.join(&out),
                    slot @ None => {
                        *slot = Some(out.clone());
                        true
                    }
                };
                if changed {
                    queue.push_back(to);
                }
            }
        }
        let mut need = BTreeSet::new();
        for b in (0..n).filter(|&b| reached[b]) {
            let st = incoming[b].clone()?;
            self.walk(b, st, kept, &mut need)?;
        }
        Some(need)
    }
}

impl Module {
    /// See the module documentation. `sites` are every exchange the lowering recorded,
    /// `outcome` what the dead and batch passes made of them, `clients` the (store, load)
    /// pointers of its lane reads through the first exchange dword.
    pub(crate) fn bank_exchanges(
        &mut self,
        sites: &[ExchangeSite],
        outcome: &XclOutcome,
        banks: Banks,
        clients: &[(V, V)],
    ) -> Banked {
        let Some(mut plan) = self.bank_plan(sites, outcome, banks, clients) else {
            return Banked::default();
        };
        // Start with every completion gone; keep the ones some path needs, until stable.
        let mut kept: FxHashSet<usize> = FxHashSet::default();
        // Completions whose window holds anything but the exchange's own reads stay.
        for g in 0..plan.groups.len() {
            if !self.window_is_clean(g, &plan) {
                kept.insert(g);
            }
        }
        // Banks: with one bank for all, each group's reads reach the next group's write; give
        // those two different banks (a greedy colouring with `count` colours, breadth first
        // over these pairs). A pair the colouring cannot separate (a loop of one, more
        // neighbours than banks) keeps the reader's completion. The certificate below decides
        // either way.
        let Some(pairs) = plan.needed(&kept) else {
            return Banked::default();
        };
        let mut next: Vec<Vec<usize>> = vec![Vec::new(); plan.groups.len()];
        for &(x, g) in &pairs {
            if g != UNKNOWN && x != g {
                next[x].push(g);
                next[g].push(x);
            }
        }
        let mut colour: Vec<Option<usize>> = vec![None; plan.groups.len()];
        if crate::emit::wave64_opt_v2() {
            // DSATUR colouring: pick the uncoloured node with the most distinct neighbour
            // colours (tie-break by uncoloured degree, total degree, then group index) and
            // assign the lowest free bank; if all banks conflict, pick the bank with the
            // fewest conflicting neighbours. The CFG fixed-point certificate below still
            // verifies every remaining path and keeps any needed completion barrier.
            for adj in &mut next {
                adj.sort_unstable();
                adj.dedup();
            }
            let cap = banks.count as usize;
            let mut remaining = 0usize;
            for (g, slot) in colour.iter_mut().enumerate() {
                if banks.compact.is_some_and(|m| plan.groups[g].members > m as usize) {
                    *slot = Some(cap);
                } else {
                    remaining += 1;
                }
            }
            while remaining > 0 {
                let mut best: Option<(usize, usize, usize, usize)> = None;
                for g in 0..plan.groups.len() {
                    if colour[g].is_some() {
                        continue;
                    }
                    let mut sat_mask = 0u64;
                    let mut uncoloured = 0usize;
                    for &h in &next[g] {
                        match colour[h] {
                            Some(c) if c < cap && c < 64 => sat_mask |= 1u64 << c,
                            Some(_) => {}
                            None => uncoloured += 1,
                        }
                    }
                    let sat = sat_mask.count_ones() as usize;
                    let deg = next[g].len();
                    let better = match best {
                        None => true,
                        Some((bsat, bun, bdeg, bg)) => {
                            (sat, uncoloured, deg) > (bsat, bun, bdeg)
                                || ((sat, uncoloured, deg) == (bsat, bun, bdeg) && g < bg)
                        }
                    };
                    if better {
                        best = Some((sat, uncoloured, deg, g));
                    }
                }
                let (_, _, _, g) = best.unwrap();
                let mut counts = vec![0usize; cap];
                for &h in &next[g] {
                    if let Some(c) = colour[h]
                        && c < cap
                    {
                        counts[c] += 1;
                    }
                }
                let chosen = (0..cap).min_by_key(|&c| (counts[c], c)).unwrap_or(0);
                colour[g] = Some(chosen);
                remaining -= 1;
            }
        } else {
            for start in 0..plan.groups.len() {
                if colour[start].is_some() {
                    continue;
                }
                let mut queue = VecDeque::from([start]);
                let mut queued = FxHashSet::from_iter([start]);
                while let Some(g) = queue.pop_front() {
                    let taken: FxHashSet<usize> = next[g].iter().filter_map(|&h| colour[h]).collect();
                    colour[g] = Some(match banks.compact {
                        Some(m) if plan.groups[g].members > m as usize => banks.count as usize,
                        _ => (0..banks.count as usize).find(|c| !taken.contains(c)).unwrap_or(0),
                    });
                    for &h in &next[g] {
                        if colour[h].is_none() && queued.insert(h) {
                            queue.push_back(h);
                        }
                    }
                }
            }
        }
        for (g, group) in plan.groups.iter_mut().enumerate() {
            group.bank = colour[g].unwrap_or(0);
        }
        for &(x, g) in &pairs {
            if g == UNKNOWN || plan.writes(g, plan.groups[x].bank) {
                kept.insert(x);
            }
        }
        // The certificate: with these banks, every read reaches the next write of its bank
        // only through a meeting, or keeps its completion.
        loop {
            let Some(need) = plan.needed(&kept) else {
                return Banked::default();
            };
            let need: FxHashSet<usize> = need.into_iter().map(|(x, _)| x).collect();
            if need.is_subset(&kept) {
                break;
            }
            kept.extend(need);
        }
        let groups = plan.groups;
        let dead_gep = plan.dead_gep;
        let stride = banks.stride;
        let mut offset: FxHashMap<u32, u32> = FxHashMap::default();
        // (compact: the store's and the reads' new place, by bank and members)
        let mut moved_to: FxHashMap<u32, (u32, Option<u32>)> = FxHashMap::default();
        for g in groups.iter().filter(|g| g.bank != 0 || banks.compact.is_some()) {
            if banks.compact.is_some() {
                if g.bank < banks.count as usize {
                    moved_to.insert(g.store_gep, (g.bank as u32, Some(g.members as u32)));
                    moved_to.extend(g.reads.iter().map(|&r| (r, (g.bank as u32, None))));
                }
                continue;
            }
            offset.insert(g.store_gep, g.bank as u32 * stride);
            for &r in &g.reads {
                offset.insert(r, g.bank as u32 * stride);
            }
        }
        let finishes = groups.iter().enumerate().filter(|(g, _)| !kept.contains(g)).count();
        let remove: FxHashSet<u32> = groups.iter().enumerate()
            .filter(|(g, _)| !kept.contains(g))
            .map(|(_, x)| x.finish)
            .collect();
        // The reads of dead exchanges (their values reach no effect) read nothing at all:
        // their scratch has no meetings any more.
        let zero = self.i32(0);
        let dead_loads: Vec<u32> = self.blocks.iter().flat_map(|b| &b.body).copied()
            .filter(|&id| matches!(self.insts[id as usize].op, Op::Load(V::Inst(p)) if dead_gep.contains(&p)))
            .collect();
        for id in dead_loads {
            self.insts[id as usize].op = Op::Bin(Bin::Add, zero, zero);
        }
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            for id in body {
                if remove.contains(&id) {
                    continue;
                }
                if let Some(&(bank, members)) = moved_to.get(&id) {
                    compact::move_index(self, b, id, &banks, bank, members);
                } else if let Some(&by) = offset.get(&id) {
                    let Op::Gep(_, _, idx) = &self.insts[id as usize].op else { unreachable!() };
                    let index = idx[1];
                    let k = self.i32(by);
                    let moved = self.bin(b, Bin::Add, index, k);
                    let Op::Gep(_, _, idx) = &mut self.insts[id as usize].op else { unreachable!() };
                    idx[1] = moved;
                }
                self.blocks[b].body.push(id);
            }
        }
        Banked { groups: groups.len(), removed: finishes }
    }

    /// The groups, their banks and accesses, or `None` where the module is not as recorded.
    fn bank_plan(&self, sites: &[ExchangeSite], outcome: &XclOutcome, banks: Banks, clients: &[(V, V)]) -> Option<Plan<'_>> {
        let mut at: FxHashMap<u32, (usize, usize)> = FxHashMap::default();
        for (b, block) in self.blocks.iter().enumerate() {
            for (p, &id) in block.body.iter().enumerate() {
                at.insert(id, (b, p));
            }
        }
        let barrier = self.func_ids.get("dx.op.barrier").copied();
        let gep_on_lds = |v: V| match v {
            V::Inst(id) => matches!(&self.insts[id as usize].op,
                Op::Gep(_, base, idx) if *base == banks.lds && idx.len() == 2).then_some(id),
            _ => None,
        };
        let mut batch_of: FxHashMap<usize, usize> = FxHashMap::default();
        for (n, batch) in outcome.batches.iter().enumerate() {
            for &s in batch {
                batch_of.insert(s, n);
            }
        }
        let mut members: Vec<Vec<usize>> = Vec::new();
        let mut seen = FxHashSet::default();
        for s in 0..sites.len() {
            if outcome.dead.contains(&s) || !seen.insert(s) {
                continue;
            }
            match batch_of.get(&s) {
                Some(&n) => {
                    seen.extend(outcome.batches[n].iter().copied());
                    members.push(outcome.batches[n].clone());
                }
                None => members.push(vec![s]),
            }
        }
        let mut groups = Vec::new();
        for list in &members {
            let first = &sites[list[0]];
            let last = &sites[*list.last()?];
            let store_gep = match &self.insts.get(first.store as usize)?.op {
                Op::Store(p, _) => gep_on_lds(*p)?,
                _ => return None,
            };
            let mut reads = Vec::new();
            for &s in list {
                reads.push(gep_on_lds(sites[s].lo_ptr)?);
                reads.push(gep_on_lds(sites[s].hi_ptr)?);
            }
            for id in [first.store, first.publish, last.read_done] {
                at.get(&id)?;
            }
            groups.push(Group { bank: 0, members: list.len(), store: first.store, store_gep, reads, publish: first.publish, finish: last.read_done });
        }
        if groups.is_empty() {
            return None;
        }
        let mut store_gep = FxHashMap::default();
        let mut read_gep = FxHashMap::default();
        for (g, x) in groups.iter().enumerate() {
            store_gep.insert(x.store_gep, g);
            for &r in &x.reads {
                read_gep.insert(r, g);
            }
        }
        let mut dead_gep = FxHashSet::default();
        for &s in &outcome.dead {
            for ptr in [sites[s].lo_ptr, sites[s].hi_ptr] {
                dead_gep.insert(gep_on_lds(ptr)?);
            }
        }
        let mut client_gep = FxHashSet::default();
        let mut client_use = FxHashSet::default();
        for &(store, load) in clients {
            let (s, l) = (gep_on_lds(store)?, gep_on_lds(load)?);
            let (writer, reader) = self.lane_read(s, l, barrier, &at)?;
            client_gep.extend([s, l]);
            client_use.extend([(s, writer), (l, reader)]);
        }
        let finish = groups.iter().enumerate().map(|(g, x)| (x.finish, g)).collect();
        let plan = Plan { m: self, banks, groups, store_gep, read_gep, dead_gep, client_gep, client_use, finish, barrier };
        // The barriers are group meetings with a shared-memory fence, and the scratch
        // pointers are used by their own accesses only.
        for g in &plan.groups {
            for id in [g.publish, g.finish] {
                if plan.mode(&self.insts[id as usize].op).is_none_or(|m| m & 9 != 9) {
                    return None;
                }
            }
        }
        let reached = self.reached();
        let live = self.effect_live();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in block.phis.iter().chain(&block.body) {
                let op = &self.insts[id as usize].op;
                if let Op::Load(V::Inst(p)) = op && plan.dead_gep.contains(p) && live.contains(&id) {
                    return None;
                }
                let mut bad = false;
                super::for_each_operand(op, |v| {
                    let V::Inst(u) = v else { return };
                    let expected = match op {
                        Op::Store(p, _) => *p == v
                            && (plan.store_gep.get(&u).is_some_and(|&g| plan.groups[g].store == id)
                                || plan.client_use.contains(&(u, id))),
                        Op::Load(p) => *p == v && (plan.read_gep.contains_key(&u) || plan.client_use.contains(&(u, id))),
                        _ => false,
                    };
                    let dead_read = matches!(op, Op::Load(p) if *p == v) && plan.dead_gep.contains(&u);
                    if !expected && !dead_read
                        && (plan.store_gep.contains_key(&u) || plan.read_gep.contains_key(&u)
                            || plan.dead_gep.contains(&u) || plan.client_gep.contains(&u))
                    {
                        bad = true;
                    }
                });
                if bad {
                    return None;
                }
            }
        }
        Some(plan)
    }

    /// A lane read as `Lower::lane_through_scratch` makes it: its (store, load)
    /// instructions. The store and the load address the same dword. The store is the only
    /// store through its pointer and ends its block, which goes straight to the load's block;
    /// there, nothing touches memory (no access, no call that reads or writes it) before the
    /// meeting (a group barrier with a shared-memory fence) right before the load's pointer,
    /// then comes the load, then another meeting. That load and that store are the only uses of the pointers allowed
    /// (`Module::bank_plan`), so a second load cannot read a bank another exchange reused.
    fn lane_read(&self, store: u32, load: u32, barrier: Option<u32>, at: &FxHashMap<u32, (usize, usize)>) -> Option<(u32, u32)> {
        let index = |id: u32| match &self.insts[id as usize].op {
            Op::Gep(_, _, idx) => Some(idx[1]),
            _ => None,
        };
        let meets = |id: u32| matches!(&self.insts[id as usize].op, Op::Call(f, args)
            if Some(*f) == barrier
                && matches!(args.get(1), Some(V::Const(c)) if matches!(self.consts[*c as usize].1, Const::Int(m) if m & 9 == 9)));
        let effects = self.effects();
        let touches_memory = |id: &u32| match &self.insts[*id as usize].op {
            Op::Load(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => matches!(effects[*f as usize], Effect::Reads | Effect::Writes),
            _ => false,
        };
        let &(b, p) = at.get(&load)?;
        let body = &self.blocks[b].body;
        let (&reader, &next) = (body.get(p + 1)?, body.get(p + 2)?);
        let reached = self.reached();
        let mut writers = self.blocks.iter().enumerate().filter(|(b, _)| reached[*b])
            .flat_map(|(_, block)| &block.body).copied()
            .filter(|&id| matches!(self.insts[id as usize].op, Op::Store(V::Inst(x), _) if x == store));
        let (writer, None) = (writers.next()?, writers.next()) else { return None };
        let &(wb, wp) = at.get(&writer)?;
        let whole = index(store).is_some() && index(store) == index(load)
            && wp + 1 == self.blocks[wb].body.len()
            && matches!(self.blocks[wb].term, Some(super::Term::Br(to)) if to == b)
            && p > 0 && meets(body[p - 1])
            && !body[..p - 1].iter().any(touches_memory)
            && matches!(self.insts[reader as usize].op, Op::Load(V::Inst(x)) if x == load)
            && meets(next);
        whole.then_some((writer, reader))
    }

    /// The instructions an effect or a branch depends on.
    fn effect_live(&self) -> FxHashSet<u32> {
        let effects = self.effects();
        let reached = self.reached();
        let mut work = Vec::new();
        for (b, block) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &id in &block.body {
                let root = match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                };
                if root {
                    work.push(id);
                }
            }
            if let Some(super::Term::CondBr(V::Inst(i), ..)) = self.blocks[b].term {
                work.push(i);
            }
        }
        let mut live = FxHashSet::default();
        while let Some(id) = work.pop() {
            if live.insert(id) {
                super::for_each_operand(&self.insts[id as usize].op, |v| if let V::Inst(i) = v { work.push(i); });
            }
        }
        live
    }

    /// Between a group's publication and its completion: only its reads and arithmetic
    /// without effects, all in one block.
    fn window_is_clean(&self, n: usize, plan: &Plan<'_>) -> bool {
        let effects = self.effects();
        let v2 = crate::emit::wave64_opt_v2();
        let private = |p: V| self.is_private_ptr(p) && self.alloca_root(p).is_some();
        let g = &plan.groups[n];
        self.blocks.iter().any(|block| {
            let (Some(p), Some(f)) = (
                block.body.iter().position(|&id| id == g.publish),
                block.body.iter().position(|&id| id == g.finish),
            ) else {
                return false;
            };
            p < f && block.body[p + 1..f].iter().all(|&id| match &self.insts[id as usize].op {
                Op::Load(V::Inst(ptr)) => {
                    plan.read_gep.get(ptr) == Some(&n) || (v2 && private(V::Inst(*ptr)))
                }
                Op::Store(ptr, _) => v2 && private(*ptr),
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                Op::Gep(_, base, _) => *base == plan.banks.lds || (v2 && private(*base)),
                Op::Call(f, _) => {
                    effects[*f as usize] == Effect::Pure
                        || (v2 && effects[*f as usize] == Effect::Lanes)
                }
                _ => false,
            })
        })
    }
}

#[cfg(test)]
#[path = "../xcl_banks_tests.rs"]
mod tests;
