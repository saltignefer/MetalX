//! `bitcode::xcl_banks`: the certificate on hand-made modules, and an interleaving oracle that
//! runs the two halves of a console wave over the emitted instructions with arbitrary skew
//! between meetings and checks every exchange read sees its own publication.
use crate::fxhash::FxHashMap;

use super::super::wave_xcl::{ExchangeSite, XclOutcome};
use super::super::{Attr, Bin, Const, Module, Op, Term, V, pred};
use super::{Banked, Banks};

const BASE: u32 = 128;
const STRIDE: u32 = 64;

struct Fixture {
    m: Module,
    lds: V,
    lane: V,
    sites: Vec<ExchangeSite>,
    /// Lane reads through the first exchange dword: (store, load) pointers.
    clients: Vec<(V, V)>,
}

fn barrier(m: &mut Module, block: usize, mode: u32) -> V {
    let int = m.int(32);
    let void = m.void();
    let ty = m.func_ty(void, vec![int, int]);
    let f = m.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
    let opcode = m.i32(80);
    let mode = m.i32(mode);
    m.call(block, f, vec![opcode, mode])
}

impl Fixture {
    fn new() -> (Self, usize) {
        let mut m = Module::default();
        let entry = m.new_block();
        let int = m.int(32);
        let array = m.array(BASE + 4 * STRIDE + 1, int);
        let lds = m.global("lds", array, 3);
        let ty = m.func_ty(int, vec![]);
        let f = m.function("test.lane", ty, Some(Attr::ReadNone), false);
        let lane = m.call(entry, f, vec![]);
        (Fixture { m, lds, lane, sites: Vec::new(), clients: Vec::new() }, entry)
    }

    /// `exchange_halves` with the scheduled per-lane layout: each half stores `mine` at
    /// `BASE + lane` (lane 0 or 32 here), meets, reads both halves, meets again.
    fn exchange(&mut self, b: usize, mine: V, publish_mode: u32) -> ExchangeSite {
        let m = &mut self.m;
        let start = m.inst_count();
        let base = m.i32(BASE);
        let index = m.bin(b, Bin::Add, base, self.lane);
        let ptr = m.element(b, self.lds, index);
        let store = m.inst_count();
        m.store(b, ptr, mine);
        let publish = m.inst_count();
        barrier(m, b, publish_mode);
        let lo_ptr = m.element(b, self.lds, base);
        let lo = m.load(b, lo_ptr);
        let k = m.i32(BASE + 32);
        let hi_ptr = m.element(b, self.lds, k);
        let hi = m.load(b, hi_ptr);
        let read_done = m.inst_count();
        barrier(m, b, 9);
        let site = ExchangeSite {
            at: b, start, end: m.inst_count(), mine, lo, hi, lane: self.lane,
            store, publish, read_done, lo_ptr, hi_ptr,
        };
        self.sites.push(site);
        site
    }

    /// `Lower::lane_through_scratch`: lane 35 stores `value` in the first exchange dword
    /// (under its own guard), both halves meet, read it, and meet again. Returns the join.
    fn lane_read(&mut self, b: usize, value: V) -> usize {
        let m = &mut self.m;
        let k35 = m.i32(35);
        let is = m.cmp(b, pred::EQ, self.lane, k35);
        let (then, join) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(is, then, join));
        let base = m.i32(BASE);
        let store = m.element(then, self.lds, base);
        m.store(then, store, value);
        m.terminate(then, Term::Br(join));
        barrier(m, join, 9);
        let load = m.element(join, self.lds, base);
        m.load(join, load);
        barrier(m, join, 9);
        self.clients.push((store, load));
        join
    }

    /// Each half's payload for exchange `k`: its lane plus `1000 * (k + 1)`.
    fn payload(&mut self, b: usize, k: u32) -> V {
        let tag = self.m.i32(1000 * (k + 1));
        self.m.bin(b, Bin::Add, self.lane, tag)
    }

    fn bank(&mut self) -> Banked {
        self.bank_in(2)
    }

    fn bank_in(&mut self, count: u32) -> Banked {
        let sites = self.sites.clone();
        let banks = Banks { lds: self.lds, base: BASE, stride: STRIDE, count, compact: None };
        self.m.bank_exchanges(&sites, &XclOutcome::default(), banks, &self.clients.clone())
    }

    fn barriers(&self) -> usize {
        let Some(&f) = self.m.func_ids.get("dx.op.barrier") else { return 0 };
        let reached = self.m.reached();
        self.m.blocks.iter().enumerate().filter(|(b, _)| reached[*b])
            .flat_map(|(_, b)| &b.body)
            .filter(|&&id| matches!(self.m.insts[id as usize].op, Op::Call(c, _) if c == f))
            .count()
    }
}

/// A straight chain of `n` exchanges; with `dependent`, each payload adds the previous
/// exchange's upper value.
fn chain(n: u32, dependent: bool) -> Fixture {
    let (mut f, b) = Fixture::new();
    let mut prev: Option<V> = None;
    for k in 0..n {
        let mut mine = f.payload(b, k);
        if dependent && let Some(p) = prev {
            mine = f.m.bin(b, Bin::Add, mine, p);
        }
        prev = Some(f.exchange(b, mine, 9).hi);
    }
    f.m.terminate(b, Term::Ret);
    f
}

#[test]
fn a_straight_chain_keeps_only_its_publications() {
    for n in [1, 2, 3, 6] {
        let mut f = chain(n, false);
        assert_eq!(f.barriers(), 2 * n as usize);
        let banked = f.bank();
        assert_eq!(banked, Banked { groups: n as usize, removed: n as usize });
        assert_eq!(f.barriers(), n as usize, "{n} exchanges");
    }
}

#[test]
fn the_odd_exchanges_read_and_write_the_second_bank() {
    let mut f = chain(3, false);
    f.bank();
    let index = |m: &Module, gep: V| {
        let V::Inst(id) = gep else { unreachable!() };
        let Op::Gep(_, _, idx) = &m.insts[id as usize].op else { unreachable!() };
        idx[1]
    };
    let offset = |m: &Module, v: V| match v {
        V::Inst(id) => match m.insts[id as usize].op {
            Op::Bin(Bin::Add, _, V::Const(c)) => match m.consts[c as usize].1 {
                Const::Int(k) => Some(k),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    };
    for (k, site) in f.sites.iter().enumerate() {
        for gep in [site.lo_ptr, site.hi_ptr] {
            let i = index(&f.m, gep);
            if k % 2 == 1 {
                assert_eq!(offset(&f.m, i), Some(i64::from(STRIDE)), "exchange {k}");
            } else {
                assert!(matches!(i, V::Const(_)), "exchange {k} stays in bank 0");
            }
        }
    }
}

#[test]
fn a_single_exchange_in_a_loop_keeps_its_completion() {
    let (mut f, entry) = Fixture::new();
    let body = f.m.new_block();
    let exit = f.m.new_block();
    f.m.terminate(entry, Term::Br(body));
    let mine = f.payload(body, 0);
    let site = f.exchange(body, mine, 9);
    let zero = f.m.i32(0);
    let again = f.m.cmp(body, pred::NE, site.lo, zero);
    f.m.terminate(body, Term::CondBr(again, body, exit));
    f.m.terminate(exit, Term::Ret);
    f.bank();
    assert_eq!(f.barriers(), 2, "the next iteration writes the same bank");
}

#[test]
fn two_exchanges_in_a_loop_alternate_without_completions() {
    let (mut f, entry) = Fixture::new();
    let body = f.m.new_block();
    let exit = f.m.new_block();
    f.m.terminate(entry, Term::Br(body));
    let a = f.payload(body, 0);
    f.exchange(body, a, 9);
    let b = f.payload(body, 1);
    let second = f.exchange(body, b, 9);
    let zero = f.m.i32(0);
    let again = f.m.cmp(body, pred::NE, second.lo, zero);
    f.m.terminate(body, Term::CondBr(again, body, exit));
    f.m.terminate(exit, Term::Ret);
    f.bank();
    assert_eq!(f.barriers(), 2, "A then B, then A again after B's publication");
}

/// A, then B under a branch, then C after the join: A's reads reach B and C, B's reach C.
fn skipped_exchange() -> (Fixture, usize, ExchangeSite, ExchangeSite) {
    let (mut f, entry) = Fixture::new();
    let mid = f.m.new_block();
    let join = f.m.new_block();
    let a = f.payload(entry, 0);
    let first = f.exchange(entry, a, 9);
    let zero = f.m.i32(0);
    let take = f.m.cmp(entry, pred::NE, first.lo, zero);
    f.m.terminate(entry, Term::CondBr(take, mid, join));
    let b = f.payload(mid, 1);
    let second = f.exchange(mid, b, 9);
    f.m.terminate(mid, Term::Br(join));
    let c = f.payload(join, 2);
    f.exchange(join, c, 9);
    f.m.terminate(join, Term::Ret);
    (f, mid, first, second)
}

#[test]
fn an_odd_cycle_of_next_writes_keeps_one_completion_in_two_banks() {
    let (mut f, mid, first, second) = skipped_exchange();
    f.bank_in(2);
    // Two of the three share a bank: one completion stays, A's or B's (C's reads reach
    // no later write).
    assert_eq!(f.barriers(), 4);
    let a = f.m.blocks[0].body.contains(&first.read_done);
    let b = f.m.blocks[mid].body.contains(&second.read_done);
    assert!(a ^ b);
}

#[test]
fn three_banks_separate_an_exchange_a_conditional_one_and_the_next() {
    let (mut f, ..) = skipped_exchange();
    f.bank_in(3);
    assert_eq!(f.barriers(), 3);
}

#[test]
fn the_switch_values() {
    use super::parse_banks;
    assert_eq!(parse_banks(None), 0);
    assert_eq!(parse_banks(Some("0")), 0);
    assert_eq!(parse_banks(Some("1")), super::DEFAULT_BANKS);
    assert_eq!(parse_banks(Some("2")), 2);
    assert_eq!(parse_banks(Some("4")), 4);
    assert_eq!(parse_banks(Some("5")), 0);
}

#[test]
fn a_fence_only_publication_leaves_the_module_alone() {
    let (mut f, b) = Fixture::new();
    for k in 0..3 {
        let mine = f.payload(b, k);
        f.exchange(b, mine, if k == 1 { 8 } else { 9 });
    }
    f.m.terminate(b, Term::Ret);
    let before = f.m.write();
    assert_eq!(f.bank(), Banked::default());
    assert_eq!(before, f.m.write());
}

#[test]
fn an_unknown_scratch_write_keeps_the_completion_before_it() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    f.exchange(b, a, 9);
    // (a lane read through the exchange dword: the address is not known to be elsewhere)
    let base = f.m.i32(BASE);
    let index = f.m.bin(b, Bin::Add, base, f.lane);
    let ptr = f.m.element(b, f.lds, index);
    f.m.store(b, ptr, a);
    barrier(&mut f.m, b, 9);
    f.m.terminate(b, Term::Ret);
    f.bank();
    assert_eq!(f.barriers(), 3);
}

#[test]
fn an_unknown_scratch_read_before_a_bank_write_gives_up() {
    let (mut f, b) = Fixture::new();
    let base = f.m.i32(BASE + 1);
    let index = f.m.bin(b, Bin::Add, base, f.lane);
    let ptr = f.m.element(b, f.lds, index);
    f.m.load(b, ptr);
    let a = f.payload(b, 0);
    f.exchange(b, a, 9);
    f.m.terminate(b, Term::Ret);
    let before = f.m.write();
    assert_eq!(f.bank(), Banked::default());
    assert_eq!(before, f.m.write());
}

#[test]
fn a_bounded_title_access_is_outside_the_banks() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    f.exchange(b, a, 9);
    // the title's `select(i < 128, i, 0)`
    let k = f.m.i32(BASE);
    let inside = f.m.cmp(b, pred::IULT, f.lane, k);
    let zero = f.m.i32(0);
    let index = f.m.select(b, inside, f.lane, zero);
    let ptr = f.m.element(b, f.lds, index);
    f.m.store(b, ptr, a);
    f.m.load(b, ptr);
    let c = f.payload(b, 1);
    f.exchange(b, c, 9);
    f.m.terminate(b, Term::Ret);
    f.bank();
    assert_eq!(f.barriers(), 2);
    // The same with a bound past the banks' start is unknown.
    let (mut g, b) = Fixture::new();
    let a = g.payload(b, 0);
    g.exchange(b, a, 9);
    let k = g.m.i32(BASE + 1);
    let inside = g.m.cmp(b, pred::IULT, g.lane, k);
    let zero = g.m.i32(0);
    let index = g.m.select(b, inside, g.lane, zero);
    let ptr = g.m.element(b, g.lds, index);
    g.m.store(b, ptr, a);
    g.m.terminate(b, Term::Ret);
    g.bank();
    assert_eq!(g.barriers(), 2, "the first completion stays before the unknown write");
}

#[test]
fn a_memory_read_between_publication_and_completion_keeps_the_completion() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    let site = f.exchange(b, a, 9);
    let int = f.m.int(32);
    let ty = f.m.func_ty(int, vec![]);
    let read = f.m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
    let value = f.m.call(b, read, vec![]);
    // move the read into the window
    let V::Inst(id) = value else { unreachable!() };
    let body = &mut f.m.blocks[b].body;
    body.retain(|&x| x != id);
    let at = body.iter().position(|&x| x == site.read_done).unwrap();
    body.insert(at, id);
    f.m.terminate(b, Term::Ret);
    f.bank();
    assert_eq!(f.barriers(), 2);
}

/// Runs both halves (lane 0 and lane 32) of the straight-line block `b` with a random
/// interleaving between group meetings; returns each half's loaded values in order.
fn interleave(m: &Module, b: usize, seed: u64) -> [Vec<i64>; 2] {
    let barrier = m.func_ids.get("dx.op.barrier").copied();
    let body = &m.blocks[b].body;
    let mut mem = vec![-1i64; 512];
    let mut pc = [0usize; 2];
    let mut vals: [FxHashMap<u32, i64>; 2] = Default::default();
    let mut loads: [Vec<i64>; 2] = Default::default();
    let mut waiting = [false; 2];
    let mut rng = seed | 1;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let value = |vals: &FxHashMap<u32, i64>, v: V| match v {
        V::Const(c) => match m.consts[c as usize].1 {
            Const::Int(n) => n,
            _ => panic!("constant"),
        },
        V::Inst(i) => vals[&i],
        _ => panic!("operand"),
    };
    loop {
        let runnable: Vec<usize> = (0..2).filter(|&t| !waiting[t] && pc[t] < body.len()).collect();
        if runnable.is_empty() {
            if waiting.iter().all(|&w| w) {
                waiting = [false; 2];
                continue;
            }
            assert!(pc.iter().all(|&p| p == body.len()), "a half waits alone");
            return loads;
        }
        let t = runnable[(next() % runnable.len() as u64) as usize];
        let id = body[pc[t]];
        pc[t] += 1;
        let v = match &m.insts[id as usize].op {
            Op::Call(f, args) if Some(*f) == barrier => {
                if value(&vals[t], args[1]) & 1 != 0 {
                    waiting[t] = true;
                }
                continue;
            }
            Op::Call(..) => 32 * t as i64,
            Op::Bin(Bin::Add, a, c) => value(&vals[t], *a) + value(&vals[t], *c),
            Op::Gep(_, _, idx) => value(&vals[t], idx[1]),
            Op::Store(p, x) => {
                mem[value(&vals[t], *p) as usize] = value(&vals[t], *x);
                continue;
            }
            Op::Load(p) => {
                let x = mem[value(&vals[t], *p) as usize];
                loads[t].push(x);
                x
            }
            op => panic!("not modelled: {op:?}"),
        };
        vals[t].insert(id, v);
    }
}

#[test]
fn every_interleaving_reads_each_exchange_s_own_values() {
    for dependent in [false, true] {
        for n in [2, 3, 5] {
            let mut f = chain(n, dependent);
            f.bank();
            let reference = interleave(&chain(n, dependent).m, 0, 1);
            for seed in 1..3000 {
                assert_eq!(interleave(&f.m, 0, seed), reference, "{n} exchanges, seed {seed}");
            }
        }
    }
}

#[test]
fn the_oracle_finds_a_stale_value_in_a_single_bank_without_completions() {
    // The mutant: completions gone, both "banks" the same dwords.
    let mut f = chain(3, false);
    let sites = f.sites.clone();
    let banks = Banks { lds: f.lds, base: BASE, stride: 0, count: 2, compact: None };
    f.m.bank_exchanges(&sites, &XclOutcome::default(), banks, &[]);
    assert_eq!(f.barriers(), 3);
    let reference = interleave(&chain(3, false).m, 0, 1);
    assert!((1..3000).any(|seed| interleave(&f.m, 0, seed) != reference));
}

/// Astra's counterexample: A and B in different banks, then a raw load of bank 0. Without
/// the banks it reads B; with them it would read A. Any such load leaves the module alone.
#[test]
fn a_raw_scratch_load_after_the_exchanges_gives_up() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    f.exchange(b, a, 9);
    let c = f.payload(b, 1);
    f.exchange(b, c, 9);
    let base = f.m.i32(BASE);
    let ptr = f.m.element(b, f.lds, base);
    f.m.load(b, ptr);
    f.m.terminate(b, Term::Ret);
    let before = f.m.write();
    assert_eq!(f.bank(), Banked::default());
    assert_eq!(before, f.m.write());
}

/// A read-modify-write of the scratch reads it too: the module stays as it is.
#[test]
fn a_scratch_read_modify_write_gives_up() {
    for at_end in [false, true] {
        let (mut f, b) = Fixture::new();
        let a = f.payload(b, 0);
        f.exchange(b, a, 9);
        let rmw = |f: &mut Fixture| {
            let base = f.m.i32(BASE);
            let index = f.m.bin(b, Bin::Add, base, f.lane);
            let ptr = f.m.element(b, f.lds, index);
            let one = f.m.i32(1);
            f.m.atomic(b, super::super::Rmw::Add, ptr, one);
        };
        if !at_end {
            rmw(&mut f);
        }
        let c = f.payload(b, 1);
        f.exchange(b, c, 9);
        if at_end {
            rmw(&mut f);
        }
        f.m.terminate(b, Term::Ret);
        let before = f.m.write();
        assert_eq!(f.bank(), Banked::default(), "rmw at the end: {at_end}");
        assert_eq!(before, f.m.write());
    }
}

/// A lane read through the first dword is a write and a read of every bank with its own
/// meetings: the exchange before it keeps its completion, the ones after it alternate.
#[test]
fn a_lane_read_through_the_scratch_is_its_own_exchange() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    let first = f.exchange(b, a, 9);
    let join = f.lane_read(b, first.lo);
    let c = f.payload(join, 1);
    f.exchange(join, c, 9);
    let d = f.payload(join, 2);
    f.exchange(join, d, 9);
    f.m.terminate(join, Term::Ret);
    assert_eq!(f.barriers(), 8);
    assert_eq!(f.bank(), Banked { groups: 3, removed: 2 });
    assert!(f.m.blocks[b].body.contains(&first.read_done), "A's reads come before the lane's store");
    assert_eq!(f.barriers(), 6);
}

/// A lane read without its second meeting is not the shape the lowering makes.
#[test]
fn a_lane_read_without_its_completion_gives_up() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    f.exchange(b, a, 9);
    let join = f.lane_read(b, a);
    f.m.blocks[join].body.pop();
    let c = f.payload(join, 1);
    f.exchange(join, c, 9);
    f.m.terminate(join, Term::Ret);
    let before = f.m.write();
    assert_eq!(f.bank(), Banked::default());
    assert_eq!(before, f.m.write());
}

/// Astra's counterexample: a lane read, exchanges A and B, then another access through
/// the lane read's pointers. With A in bank 0 and B in bank 1 a second load would read A
/// where the unbanked program reads B. Only the lane read's own store and load may use them.
#[test]
fn another_access_through_a_lane_read_pointer_gives_up() {
    for (through_store, load) in [(false, true), (true, true), (true, false), (false, false)] {
        let (mut f, b) = Fixture::new();
        let a = f.payload(b, 0);
        let join = f.lane_read(b, a);
        let c = f.payload(join, 1);
        f.exchange(join, c, 9);
        let d = f.payload(join, 2);
        f.exchange(join, d, 9);
        let (store, read) = f.clients[0];
        if through_store {
            // Inside the guarded block, between the pointer and its store: the only
            // place the pointer's definition reaches.
            let V::Inst(gep) = store else { unreachable!() };
            let then = (0..f.m.blocks.len()).find(|&x| f.m.blocks[x].body.contains(&gep)).unwrap();
            if load {
                f.m.load(then, store);
            } else {
                f.m.store(then, store, a);
            }
            let body = &mut f.m.blocks[then].body;
            let at = body.iter().position(|&id| id == gep).unwrap() + 1;
            let extra = body.pop().unwrap();
            body.insert(at, extra);
        } else if load {
            f.m.load(join, read);
        } else {
            f.m.store(join, read, d);
        }
        f.m.terminate(join, Term::Ret);
        let before = f.m.write();
        assert_eq!(f.bank(), Banked::default(), "through the store pointer: {through_store}, load: {load}");
        assert_eq!(before, f.m.write());
    }
}

/// A buffer store (a call with effects) before the lane read's first meeting is memory
/// the meeting must order, so the lane read is not the lowering's shape.
#[test]
fn a_memory_call_before_a_lane_read_meeting_gives_up() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    let join = f.lane_read(b, a);
    let int = f.m.int(32);
    let void = f.m.void();
    let ty = f.m.func_ty(void, vec![int; 10]);
    let raw = f.m.function("dx.op.rawBufferStore.i32", ty, None, false);
    let (opcode, zero, mask, align) = (f.m.i32(140), f.m.i32(0), f.m.i32(1), f.m.i32(4));
    f.m.call(join, raw, vec![opcode, zero, zero, zero, a, a, a, a, mask, align]);
    let call = f.m.blocks[join].body.pop().unwrap();
    f.m.blocks[join].body.insert(0, call);
    let c = f.payload(join, 1);
    f.exchange(join, c, 9);
    let d = f.payload(join, 2);
    f.exchange(join, d, 9);
    f.m.terminate(join, Term::Ret);
    let before = f.m.write();
    assert_eq!(f.bank(), Banked::default());
    assert_eq!(before, f.m.write());
}

/// The same lane read and exchanges without the extra access are banked: the refusal above
/// is the extra access alone.
#[test]
fn a_lane_read_before_two_exchanges_is_banked() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    let join = f.lane_read(b, a);
    let c = f.payload(join, 1);
    f.exchange(join, c, 9);
    let d = f.payload(join, 2);
    f.exchange(join, d, 9);
    f.m.terminate(join, Term::Ret);
    assert_eq!(f.bank(), Banked { groups: 2, removed: 2 });
}

/// A lane read whose store does not lead straight into its meeting (here a second store
/// block between them) is not the shape the lowering makes.
#[test]
fn a_lane_read_store_away_from_its_meeting_gives_up() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    let join = f.lane_read(b, a);
    let (store, _) = f.clients[0];
    let V::Inst(gep) = store else { unreachable!() };
    let then = (0..f.m.blocks.len()).find(|&x| f.m.blocks[x].body.contains(&gep)).unwrap();
    let detour = f.m.new_block();
    f.m.blocks[then].term = Some(Term::Br(detour));
    let base = f.m.i32(BASE);
    let ptr = f.m.element(detour, f.lds, base);
    f.m.store(detour, ptr, a);
    f.m.terminate(detour, Term::Br(join));
    let c = f.payload(join, 1);
    f.exchange(join, c, 9);
    let d = f.payload(join, 2);
    f.exchange(join, d, 9);
    f.m.terminate(join, Term::Ret);
    let before = f.m.write();
    assert_eq!(f.bank(), Banked::default());
    assert_eq!(before, f.m.write());
}

/// The title's bound is unsigned: `select(i < 0xffffffff, i, 0)` with `i = 128` addresses
/// the first bank, so its store is a write of every bank.
#[test]
fn a_title_bound_compares_unsigned() {
    let (mut f, b) = Fixture::new();
    let a = f.payload(b, 0);
    f.exchange(b, a, 9);
    let i = f.m.i32(BASE);
    let k = f.m.i32(0xffff_ffff);
    let inside = f.m.cmp(b, pred::IULT, i, k);
    let zero = f.m.i32(0);
    let index = f.m.select(b, inside, i, zero);
    let ptr = f.m.element(b, f.lds, index);
    f.m.store(b, ptr, a);
    let c = f.payload(b, 1);
    f.exchange(b, c, 9);
    f.m.terminate(b, Term::Ret);
    f.bank();
    assert_eq!(f.barriers(), 3, "A keeps its completion before the store into bank 0");
}
