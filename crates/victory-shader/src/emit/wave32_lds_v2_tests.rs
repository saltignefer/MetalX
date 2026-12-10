//! `VICTORY_SHADER_WAVE32_LDS_V2` (W12-220): the compact exchange banks
//! (`bitcode::xcl_banks::compact`) on hand-made scheduled-wave modules, checked by an oracle
//! that runs all 64 lanes of a console wave as two host waves of 32 (each in step, the two
//! with arbitrary skew between meetings) and compares every load with the module's before
//! the banks.
use crate::fxhash::FxHashMap;

use super::super::super::wave_xcl::{ExchangeSite, XclOutcome};
use super::super::super::{Attr, Bin, Const, Module, Op, Term, V, pred};
use super::super::{Banked, Banks};
use super::{COUNT, MEMBERS, OWN, dwords};

/// The exchange's own dwords, as `Lower` places them past the title's LDS.
const BASE: u32 = 128;

struct Fixture {
    m: Module,
    lds: V,
    lane: V,
    block: usize,
    sites: Vec<ExchangeSite>,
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
    fn new() -> Self {
        let mut m = Module::default();
        let block = m.new_block();
        let int = m.int(32);
        let array = m.array(BASE + OWN + dwords() + 1, int);
        let lds = m.global("lds", array, 3);
        let ty = m.func_ty(int, vec![]);
        let f = m.function("test.lane", ty, Some(Attr::ReadNone), false);
        let lane = m.call(block, f, vec![]);
        Fixture { m, lds, lane, block, sites: Vec::new() }
    }

    /// Each half's value for exchange `k`, the same in all its lanes (as `exchange_halves`
    /// asks): `1000 * (k + 1)` for the lower half, 32 more for the upper.
    fn payload(&mut self, k: u32) -> V {
        let (b, five) = (self.block, self.m.i32(5));
        let half = self.m.bin(b, Bin::LShr, self.lane, five);
        let upper = self.m.bin(b, Bin::Shl, half, five);
        let tag = self.m.i32(1000 * (k + 1));
        self.m.bin(b, Bin::Add, upper, tag)
    }

    /// `exchange_halves` in the scheduled per-lane layout of a 64-thread group.
    fn exchange(&mut self, mine: V) -> ExchangeSite {
        let (m, b) = (&mut self.m, self.block);
        let start = m.inst_count();
        let base = m.i32(BASE);
        let index = m.bin(b, Bin::Add, base, self.lane);
        let ptr = m.element(b, self.lds, index);
        let store = m.inst_count();
        m.store(b, ptr, mine);
        let publish = m.inst_count();
        barrier(m, b, 9);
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

    /// `n` exchanges in a row; with `batched`, their values are made first so the
    /// scheduled form's batch pass may join them (as many as it likes).
    fn chain(n: u32, batched: bool) -> Self {
        let mut f = Fixture::new();
        let values: Vec<V> =
            if batched { (0..n).map(|k| f.payload(k)).collect() } else { Vec::new() };
        for k in 0..n {
            let mine = if batched { values[k as usize] } else { f.payload(k) };
            f.exchange(mine);
        }
        f
    }

    /// A run of `runs.len()` independent batches, `runs[r]` exchanges each, kept apart by a
    /// store of the title's below the exchange (the batch pass does not join across it).
    fn batches(runs: &[u32]) -> (Self, Vec<Vec<usize>>) {
        let mut f = Fixture::new();
        let mut k = 0;
        for &n in runs {
            let values: Vec<V> = (0..n).map(|j| f.payload(k + j)).collect();
            for mine in values {
                f.exchange(mine);
            }
            k += n;
            let (b, zero) = (f.block, f.m.i32(0));
            let ptr = f.m.element(b, f.lds, zero);
            f.m.store(b, ptr, zero);
        }
        f.m.terminate(f.block, Term::Ret);
        let sites = f.sites.clone();
        let batches = f.m.batch_exchanges(&sites, 64);
        (f, batches)
    }

    fn bank(&mut self, outcome: &XclOutcome) -> Banked {
        let banks = Banks {
            lds: self.lds,
            base: BASE,
            stride: 2 * MEMBERS,
            count: COUNT,
            compact: Some(MEMBERS),
        };
        let sites = self.sites.clone();
        self.m.bank_exchanges(&sites, outcome, banks, &[])
    }

    fn barriers(&self) -> usize {
        let Some(&f) = self.m.func_ids.get("dx.op.barrier") else { return 0 };
        self.m.blocks[self.block].body.iter()
            .filter(|&&id| matches!(self.m.insts[id as usize].op, Op::Call(c, _) if c == f))
            .count()
    }
}

/// Runs block `b` of `m` as a console wave of 64 lanes in two host waves of 32: each host
/// wave runs an instruction in all its lanes at once, the two in an order `seed` picks, and
/// a barrier with the group bit waits for both. Gives every lane's loads in order, and the
/// LDS at the end.
fn run(m: &Module, b: usize, seed: u64) -> (Vec<Vec<i64>>, Vec<i64>) {
    let barrier = m.func_ids.get("dx.op.barrier").copied();
    let body = &m.blocks[b].body;
    let mut mem = vec![-1i64; (BASE + 4 * OWN) as usize];
    let mut pc = [0usize; 2];
    let mut vals: Vec<FxHashMap<u32, i64>> = vec![FxHashMap::default(); 64];
    let mut loads: Vec<Vec<i64>> = vec![Vec::new(); 64];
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
        let runnable: Vec<usize> = (0..2).filter(|&h| !waiting[h] && pc[h] < body.len()).collect();
        if runnable.is_empty() {
            if waiting.iter().all(|&w| w) {
                waiting = [false; 2];
                continue;
            }
            assert!(pc.iter().all(|&p| p == body.len()), "a host wave waits alone");
            return (loads, mem);
        }
        let h = runnable[(next() % runnable.len() as u64) as usize];
        let id = body[pc[h]];
        pc[h] += 1;
        if let Op::Call(f, args) = &m.insts[id as usize].op
            && Some(*f) == barrier
        {
            if value(&vals[32 * h], args[1]) & 1 != 0 {
                waiting[h] = true;
            }
            continue;
        }
        for lane in 32 * h..32 * h + 32 {
            let vals_l = &vals[lane];
            let v = match &m.insts[id as usize].op {
                Op::Call(..) => lane as i64,
                Op::Bin(op, a, c) => {
                    let (a, c) = (value(vals_l, *a), value(vals_l, *c));
                    match op {
                        Bin::Add => a + c,
                        Bin::Sub => a - c,
                        Bin::And => a & c,
                        Bin::LShr => a >> c,
                        Bin::Shl => a << c,
                        op => panic!("not modelled: {op:?}"),
                    }
                }
                Op::Cmp(p, a, c) => {
                    let (a, c) = (value(vals_l, *a), value(vals_l, *c));
                    i64::from(match *p {
                        pred::IULT => a < c,
                        pred::EQ => a == c,
                        p => panic!("not modelled: {p}"),
                    })
                }
                Op::Select(c, t, e) => {
                    if value(vals_l, *c) != 0 { value(vals_l, *t) } else { value(vals_l, *e) }
                }
                Op::Gep(_, _, idx) => value(vals_l, idx[1]),
                Op::Store(p, x) => {
                    mem[value(vals_l, *p) as usize] = value(vals_l, *x);
                    continue;
                }
                Op::Load(p) => {
                    let x = mem[value(vals_l, *p) as usize];
                    loads[lane].push(x);
                    x
                }
                op => panic!("not modelled: {op:?}"),
            };
            vals[lane].insert(id, v);
        }
    }
}

/// Every lane reads `(1000 * (k + 1), 1000 * (k + 1) + 32)` for exchange `k`, in every
/// interleaving, and the same as before the banks.
fn exact(before: &Module, after: &Module, b: usize, n: u32) {
    let want: Vec<i64> = (0..n).flat_map(|k| {
        let tag = 1000 * (i64::from(k) + 1);
        [tag, tag + 32]
    }).collect();
    let (reference, _) = run(before, b, 1);
    for seed in 1..400 {
        let (loads, _) = run(after, b, seed);
        for lane in 0..64 {
            assert_eq!(loads[lane], reference[lane], "lane {lane}, seed {seed}");
            assert_eq!(loads[lane], want, "lane {lane}, seed {seed}");
        }
    }
}

#[test]
fn the_switch_values() {
    use super::super::super::super::wave32_lds_v2::parse;
    for on in ["1", "all", " 1 ", "all\n"] {
        assert!(parse(Some(on)), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2")] {
        assert!(!parse(off), "{off:?}");
    }
}

#[test]
fn the_compact_banks_fit_beside_the_exchange_and_are_smaller() {
    // Three banks of two dwords per batched exchange: 48 dwords, where
    // `VICTORY_SHADER_EXCHANGE_BANKS=1` adds 128.
    assert_eq!(dwords(), 48);
    assert!(dwords() < (super::super::DEFAULT_BANKS - 1) * OWN);
    assert!(MEMBERS.is_power_of_two());
}

#[test]
fn a_straight_chain_keeps_only_its_publications_and_reads_exactly() {
    for n in [1, 2, 3, 4, 7] {
        let mut f = Fixture::chain(n, false);
        f.m.terminate(f.block, Term::Ret);
        let mut before = Fixture::chain(n, false);
        before.m.terminate(before.block, Term::Ret);
        assert_eq!(f.barriers(), 2 * n as usize);
        let banked = f.bank(&XclOutcome::default());
        assert_eq!(banked, Banked { groups: n as usize, removed: n as usize }, "{n}");
        assert_eq!(f.barriers(), n as usize);
        exact(&before.m, &f.m, f.block, n);
    }
}

#[test]
fn the_banks_leave_the_exchange_s_own_dwords_to_the_lanes_that_do_not_publish() {
    let mut f = Fixture::chain(3, false);
    f.m.terminate(f.block, Term::Ret);
    f.bank(&XclOutcome::default());
    let (_, mem) = run(&f.m, f.block, 7);
    // Lanes 0 and 32 publish in the banks; the others leave their value in their own dword.
    let first = (BASE + OWN) as usize;
    assert_eq!(mem[BASE as usize], -1);
    assert_eq!(mem[(BASE + 32) as usize], -1);
    assert_eq!(mem[(BASE + 1) as usize], 3000);
    assert_eq!(mem[(BASE + 33) as usize], 3032);
    // The chain alternates two banks (each exchange's reads reach the next one's store), so
    // bank 0 ends with exchange 2 and bank 1 with exchange 1: the lower half's value, then the
    // upper half's `MEMBERS` on. Bank 2 is unused.
    for (bank, k) in [(0usize, 2i64), (1, 1)] {
        let at = first + bank * 2 * MEMBERS as usize;
        assert_eq!(mem[at], 1000 * (k + 1));
        assert_eq!(mem[at + MEMBERS as usize], 1000 * (k + 1) + 32);
        assert!(mem[at + 1..at + MEMBERS as usize].iter().all(|&x| x == -1));
    }
    assert!(mem[first + 4 * MEMBERS as usize..first + dwords() as usize].iter().all(|&x| x == -1));
    assert!(mem[first + dwords() as usize..].iter().all(|&x| x == -1));
}

#[test]
fn batches_publish_from_their_first_lanes_and_read_exactly() {
    let (mut f, batches) = Fixture::batches(&[2, 3, 2, 4]);
    assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(), [2, 3, 2, 4]);
    let (before, _) = Fixture::batches(&[2, 3, 2, 4]);
    let outcome = XclOutcome { batches, ..Default::default() };
    let banked = f.bank(&outcome);
    assert_eq!(banked.groups, 4);
    assert_eq!(banked.removed, 4);
    assert_eq!(f.barriers(), 4);
    exact(&before.m, &f.m, f.block, 11);
}

#[test]
fn a_batch_over_the_bank_size_stays_in_the_exchange_s_own_dwords() {
    // A batch of MEMBERS + 1 after a compact one: it keeps its place (no select on its store),
    // the compact batch's lanes that do not publish wrote its dwords before it published, and
    // both completions go.
    let big = MEMBERS + 1;
    let (mut f, batches) = Fixture::batches(&[2, big]);
    assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(), [2, big as usize]);
    let (before, _) = Fixture::batches(&[2, big]);
    let outcome = XclOutcome { batches, ..Default::default() };
    let banked = f.bank(&outcome);
    assert_eq!(banked, Banked { groups: 2, removed: 2 });
    let selects = f.m.blocks[f.block].body.iter()
        .filter(|&&id| matches!(f.m.insts[id as usize].op, Op::Select(_, V::Inst(_), V::Inst(_))))
        .count();
    // the batch pass's choice of value per lane (1 + 8), the compact store's select (1)
    assert_eq!(selects, 1 + big as usize - 1 + 1);
    exact(&before.m, &f.m, f.block, 2 + big);
}

#[test]
fn a_big_batch_before_a_compact_one_keeps_its_completion() {
    // The compact batch after it writes the big batch's dwords (its lanes that do not
    // publish): the big batch keeps its completion.
    let big = MEMBERS + 2;
    let (mut f, batches) = Fixture::batches(&[big, 2]);
    let (before, _) = Fixture::batches(&[big, 2]);
    let outcome = XclOutcome { batches, ..Default::default() };
    let banked = f.bank(&outcome);
    assert_eq!(banked, Banked { groups: 2, removed: 1 });
    exact(&before.m, &f.m, f.block, big + 2);
}

#[test]
fn the_oracle_finds_a_compact_store_from_every_lane() {
    // The mutant: every lane stores in the bank (no `(t & 31) < n` select), so lane 8 of
    // bank 0 lands on the upper half's dword: a stale or foreign value.
    let mut f = Fixture::chain(2, false);
    f.m.terminate(f.block, Term::Ret);
    let mut before = Fixture::chain(2, false);
    before.m.terminate(before.block, Term::Ret);
    f.bank(&XclOutcome::default());
    let selects: Vec<u32> = f.m.blocks[f.block].body.iter().copied()
        .filter(|&id| matches!(f.m.insts[id as usize].op, Op::Select(..)))
        .collect();
    assert_eq!(selects.len(), 2);
    for id in selects {
        let Op::Select(_, moved, _) = f.m.insts[id as usize].op else { unreachable!() };
        let always = f.m.i32(1);
        f.m.insts[id as usize].op = Op::Select(always, moved, moved);
    }
    let caught = (1..400).any(|seed| {
        let (loads, _) = run(&f.m, f.block, seed);
        let (reference, _) = run(&before.m, f.block, seed);
        loads != reference
    });
    assert!(caught);
}

#[test]
fn the_switch_off_leaves_the_exchange_in_its_place() {
    // Without the compact banks (`compact: None`, the offset layout of
    // `VICTORY_SHADER_EXCHANGE_BANKS`), bank 0 is the exchange's own dwords.
    let mut f = Fixture::chain(2, false);
    f.m.terminate(f.block, Term::Ret);
    let banks = Banks { lds: f.lds, base: BASE, stride: OWN, count: 2, compact: None };
    let sites = f.sites.clone();
    f.m.bank_exchanges(&sites, &XclOutcome::default(), banks, &[]);
    let (_, mem) = run(&f.m, f.block, 3);
    assert_eq!(mem[BASE as usize], 1000);
    assert_eq!(mem[(BASE + OWN) as usize], 2000);
}

#[test]
fn wave64_opt_v2_compact_count_for_respects_32kib_budget_and_six_bank_oracle() {
    use super::{V2_MAX_COUNT, count_for};
    // Room for all 6 compact banks (6 * 16 = 96 dwords past base + 64):
    assert_eq!(count_for(128, 8192, V2_MAX_COUNT), Some(6));
    // Scales down gracefully near the 8192-dword limit (leaving 1 dword for wave ticket):
    assert_eq!(count_for(8192 - 64 - 1 - 4 * 16, 8192, V2_MAX_COUNT), Some(4));
    assert_eq!(count_for(8192 - 64 - 1 - 2 * 16, 8192, V2_MAX_COUNT), Some(2));
    // Fewer than 2 banks fit -> None:
    assert_eq!(count_for(8192 - 64 - 1 - 16, 8192, V2_MAX_COUNT), None);

    // 6-bank DSATUR compact banking on an 8-exchange chain passes the 64-lane interleaving oracle.
    crate::emit::with_wave64_opt_v2(true, || {
        let mut f = Fixture::chain(8, false);
        f.m.terminate(f.block, Term::Ret);
        let mut before = Fixture::chain(8, false);
        before.m.terminate(before.block, Term::Ret);
        let banks = Banks {
            lds: f.lds,
            base: BASE,
            stride: 2 * MEMBERS,
            count: V2_MAX_COUNT,
            compact: Some(MEMBERS),
        };
        let sites = f.sites.clone();
        let banked = f.m.bank_exchanges(&sites, &XclOutcome::default(), banks, &[]);
        assert_eq!(banked, Banked { groups: 8, removed: 8 });
        exact(&before.m, &f.m, f.block, 8);
    });
}

/// Pins Mutant #7: `window_is_clean` allows thread-private `alloca` stores under V2=1,
/// and MUST reject non-alloca (shared/LDS, global, or addrspace-0 global) stores even under V2=1.
#[test]
fn wave64_opt_v2_window_is_clean_rejects_non_alloca_stores() {
    #[derive(Clone, Copy)]
    enum StoreKind {
        PrivateAlloca,
        SharedLds,
        GlobalAddr1,
        NonAllocaAddr0,
    }
    let run_case = |v2: bool, kind: StoreKind| -> Banked {
        crate::emit::with_wave64_opt_v2(v2, || {
            let mut f = Fixture::new();
            let int = f.m.int(32);
            let priv_slot = f.m.alloca(f.block, int);
            let glob_addr1 = f.m.global("g1", int, 1);
            let glob_addr0 = f.m.global("g0", int, 0);
            let mine = f.payload(0);
            let site = f.exchange(mine);
            // Insert a store inside `[publish..finish]` right before `site.read_done`.
            let val = f.m.i32(42);
            let store_id = match kind {
                StoreKind::PrivateAlloca => {
                    let id = f.m.inst_count();
                    f.m.store(f.block, priv_slot, val);
                    id
                }
                StoreKind::SharedLds => {
                    let zero = f.m.i32(0);
                    let gep_id = f.m.inst_count();
                    let ptr = f.m.element(f.block, f.lds, zero);
                    let id = f.m.inst_count();
                    f.m.store(f.block, ptr, val);
                    // Move both gep and store right before `read_done`.
                    let body = &mut f.m.blocks[f.block].body;
                    body.retain(|&x| x != gep_id && x != id);
                    let pos = body.iter().position(|&x| x == site.read_done).unwrap();
                    body.insert(pos, gep_id);
                    body.insert(pos + 1, id);
                    f.m.terminate(f.block, Term::Ret);
                    let banks = Banks {
                        lds: f.lds,
                        base: BASE,
                        stride: 2 * MEMBERS,
                        count: COUNT,
                        compact: Some(MEMBERS),
                    };
                    let sites = f.sites.clone();
                    return f.m.bank_exchanges(&sites, &XclOutcome::default(), banks, &[]);
                }
                StoreKind::GlobalAddr1 => {
                    let id = f.m.inst_count();
                    f.m.store(f.block, glob_addr1, val);
                    id
                }
                StoreKind::NonAllocaAddr0 => {
                    let id = f.m.inst_count();
                    f.m.store(f.block, glob_addr0, val);
                    id
                }
            };
            let body = &mut f.m.blocks[f.block].body;
            body.retain(|&x| x != store_id);
            let pos = body.iter().position(|&x| x == site.read_done).unwrap();
            body.insert(pos, store_id);
            f.m.terminate(f.block, Term::Ret);
            let banks = Banks {
                lds: f.lds,
                base: BASE,
                stride: 2 * MEMBERS,
                count: COUNT,
                compact: Some(MEMBERS),
            };
            let sites = f.sites.clone();
            f.m.bank_exchanges(&sites, &XclOutcome::default(), banks, &[])
        })
    };

    // Private alloca store inside [publish..finish]: V2=0 keeps completion, V2=1 removes it.
    assert_eq!(run_case(false, StoreKind::PrivateAlloca).removed, 0);
    assert_eq!(run_case(true, StoreKind::PrivateAlloca).removed, 1);
    // Shared/LDS, global (addrspace 1), and non-alloca (addrspace 0 global) stores MUST stay rejected even with V2=1.
    assert_eq!(
        run_case(true, StoreKind::SharedLds).removed,
        0,
        "window_is_clean must reject LDS store under V2=1"
    );
    assert_eq!(
        run_case(true, StoreKind::GlobalAddr1).removed,
        0,
        "window_is_clean must reject global addrspace(1) store under V2=1"
    );
    assert_eq!(
        run_case(true, StoreKind::NonAllocaAddr0).removed,
        0,
        "window_is_clean must reject non-alloca addrspace(0) global store under V2=1"
    );
}
