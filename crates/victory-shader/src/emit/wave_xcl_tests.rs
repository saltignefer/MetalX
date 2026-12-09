use super::super::{Attr, Module, Term, V};
use super::LdsBarrier;

fn barrier(m: &mut Module, block: usize, mode: u32) -> V {
    let int = m.int(32);
    let void = m.void();
    let ty = m.func_ty(void, vec![int, int]);
    let f = m.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
    let opcode = m.i32(80);
    let mode = m.i32(mode);
    m.call(block, f, vec![opcode, mode])
}

fn contains(m: &Module, block: usize, v: V) -> bool {
    let V::Inst(id) = v else { panic!("expected instruction") };
    m.blocks[block].body.contains(&id)
}

#[test]
fn split_lds_reads_share_a_barrier_but_writes_do_not() {
    let mut m = Module::default();
    let b = m.new_block();
    let first = barrier(&mut m, b, 9);
    let second = barrier(&mut m, b, 9);
    let write = barrier(&mut m, b, 9);
    m.terminate(b, Term::Ret);
    m.elide_split_lds(&[
        LdsBarrier { id: first, read: true },
        LdsBarrier { id: second, read: true },
        LdsBarrier { id: write, read: false },
    ]);
    assert!(contains(&m, b, first));
    assert!(!contains(&m, b, second));
    assert!(contains(&m, b, write));
}

#[test]
fn fence_only_does_not_reset_lds_state() {
    let mut m = Module::default();
    let b = m.new_block();
    let first = barrier(&mut m, b, 9);
    let fence = barrier(&mut m, b, 8);
    let read = barrier(&mut m, b, 9);
    m.terminate(b, Term::Ret);
    m.elide_split_lds(&[
        LdsBarrier { id: first, read: false },
        LdsBarrier { id: fence, read: true },
        LdsBarrier { id: read, read: true },
    ]);
    assert!(contains(&m, b, first));
    assert!(contains(&m, b, fence));
    assert!(contains(&m, b, read));
}

fn exchange(m: &mut Module, b: usize, lds: V, lane: V, mine: V) -> super::ExchangeSite {
    let start = m.inst_count();
    let zero = m.i32(0);
    let upper = m.i32(32);
    let ptr = m.element(b, lds, lane);
    let store = m.inst_count();
    m.store(b, ptr, mine);
    let publish = m.inst_count();
    barrier(m, b, 9);
    let lo_ptr = m.element(b, lds, zero);
    let lo = m.load(b, lo_ptr);
    let hi_ptr = m.element(b, lds, upper);
    let hi = m.load(b, hi_ptr);
    let read_done = m.inst_count();
    barrier(m, b, 9);
    super::ExchangeSite {
        at: b, start, end: m.inst_count(), mine, lo, hi, lane,
        store, publish, read_done, lo_ptr, hi_ptr,
    }
}

fn exchange_fixture(group: u32, intervening_store: bool, dependent: bool) -> u32 {
    use super::super::Op;
    let mut m = Module::default();
    let b = m.new_block();
    let int = m.int(32);
    let array = m.array(64, int);
    let lds = m.global("scratch", array, 3);
    let lane = m.i32(0);
    let mine = m.i32(7);
    let first = exchange(&mut m, b, lds, lane, mine);
    if intervening_store {
        let ptr = m.element(b, lds, lane);
        m.store(b, ptr, mine);
    }
    let one = m.i32(1);
    let mine = if dependent { first.lo } else { mine };
    let second_mine = m.bin(b, super::super::Bin::Add, mine, one);
    let second = exchange(&mut m, b, lds, lane, second_mine);
    m.terminate(b, Term::Ret);
    m.batch_exchanges(&[first, second], group);
    let f = m.func_ids["dx.op.barrier"];
    m.blocks[b].body.iter().filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(c, _) if c == f)).count() as u32
}

#[test]
fn independent_exchanges_share_two_barriers() {
    assert_eq!(exchange_fixture(64, false, false), 2);
}

#[test]
fn a_partial_upper_half_cannot_publish_two_values() {
    assert_eq!(exchange_fixture(33, false, false), 4);
}

#[test]
fn a_store_or_dependency_prevents_batching() {
    assert_eq!(exchange_fixture(64, true, false), 4);
    assert_eq!(exchange_fixture(64, false, true), 4);
}

fn scheduled_write_fixture(enabled: bool) -> Module {
    use super::super::wave_schedule::WaveSchedule;
    use super::{TEST_XCL_WAVE_OPT, XclWaveOpt};
    let mut m = Module::default();
    let entry = m.new_block();
    let write = m.new_block();
    let read = m.new_block();
    let void = m.void();
    let ty = m.func_ty(void, vec![]);
    let f = m.function("dx.op.rawBufferStore.i32", ty, Some(Attr::NoUnwind), false);
    m.call(write, f, vec![]);
    m.terminate(entry, Term::Br(write));
    m.terminate(write, Term::Br(read));
    m.terminate(read, Term::Ret);
    let status_index = m.i32(0);
    let leader = m.bool(true);
    let previous = TEST_XCL_WAVE_OPT.replace(Some(XclWaveOpt { fence: enabled, ..Default::default() }));
    let result = m.schedule_wave64(WaveSchedule {
        body: write, entries: &[write, read], console_barriers: &Default::default(),
        status_index, leader, waves: 2, device_fence: true,
    });
    TEST_XCL_WAVE_OPT.set(previous);
    result.unwrap();
    m.assert_phi_predecessors();
    m
}

#[test]
fn dispatcher_uses_a_device_fence_only_in_a_write_round() {
    use super::super::{Const, Op};
    let m = scheduled_write_fixture(true);
    let f = m.func_ids["dx.op.barrier"];
    let modes: Vec<_> = m.blocks.iter().flat_map(|b| &b.body).filter_map(|&id| {
        let Op::Call(call, args) = &m.insts[id as usize].op else { return None };
        if *call != f { return None; }
        let V::Const(c) = args[1] else { panic!("barrier mode") };
        let Const::Int(mode) = m.consts[c as usize].1 else { panic!("barrier mode") };
        Some(mode)
    }).collect();
    assert_eq!(modes, [9, 11, 9]);
    // Only the edge leaving the writing piece carries the WROTE bit.
    let wrote = m.blocks.iter().flat_map(|b| &b.phis).filter_map(|&id| {
        let Op::Phi(args) = &m.insts[id as usize].op else { return None };
        Some(args.iter().filter(|(v, _)| matches!(v, V::Const(c)
            if matches!(m.consts[*c as usize].1, Const::Int(n) if n & (1 << 30) != 0))).count())
    }).sum::<usize>();
    assert_eq!(wrote, 1);
}

#[test]
fn a_live_exchange_keeps_the_exchange_its_value_reads() {
    let mut m = Module::default();
    let b = m.new_block();
    let int = m.int(32);
    let array = m.array(64, int);
    let lds = m.global("scratch", array, 3);
    let lane = m.i32(0);
    let mine = m.i32(7);
    let first = exchange(&mut m, b, lds, lane, mine);
    let second = exchange(&mut m, b, lds, lane, first.lo);
    let dead = exchange(&mut m, b, lds, lane, first.lo);
    let out = m.alloca(b, int);
    m.store(b, out, second.hi);
    m.terminate(b, Term::Ret);
    m.elide_dead_exchanges(&[first, second, dead]);
    assert!(contains(&m, b, V::Inst(first.store)));
    assert!(contains(&m, b, V::Inst(second.store)));
    for id in [dead.store, dead.publish, dead.read_done] {
        assert!(!contains(&m, b, V::Inst(id)));
    }
}

#[test]
fn disabled_parts_leave_the_module_byte_identical() {
    let mut m = Module::default();
    let b = m.new_block();
    let int = m.int(32);
    let array = m.array(64, int);
    let lds = m.global("scratch", array, 3);
    let lane = m.i32(0);
    let mine = m.i32(7);
    let first = exchange(&mut m, b, lds, lane, mine);
    let second = exchange(&mut m, b, lds, lane, mine);
    let read = barrier(&mut m, b, 9);
    m.terminate(b, Term::Ret);
    let before = m.write();
    m.xcl_wave_opt(&[first, second], &[LdsBarrier { id: read, read: true }], 64, Default::default());
    assert_eq!(before, m.write());
}

#[test]
fn batching_keeps_sibling_extracts_with_a_hoisted_constant_buffer_load() {
    let mut m = Module::default();
    let entry = m.new_block();
    let b = m.new_block();
    let int = m.int(32);
    let array = m.array(128, int);
    let lds = m.global("scratch", array, 3);
    let lane = m.i32(0);
    let mine = m.i32(7);
    let first = exchange(&mut m, b, lds, lane, mine);
    let ret = m.named_struct("dx.types.CBufRet.i32", vec![int; 4]);
    let ty = m.func_ty(ret, vec![]);
    let f = m.function("dx.op.cbufferLoadLegacy.i32", ty, Some(Attr::ReadOnly), false);
    let aggregate = m.call(b, f, vec![]);
    let mine = m.extract(b, aggregate, 0);
    let sibling = m.extract(b, aggregate, 1);
    let second = exchange(&mut m, b, lds, lane, mine);
    let out = m.alloca(entry, int);
    m.store(b, out, sibling);
    m.store(b, out, first.lo);
    m.store(b, out, second.lo);
    m.terminate(entry, Term::Br(b));
    m.terminate(b, Term::Ret);
    m.batch_exchanges(&[first, second], 128);
    let V::Inst(sibling) = sibling else { unreachable!() };
    let body = &m.blocks[b].body;
    assert!(body.iter().position(|&id| id == sibling).unwrap()
        < body.iter().position(|&id| id == first.store).unwrap());
    let status_index = m.i32(0);
    let leader = m.bool(true);
    m.schedule_wave64(super::super::wave_schedule::WaveSchedule {
        body: b, entries: &[b], console_barriers: &Default::default(),
        status_index, leader, waves: 2, device_fence: false,
    }).unwrap();
}

#[test]
fn wave64_opt_v2_batches_across_private_alloca_store_and_hoists_unclobbered_load() {
    use super::super::Op;
    let run = |v2: bool, clobber_same: bool| -> u32 {
        crate::emit::with_wave64_opt_v2(v2, || {
            let mut m = Module::default();
            let entry = m.new_block();
            let b = m.new_block();
            let int = m.int(32);
            let array = m.array(64, int);
            let lds = m.global("scratch", array, 3);
            let slot_a = m.alloca(entry, int);
            let slot_b = m.alloca(entry, int);
            let lane = m.i32(0);
            let mine = m.i32(7);
            m.store(entry, slot_a, mine);
            m.terminate(entry, Term::Br(b));
            let first = exchange(&mut m, b, lds, lane, mine);
            // Intervening store to a thread-private `alloca`:
            m.store(b, if clobber_same { slot_a } else { slot_b }, first.lo);
            // Second exchange's input loads from `slot_a`:
            let loaded = m.load(b, slot_a);
            let second = exchange(&mut m, b, lds, lane, loaded);
            m.store(b, slot_b, second.hi);
            m.terminate(b, Term::Ret);
            m.batch_exchanges(&[first, second], 64);
            let f = m.func_ids["dx.op.barrier"];
            m.blocks[b].body.iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(c, _) if c == f))
                .count() as u32
        })
    };
    // V2=0: private alloca store blocks batching (4 barriers).
    assert_eq!(run(false, false), 4);
    // V2=1 with disjoint allocas: batches across store and hoists unclobbered load (2 barriers).
    assert_eq!(run(true, false), 2);
    // V2=1 with store clobbering the same alloca: refuses to hoist load (4 barriers).
    assert_eq!(run(true, true), 4);

    // V2=1 with an intervening shared/LDS (addrspace 3) or global (addrspace 1) store still blocks batching.
    for addrspace in [3u32, 1u32] {
        let barriers = crate::emit::with_wave64_opt_v2(true, || {
            let mut m = Module::default();
            let b = m.new_block();
            let int = m.int(32);
            let array = m.array(64, int);
            let lds = m.global("scratch", array, 3);
            let shared = m.global("ext", int, addrspace);
            let lane = m.i32(0);
            let mine = m.i32(7);
            let first = exchange(&mut m, b, lds, lane, mine);
            m.store(b, shared, mine);
            let second = exchange(&mut m, b, lds, lane, mine);
            m.terminate(b, Term::Ret);
            m.batch_exchanges(&[first, second], 64);
            let f = m.func_ids["dx.op.barrier"];
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(c, _) if c == f))
                .count() as u32
        });
        assert_eq!(barriers, 4, "addrspace({addrspace}) store must prevent batching under V2=1");
    }
}
