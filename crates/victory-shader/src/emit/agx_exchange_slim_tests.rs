//! Unit tests for `VICTORY_SHADER_AGX_EXCHANGE_SLIM` (W12-283):
//! - Part 1 (`tg`): Wave64 `exchange_halves` scratch shrunk 64 -> 2 dwords/wave + `waveIsFirstLane` store guard
//! - Part 2 (`bcast`): Direct MSL `simd_broadcast` for wave-uniform `WaveReadLaneAt`, `simd_shuffle` kept for per-lane
//! - Part 3 (`bit`): native `extract_bits`/`insert_bits` prelude + branchless `v_alignbit_b32`/`v_alignbyte_b32`

use super::bitcode::view::{ConstView, OpView};
use super::bitcode::{Attr, Bin, Module, Term, V, pred};
use super::lower;
use crate::agx_exchange_slim::{self, Mode};
use crate::msl::{self, Addr, Binding, Location, MathMode, Options};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

fn cs_program(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

fn lower_wave32(native: &NativeProgram) -> lower::Lowered {
    lower_wave32_mode(native, false)
}

fn lower_wave32_scheduled(native: &NativeProgram) -> lower::Lowered {
    lower_wave32_mode(native, true)
}

fn lower_wave32_mode(native: &NativeProgram, scheduled: bool) -> lower::Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st0 = structure::structure_wide(&p, &crate::fxhash::FxHashSet::default()).unwrap();
    let st = if scheduled {
        let wide = st0
            .wave_any
            .iter()
            .enumerate()
            .filter_map(|(b, k)| k.is_some().then_some(b))
            .collect();
        structure::structure_wide_with_limit(&p, &wide, st0.limited).unwrap()
    } else {
        st0
    };
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    let parts = lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    let prev = lower::TEST_HOST_WAVE.replace(Some(32));
    let out = if scheduled {
        lower::lower_scheduled(&parts)
    } else {
        lower::lower_counted(&parts, false)
    }
    .unwrap();
    lower::TEST_HOST_WAVE.set(prev);
    out
}

fn msl_layout() -> Vec<Location> {
    vec![
        Location { binding: Binding::UserData, offset: 0 },
        Location { binding: Binding::TableUav(0), offset: 16 },
    ]
}

fn print_msl(module: &Module, threads: [u32; 3], opt: Options) -> String {
    let kernel = msl::with_options(opt, || msl::print(module, threads, Some(32))).expect("direct MSL");
    kernel.source(&msl_layout(), MathMode::Safe).expect("source")
}

/// Wave64 compute shader with a cross-half wave reduction inside a per-lane branch (forces
/// scheduled split-wave64). Verifies `lds_dwords` shrinks from `64*waves + ticket` to
/// `2*waves + ticket`, `simd_is_first()` guards the exchange store, and `Off` is bit-identical.
#[test]
fn part1_wave64_exchange_scratch_shrinks_and_guards_half_leader() {
    let mut body = vec![
        0x7E0E_0000, // v_mov_b32 v7, v0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz +23
    ];
    body.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    body.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);

    for (threads, want_off_exchange, want_on_exchange) in [(64u32, 64u32, 2u32), (256, 256, 8), (96, 128, 4)] {
        let native = cs_program(&body, true, threads);
        let off = agx_exchange_slim::with(Mode::Off, || lower_wave32_scheduled(&native));
        let on = agx_exchange_slim::with(Mode::All, || lower_wave32_scheduled(&native));
        let tg = agx_exchange_slim::with(Mode::Tg, || lower_wave32_scheduled(&native));

        assert_eq!(
            off.lds_dwords - on.lds_dwords,
            want_off_exchange - want_on_exchange,
            "threads={threads}: off={} on={}",
            off.lds_dwords,
            on.lds_dwords
        );
        assert_eq!(on.lds_dwords, tg.lds_dwords, "threads={threads}: tg mode matches all");
        on.module.assert_phi_predecessors();

        // Verify DXIL IR has `dx.op.waveIsFirstLane` guarding a CondBr to the LDS store,
        // reconverging at the join block BEFORE the barrier / dispatcher yield (P1-1: both MSC and Direct MSL).
        let mut found_guarded_store = false;
        for b in 0..on.module.view_block_count() {
            if let Some(Term::CondBr(V::Inst(cond_id), then_bb, join_bb)) = on.module.view_term(b)
                && matches!(on.module.view_inst(cond_id).1, OpView::Call("dx.op.waveIsFirstLane", _))
            {
                let then_has_store = on
                    .module
                    .view_body(then_bb)
                    .iter()
                    .any(|&id| matches!(on.module.view_inst(id).1, OpView::Store(..)));
                let then_has_barrier = on
                    .module
                    .view_body(then_bb)
                    .iter()
                    .any(|&id| matches!(on.module.view_inst(id).1, OpView::Call("dx.op.barrier", _)));
                let then_reconverges = matches!(on.module.view_term(then_bb), Some(Term::Br(t)) if t == join_bb);
                let join_has_barrier = on
                    .module
                    .view_body(join_bb)
                    .iter()
                    .any(|&id| matches!(on.module.view_inst(id).1, OpView::Call("dx.op.barrier", _)));
                assert!(!then_has_barrier, "barrier must never sit inside the waveIsFirstLane branch");
                if then_has_store && then_reconverges && (threads > 64 || join_has_barrier) {
                    found_guarded_store = true;
                }
            }
        }
        assert!(
            found_guarded_store,
            "threads={threads}: DXIL IR must guard slim exchange store with waveIsFirstLane CondBr reconverging before barrier"
        );

        let msl_off = agx_exchange_slim::with(Mode::Off, || print_msl(&off.module, [threads, 1, 1], Options::DEFAULT));
        let msl_on = agx_exchange_slim::with(Mode::All, || print_msl(&on.module, [threads, 1, 1], Options::DEFAULT));
        assert!(msl_on.contains("simd_is_first()"), "Direct MSL must emit simd_is_first() guard:\n{msl_on}");
        assert!(!msl_off.contains("simd_is_first()"), "Off Direct MSL must not emit simd_is_first()");
    }
}

/// Arbitrary-lane `v_readlane_b32` across halves (`lane_through_scratch`) stays valid under
/// slim 2-dword/wave scratch (it writes/reads only offset 0 of the wave's pair).
#[test]
fn part1_arbitrary_cross_half_readlane_through_scratch_preserved() {
    let body = [
        0xD760_0007, // v_readlane_b32 s7, v0, s0 (VOP3: op=0x360)
        0x0000_0100, // src0=v0 (256), src1=s0 (0)
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = cs_program(&body, true, 64);
    let off = agx_exchange_slim::with(Mode::Off, || lower_wave32(&native));
    let on = agx_exchange_slim::with(Mode::All, || lower_wave32(&native));
    // Unscheduled 64-thread split already uses 2 dwords/wave; slim preserves it cleanly.
    assert!(on.lds_dwords <= off.lds_dwords);
    assert!(on.lds_dwords >= 2);
}

/// Part 2 (`bcast`): Direct MSL emits `simd_broadcast` for wave-uniform `WaveReadLaneAt`
/// (constant, `groupId`, `waveReadLaneFirst`, uniform arithmetic) and keeps `simd_shuffle`
/// for per-lane indices (`waveGetLaneIndex`, `lane ^ 1`).
#[test]
fn part2_simd_broadcast_only_for_wave_uniform_lane_index() {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let i8t = m.int(8);
    let main_ty = m.func_ty(void, vec![]);
    let entry = m.function("main", main_ty, None, true);
    let b = m.new_block();

    let ft_read = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let f_read = m.function("dx.op.waveReadLaneAt.i32", ft_read, Some(Attr::NoUnwind), false);
    let ft_gid = m.func_ty(i32t, vec![i32t, i32t]);
    let f_gid = m.function("dx.op.groupId.i32", ft_gid, Some(Attr::ReadNone), false);
    let ft_lane = m.func_ty(i32t, vec![i32t]);
    let f_lane = m.function("dx.op.waveGetLaneIndex", ft_lane, Some(Attr::ReadNone), false);
    let ft_tid = m.func_ty(i32t, vec![i32t, i32t]);
    let f_tid = m.function("dx.op.threadId.i32", ft_tid, Some(Attr::ReadNone), false);
    let ft_first = m.func_ty(i32t, vec![i32t, i32t]);
    let f_first = m.function("dx.op.waveReadLaneFirst.i32", ft_first, Some(Attr::NoUnwind), false);

    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k5 = m.i32(5);
    let k31 = m.i32(31);
    let k93 = m.i32(93);
    let k94 = m.i32(94);
    let k111 = m.i32(111);
    let k117 = m.i32(117);
    let k118 = m.i32(118);

    let tid = m.call(b, f_tid, vec![k93, k0]);
    let gid = m.call(b, f_gid, vec![k94, k0]);
    let lane = m.call(b, f_lane, vec![k111]);
    let first = m.call(b, f_first, vec![k118, tid]);

    // Uniform 1: constant lane 5
    let u_const = m.call(b, f_read, vec![k117, tid, k5]);
    // Uniform 2: groupId & 31
    let gid_m = m.bin(b, Bin::And, gid, k31);
    let u_gid = m.call(b, f_read, vec![k117, tid, gid_m]);
    // Uniform 3: waveReadLaneFirst & 31
    let first_m = m.bin(b, Bin::And, first, k31);
    let u_first = m.call(b, f_read, vec![k117, tid, first_m]);
    // Non-uniform: lane ^ 1 (butterfly shuffle)
    let partner = m.bin(b, Bin::Xor, lane, k1);
    let nu_lane = m.call(b, f_read, vec![k117, tid, partner]);

    // Keep all 4 live via a raw UAV store to LDS
    let arr = m.array(4, i32t);
    let lds = m.global("lds", arr, 3);
    let s1 = m.bin(b, Bin::Add, u_const, u_gid);
    let s2 = m.bin(b, Bin::Add, u_first, nu_lane);
    let sum = m.bin(b, Bin::Add, s1, s2);
    let ptr = m.element(b, lds, k0);
    let _ = i8t;
    m.store(b, ptr, sum);
    m.terminate(b, Term::Ret);
    let _ = entry;

    let msl_off = agx_exchange_slim::with(Mode::Off, || print_msl(&m, [32, 1, 1], Options::DEFAULT));
    let msl_on = agx_exchange_slim::with(Mode::Bcast, || print_msl(&m, [32, 1, 1], Options::DEFAULT));

    assert_eq!(msl_off.matches("simd_broadcast(").count(), 0);
    assert_eq!(msl_off.matches("simd_shuffle(").count(), 4);

    assert_eq!(msl_on.matches("simd_broadcast(").count(), 3, "3 uniform reads must become simd_broadcast:\n{msl_on}");
    assert_eq!(msl_on.matches("simd_shuffle(").count(), 1, "1 non-uniform read must stay simd_shuffle:\n{msl_on}");
}

/// P1-2 regression: `CBV[lane & 1]` has a uniform row (0) but a lane-dependent heap handle
/// index. Direct MSL must emit `simd_shuffle` (NOT `simd_broadcast`) for it, while a uniform
/// heap handle `CBV[0]` with uniform row 0 still emits `simd_broadcast`.
#[test]
fn part2_bcast_rejects_nonuniform_cbv_handle() {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let i1t = m.int(1);
    let i8t = m.int(8);
    let i8p = m.ptr(i8t);
    let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
    let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let cbuf_ret = m.named_struct("dx.types.cbufRet.i32", vec![i32t; 4]);
    let main_ty = m.func_ty(void, vec![]);
    let _entry = m.function("main", main_ty, None, true);
    let b = m.new_block();

    let ft_read = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let f_read = m.function("dx.op.waveReadLaneAt.i32", ft_read, Some(Attr::NoUnwind), false);
    let ft_lane = m.func_ty(i32t, vec![i32t]);
    let f_lane = m.function("dx.op.waveGetLaneIndex", ft_lane, Some(Attr::ReadNone), false);
    let ft_tid = m.func_ty(i32t, vec![i32t, i32t]);
    let f_tid = m.function("dx.op.threadId.i32", ft_tid, Some(Attr::ReadNone), false);
    let ft_heap = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
    let f_heap = m.function("dx.op.createHandleFromHeap", ft_heap, Some(Attr::ReadNone), false);
    let ft_ann = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
    let f_ann = m.function("dx.op.annotateHandle", ft_ann, Some(Attr::ReadNone), false);
    let ft_cbv = m.func_ty(cbuf_ret, vec![i32t, handle_ty, i32t]);
    let f_cbv = m.function("dx.op.cbufferLoadLegacy.i32", ft_cbv, Some(Attr::ReadNone), false);

    let (k0, k1, k59, k93, k111, k117, k216, k218) = (
        m.i32(0), m.i32(1), m.i32(59), m.i32(93), m.i32(111), m.i32(117), m.i32(216), m.i32(218),
    );
    let (bfalse, btrue) = (m.bool(false), m.bool(true));
    let props_vals = [m.i32(13), m.i32(0)]; // kind 13 = CBuffer
    let props = m.aggregate(props_ty, &props_vals);

    let tid = m.call(b, f_tid, vec![k93, k0]);
    let lane = m.call(b, f_lane, vec![k111]);
    let lane_bit = m.bin(b, Bin::And, lane, k1);

    // Non-uniform handle: CBV[lane & 1], row 0
    let h_nu = m.call(b, f_heap, vec![k218, lane_bit, bfalse, btrue]);
    let ah_nu = m.call(b, f_ann, vec![k216, h_nu, props]);
    let cb_nu = m.call(b, f_cbv, vec![k59, ah_nu, k0]);
    let idx_nu = m.extract(b, cb_nu, 0);
    let r_nu = m.call(b, f_read, vec![k117, tid, idx_nu]);

    // Uniform handle: CBV[0], row 0
    let h_u = m.call(b, f_heap, vec![k218, k0, bfalse, bfalse]);
    let ah_u = m.call(b, f_ann, vec![k216, h_u, props]);
    let cb_u = m.call(b, f_cbv, vec![k59, ah_u, k0]);
    let idx_u = m.extract(b, cb_u, 0);
    let r_u = m.call(b, f_read, vec![k117, tid, idx_u]);

    let arr = m.array(4, i32t);
    let lds = m.global("lds", arr, 3);
    let sum = m.bin(b, Bin::Add, r_nu, r_u);
    let ptr = m.element(b, lds, k0);
    m.store(b, ptr, sum);
    m.terminate(b, Term::Ret);

    let msl_on = agx_exchange_slim::with(Mode::Bcast, || print_msl(&m, [32, 1, 1], Options::DEFAULT));
    assert_eq!(
        msl_on.matches("simd_broadcast(").count(),
        1,
        "only uniform CBV[0] must become simd_broadcast:\n{msl_on}"
    );
    assert_eq!(
        msl_on.matches("simd_shuffle(").count(),
        1,
        "lane-dependent CBV[lane & 1] must stay simd_shuffle:\n{msl_on}"
    );
}

/// P1-3 regression: a `WaveReadLaneFirst` defined inside a divergent loop loses wave uniformity
/// after reconvergence outside the loop (even lanes exit iter 0, odd lanes exit iter 1). Direct
/// MSL must emit `simd_shuffle` (NOT `simd_broadcast`) at the post-reconvergence use, while a
/// use inside the same loop may still use `simd_broadcast`.
#[test]
fn part2_bcast_rejects_wave_op_across_divergent_loop_exit() {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let main_ty = m.func_ty(void, vec![]);
    let _entry = m.function("main", main_ty, None, true);
    let b_entry = m.new_block();
    let b_head = m.new_block();
    let b_latch = m.new_block();
    let b_exit = m.new_block();

    let ft_read = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let f_read = m.function("dx.op.waveReadLaneAt.i32", ft_read, Some(Attr::NoUnwind), false);
    let ft_first = m.func_ty(i32t, vec![i32t, i32t]);
    let f_first = m.function("dx.op.waveReadLaneFirst.i32", ft_first, Some(Attr::NoUnwind), false);
    let ft_lane = m.func_ty(i32t, vec![i32t]);
    let f_lane = m.function("dx.op.waveGetLaneIndex", ft_lane, Some(Attr::ReadNone), false);
    let ft_tid = m.func_ty(i32t, vec![i32t, i32t]);
    let f_tid = m.function("dx.op.threadId.i32", ft_tid, Some(Attr::ReadNone), false);

    let (k0, k1, k93, k111, k117, k118) = (m.i32(0), m.i32(1), m.i32(93), m.i32(111), m.i32(117), m.i32(118));

    let tid = m.call(b_entry, f_tid, vec![k93, k0]);
    let lane = m.call(b_entry, f_lane, vec![k111]);
    let parity = m.bin(b_entry, Bin::And, lane, k1);
    m.terminate(b_entry, Term::Br(b_head));

    // Loop header: `first` is wave-uniform inside the loop, divergent across loop exit.
    let iter = m.phi(b_head, i32t);
    let first = m.call(b_head, f_first, vec![k118, iter]);
    let in_loop = m.call(b_head, f_read, vec![k117, tid, first]);
    let done = m.cmp(b_head, pred::EQ, parity, iter);
    m.terminate(b_head, Term::CondBr(done, b_exit, b_latch));

    // Latch
    let next_iter = m.bin(b_latch, Bin::Add, iter, k1);
    m.terminate(b_latch, Term::Br(b_head));
    m.set_phi(iter, vec![(k0, b_entry), (next_iter, b_latch)]);

    // Post-reconvergence exit: `first` holds 0 on even lanes, 1 on odd lanes -> NOT uniform!
    let post_loop = m.call(b_exit, f_read, vec![k117, tid, first]);
    let arr = m.array(4, i32t);
    let lds = m.global("lds", arr, 3);
    let sum = m.bin(b_exit, Bin::Add, in_loop, post_loop);
    let ptr = m.element(b_exit, lds, k0);
    m.store(b_exit, ptr, sum);
    m.terminate(b_exit, Term::Ret);

    let msl_on = agx_exchange_slim::with(Mode::Bcast, || print_msl(&m, [32, 1, 1], Options::DEFAULT));
    assert_eq!(
        msl_on.matches("simd_broadcast(").count(),
        1,
        "only the in-loop WaveReadLaneAt may become simd_broadcast:\n{msl_on}"
    );
    assert_eq!(
        msl_on.matches("simd_shuffle(").count(),
        1,
        "post-reconvergence WaveReadLaneAt after divergent loop exit must stay simd_shuffle:\n{msl_on}"
    );
}

/// Part 3 (`bit`): Direct MSL prelude emits native `extract_bits`/`insert_bits` with clamped
/// width `min(w, 32u - o)`, and `v_alignbit_b32`/`v_alignbyte_b32` emit branchless lowering.
#[test]
fn part3_native_bitfield_prelude_and_branchless_alignbit() {
    // 1. Check Direct MSL prelude (both Wide and U32, plain and lean).
    let mut m = Module::default();
    let void = m.void();
    let main_ty = m.func_ty(void, vec![]);
    let _entry = m.function("main", main_ty, None, true);
    let b = m.new_block();
    m.terminate(b, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        for lean in [false, true] {
            let opt = Options { addr, lean, ..Options::DEFAULT };
            let off = agx_exchange_slim::with(Mode::Off, || print_msl(&m, [32, 1, 1], opt));
            let on = agx_exchange_slim::with(Mode::Bit, || print_msl(&m, [32, 1, 1], opt));
            assert!(!off.contains("extract_bits("), "off must not emit extract_bits");
            assert!(!off.contains("insert_bits("), "off must not emit insert_bits");
            assert!(on.contains("extract_bits(v, o, min(w, 32u - o))"), "on must emit ubfe extract_bits");
            assert!(on.contains("extract_bits(as_type<int>(v), o, min(w, 32u - o))"), "on must emit ibfe extract_bits");
            assert!(on.contains("insert_bits(base, insert, o, min(w, 32u - o))"), "on must emit bfi insert_bits");
        }
    }

    // 2. Check v_alignbit_b32 dynamic shift eliminates icmp/select (fewer instructions) and
    //    constant shift 0 eliminates all shift ops.
    let vop3_alignbit = |dst: u32, src0: u32, src1: u32, src2: u32| -> [u32; 2] {
        // VOP3 v_alignbit_b32: op = 0x14e -> (0x35 << 26) | (0x14e << 16) | dst
        let w0 = (0x35 << 26) | (0x14e << 16) | dst;
        let w1 = src0 | (src1 << 9) | (src2 << 18);
        [w0, w1]
    };
    // Dynamic shift: v_alignbit_b32 v3, v0, v1, s0 (v0=256, v1=257, s0=0)
    let dyn_inst = vop3_alignbit(3, 256, 257, 0);
    let body_dyn = [
        0x7E02_0081, // v_mov_b32 v1, 1
        dyn_inst[0],
        dyn_inst[1],
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 3 << 8, // buffer_store_dword v3, off, s[8:11], 0
    ];
    let native_dyn = cs_program(&body_dyn, false, 32);
    let off_dyn = agx_exchange_slim::with(Mode::Off, || lower_wave32(&native_dyn));
    let on_dyn = agx_exchange_slim::with(Mode::Bit, || lower_wave32(&native_dyn));
    let off_dyn_again = agx_exchange_slim::with(Mode::Off, || lower_wave32(&native_dyn));
    assert_eq!(off_dyn.dxil, off_dyn_again.dxil, "Off must be deterministic & bit-identical");
    assert_ne!(off_dyn.dxil, on_dyn.dxil, "Bit mode must change dynamic alignbit lowering");
    assert!(
        on_dyn.module.inst_count() < off_dyn.module.inst_count(),
        "Branchless alignbit must emit fewer IR insts: on={} off={}",
        on_dyn.module.inst_count(),
        off_dyn.module.inst_count()
    );

    // Constant shift = 7 (inline const 0x87): v_alignbit_b32 v3, v0, v1, 7
    let const_inst = vop3_alignbit(3, 256, 257, 0x87);
    let body_const = [
        0x7E02_0081, // v_mov_b32 v1, 1
        const_inst[0],
        const_inst[1],
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 3 << 8,
    ];
    let native_const = cs_program(&body_const, false, 32);
    let off_const = agx_exchange_slim::with(Mode::Off, || lower_wave32(&native_const));
    let on_const = agx_exchange_slim::with(Mode::Bit, || lower_wave32(&native_const));
    assert!(
        on_const.module.inst_count() <= off_const.module.inst_count(),
        "Const alignbit must not grow IR: on={} off={}",
        on_const.module.inst_count(),
        off_const.module.inst_count()
    );
    let _ = V::Const(0);
}

/// Evaluates a pure integer SSA subgraph in `m` given bindings for leaf values (`a`, `b`, `sh`).
fn eval_u32_ir(m: &Module, v: V, env: &crate::fxhash::FxHashMap<V, u32>) -> u32 {
    if let Some(&x) = env.get(&v) {
        return x;
    }
    match v {
        V::Const(c) => match m.view_const(c).1 {
            ConstView::Int(n) => n as u32,
            other => panic!("unexpected const {other:?}"),
        },
        V::Inst(id) => match m.view_inst(id).1 {
            OpView::Bin(op, x, y) => {
                let (x, y) = (eval_u32_ir(m, x, env), eval_u32_ir(m, y, env));
                match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                    Bin::Shl => x.wrapping_shl(y & 31),
                    Bin::LShr => x.wrapping_shr(y & 31),
                    other => panic!("unexpected bin op {other:?}"),
                }
            }
            other => panic!("unexpected op {other:?} for {v:?}"),
        },
        other => panic!("unbound value {other:?}"),
    }
}

/// Emitted-IR value test for branchless `v_alignbit_b32` and `v_alignbyte_b32` (dynamic and
/// constant shifts). Evaluates the actual lowered SSA DAG against 64-bit funnel shift across
/// concrete `(a, b, sh)` vectors — kills mutating the final `Bin::Or` to `Bin::And`.
#[test]
fn part3_alignbit_and_alignbyte_emitted_ir_exact_values() {
    let vop3 = |op: u32, dst: u32, src0: u32, src1: u32, src2: u32| -> [u32; 2] {
        [(0x35 << 26) | (op << 16) | dst, src0 | (src1 << 9) | (src2 << 18)]
    };
    let find_stored_val = |m: &Module| -> V {
        for b in 0..m.view_block_count() {
            for &id in m.view_body(b) {
                if let OpView::Call("dx.op.rawBufferStore.i32", args) = m.view_inst(id).1 {
                    return args[4];
                }
            }
        }
        panic!("expected rawBufferStore.i32 in lowered module");
    };
    let collect_leaves = |m: &Module, root: V| -> Vec<V> {
        let mut out = Vec::new();
        let mut seen = crate::fxhash::FxHashSet::default();
        let mut stack = vec![root];
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let V::Inst(id) = v {
                match m.view_inst(id).1 {
                    OpView::Bin(_, x, y) => {
                        stack.push(x);
                        stack.push(y);
                    }
                    _ => out.push(v),
                }
            }
        }
        out
    };

    // Dynamic v_alignbit_b32 v3, v0, v1, s0  (v0=tid.x -> a, v1=tid.y -> b, s0=ud[0] -> sh)
    // Dynamic v_alignbyte_b32 v3, v0, v1, s0 (op 0x14f)
    for (op_name, opcode, is_byte) in [("v_alignbit_b32", 0x14eu32, false), ("v_alignbyte_b32", 0x14fu32, true)] {
        let inst = vop3(opcode, 3, 256, 257, 0); // v0, v1, s0
        let body = [
            inst[0],
            inst[1],
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | 2 << 16 | 3 << 8, // buffer_store_dword v3, off, s[8:11], 0
        ];
        let mut native = cs_program(&body, false, 32);
        native.io = StageIo::Cs(ComputeIo {
            rsrc2: (5 << 1) | (1 << 11), // enable tid.y in v1
            threads: [32, 2, 1],
        });
        let lowered = agx_exchange_slim::with(Mode::Bit, || lower_wave32(&native));
        let root = find_stored_val(&lowered.module);
        let leaves = collect_leaves(&lowered.module, root);
        // Identify which leaf is v0 (threadId 0), v1 (threadId 1), s0 (cbufferLoadLegacy extract 0)
        let mut leaf_a = None;
        let mut leaf_b = None;
        let mut leaf_sh = None;
        for &lv in &leaves {
            let V::Inst(id) = lv else { continue };
            match lowered.module.view_inst(id).1 {
                OpView::Call("dx.op.threadIdInGroup.i32" | "dx.op.threadId.i32", args) => {
                    if let Some(0) = lowered.module.int_value(args[1]) {
                        leaf_a = Some(lv);
                    } else if let Some(1) = lowered.module.int_value(args[1]) {
                        leaf_b = Some(lv);
                    }
                }
                OpView::Extract(_, 0) => leaf_sh = Some(lv),
                _ => {}
            }
        }
        let (la, lb, lsh) = (
            leaf_a.unwrap_or_else(|| panic!("{op_name}: missing a leaf in {leaves:?}")),
            leaf_b.unwrap_or_else(|| panic!("{op_name}: missing b leaf in {leaves:?}")),
            leaf_sh.unwrap_or_else(|| panic!("{op_name}: missing sh leaf in {leaves:?}")),
        );
        let a = 0x1234_5678u32;
        let b = 0x9ABC_DEF0u32;
        for sh in 0..=35u32 {
            let mut env = crate::fxhash::FxHashMap::default();
            env.insert(la, a);
            env.insert(lb, b);
            env.insert(lsh, sh);
            let got = eval_u32_ir(&lowered.module, root, &env);
            let shift = if is_byte { (sh & 3) * 8 } else { sh & 31 };
            let want = ((((a as u64) << 32) | (b as u64)) >> shift) as u32;
            assert_eq!(got, want, "{op_name} dyn sh={sh} (shift={shift}): got {got:#x} want {want:#x}");
        }
    }

    // Constant-shift v_alignbit_b32 v3, v0, v1, 7 (inline const 0x87 -> 7)
    let cinst = vop3(0x14e, 3, 256, 257, 0x87);
    let body_c = [
        cinst[0],
        cinst[1],
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 3 << 8,
    ];
    let mut native_c = cs_program(&body_c, false, 32);
    native_c.io = StageIo::Cs(ComputeIo {
        rsrc2: (5 << 1) | (1 << 11),
        threads: [32, 2, 1],
    });
    let lowered_c = agx_exchange_slim::with(Mode::Bit, || lower_wave32(&native_c));
    let root_c = find_stored_val(&lowered_c.module);
    let leaves_c = collect_leaves(&lowered_c.module, root_c);
    let (mut la, mut lb) = (None, None);
    for &lv in &leaves_c {
        let V::Inst(id) = lv else { continue };
        if let OpView::Call("dx.op.threadIdInGroup.i32" | "dx.op.threadId.i32", args) = lowered_c.module.view_inst(id).1 {
            if let Some(0) = lowered_c.module.int_value(args[1]) {
                la = Some(lv);
            } else if let Some(1) = lowered_c.module.int_value(args[1]) {
                lb = Some(lv);
            }
        }
    }
    let a = 0x1234_5678u32;
    let b = 0x9ABC_DEF0u32;
    let mut env = crate::fxhash::FxHashMap::default();
    env.insert(la.expect("a leaf"), a);
    env.insert(lb.expect("b leaf"), b);
    let got = eval_u32_ir(&lowered_c.module, root_c, &env);
    let want = ((((a as u64) << 32) | (b as u64)) >> 7) as u32;
    assert_eq!(got, want, "v_alignbit_b32 const sh=7: got {got:#x} want {want:#x}");
}

/// P1 regression (W12-283c): `prelude_tail_bit!` must share `prelude_tail_rest!()` with the
/// legacy prelude so EVERY `vm_*` helper/struct called in Direct MSL (`vm_tex`, `VTexRef`,
/// `vm_skip`, `vm_min_lod`, `vm_smp`, `VSmpRef`, `vm_smp_bias`, `vm_cas`, `vm_cas_tg`) is
/// defined under `Mode::Bit` and `Mode::All` across Wide/U32 and plain/lean.
#[test]
fn part3_bit_prelude_defines_all_called_vm_helpers() {
    let mut m = Module::default();
    let void = m.void();
    let i1t = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let f32t = m.float();
    let i8p = m.ptr(i8t);
    let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
    let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
    let main_ty = m.func_ty(void, vec![]);
    let _entry = m.function("main", main_ty, None, true);
    let b = m.new_block();

    let ft_tid = m.func_ty(i32t, vec![i32t, i32t]);
    let f_tid = m.function("dx.op.threadId.i32", ft_tid, Some(Attr::ReadNone), false);
    let ft_heap = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
    let f_heap = m.function("dx.op.createHandleFromHeap", ft_heap, Some(Attr::ReadNone), false);
    let ft_ann = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
    let f_ann = m.function("dx.op.annotateHandle", ft_ann, Some(Attr::ReadNone), false);
    let ft_sample = m.func_ty(
        res_ret,
        vec![i32t, handle_ty, handle_ty, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t],
    );
    let f_sample = m.function("dx.op.sampleLevel.f32", ft_sample, Some(Attr::ReadNone), false);
    let ft_bufload = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t]);
    let f_bufload = m.function("dx.op.bufferLoad.f32", ft_bufload, Some(Attr::ReadNone), false);
    let ft_cas = m.func_ty(i32t, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t]);
    let f_cas = m.function("dx.op.atomicCompareExchange.i32", ft_cas, Some(Attr::NoUnwind), false);

    let (k0, k3, k62, k68, k79, k93, k216, k218) = (
        m.i32(0), m.i32(3), m.i32(62), m.i32(68), m.i32(79), m.i32(93), m.i32(216), m.i32(218),
    );
    let (bfalse, btrue) = (m.bool(false), m.bool(true));
    let (iu, fu) = (m.undef(i32t), m.undef(f32t));

    let tid = m.call(b, f_tid, vec![k93, k0]);

    // 1. Sampled 2D texture + heap sampler -> vm_tex, VTexRef, vm_min_lod, vm_smp, VSmpRef, vm_smp_bias
    let tex_vals = [m.i32(2), m.i32(0x409)];
    let tex_props = m.aggregate(props_ty, &tex_vals);
    let h_tex = m.call(b, f_heap, vec![k218, tid, bfalse, bfalse]);
    let ah_tex = m.call(b, f_ann, vec![k216, h_tex, tex_props]);
    let smp_vals = [m.i32(14), m.i32(0)];
    let smp_props = m.aggregate(props_ty, &smp_vals);
    let h_smp = m.call(b, f_heap, vec![k218, k3, btrue, bfalse]);
    let ah_smp = m.call(b, f_ann, vec![k216, h_smp, smp_props]);
    let f1 = m.f32(1.0f32.to_bits());
    let f05 = m.f32(0.5f32.to_bits());
    let lod = m.f32(1.5f32.to_bits());
    let sampled = m.call(b, f_sample, vec![k62, ah_tex, ah_smp, f1, f05, fu, fu, iu, iu, iu, lod]);
    let sx = m.extract(b, sampled, 0);
    let sbits = m.cast(b, super::bitcode::Cast::Bitcast, sx, i32t);

    // 2. Typed buffer load -> vm_skip, vm_tex
    let typed_vals = [m.i32(10), m.i32(9)];
    let typed_props = m.aggregate(props_ty, &typed_vals);
    let h_typed = m.call(b, f_heap, vec![k218, tid, bfalse, bfalse]);
    let ah_typed = m.call(b, f_ann, vec![k216, h_typed, typed_props]);
    let tload = m.call(b, f_bufload, vec![k68, ah_typed, tid, iu]);
    let tx = m.extract(b, tload, 0);
    let tbits = m.cast(b, super::bitcode::Cast::Bitcast, tx, i32t);

    // 3. Threadgroup atomic CAS -> vm_cas_tg
    let arr = m.array(64, i32t);
    let lds = m.global("lds", arr, 3);
    let ptr = m.element(b, lds, k0);
    let tg_old = m.cmpxchg(b, ptr, sbits, tbits);

    // 4. Device buffer atomic CAS -> vm_cas
    let uav_vals = [m.i32(11 | 0x1000), m.i32(0)];
    let uav_props = m.aggregate(props_ty, &uav_vals);
    let h_uav = m.call(b, f_heap, vec![k218, k0, bfalse, bfalse]);
    let ah_uav = m.call(b, f_ann, vec![k216, h_uav, uav_props]);
    let _dev_old = m.call(b, f_cas, vec![k79, ah_uav, tid, iu, iu, tg_old, tbits]);
    m.terminate(b, Term::Ret);

    let extract_called_vm_helpers = |body: &str| -> std::collections::BTreeSet<String> {
        let mut called = std::collections::BTreeSet::new();
        let bytes = body.as_bytes();
        let mut i = 0;
        while i + 3 < bytes.len() {
            let at_ident_start =
                i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if at_ident_start && &bytes[i..i + 3] == b"vm_" {
                let mut j = i + 3;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                if j < bytes.len() && matches!(bytes[j], b'(' | b'<') {
                    let ident = &body[i..j];
                    if ident != "vm_main" {
                        called.insert(ident.to_string());
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
        called
    };

    for mode in [Mode::Bit, Mode::All] {
        for addr in [Addr::Wide, Addr::U32] {
            for lean in [false, true] {
                let opt = Options { addr, lean, ..Options::DEFAULT };
                let src = agx_exchange_slim::with(mode, || print_msl(&m, [32, 1, 1], opt));
                let split = src.find("kernel void ").expect("emitted MSL must contain kernel entry");
                let (prelude, body) = src.split_at(split);

                let called = extract_called_vm_helpers(body);
                for must_call in ["vm_tex", "vm_skip", "vm_min_lod", "vm_smp", "vm_smp_bias", "vm_cas", "vm_cas_tg"] {
                    assert!(
                        called.contains(must_call),
                        "test shader must exercise {must_call} (called={called:?})"
                    );
                }
                for name in &called {
                    let needle = format!("{name}(");
                    let defined = prelude.lines().any(|line| {
                        (line.contains("static inline") || line.contains("template <"))
                            && line.contains(&needle)
                    });
                    assert!(
                        defined,
                        "mode={mode:?} addr={addr:?} lean={lean}: called helper `{name}` missing from prelude!"
                    );
                }
                assert!(prelude.contains("struct VTexRef"), "mode={mode:?}: missing struct VTexRef");
                assert!(prelude.contains("struct VSmpRef"), "mode={mode:?}: missing struct VSmpRef");
            }
        }
    }
}

/// W12-308 Fix 1: `AGX_EXCHANGE_SLIM` `tg` mode must NEVER disable `wave_xcl` multi-exchange
/// barrier batching when a scheduled Wave64 shader has batchable back-to-back exchanges.
#[test]
fn part1_batchable_multi_exchange_preserves_wave_xcl_batching() {
    let mut inner = Vec::new();
    // First cross-half wave OR reduction of v7 -> s7.
    inner.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    inner.push(0xBE8E_0307); // s_mov_b32 s14, s7
    inner.push(0x4A0E_0181); // v_add_nc_u32 v7, 1, v0 (distinct input so reductions are independent)
    // Second independent cross-half wave OR reduction of v7 -> s7 (batchable with the first!).
    inner.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    inner.extend_from_slice(&[
        0x8007_0E07, // s_add_u32 s7, s7, s14
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let skip = inner.len() as u32;
    let mut body = vec![
        0x7E0E_0000, // v_mov_b32 v7, v0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | skip, // s_cbranch_execz +skip (lands on s_mov_b64 exec)
    ];
    body.extend_from_slice(&inner);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let count_barriers = |m: &Module| -> usize {
        (0..m.view_block_count())
            .flat_map(|b| m.view_body(b).iter())
            .filter(|&&id| matches!(m.view_inst(id).1, OpView::Call("dx.op.barrier", _)))
            .count()
    };
    let count_stores = |m: &Module| -> usize {
        (0..m.view_block_count())
            .flat_map(|b| m.view_body(b).iter())
            .filter(|&&id| matches!(m.view_inst(id).1, OpView::Store(..)))
            .count()
    };

    for threads in [64u32, 128] {
        let native = cs_program(&body, true, threads);
        let prev_xcl = super::bitcode::wave_xcl::TEST_XCL_WAVE_OPT.replace(Some(
            super::bitcode::wave_xcl::XclWaveOpt { lds: true, batch: false, fence: true, dead: true },
        ));
        let off_nobatch = agx_exchange_slim::with(Mode::Off, || lower_wave32_scheduled(&native));
        super::bitcode::wave_xcl::TEST_XCL_WAVE_OPT.set(prev_xcl);

        let off = agx_exchange_slim::with(Mode::Off, || lower_wave32_scheduled(&native));
        let on = agx_exchange_slim::with(Mode::All, || lower_wave32_scheduled(&native));
        let tg = agx_exchange_slim::with(Mode::Tg, || lower_wave32_scheduled(&native));
        on.module.assert_phi_predecessors();
        tg.module.assert_phi_predecessors();
        let b_nobatch = count_barriers(&off_nobatch.module);
        let b_off = count_barriers(&off.module);
        let b_on = count_barriers(&on.module);
        let b_tg = count_barriers(&tg.module);
        let s_nobatch = count_stores(&off_nobatch.module);
        let s_off = count_stores(&off.module);
        let s_on = count_stores(&on.module);
        if threads == 64 {
            assert!(
                b_off < b_nobatch,
                "threads=64: test must genuinely exercise wave_xcl batching ({b_off} vs unbatched {b_nobatch})"
            );
        }
        assert!(
            s_off < s_nobatch,
            "threads={threads}: test must exercise wave_xcl batching ({s_off} vs unbatched {s_nobatch} stores)"
        );
        assert!(
            s_on <= s_off,
            "threads={threads}: AGX_EXCHANGE_SLIM=1 broke wave_xcl batching ({s_off} -> {s_on} stores)"
        );
        assert!(
            b_on <= b_off,
            "threads={threads}: AGX_EXCHANGE_SLIM=1 increased barriers {b_off} -> {b_on}"
        );
        assert_eq!(b_tg, b_on, "threads={threads}: tg and all barrier counts must match");
        // Must have fallen back to per-lane scratch (64 dwords/wave, no simd_is_first() guard)
        // so batched exchanges never overwrite each other in 2-dword slim scratch.
        assert_eq!(
            on.lds_dwords, off.lds_dwords,
            "threads={threads}: batched shader must fall back to per-lane exchange scratch"
        );
        let msl_on = agx_exchange_slim::with(Mode::All, || print_msl(&on.module, [threads, 1, 1], Options::DEFAULT));
        assert!(
            !msl_on.contains("simd_is_first()"),
            "threads={threads}: batched per-lane exchange must not keep simd_is_first() guard:\n{msl_on}"
        );
    }
}
