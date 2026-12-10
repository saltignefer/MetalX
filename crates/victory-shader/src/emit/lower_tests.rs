//! Tests of `lower` (moved out of lower.rs to keep it under the size limit).

use super::{
    Lower, LowerMode, Lowered, Numeric, Parts, TEST_F16_NEAREST, TEST_NATIVE_F16, Val, buffer_format, flags, half_shift, lower,
    native_f16_choice, vertex_fetch_channels,
};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn loops_sharing_a_latch() {
    let words = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBE95_0380, // s_mov_b32 s21, 0
        0xBF82_0003, // jump to the outer header
        0x8016_8116, // latch: s_add_u32 s22, s22, 1
        0xBF0A_8316, // s_cmp_lt_u32 s22, 3
        0xBF85_0004, // jump back to inner header or fall through to outer header
        0x8014_8114, // outer: s_add_u32 s20, s20, 1
        0xBF08_8214, // s_cmp_gt_u32 s20, 2
        0xBF85_0003, // exit both loops
        0xBE96_0380, // s_mov_b32 s22, 0
        0x8015_8115, // inner: s_add_u32 s21, s21, 1
        0xBF82_FFF7, // jump to the shared latch
        0x7E04_0215, // v_mov_b32 v2, s21
        0xD834_0000, 0x0000_0201, // ds_write_b32 v1, v2
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15, threads: [64, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let previous = super::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower_compute(&native);
    super::TEST_HOST_WAVE.set(previous);
    let lowered = lowered.expect("two nested loops with one latch");
    assert_eq!(lowered.wave_size, Some(32));
    assert!(crate::Container::parse(&lowered.dxil).is_ok());
    lowered.module.assert_phi_predecessors();
}

#[test]
fn a_halves_exchange_borrows_a_full_lds() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0x7E06_020C, // v_mov_b32 v3, s12
        0xD834_0000, 0x0000_0301, // ds_write_b32 v1, v3
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 64 << 15, threads: [1024, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let previous = super::TEST_HOST_WAVE.replace(Some(32));
    // (the scheduled form without `VICTORY_SHADER_XCL_WAVE_OPT`, which is on by default)
    let xcl = crate::emit::bitcode::wave_xcl::TEST_XCL_WAVE_OPT.replace(Some(Default::default()));
    let lowered = lower_compute_with(&native, super::lower_scheduled);
    crate::emit::bitcode::wave_xcl::TEST_XCL_WAVE_OPT.set(xcl);
    super::TEST_HOST_WAVE.set(previous);
    let lowered = lowered.expect("a full 32 KiB of LDS");
    assert_eq!(lowered.wave_size, Some(32));
    assert_eq!(lowered.lds_dwords, 8192);
    let counts = lowered.module.census().counts;
    let instructions = |kind| {
        let index = super::super::bitcode::census::KINDS.iter().position(|&k| k == kind).unwrap();
        counts[index]
    };
    // Two LDS access fences, the original barrier, and five for the exchange.
    assert_eq!(instructions("barrier"), 8);
    assert_eq!(instructions("lds_store"), 4, "two program stores, exchange, restore");
    assert_eq!(instructions("lds_load"), 3, "two exchange reads and one save");
}

#[test]
fn alike_reads_in_a_region() {
    let run = |inside: bool| {
        let mut words = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD765_0007, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
            0x7E04_0280, // v_mov_b32 v2, 0
        ];
        let make_alike = 0x7E08_02AA; // v_mov_b32 v4, 42
        if !inside {
            words.push(make_alike);
        }
        words.extend([
            0x3606_00BE, // v_and_b32 v3, 62, v0
            0x7D84_06A8, // v_cmp_eq_u32 vcc, 40, v3
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        ]);
        if inside {
            words.push(make_alike);
        }
        words.push(0x7E20_0504); // v_readfirstlane_b32 s16, v4
        let consume = 0x7E04_0210; // v_mov_b32 v2, s16
        if inside {
            words.push(consume);
        }
        words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        if !inside {
            words.push(consume);
        }
        words.extend([0xD834_0000, 0x0000_0201, S_ENDPGM]); // ds_write_b32 v1, v2
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15, threads: [64, 1, 1] }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let previous = super::TEST_HOST_WAVE.replace(Some(32));
        let lowered = lower_compute(&native);
        super::TEST_HOST_WAVE.set(previous);
        let lowered = lowered.expect("a first-lane read with only lanes 40 and 41 in EXEC");
        assert_eq!(lowered.wave_size, Some(32));
        let index = super::super::bitcode::census::KINDS.iter().position(|&k| k == "lds_load").unwrap();
        lowered.module.census().counts[index]
    };
    assert_eq!(run(true), 0, "only the active half sees the result");
    assert_eq!(run(false), 4, "exchange both halves' presence bits and values");
}

#[test]
fn each_console_thread_of_a_tiled_wave32_group_is_assigned_once() {
    use super::super::bitcode::thread_ticket_tests::entry_values;

    let run = |threads, waves: &[(u32, Vec<u32>)], enabled, lds_blocks: u32| {
        let words = [0xD765_0003, 0x0001_007E, S_ENDPGM]; // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (lds_blocks << 15) | (1 << 11),
                threads,
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let parts = Parts {
            native: &native,
            p: &p,
            st: &st,
            res: &res,
            io: &io,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let bad = Default::default();
        let previous = super::TEST_THREAD_TICKET.replace(Some(enabled));
        let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
        super::TEST_THREAD_TICKET.set(previous);
        let ids = [0, 1].map(|c| match lower.thread_id(c) {
            Val::I32(v) => v,
            _ => panic!("missing thread ID component {c}"),
        });
        let mut writes = vec![0; (threads[0] * threads[1]) as usize];
        for [x, y] in entry_values(&lower.s.m, lower.s.entry, waves, ids, lower.s.lds_dwords) {
            writes[(y * threads[0] + x) as usize] += 1;
        }
        (writes, lower.s.lds_dwords * 4)
    };

    // 16x2 tiles put both first lanes in row 0. The shader writes to y * 32 + x.
    let tiled = [(0, (0..16).chain(32..48).collect()), (0, (16..32).chain(48..64).collect())];
    assert_eq!(run([32, 2, 1], &tiled, true, 0), (vec![1; 64], 4));
    let legacy_writes: Vec<_> = [2; 32].into_iter().chain([0; 32]).collect();
    assert_eq!(run([32, 2, 1], &tiled, false, 0), (legacy_writes.clone(), 0));
    assert_eq!(run([32, 2, 1], &tiled, true, 63), (vec![1; 64], 63 * 512 + 4));
    assert_eq!(run([32, 2, 1], &tiled, true, 64), (legacy_writes, 32 * 1024));
    assert_eq!(run([8, 4, 1], &[(0, (0..32).collect())], true, 0), (vec![1; 32], 0));
    let linear = [(0, (0..32).collect()), (0, (32..64).collect())];
    assert_eq!(run([64, 1, 1], &linear, true, 0), (vec![1; 64], 0));

    // The partial wave arrives first and its first active lane is lane 8.
    let partial_first = [(8, (24..32).collect()), (0, (0..24).chain(32..40).collect())];
    assert_eq!(run([20, 2, 1], &partial_first, true, 0), (vec![1; 40], 4));
}

/// A primitive export's corners are 9-bit vertex indices, each with the
/// console's edge flag above it (bits 9, 19 and 29), which is no part of the
/// index: a flagged corner read as ten bits named vertex 512 or more, past
/// any mesh program's vertices, and the triangle was culled.
#[test]
fn primitive_export_indices_drop_the_edge_flags() {
    use super::super::bitcode::const_eval_tests::constant_bits;
    use crate::native::MeshIo;
    use super::super::container::SigElement;
    const EDGE_FLAGS: u32 = 1 << 9 | 1 << 19 | 1 << 29;
    const CULL: u32 = 1 << 31;
    let corners = |a: u32, b: u32, c: u32| a | b << 10 | c << 20;
    let indices = |prim: u32| -> [u32; 3] {
        let words = [
            0x7E12_02FF, prim, // v_mov_b32 v9, prim
            0xF800_0941, 0x0000_0009, // exp prim v9, off, off, off done
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0xF800_08CF, 0x0707_0707, // exp pos0 v7, v7, v7, v7 done
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let lowered = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            res: &res,
            io: &io,
            inputs: vec![],
            outputs: vec![position],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
        // Every primitive culled first, then the lane's export.
        let emits = lowered.module.calls("dx.op.emitIndices");
        assert_eq!(emits.len(), 2, "{prim:#x}");
        // (the opcode, the primitive, its three corners)
        std::array::from_fn(|k| constant_bits(&lowered.module, emits[1].1[2 + k]) as u32)
    };
    for (prim, expected) in [
        (corners(0, 1, 2), [0, 1, 2]),
        (corners(0, 1, 2) | EDGE_FLAGS, [0, 1, 2]),
        (corners(31, 30, 29) | EDGE_FLAGS, [31, 30, 29]),
        (corners(3, 4, 5) | 1 << 9, [3, 4, 5]),
        // Culled: bit 31, or a corner past the vertices the lanes write.
        (corners(0, 1, 2) | EDGE_FLAGS | CULL, [0, 0, 0]),
        (corners(0, 1, 32), [0, 0, 0]),
        (corners(0, 1, 32) | EDGE_FLAGS, [0, 0, 0]),
    ] {
        assert_eq!(indices(prim), expected, "prim {prim:#010x}");
    }
}

#[test]
fn a_wave64_mesh_programs_first_lane_read_is_its_console_waves() {
    use crate::native::{MeshIo, Usage, VsOutput};
    use super::super::container::SigElement;

    let words = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7E28_0501, // v_readfirstlane_b32 s20, v1
        0x7E0C_0214, // v_mov_b32 v6, s20
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0xF800_020F, 0x0707_0706, // exp param0 v6, v7, v7, v7
        0x7E12_02FF, 0x0020_0400, // v_mov_b32 v9, 0x200400
        0xF800_0941, 0x0000_0009, // exp prim v9, off, off, off done
        0xF800_08CF, 0x0707_0707, // exp pos0 v7, v7, v7, v7 done
        S_ENDPGM,
    ];
    let emit = |wave64, threads, host_wave| {
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![VsOutput {
                    usage: Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: false,
                    pack2: false,
                }],
                clip_cntl: 0,
                threads,
                max_vertices: threads,
                max_primitives: threads,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let element = |name: &str, kind, row| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let old = super::TEST_HOST_WAVE.replace(Some(host_wave));
        let lowered = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            res: &res,
            io: &io,
            inputs: vec![],
            outputs: vec![element("SV_Position", 3, 0), element("TEXCOORD", 0, 1)],
            prims: vec![],
            mesh_stride: 0,
        });
        super::TEST_HOST_WAVE.set(old);
        lowered.unwrap()
    };

    for (wave64, threads, host_wave, slots) in [
        (true, 64, 32, 4),
        (true, 65, 32, 8),
        (true, 32, 32, 0),
        (true, 64, 64, 0),
        (false, 64, 32, 0),
    ] {
        let lowered = emit(wave64, threads, host_wave);
        assert_eq!(lowered.lds_dwords, slots);
        assert_eq!(lowered.module.calls("dx.op.barrier").len(), if slots == 0 { 0 } else { 2 });
    }
}

/// A wave64 mesh program of 64 lanes on host waves of 32: `body`, then `v_readfirstlane_b32
/// s20, v1` and exports of s20; the LDS dwords and group barriers its lowering takes with
/// `VICTORY_SHADER_MESH_ALIKE` as `on`.
fn mesh_first_lane_cost(body: &[u32], on: bool) -> (u32, usize) {
    let words: Vec<u32> = [
        body,
        &[
            0x7E28_0501, // v_readfirstlane_b32 s20, v1
            0x7E02_0214, // v_mov_b32 v1, s20
        ],
    ]
    .concat();
    let old = super::TEST_HOST_WAVE.replace(Some(32));
    let was = super::mesh_alike::TEST_ON.replace(Some(on));
    let lowered = mesh(&words);
    super::mesh_alike::TEST_ON.set(was);
    super::TEST_HOST_WAVE.set(old);
    let lowered = lowered.unwrap();
    (lowered.lds_dwords, lowered.module.calls("dx.op.barrier").len())
}

#[test]
fn mesh_alike_skips_the_exchange_only_for_a_value_both_halves_hold_alike() {
    let constant = [0x7E02_02FF, 0x0000_0007]; // v_mov_b32 v1, 7
    let from_user = [0x7E02_0231, 0x0602_0230]; // v_mov_b32 v1, s49; v_add_f32 v1, s48, v1
    assert_eq!(mesh_first_lane_cost(&constant, false), (4, 2), "the exchange without the switch");
    assert_eq!(mesh_first_lane_cost(&constant, true), (0, 0));
    assert_eq!(mesh_first_lane_cost(&from_user, true), (0, 0), "the scalars the group starts with agree");
    let own = [0xD765_0001, 0x0001_00C1]; // v_mbcnt_lo_u32_b32 v1, -1, 0
    assert_eq!(mesh_first_lane_cost(&own, true), (4, 2), "the lane's own");
    // v_readfirstlane_b32 s4, v0 (exchanged); v_mov_b32 v1, s4: one exchange, not two.
    let after_exchange = [0x7E08_0500, 0x7E02_0204];
    assert_eq!(mesh_first_lane_cost(&after_exchange, false), (4, 4));
    assert_eq!(mesh_first_lane_cost(&after_exchange, true), (4, 2));
}

/// What the exchange of `v_readfirstlane_b32 s20, v1` costs (LDS dwords, group barriers) with
/// the switch off and on.
fn mesh_alike_costs(body: &[u32]) -> [(u32, usize); 2] {
    [mesh_first_lane_cost(body, false), mesh_first_lane_cost(body, true)]
}

/// A uniform branch on user SGPR s48 around `v_readfirstlane_b32 s4, v0`: that read is not run
/// once, so it is each host half's own first lane and nothing exchanges it.
const HALF_OWN_S4: [u32; 4] = [
    0xBE84_0380, // s_mov_b32 s4, 0
    0xBF06_8030, // s_cmp_eq_u32 s48, 0
    0xBF85_0001, // s_cbranch_scc1 +1
    0x7E08_0500, // v_readfirstlane_b32 s4, v0
];

#[test]
fn mesh_alike_keeps_the_exchange_of_a_value_made_of_a_halfs_own_scalar() {
    const KEPT: [(u32, usize); 2] = [(4, 2), (4, 2)];
    // `tainted`: v1 is s4, joined from a half's own first lane.
    let inner_read = [&HALF_OWN_S4[..], &[0x7E02_0204]].concat(); // v_mov_b32 v1, s4
    assert_eq!(mesh_alike_costs(&inner_read), KEPT, "inner_read");
    // `split`: a branch on that scalar; v1 joins two constants past it.
    let split = [
        &HALF_OWN_S4[..],
        &[
            0xBF06_8004, // s_cmp_eq_u32 s4, 0
            0xBF85_0002, // s_cbranch_scc1 +2
            0x7E02_028B, // v_mov_b32 v1, 11
            0xBF82_0001, // s_branch +1
            0x7E02_028C, // v_mov_b32 v1, 12
        ],
    ]
    .concat();
    assert_eq!(mesh_alike_costs(&split), KEPT, "split");
    // `tainted`: a select by a compare of that scalar, read as VCC's value.
    let vcc_select = [
        &HALF_OWN_S4[..],
        &[
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0404, // v_cmp_eq_u32 vcc, s4, v2
            0x7E06_028C, // v_mov_b32 v3, 12
            0x7E08_028D, // v_mov_b32 v4, 13
            0xD501_0001, 0x01AA_0903, // v_cndmask_b32 v1, v3, v4, vcc
        ],
    ]
    .concat();
    assert_eq!(mesh_alike_costs(&vcc_select), KEPT, "vcc_select");
    // The same select by a copy of the EXEC that compare narrowed, once EXEC is whole again:
    // the copy's bit tests the half's own scalar.
    let exec_copy = [
        &HALF_OWN_S4[..],
        &[
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0404, // v_cmp_eq_u32 vcc, s4, v2
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBE8A_047E, // s_mov_b64 s[10:11], exec
            0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
            0x7E06_028C, // v_mov_b32 v3, 12
            0x7E08_028D, // v_mov_b32 v4, 13
            0xD501_0001, 0x002A_0903, // v_cndmask_b32 v1, v3, v4, s[10:11]
        ],
    ]
    .concat();
    assert_eq!(mesh_alike_costs(&exec_copy), KEPT, "exec_copy");
}

#[test]
fn mesh_alike_keeps_the_exchange_of_a_scalar_joined_past_a_lane_branch() {
    // Each host thread holds its own s4: 1 in lane 0, 0 elsewhere. Thread 0 reads 1 and
    // thread 32 reads 0, where the console's first lane reads 1 in both halves.
    let lane_join = [
        0xBE84_0380, // s_mov_b32 s4, 0
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0xBE84_0381, // s_mov_b32 s4, 1
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        0x7E02_0204, // v_mov_b32 v1, s4
    ];
    assert_eq!(mesh_alike_costs(&lane_join), [(4, 2), (4, 2)]);
}

#[test]
fn mesh_alike_skips_the_exchange_past_a_branch_both_halves_take_alike() {
    // A branch on a user SGPR; v1 joins two constants past it.
    let user_branch = [
        0xBF06_8030, // s_cmp_eq_u32 s48, 0
        0xBF85_0002, // s_cbranch_scc1 +2
        0x7E02_028B, // v_mov_b32 v1, 11
        0xBF82_0001, // s_branch +1
        0x7E02_028C, // v_mov_b32 v1, 12
    ];
    assert_eq!(mesh_alike_costs(&user_branch), [(4, 2), (0, 0)]);
}

/// Whether [`super::mesh_alike::reads`] names the value the last instruction writes to v1, of
/// a one-block wave64 mesh program every lane runs. (A lane mask read as data does not lower in
/// [`mesh`].)
fn mesh_halves_hold_alike(words: &[u32]) -> bool {
    let code: Vec<_> = words.iter().copied().chain([S_ENDPGM]).flat_map(u32::to_le_bytes).collect();
    let p = ir::build(&code, true, 8).unwrap();
    let st = structure::structure(&p).unwrap();
    let v1 = p.blocks[0].insts.iter().rev().find_map(|inst| inst.write(ir::Reg::V(1))).unwrap();
    let was = super::mesh_alike::TEST_ON.replace(Some(true));
    let same = super::mesh_alike::reads(&p, &st, Some(&[true]), |_| true);
    super::mesh_alike::TEST_ON.set(was);
    same.contains(&v1)
}

#[test]
fn mesh_alike_takes_a_number_of_a_lane_mask_as_each_halfs_own() {
    // A compare of alike values: its bit is the same in every lane.
    const EVEN_VCC: [u32; 2] = [
        0x7E04_028B, // v_mov_b32 v2, 11
        0x7D84_048B, // v_cmp_eq_u32 vcc, 11, v2
    ];
    const V1_S4: u32 = 0x7E02_0204; // v_mov_b32 v1, s4
    let with = |ops: &[u32]| [&EVEN_VCC[..], ops, &[V1_S4]].concat();
    assert!(mesh_halves_hold_alike(&with(&[0xBE84_0380])), "s_mov_b32 s4, 0");
    // `HALF_MADE`: 64 lanes on the console, 32 in each half.
    assert!(!mesh_halves_hold_alike(&with(&[0xBE84_106A])), "s_bcnt1_i32_b64 s4, vcc");
    assert!(!mesh_halves_hold_alike(&with(&[0xBE84_146A])), "s_ff1_i32_b64 s4, vcc");
    // `even`: "does a lane hold vcc" (SCC) agrees when its bit is the same in every lane.
    let any = [0x8786_6A6A, 0x8504_8081]; // s_and_b64 s[6:7], vcc, vcc; s_cselect_b32 s4, 1, 0
    assert!(mesh_halves_hold_alike(&with(&any)), "any lane of an even mask");
    let uneven = [0x7D84_0080, any[0], any[1], V1_S4]; // v_cmp_eq_u32 vcc, 0, v0
    assert!(!mesh_halves_hold_alike(&uneven), "any lane of a lane's own mask");
}

fn last_valu_is_uniform(words: &[u32], reg: u8) -> bool {
    let code: Vec<_> = words.iter().copied().chain([S_ENDPGM]).flat_map(u32::to_le_bytes).collect();
    let p = ir::build(&code, true, 8).unwrap();
    let st = structure::structure(&p).unwrap();
    let result = p.blocks[0].insts.iter().rev().find_map(|inst| inst.write(ir::Reg::V(reg))).unwrap();
    super::lane_uniform(&p, &st, &[true]).contains(&result)
}

#[test]
fn a_swap_also_depends_on_its_old_destination() {
    let words = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E00_CB01, // v_swap_b32 v0, v1
    ];
    assert!(!last_valu_is_uniform(&words, 1));
    assert!(last_valu_is_uniform(&[0x7E00_0281, words[0], words[1]], 1)); // v0 starts at 1
}

#[test]
fn an_accumulator_also_depends_on_its_old_destination() {
    let words = [
        0x7E02_02F2, // v_mov_b32 v1, 1.0
        0x5600_02F2, // v_fmac_f32 v0, 1.0, v1
    ];
    assert!(!last_valu_is_uniform(&words, 0));
    assert!(last_valu_is_uniform(&[0x7E00_0280, words[0], words[1]], 0)); // v0 starts at 0
}

#[test]
fn a_whole_register_write_ignores_the_retained_destination() {
    assert!(last_valu_is_uniform(&[
        0x7E00_0281, // v_mov_b32 v0, 1
        0x7E02_0300, // v_mov_b32 v1, v0
    ], 1));
}

#[test]
fn a_half_register_write_depends_on_the_other_half() {
    let convert = 0x7E02_14F2; // v_cvt_f16_f32 v1, 1.0
    assert!(!last_valu_is_uniform(&[convert], 1));
    assert!(last_valu_is_uniform(&[0x7E02_0280, convert], 1)); // v1 starts at 0
}

#[test]
fn a_conditional_select_needs_a_uniform_predicate() {
    for (predicate, uniform) in [
        (vec![0xBEEA_04FF, 0x5555_5555], false), // s_mov_b64 vcc, 0x55555555
        (vec![0x7D84_0080], false), // v_cmp_eq_u32 vcc, 0, v0
        (vec![0x7D84_0480], true), // v_cmp_eq_u32 vcc, 0, v2
    ] {
        let mut words = vec![0x7E04_028B]; // v_mov_b32 v2, 11
        words.extend(predicate);
        words.push(0x0202_0480); // v_cndmask_b32 v1, 0, v2, vcc
        assert_eq!(last_valu_is_uniform(&words, 1), uniform, "{words:08x?}");
    }
}

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

/// The packed pedestrian layouts of the title: an element
/// behind another one in its register follows in the first parameter
/// with a dword left, and is not a half of its register's row.
#[test]
fn packed_elements_behind_another_take_the_first_free_dword() {
    use super::super::container::SigElement;
    use super::packed_half;
    let element = |index, row, col, cols| SigElement {
        name: "TEXCOORD".into(),
        index,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: true,
    };
    // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
    // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
    // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
    let sig = vec![
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
        element(6, 4, 3, 1),
        element(3, 5, 0, 4),
        element(5, 6, 0, 4),
        element(7, 7, 0, 2),
        element(9, 9, 0, 3),
        element(11, 10, 0, 3),
        element(15, 12, 0, 4),
    ];
    let packs = [
        (2, Some(3)),
        (4, Some(5)),
        (6, Some(7)),
        (9, Some(10)),
        (12, None),
    ];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
    assert_eq!(at(4, 2), Some((4, 2)));
    assert_eq!(at(4, 3), None);
    assert_eq!(at(4, 4), Some((5, 0)));
    assert_eq!(at(4, 7), Some((5, 3)));
    // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
    assert_eq!(at(6, 3), Some((6, 3)));
    assert_eq!(at(6, 5), Some((7, 1)));
    assert_eq!(at(6, 6), Some((4, 3)));
    assert_eq!(at(6, 7), None);
    // Parameters without such an element are as before.
    assert_eq!(at(9, 3), None);
    assert_eq!(at(9, 4), Some((10, 0)));
    assert_eq!(at(12, 3), Some((12, 3)));
    assert_eq!(at(12, 4), None);
    // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
    // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
    // TEXCOORD7.
    let sig = vec![
        element(0, 1, 0, 2),
        element(7, 1, 2, 2),
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
    ];
    let packs = [(3, Some(4)), (1, Some(2))];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    assert_eq!(at(1, 1), Some((1, 1)));
    assert_eq!(at(1, 2), Some((2, 0)));
    assert_eq!(at(1, 5), Some((2, 3)));
    assert_eq!(at(1, 6), Some((1, 2)));
    assert_eq!(at(1, 7), Some((1, 3)));
    assert_eq!(at(3, 6), Some((4, 2)));
    assert_eq!(at(3, 7), None);
    // A row no element holds gives nothing, as before.
    assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
        float_mode: None,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
        float_mode: None,
    };
    lower_compute(&native)
}

fn lower_compute(native: &NativeProgram) -> Result<Lowered, crate::ShaderError> {
    lower_compute_with(native, lower)
}

fn lower_compute_with(
    native: &NativeProgram,
    emit: fn(&Parts<'_>) -> Result<Lowered, crate::ShaderError>,
) -> Result<Lowered, crate::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native).unwrap();
    emit(&Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

/// A face program (`emit::LDS_PAST_HEADER`) addresses LDS past its header's size: the host
/// array holds the whole 32 KiB for it, every other program keeps its header's size.
#[test]
fn a_program_past_its_lds_header_gets_the_whole_host_array() {
    let words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD834_0000, 0x0000_0301, // ds_write_b32 v1, v3
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15, threads: [32, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let dwords = |past| {
        crate::emit::with_lds_past_header(past, || lower_compute(&native))
            .expect("an LDS store")
            .lds_dwords
    };
    assert_eq!(dwords(false), 128);
    assert_eq!(dwords(true), 8192);
    assert!(!crate::emit::lds_past_header(), "the thread's choice is put back");
    assert!(crate::emit::lds_past_header_for("e4a7e088c7780ce8f00d"));
    assert!(!crate::emit::lds_past_header_for("0123456789abcdef"));
}

/// A straight-line wave64 program of 96 threads with a 512-byte LDS header: every thread
/// stores its ID at dword 128 (past the header), the halves exchange a lane mask's bit count,
/// then each thread adds dword 128 to that count and stores it at its own dword.
fn guest_word_across_an_exchange() -> NativeProgram {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD834_0200, 0x0000_0002, // ds_write_b32 v2, v0 offset:512
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0xD8D8_0200, 0x0400_0002, // ds_read_b32 v4, v2 offset:512
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A06_080C, // v_add_nc_u32 v3, s12, v4
        0xD834_0000, 0x0000_0301, // ds_write_b32 v1, v3
        S_ENDPGM,
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15, threads: [96, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    }
}

/// A face program (`emit::LDS_PAST_HEADER`) addresses every dword of the host array, so the
/// lane exchange's scratch cannot follow its header (it would overwrite the program's dword
/// 128 of a 512-byte header): it borrows the first dwords, one a thread, and puts them back.
#[test]
fn a_face_programs_exchange_borrows_the_dwords_it_overlaps() {
    crate::agx_exchange_slim::with(crate::agx_exchange_slim::Mode::Off, || {
        let native = guest_word_across_an_exchange();
        for scheduled in [true, false] {
            let place = |past| {
                crate::emit::with_lds_past_header(past, || {
                    let mut lds = 128;
                    let e = super::Exchange::new(&mut lds, 96, scheduled, vec![], &native)
                        .expect("an exchange");
                    (e.base, e.borrowed, e.per_lane, lds)
                })
            };
            let own = if scheduled { 128 } else { 4 };
            assert_eq!(place(false), (128, false, scheduled, 128 + own), "scheduled {scheduled}");
            assert_eq!(place(true), (0, true, true, 128), "scheduled {scheduled}");
        }
        // the guest's dword 128 lives across the exchange in the form the program gets
        let previous = super::TEST_HOST_WAVE.replace(Some(32));
        let xcl = crate::emit::bitcode::wave_xcl::TEST_XCL_WAVE_OPT.replace(Some(Default::default()));
        let lowered = crate::emit::with_lds_past_header(true, || {
            lower_compute_with(&native, super::lower_scheduled)
        });
        crate::emit::bitcode::wave_xcl::TEST_XCL_WAVE_OPT.set(xcl);
        super::TEST_HOST_WAVE.set(previous);
        let lowered = lowered.expect("a straight-line program past its header");
        assert_eq!(lowered.wave_size, Some(32));
        assert_eq!(lowered.lds_dwords, 8192);
        let counts = lowered.module.census().counts;
        let instructions = |kind| {
            let index = super::super::bitcode::census::KINDS.iter().position(|&k| k == kind).unwrap();
            counts[index]
        };
        // (the exchange writes dwords 0..95 only, each saved before and put back after it)
        assert_eq!(instructions("lds_store"), 4, "two program stores, exchange, restore");
        assert_eq!(instructions("lds_load"), 4, "the program's read, two exchange reads, the save");
    });
}

/// A lowering whose threadgroup memory is past AGX's 32 KiB is refused at translation (Metal
/// would refuse its pipeline and drop every dispatch), which leaves the choice to another form.
#[test]
fn a_lowering_past_the_hosts_32_kib_of_threadgroup_memory_is_refused() {
    let words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD834_0000, 0x0000_0301, // ds_write_b32 v1, v3
        S_ENDPGM,
    ];
    let native = |blocks: u32| NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        // LDS in 512-byte blocks
        io: StageIo::Cs(ComputeIo { rsrc2: blocks << 15, threads: [32, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    assert_eq!(lower_compute(&native(64)).expect("all 32 KiB").lds_dwords, 8192);
    match lower_compute(&native(65)) {
        Err(crate::ShaderError::Unsupported { what, .. }) => assert_eq!(what, super::THREADGROUP_PAST_HOST),
        Err(e) => panic!("another refusal: {e}"),
        Ok(l) => panic!("{} dwords of LDS translated", l.lds_dwords),
    }
}

#[test]
fn divergent_lds_atomics_need_wave64_when_order_matters() {
    for (first, second, width) in [
        (0x07, 0x00, 64), // ds_min_u32 then ds_add_u32
        (0x00, 0x00, 32), // two non-returning ds_add_u32 operations
        (0x20, 0x20, 64), // two ds_add_rtn_u32 operations
    ] {
        let words: [u32; 13] = [
            0x7E12_0280, // v_mov_b32 v9, 0
            0x7E04_0281, // v_mov_b32 v2, 1
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz past both atomics
            0xD800_0000 | first << 18,
            5 << 24 | 9 << 8 | 9,
            0xBF07_8001, // s_cmp_lg_u32 s1, 0
            0xBF85_0002, // s_cbranch_scc1 past the second atomic
            0xD800_0000 | second << 18,
            5 << 24 | 2 << 8 | 9,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![
                root(RootType::Constants, 0, 0),
                root(RootType::Constants, 1, 1),
            ],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15 | 2 << 1,
                threads: [64, 1, 1],
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let previous = super::TEST_HOST_WAVE.replace(Some(32));
        let lowered = lower_compute(&native);
        super::TEST_HOST_WAVE.set(previous);
        assert_eq!(
            lowered.unwrap().wave_size,
            Some(width),
            "DS opcodes {first:#x}, {second:#x}",
        );
    }
}

#[test]
fn sdwa_word0_sign_extends_a_16_bit_result() {
    use super::super::bitcode::{Term, census::KINDS, opt::MODULE, pred};

    for (select, unused, result, expected) in [
        (4, 1, 0xFFFF, 0xFFFF_FFFF),
        (4, 1, 0x8000, 0xFFFF_8000),
        (4, 1, 0x7FFF, 0x0000_7FFF),
        (4, 0, 0xFFFF, 0x0000_FFFF),
        (5, 1, 0xFFFF, 0xFFFF_0000),
    ] {
        let words: [u32; 3] = [
            0x7E04_A6F9, // v_cvt_i16_f16 v2, -1.0 with SDWA
            0x0084_00F3 | select << 8 | unused << 11,
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let parts = Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let inst = &p.blocks[0].insts[0];
        let bad = crate::fxhash::FxHashMap::default();
        let mut lowered = Lower::new(&parts, &bad, LowerMode::Normal);
        let value = lowered.s.m.i32(result);
        lowered.write_half(inst, value, None).unwrap();
        let Val::I32(actual) = lowered.vals[&inst.write(ir::Reg::V(2)).unwrap()] else {
            panic!("missing SDWA result");
        };

        // The optimizer removes the LDS store only if the dword matches.
        let m = &mut lowered.s.m;
        let entry = lowered.cur;
        let store = m.new_block();
        let end = m.new_block();
        let out = m.global("out", lowered.s.t.i32, 3);
        let expected_value = m.i32(expected);
        let mismatch = m.cmp(entry, pred::NE, actual, expected_value);
        m.terminate(entry, Term::CondBr(mismatch, store, end));
        m.store(store, out, actual);
        m.terminate(store, Term::Br(end));
        m.terminate(end, Term::Ret);
        m.optimise(MODULE);
        let lds_store = KINDS.iter().position(|kind| *kind == "lds_store").unwrap();
        assert_eq!(
            m.census().counts[lds_store],
            0,
            "SDWA word {select}, fill {unused}, result {result:#x}, expected {expected:#x}",
        );
    }
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

/// The census of a store of each lane's thread ID at that byte through a descriptor the code
/// builds around the root view in s[0:1]: `num` records, out-of-bounds mode `oob`. Its
/// buffer stores, and its blocks (a bound puts the store in a block of its own).
fn built_store(num: u32, oob: u32) -> (u32, u32) {
    use super::super::bitcode::census::KINDS;
    let words = [
        0xBE82_03FF, num, // s_mov_b32 s2, num
        0xBE83_03FF, oob << 28 | 0x0101_4FAC, // s_mov_b32 s3, w3
        0xE070_1000, 0x8000_0000, // buffer_store_dword v0, v0, s[0:3], 0 offen
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![root(RootType::Descriptor, 0, 0)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 2,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [1, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    assert!(lower.inputs().is_ok());
    for i in 0..p.blocks[0].insts.len() {
        assert!(lower.inst(0, i).is_ok(), "instruction {i}");
    }
    let m = &mut lower.s.m;
    m.terminate(lower.cur, super::super::bitcode::Term::Ret);
    m.optimise(super::super::bitcode::opt::MODULE);
    let counts = m.census().counts;
    let at = |k: &str| counts[KINDS.iter().position(|n| *n == k).unwrap()];
    (at("buffer_store"), at("blocks"))
}

#[test]
fn stores_through_built_descriptors_keep_the_console_bounds() {
    // Mode 2 checks only for an empty buffer: a store with no bound.
    let (stores, unbounded) = built_store(1, 2);
    assert_eq!(stores, 1);
    assert_eq!(built_store(0, 2).0, 0);
    // Raw (mode 3, and mode 0 at stride 0): the store is kept under a bound.
    for oob in [3, 0] {
        let (stores, blocks) = built_store(64, oob);
        assert_eq!(stores, 1, "mode {oob}");
        assert!(blocks > unbounded, "mode {oob}: {blocks} blocks");
        // No record holds a whole dword: the console drops every store, and so does the host.
        assert_eq!(built_store(3, oob).0, 0, "mode {oob}");
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
    assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
        float_mode: None,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(p.blocks.iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_perm_b32"));

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    }).unwrap();

    let container =
        crate::Container::parse(&emitted.dxil).unwrap();

    let features =
        container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

#[test]
fn a_declared_buffer_can_be_loaded_only_for_its_record_count() {
    let translate = |kind: ResourceType, stride: u32, word: u32, offset: u32| {
        let words = [
            0xBE81_0380, // s_mov_b32 s1, 0
            0xF408_0200, 0xFA00_0000 | offset, // s_load_dwordx4 s[8:11], s[0:1], offset
            0xBF06_8008 | word, // s_cmp_eq_u32 s[8+word], 0
            0xBF85_0003, // s_cbranch_scc1 -> s_endpgm
            0x7E02_0208 | word, // v_mov_b32 v1, s[8+word]
            0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![root(RootType::Table, 0, 0)],
            used: vec![UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: 1,
                lower_bound: 109,
                stride,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: (1 << 15) | 2, threads: [1, 1, 1] }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        lower_compute(&native)
    };
    for kind in [ResourceType::Srv, ResourceType::Uav] {
        for stride in [0, 3, 4, 12, 16] {
            let shader = translate(kind, stride, 2, 4).unwrap();
            assert!(shader.root_srvs.is_empty());
            assert!(shader.user_data.iter().all(|word| word.root == RootType::Table));
            assert_eq!(shader.module.calls("dx.op.getDimensions").len(), 1);
            assert_eq!(shader.module.divides_dimension_by(i64::from(stride)), stride == 3);
        }
    }
    for (word, offset) in [(2, 32), (3, 4)] {
        let error = translate(ResourceType::Srv, 16, word, offset).err();
        assert!(
            matches!(error, Some(crate::ShaderError::Unsupported { .. })),
            "word {word} at offset {offset}: {error:?}",
        );
    }
}

#[test]
fn bindless_texture_dimensions_translate_without_sampling_that_descriptor() {
    let sop2 = |op: u32, dst: u32, lhs: u32, rhs: u32| 0x8000_0000 | op << 23 | dst << 16 | rhs << 8 | lhs;
    let mut words = [
        0xBE85_0380,                         // s_mov_b32 s5, 0
        0xF40C_0302, 0xFA00_0000,             // s_load_dwordx8 s[12:19], s[4:5], 0
        sop2(0x20, 1, 13, 158),              // s_lshr_b32 s1, s13, 30
        sop2(0x1e, 2, 14, 130),              // s_lshl_b32 s2, s14, 2
        sop2(0x27, 3, 14, 255), 0x0010_000e, // s_bfe_u32 s3, s14, 14:16
        sop2(0x27, 6, 15, 255), 0x0004_000c, // s_bfe_u32 s6, s15, 12:4
        sop2(0x10, 2, 1, 2),                 // s_or_b32 s2, s1, s2
        sop2(0x00, 3, 2, 3),                 // s_add_u32 s3, s2, s3
        sop2(0x20, 3, 3, 6),                 // s_lshr_b32 s3, s3, s6
        0x7E02_0203,                         // v_mov_b32 v1, s3
        0x7E00_0280,                         // v_mov_b32 v0, 0
        0xD834_0000, 0x0000_0100,             // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let roots = || {
        let mut roots = (0..4).map(|n| root(RootType::Constants, n, 0)).collect::<Vec<_>>();
        roots.push(root(RootType::ResourceHeap, 4, 0));
        roots
    };
    lower_with(&words, roots(), vec![]).unwrap();

    words[6] = 0x0010_000d; // Reads a different set of bits, not the image height.
    assert!(matches!(
        lower_with(&words, roots(), vec![]),
        Err(crate::ShaderError::Unsupported { what: "a descriptor read only as data", .. }),
    ));
}

#[test]
fn a_uniform_branch_can_choose_between_immediate_samplers() {
    // A root constant selects wrap or clamp. Keep the sample live with an LDS store.
    let words = [
        0xBE84_0300, 0xBE85_0380,       // s[4:5] = texture table
        0xF40C_0302, 0xFA00_0000,       // s_load_dwordx8 s[12:19], s[4:5], 0
        0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // sampler words 1-3
        0xBF06_8001,                    // s_cmp_eq_u32 s1, 0
        0xBF85_0002,                    // branch to clamp
        0xBE88_0380, 0xBF82_0002,       // wrap, skip clamp
        0xBE88_03FF, 0x0000_0092,       // clamp all axes
        0xF09C_0F08, 0x0043_0C02,       // image_sample_lz v[12:15], ..., s[8:11]
        0xD834_0000, 0x0000_0C00,       // ds_write_b32 v0, v12
        S_ENDPGM,
    ];
    let (mut layout, mut used) = texture_tables();
    layout[1] = root(RootType::Constants, 1, 1);
    used.truncate(1);
    let shader = lower_with(&words, layout, used).unwrap();
    assert_eq!(shader.samplers.len(), 2);
    assert!(shader.samplers.contains(&[0, 0, 0, 0]));
    assert!(shader.samplers.contains(&[0x92, 0, 0, 0]));
}

#[test]
fn nested_branches_choose_between_distinct_immediate_samplers() {
    let words = [
        0xBE84_0300, 0xBE85_0380, // s[4:5] = texture table
        0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
        0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // sampler words 1-3
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // branch to the second choice
        0xBE88_0380, 0xBF82_0002, // wrap, branch to the first join
        0xBE88_03FF, 0x0000_0092, // clamp
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF85_0002, // branch to the final join with the earlier choice
        0xBE88_03FF, 0x0000_0049, // mirror
        0xF09C_0F08, 0x0043_0C02, // image_sample_lz v[12:15], ..., s[8:11]
        0xD834_0000, 0x0000_0C00, // ds_write_b32 v0, v12
        S_ENDPGM,
    ];
    let (mut layout, mut used) = texture_tables();
    layout[1] = root(RootType::Constants, 1, 1);
    layout.push(root(RootType::Constants, 2, 2));
    used.truncate(1);
    for (last, expected) in [(0x49, vec![0, 0x49, 0x92]), (0x92, vec![0, 0x92])] {
        let mut words = words;
        words[16] = last;
        let shader = lower_with(&words, layout.clone(), used.clone()).unwrap();
        let mut samplers = shader.samplers;
        samplers.sort_unstable();
        assert_eq!(samplers, expected.into_iter().map(|w| [w, 0, 0, 0]).collect::<Vec<_>>());
    }
}

#[test]
fn explicit_level_samples_use_the_view_clamp() {
    use crate::emit::SLOT_STRIDES;
    let mut words = [
        0xBE84_0300, 0xBE85_0380, // s[4:5] = texture table
        0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
        0xBE88_0380, 0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // static sampler
        0x7E08_02FF, 2.0f32.to_bits(), // v4 = explicit level
        0xF09C_0F08, 0x0043_0C02, // image_sample_lz
        0xD834_0000, 0x0000_0C00, // ds_write_b32 v0, v12
        S_ENDPGM,
    ];
    for encoding in [0xF09C_0F08, 0xF090_0F08] { // image_sample_lz, image_sample_l
        words[10] = encoding;
        let (layout, used) = texture_tables();
        let shader = lower_with(&words, layout, used).unwrap();
        assert_eq!(shader.root_srvs, [SLOT_STRIDES]);
        let sample = shader.module.calls("dx.op.sampleLevel.f32");
        let max = shader.module.calls("dx.op.binary.f32");
        assert_eq!(sample.len(), 1);
        let [(result, args)] = max.as_slice() else { panic!("expected one level clamp") };
        assert_eq!(shader.module.int_value(args[0]), Some(35));
        assert_eq!(sample[0].1.last(), Some(result));
    }
}

/// Sample a 2D SRV and store its red channel in a UAV. v3/v4 are UV,
/// v2 is an optional bias, and v5 is the instruction clamp.
fn implicit_sample_program(op: u32, threads: Option<[u32; 3]>, wave64: bool, branch: bool) -> NativeProgram {
    let (layout, used) = texture_and_uav_tables();
    let mut words = vec![
        0xBE84_0300, 0xBE85_0380, // texture/UAV table in s[4:5]
        0xF40C_0302, 0xFA00_0000, // SRV s[12:19]
        0xF408_0A02, 0xFA00_0040, // UAV s[40:43]
        0xBE88_0380, 0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // static sampler
        0x7E04_02FF, 1.5f32.to_bits(), // bias in mip levels
        0x7E0A_02FF, 0.75f32.to_bits(), // minimum mip level
    ];
    if threads.is_some() {
        words.extend([0x7E06_0D00, 0x7E08_0D01]); // v3/v4 = float(local x/y)
    } else {
        words.extend([0x7E06_02FF, 0.25f32.to_bits(), 0x7E08_02FF, 0.5f32.to_bits()]);
    }
    if branch {
        words.extend([0x7D88_0081, 0xBEA0_246A, 0xBF88_0004]); // lane branch past sample/store
    }
    let first = if matches!(op, 0x25 | 0x26) { 2 } else { 3 };
    words.extend([
        0xF000_0108 | op << 18, 0x0043_0C00 | first, // sample -> v12
        0xE070_0000, 0x800A_0C00, // store v12
        S_ENDPGM,
    ]);
    let io = match threads {
        Some(threads) => StageIo::Cs(ComputeIo { threads, rsrc2: (1 << 11) | (2 << 1) }),
        None => StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
    };
    NativeProgram {
        stage: if threads.is_some() { HwStage::Cs } else { HwStage::Ps },
        wave64, vgprs: 16, layout, used, io,
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    }
}

/// A 2x2 UV grid with signed, distinct changes on both axes. Supply the
/// neighbor selected by each emitted shuffle and evaluate the remaining DXIL.
fn sample_quad_results(
    m: &crate::emit::bitcode::Module,
    sample: &[super::V],
    lane: u32,
) -> Vec<(super::V, u64)> {
    let uv = |lane: u32| {
        let x = (lane & 1) as f32;
        let y = ((lane >> 1) & 1) as f32;
        [4.0 - 2.0 * x + 0.5 * y, 1.0 + 3.0 * x - y]
    };
    let bits = |f: f32| u64::from(f.to_bits());
    let mut results: Vec<_> = m.calls("dx.op.waveGetLaneIndex")
        .iter().map(|&(v, _)| (v, u64::from(lane))).collect();
    let shuffles = m.calls("dx.op.quadOp.f32");
    for (component, &coord) in sample[3..5].iter().enumerate() {
        results.push((coord, bits(uv(lane)[component])));
        for axis in 0..2 {
            let (v, _) = shuffles.iter().find(|(_, args)| {
                args[1] == coord && m.int_value(args[2]) == Some(axis)
            }).expect("quad read of the sampled coordinate");
            results.push((*v, bits(uv(lane ^ (1 << axis))[component])));
        }
    }
    results
}

#[test]
fn implicit_compute_samples_use_both_uv_gradients_bias_and_lod_floors() {
    use crate::emit::bitcode::const_eval_tests::bits_with_results;
    let groups = [([8, 8, 1], true), ([8, 8, 1], false), ([64, 1, 1], true), ([6, 4, 2], false)];
    for (threads, wave64) in groups {
        for (op, scale, clamp) in [
            (0x20, 1., 0.), (0x21, 1., 0.75),
            (0x25, 1.5f32.exp2(), 0.), (0x26, 1.5f32.exp2(), 0.75),
        ] {
            let native = implicit_sample_program(op, Some(threads), wave64, false);
            let shader = lower_compute(&native).unwrap();
            let m = &shader.module;
            let calls = m.calls("dx.op.sampleGrad.f32");
            let [(_, args)] = calls.as_slice() else { panic!("expected one gradient sample") };
            assert!(m.calls("dx.op.sampleLevel.f32").is_empty());
            // SampleGrad puts ddx in operands 10..13, ddy in 13..16 and MinLOD in 16.
            for lane in [0, 1, 2, 3, 30, 31, 32, 63] {
                let results = sample_quad_results(m, args, lane);
                for (index, d) in [(10, -2.0f32), (11, 3.), (13, 0.5), (14, -1.)] {
                    let actual = bits_with_results(m, args[index], &results, &|name, _| {
                        assert_eq!(name, "dx.op.waveActiveBallot");
                        u64::from(u32::MAX)
                    });
                    assert_eq!(actual, u64::from((scale * d).to_bits()), "lane {lane}, arg {index}");
                }
            }
            assert_eq!(shader.root_srvs, [crate::emit::SLOT_STRIDES]);
            for view in [0.25f32, 2.] {
                let floor = bits_with_results(m, args[16], &sample_quad_results(m, args, 0), &|name, n| {
                    match (name, n) {
                        ("dx.op.rawBufferLoad.f32", 0) => (view * 256.) as u64,
                        ("dx.op.waveActiveBallot", _) => u64::from(u32::MAX),
                        ("dx.op.cbufferLoadLegacy.i32", _) => 0, // heap index 0
                        _ => panic!("unexpected read {name}"),
                    }
                });
                assert_eq!(floor, u64::from(view.max(clamp).to_bits()));
            }
        }
    }
}

#[test]
fn nonquad_compute_samples_apply_clamp_and_view_min_lod_to_the_fallback_level() {
    use crate::emit::bitcode::const_eval_tests::constant_bits_given;
    for threads in [[1, 1, 1], [6, 1, 1], [7, 4, 1], [4, 3, 1], [4, 1, 2]] {
        for (op, lod) in [(0x20, 0.0f32), (0x21, 0.75), (0x25, 1.5), (0x26, 1.5)] {
            let native = implicit_sample_program(op, Some(threads), false, false);
            let shader = lower_compute(&native).unwrap();
            let m = &shader.module;
            assert!(m.calls("dx.op.sampleGrad.f32").is_empty());
            let calls = m.calls("dx.op.sampleLevel.f32");
            let [(_, args)] = calls.as_slice() else { panic!("expected one explicit level") };
            for view in [0., 2.25f32] {
                let bits = constant_bits_given(m, args[10], &|name, n| match (name, n) {
                    ("dx.op.rawBufferLoad.f32", 0) => (view * 256.) as u64,
                    ("dx.op.cbufferLoadLegacy.i32", _) => 0, // heap index 0
                    _ => panic!("unexpected read {name} {n}"),
                });
                assert_eq!(bits, u64::from(view.max(lod).to_bits()));
            }
        }
    }
}

#[test]
fn a_partial_quad_uses_the_bias_floor_even_in_the_upper_half_of_a_wave() {
    use crate::emit::bitcode::const_eval_tests::bits_with_results;
    let native = implicit_sample_program(0x26, Some([64, 1, 1]), true, true);
    let shader = lower_compute(&native).unwrap();
    let m = &shader.module;
    let samples = m.calls("dx.op.sampleGrad.f32");
    let [(_, sample)] = samples.as_slice() else { panic!("expected a gradient sample") };
    for lane in [0u32, 31, 32, 63] {
        let results = sample_quad_results(m, sample, lane);
        for full in [true, false] {
            let word: u32 = if full { 15 << (lane & 28) } else { 1 << (lane & 31) };
            let given = |name: &str, n: u32| match name {
                "dx.op.waveActiveBallot" => u64::from(if n == lane / 32 { word } else { 0 }),
                "dx.op.rawBufferLoad.f32" => 256, // SRV MinLOD = 1
                "dx.op.cbufferLoadLegacy.i32" => 0, // heap index 0
                _ => panic!("unexpected read {name}"),
            };
            let ddx = if full { -2.0 * 1.5f32.exp2() } else { 0. };
            let floor = if full { 1.0f32 } else { 1.5 };
            for (arg, want) in [(10, ddx), (16, floor)] {
                assert_eq!(bits_with_results(m, sample[arg], &results, &given), u64::from(want.to_bits()));
            }
        }
    }
}

/// [`implicit_sample_program`] in console lane numbering: a leading
/// `v_mbcnt_lo_u32_b32 v0, -1, 0` makes the shader use console lanes.
fn relabelled_sample_program(op: u32, threads: [u32; 3], wave64: bool) -> NativeProgram {
    let mut native = implicit_sample_program(op, Some(threads), wave64, false);
    native.code.splice(..0, [0xD765_0000u32, 0x0001_00C1].into_iter().flat_map(u32::to_le_bytes));
    native
}

#[test]
fn relabelled_groups_read_quad_neighbours_by_console_lane() {
    // A row of four neighbours keeps the host's quad operations; any other
    // shape reads lanes n ^ 1 and n ^ 2, the console's quad, instead of
    // sampling the base level.
    for (threads, by_lane) in [
        ([8, 8, 1], true), ([8, 4, 1], true), ([4, 8, 1], true), ([4, 4, 2], true),
        ([2, 32, 1], false), ([64, 1, 1], false),
    ] {
        let shader = lower_compute(&relabelled_sample_program(0x20, threads, false)).unwrap();
        let m = &shader.module;
        assert_eq!(shader.wave_size, Some(32));
        assert_eq!(m.calls("dx.op.sampleGrad.f32").len(), 1, "{threads:?}");
        assert!(m.calls("dx.op.sampleLevel.f32").is_empty(), "{threads:?}");
        assert_eq!(m.calls("dx.op.waveReadLaneAt.f32").len(), if by_lane { 4 } else { 0 }, "{threads:?}");
        assert_eq!(m.calls("dx.op.quadOp.f32").len(), if by_lane { 0 } else { 4 }, "{threads:?}");
    }
}

/// With each host wave taking its loop exits alone ([`super::with_exact_loop`]) a compute
/// sample keeps the console's quad (lanes n ^ 1, n ^ 2 of the 64, as the paired form reads them)
/// or the program is refused: an 8x8 group's SM 6.6 2x2 tile reads lane (0, 1) where the console
/// reads (2, 0), and a shape with no host quad would lose its derivatives. A row of four and a
/// group two wide have the console's quads; without the switch nothing changes.
#[test]
fn exact_loop_waves_keep_the_console_sample_quad_or_refuse() {
    for (threads, console) in [
        ([8, 8, 1], false), ([4, 4, 2], false), ([6, 1, 1], false), ([2, 32, 1], true), ([64, 1, 1], true),
    ] {
        let native = implicit_sample_program(0x20, Some(threads), true, false);
        let plain = lower_compute(&native).expect("without the switch");
        match super::with_exact_loop(|| lower_compute(&native)) {
            Ok(exact) => {
                assert!(console, "{threads:?}");
                assert_eq!(exact.module.calls("dx.op.quadOp.f32").len(), 4, "{threads:?}");
                assert_eq!(exact.dxil, plain.dxil, "{threads:?}");
            }
            Err(e) => {
                assert!(!console, "{threads:?}: {e}");
                assert!(matches!(e, crate::ShaderError::Unsupported { what, .. } if what == super::EXACT_QUAD), "{e}");
            }
        }
    }
}

#[test]
fn lane_read_gradients_match_the_console_quad() {
    use crate::emit::bitcode::const_eval_tests::bits_with_results;
    let uv = |lane: u32| {
        let x = (lane & 1) as f32;
        let y = ((lane >> 1) & 1) as f32;
        [4.0 - 2.0 * x + 0.5 * y, 1.0 + 3.0 * x - y]
    };
    let bits = |f: f32| u64::from(f.to_bits());
    for (threads, wave64) in [([8, 8, 1], false), ([8, 4, 1], false), ([8, 8, 1], true), ([4, 4, 2], false)] {
        for (op, scale) in [(0x20, 1.), (0x25, 1.5f32.exp2())] {
            let shader = lower_compute(&relabelled_sample_program(op, threads, wave64)).unwrap();
            let m = &shader.module;
            let calls = m.calls("dx.op.sampleGrad.f32");
            let [(_, args)] = calls.as_slice() else { panic!("expected one gradient sample") };
            for lane in [0u32, 1, 2, 3, 13, 30, 31] {
                let mut results: Vec<_> = m.calls("dx.op.waveGetLaneIndex")
                    .iter().map(|&(v, _)| (v, u64::from(lane))).collect();
                for (component, &coord) in args[3..5].iter().enumerate() {
                    results.push((coord, bits(uv(lane)[component])));
                }
                // Each lane read gets the coordinate of the lane it names.
                let reads: Vec<_> = m.calls("dx.op.waveReadLaneAt.f32").into_iter().map(|(v, read)| {
                    let component = args[3..5].iter().position(|&c| c == read[1]).expect("a sampled coordinate");
                    let src = bits_with_results(m, read[2], &results, &|name, _| panic!("unexpected read {name}"));
                    (v, src as u32, component)
                }).collect();
                assert_eq!(reads.len(), 4);
                for (v, src, component) in reads {
                    assert!(src == lane ^ 1 || src == lane ^ 2, "lane {lane} reads {src}");
                    results.push((v, bits(uv(src)[component])));
                }
                for (index, d) in [(10, -2.0f32), (11, 3.), (13, 0.5), (14, -1.)] {
                    let actual = bits_with_results(m, args[index], &results, &|name, _| {
                        assert_eq!(name, "dx.op.waveActiveBallot");
                        u64::from(u32::MAX)
                    });
                    assert_eq!(actual, bits(scale * d), "{threads:?} lane {lane}, arg {index}");
                }
            }
        }
    }
}

#[test]
fn implicit_pixel_samples_preserve_native_bias_and_clamp_operands() {
    for (op, has_bias, has_clamp) in [
        (0x20, false, false), (0x21, false, true), (0x25, true, false), (0x26, true, true),
    ] {
        let native = implicit_sample_program(op, None, false, false);
        // Off whatever the environment says (W12-160b's switch changes the clamp operand).
        let old = super::sample::TEST_SAMPLE_VIEW_MIN_LOD.replace(Some(false));
        let shader = lower_compute(&native);
        super::sample::TEST_SAMPLE_VIEW_MIN_LOD.set(old);
        let shader = shader.unwrap();
        let m = &shader.module;
        let calls = m.calls(if has_bias { "dx.op.sampleBias.f32" } else { "dx.op.sample.f32" });
        let [(_, args)] = calls.as_slice() else { panic!("expected one native pixel sample") };
        if has_bias {
            assert_eq!(m.float_bits(args[10]), Some(1.5f32.to_bits()));
        }
        assert_eq!(m.float_bits(*args.last().unwrap()), has_clamp.then_some(0.75f32.to_bits()));
        assert!(m.calls("dx.op.sampleGrad.f32").is_empty());
    }
}

/// W12-160b (`#26` BC7 blocks): with `VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD=1`
/// an implicit pixel sample's clamp operand is `max(instruction clamp, view
/// min LOD)`, the view's clamp read from the view table, so Metal's `sample`
/// never goes under the SRV's `ResourceMinLODClamp`. Off, the operand is the
/// instruction's (undefined without `_cl`), as before.
#[test]
fn implicit_pixel_samples_take_the_view_min_lod_as_their_clamp() {
    use crate::emit::bitcode::const_eval_tests::constant_bits_given;
    use super::sample::TEST_SAMPLE_VIEW_MIN_LOD;
    for (op, has_bias, cl) in [(0x20, false, None), (0x21, false, Some(0.75f32)), (0x25, true, None), (0x26, true, Some(0.75))] {
        let native = implicit_sample_program(op, None, false, false);
        for on in [false, true] {
            let old = TEST_SAMPLE_VIEW_MIN_LOD.replace(Some(on));
            let shader = lower_compute(&native).unwrap();
            TEST_SAMPLE_VIEW_MIN_LOD.set(old);
            let m = &shader.module;
            let calls = m.calls(if has_bias { "dx.op.sampleBias.f32" } else { "dx.op.sample.f32" });
            let [(_, args)] = calls.as_slice() else { panic!("expected one native pixel sample") };
            let last = *args.last().unwrap();
            if !on {
                assert_eq!(m.float_bits(last), cl.map(f32::to_bits), "{op:#x}");
                continue;
            }
            if has_bias {
                assert_eq!(m.float_bits(args[10]), Some(1.5f32.to_bits()));
            }
            for view in [0f32, 0.5, 2.0, 7.25] {
                // `user` is the user data the heap index comes from.
                let given = |user: u64| move |name: &str, n| match (name, n) {
                    ("dx.op.rawBufferLoad.f32", 0) => (view * 256.) as u64,
                    ("dx.op.cbufferLoadLegacy.i32", _) => user,
                    _ => panic!("unexpected read {name} {n}"),
                };
                let bits = constant_bits_given(m, last, &given(0));
                assert_eq!(bits, u64::from(view.max(cl.unwrap_or(0.)).to_bits()), "{op:#x} {view}");
                // A heap index past the view table's 2^21 floors gives 0, not the last one's.
                let bits = constant_bits_given(m, last, &given(0xFFFF_FFF0));
                assert_eq!(bits, u64::from(cl.unwrap_or(0.).to_bits()), "{op:#x} {view} past the table");
            }
        }
    }
}

/// The implicit sample a `sampleLevel` stands in for in [`biased_level_program`].
#[derive(Clone, Copy, Debug)]
enum LevelStandIn {
    /// `image_sample_o` with offset word 0: the non-pixel offset fallback.
    Offset,
    /// `image_sample_d` of a cube: the cube-gradient stand-in.
    Cube,
    /// `image_sample` with no offset in a `[1, 1, 1]` group: `compute_sample`'s no-quad fallback.
    NoQuad,
}

/// A `[1, 1, 1]` compute program sampling the 2D SRV of [`implicit_sample_program`] with an
/// immediate sampler of LOD bias +1 (S# word 2 `0x100`), a linear mip filter and MaxLOD 15
/// (so the host's sampler keeps the mips): `image_sample_o` at (0.25, 0.5) with offset word 0,
/// `image_sample` at (0.25, 0.5), or `image_sample_d` of a cube whose gradients span one texel
/// of a 64-wide face.
fn biased_level_program(stand_in: LevelStandIn) -> NativeProgram {
    let mut native = implicit_sample_program(0x20, Some([1, 1, 1]), false, false);
    let mut words = vec![
        0xBE84_0300, 0xBE85_0380, // texture/UAV table in s[4:5]
        0xF40C_0302, 0xFA00_0000, // SRV s[12:19]
        0xF408_0A02, 0xFA00_0040, // UAV s[40:43]
        0xBE88_0380, // sampler s8
        0xBE89_03FF, 0x00F0_0000, // MaxLOD 15 (bits 12-23, 4.8)
        0xBE8A_03FF, 0x0800_0100, // linear mips, bias +1
        0xBE8B_0380,
    ];
    let (addr, op, dim): (&[f32], u32, u32) = match stand_in {
        LevelStandIn::Cube => (&[1. / 64., 0., 0., 1. / 64., 1.5, 1.5, 0.], 0x22, 0x18),
        LevelStandIn::Offset => (&[0., 0.25, 0.5], 0x30, 0x08),
        LevelStandIn::NoQuad => (&[0.25, 0.5], 0x20, 0x08),
    };
    for (k, x) in addr.iter().enumerate() {
        words.extend([0x7E00_02FF | (2 + k as u32) << 17, x.to_bits()]);
    }
    words.extend([
        0xF000_0100 | dim | op << 18, 0x0043_0C02, // sample -> v12
        0xE070_0000, 0x800A_0C00, // store v12
        S_ENDPGM,
    ]);
    native.code = words.into_iter().flat_map(u32::to_le_bytes).collect();
    native
}

/// W12-160c/d (Astra Max P2): a `sampleLevel` standing in for an implicit sample (cube
/// gradients, the offset fallback, or a compute group with no quad) takes
/// `max(lod, floor - bias)`, since MSC and direct MSL add the sampler's bias to it before the
/// descriptor's minimum: the level read is `max(lod + bias, floor)`. With level 0, view floor
/// 2 and bias +1 that is mip 2; a floor taken before the bias read mip 3. Off, the operand is
/// as before: 0 for the cube and offset stand-ins, `max(0, view)` for the no-quad fallback.
#[test]
fn view_floor_of_a_level_sample_leaves_room_for_the_samplers_bias() {
    use crate::emit::bitcode::const_eval_tests::constant_bits_given;
    use super::sample::TEST_SAMPLE_VIEW_MIN_LOD;
    for stand_in in [LevelStandIn::Offset, LevelStandIn::Cube, LevelStandIn::NoQuad] {
        for on in [false, true] {
            let old = TEST_SAMPLE_VIEW_MIN_LOD.replace(Some(on));
            let shader = lower_compute(&biased_level_program(stand_in));
            TEST_SAMPLE_VIEW_MIN_LOD.set(old);
            let m = &shader.unwrap().module;
            let calls = m.calls("dx.op.sampleLevel.f32");
            let [(_, args)] = calls.as_slice() else { panic!("expected one sampleLevel ({stand_in:?})") };
            let lod = *args.last().unwrap();
            for view in [0f32, 0.5, 2.0, 3.5] {
                let bits = constant_bits_given(m, lod, &|name, n| match name {
                    "dx.op.rawBufferLoad.f32" => (view * 256.) as u64,
                    "dx.op.cbufferLoadLegacy.i32" => 0,
                    "dx.op.getDimensions" if n == 0 => 64,
                    _ => panic!("unexpected read {name} {n}"),
                });
                let lod = f32::from_bits(bits as u32);
                if !on {
                    let before = if matches!(stand_in, LevelStandIn::NoQuad) { view } else { 0. };
                    assert_eq!(lod, before, "{stand_in:?} view {view}");
                    continue;
                }
                assert_eq!(lod, (view - 1.).max(0.), "{stand_in:?} view {view}");
                // The host adds the sampler's bias, then (MSC, direct MSL) the descriptor's
                // minimum; either way the level read is D3D's max(0 + 1, view).
                assert_eq!((lod + 1.).max(view), view.max(1.), "{stand_in:?} view {view}");
                assert_eq!(lod + 1., view.max(1.), "{stand_in:?} view {view}: without the host's floor");
            }
        }
    }
}

#[test]
fn an_image_descriptor_read_only_for_dimensions_uses_its_table_kind() {
    let words = [
        0xBE84_0300, 0xBE85_0380, // s[4:5] = texture table
        0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
        0xBE88_0380, 0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // static sampler
        0xF09C_0F08, 0x0043_0C02, // image_sample_lz v[12:15], ..., s[8:11]
        0xD834_0000, 0x0000_0C00, // ds_write_b32 v0, v12
        0xF40C_0502, 0xFA00_0020, // s_load_dwordx8 s[20:27], s[4:5], 32
        0xBF06_8016, // s_cmp_eq_u32 s22, 0 (dimension bits)
        0xBF85_0001, // s_cbranch_scc1 -> second exit
        S_ENDPGM,
        S_ENDPGM,
    ];
    let (layout, used) = texture_tables();
    lower_with(&words, layout.clone(), used.clone()).unwrap();
    let without_image: Vec<_> = words[..2].iter().chain(&words[12..]).copied().collect();
    assert!(lower_with(&without_image, layout, used).is_err());
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
fn only_an_empty_exec_can_discard_a_relayed_join_value() {
    let relay = [
        0xD4C4_000A, 0x0202_0090, // v_cmp_gt_u32 s[10:11], 16, v0
        0xBE8A_0385, // s_mov_b32 s10, 5
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A06_00FF, 0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0008, // skip to the AND
        0x7DA8_0004, // v_cmpx_gt_u32 s4, v0
        0xBF88_0005, // skip to the relay
        0xD760_0008, 0x0201_4703, // v_readlane_b32 s8, v3, 35
        0x7E04_0208, // v_mov_b32 v2, s8
        0xD4C4_000A, 0x0202_0088, // v_cmp_gt_u32 s[10:11], 8, v0
        0xBE89_0380, // relay s[10:11] unchanged
        0x878C_7E0A, // s_and_b64 s[12:13], s[10:11], exec
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        0x87FE_7E0C, // s_and_b64 exec, s[12:13], exec
        0x4A04_0487, // v_add_nc_u32 v2, 7, v2
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let dead = |words: &[u32], branch_offset| {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![RootParam { sgprs: 5, ..root(RootType::Constants, 0, 0) }],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let branch = p.blocks.iter().position(|b| {
            b.insts.last().is_some_and(|i| i.machine.offset == branch_offset)
        }).unwrap();
        let ir::Exit::Branch { taken, .. } = p.blocks[branch].exit else { panic!("skip") };
        let edge = p.blocks[taken].preds.iter().position(|&pred| pred == branch).unwrap();
        let reg = ir::Reg::S(10);
        assert!(p.blocks[taken].phis.iter().any(|phi| phi.reg == reg));
        assert!(matches!(p.blocks[taken].exit, ir::Exit::Jump(_)));
        let st = structure::structure_wide(&p, &[branch].into_iter().collect()).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let parts = Parts {
            native: &native, p: &p, st: &st, io: &io, res: &res,
            inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
        };
        let bad = Default::default();
        let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
        for (n, b) in ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
            lower.rpo[b] = n;
        }
        lower.dead_on_edge(taken, edge, reg)
    };
    assert!(dead(&relay, 44));

    let mut restored = relay;
    restored[17] = 0xBEFE_0406; // s_mov_b64 exec, s[6:7]
    assert!(!dead(&restored, 44));

    let mut low_only = relay.to_vec();
    low_only[9] = 0xBF88_0009;
    low_only.splice(11..12, [0xBF06_807E, 0xBF85_0005]); // s_cmp_eq_u32 exec_lo, 0; s_cbranch_scc1
    assert!(!dead(&low_only, 48));

    low_only[11] = 0xBF12_807E; // s_cmp_eq_u64 exec, 0
    assert!(dead(&low_only, 48));
}

#[test]
#[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn vertex_fetches_by_their_elements() {
    use crate::native::VsFetch;
    let el = |row, offset, bytes, format| VsFetch { row, slot: 0, offset, bytes, format };
    // R8G8B8A8_UNORM, two R32G32_FLOAT, R8G8B8A8_UINT, R16G16B16A16_FLOAT
    let fetch = [
        el(0, 0, 4, 28),
        el(1, 4, 8, 16),
        el(2, 12, 8, 16),
        el(3, 20, 4, 30),
        el(4, 24, 8, 10),
    ];
    let by = |byte, name, format| vertex_fetch_channels(&fetch, 0, byte, name, format);
    // two neighbouring float pairs in one load
    assert_eq!(
        by(4, "buffer_load_dwordx4", None),
        Ok(vec![(1, 0), (1, 1), (2, 0), (2, 1)])
    );
    // the last dword of the pair and the first of the next
    assert_eq!(by(8, "buffer_load_dwordx2", None), Ok(vec![(1, 1), (2, 0)]));
    // dwords that leave the elements, or read 8 or 16-bit ones
    assert!(by(12, "buffer_load_dwordx4", None).is_err());
    assert!(by(0, "buffer_load_dword", None).is_err());
    assert!(by(24, "buffer_load_dword", None).is_err());
    // 8_8_8_8_UNORM, all four, or 8_8_UNORM of the last two (z, w)
    assert_eq!(by(0, "tbuffer_load_format_xyzw", Some(56)).unwrap().len(), 4);
    assert_eq!(by(2, "tbuffer_load_format_xy", Some(14)), Ok(vec![(0, 2), (0, 3)]));
    // 8_UINT of the uint element, not of the unorm one
    assert_eq!(by(20, "tbuffer_load_format_x", Some(5)), Ok(vec![(3, 0)]));
    assert!(by(0, "tbuffer_load_format_x", Some(5)).is_err());
    // 16_16_16_16_FLOAT: xyz, or the second pair as 16_16_FLOAT
    assert_eq!(
        by(24, "tbuffer_load_format_xyz", Some(71)),
        Ok(vec![(4, 0), (4, 1), (4, 2)])
    );
    assert_eq!(by(28, "tbuffer_load_format_xy", Some(29)), Ok(vec![(4, 2), (4, 3)]));
    // a format of other channel widths or more channels than it has
    assert!(by(24, "tbuffer_load_format_xy", Some(63)).is_err());
    assert!(by(0, "tbuffer_load_format_xyzw", Some(14)).is_err());
    assert!(by(2, "tbuffer_load_format_xyzw", Some(56)).is_err());
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

#[test]
fn a_packed_scalar_id_from_a_reused_mask_register_translates() {
    let words = [
        0xBE84_0300,
        0xBE85_0380, // s[4:5] = output table
        0xF408_0402,
        0xFA00_0000, // s[16:19] = output UAV
        0xBE8A_037E, // s10 = initial exec
        0xBE8C_3C0A, // s_and_saveexec_b32 s12, s10
        0xBF88_0001, // s_cbranch_execz merge (never taken)
        0xBE8A_0301, // s10 = packed scalar input
        0xBEFE_030C, // merge: restore exec
        0xD4C2_0006,
        0x0002_0080, // v_cmp_eq_u32 s6, 0, v0
        0xBE8E_3C06, // s_and_saveexec_b32 s14, s6
        0xBF88_0007, // only lane zero uses the packed word
        0x870B_FF0A,
        0x001F_FFFF, // s11 = lower 21 bits
        0x880D_FF0B,
        0xDAE0_0000, // s13 = upper field | s11
        0x7E02_020D, // v1 = s13
        0xE070_1000,
        0x8004_0100, // buffer_store_dword v1, v0, s[16:19]
        0xBEFE_030E, // restore exec
        S_ENDPGM,
    ];
    let layout = vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    let output = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let lowered = lower_with(&words, layout, vec![output]).unwrap();
    assert!(!lowered.dxil.is_empty());
}

fn lower_valu(body: &[u32]) -> Result<Lowered, crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    lower_with(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
    )
}

fn buffer_output_module(body: &[u32]) -> super::super::bitcode::Module {
    let words = [
        &[0xBE81_0380, 0xF408_0200, 0xFA00_0000][..], // load s[8:11] from s[0:1]
        body,
        &[0xE070_0004, 0x8002_0000, S_ENDPGM], // buffer_store_dword v0 at byte 4
    ].concat();
    table_module(&words, 1, 4)
}

/// The lowered, optimised module of a one-block compute program whose only
/// root parameter is a table in s0 of one UAV of `stride` and `dwords`.
fn table_module(words: &[u32], stride: u32, dwords: u8) -> super::super::bitcode::Module {
    let used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    }];
    module_with(words, vec![root(RootType::Table, 0, 0)], used)
}

/// [`table_module`] with the root parameters `layout` (in user SGPRs from s0
/// on, two of them) and the used resources `used`.
fn module_with(words: &[u32], layout: Vec<RootParam>, used: Vec<UsedResource>) -> super::super::bitcode::Module {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 4, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    assert!(lower.inputs().is_ok());
    assert_eq!(p.blocks.len(), 1);
    for i in 0..p.blocks[0].insts.len() {
        match lower.inst(0, i) {
            Ok(()) => {}
            Err(super::Stop::Fail(err)) => panic!("{err}"),
            Err(super::Stop::Retry(_, why)) => panic!("{why}"),
            Err(super::Stop::Unbank) => panic!("unbank"),
            Err(super::Stop::Unslim) => panic!("unslim"),
        }
    }
    let m = &mut lower.s.m;
    m.terminate(lower.cur, super::super::bitcode::Term::Ret);
    m.optimise(super::super::bitcode::opt::MODULE);
    lower.s.m
}

#[test]
fn clamped_unsigned_add_and_sub_saturate() {
    for (op, a, b, expected) in [
        (0x25, u32::MAX, 3, -1),
        (0x25, 5, 3, 8),
        (0x26, 1, 3, 0),
        (0x26, 8, 3, 5),
        (0x27, 8, 3, 0),
        (0x27, 3, 8, 5),
    ] {
        let module = buffer_output_module(&[
            0x7E02_02FF, a, // v_mov_b32 v1, a
            0x7E04_02FF, b, // v_mov_b32 v2, b
            0xD500_8000 | op << 16, 0x0002_0501, // v_op v0, v1, v2 clamp
        ]);
        let stores = module.calls("dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        assert_eq!(module.int_value(stores[0].1[4]), Some(expected), "opcode {op:#x}, {a}, {b}");
    }
}

#[test]
fn integer_pairs_pack_to_16_bits_with_saturation() {
    for (op, a, b, expected) in [
        (0x36a, 0x0000_1234, 0x0000_abcd, 0xabcd_1234u32),
        (0x36a, u32::MAX, 0, 0x0000_ffff),
        (0x36a, 0xffff, 0x1_0000, 0xffff_ffff),
        (0x36b, (-32769i32) as u32, 32768, 0x7fff_8000),
        (0x36b, 32767, (-32768i32) as u32, 0x8000_7fff),
        (0x36b, (-1i32) as u32, 1234, 0x04d2_ffff),
    ] {
        let module = buffer_output_module(&[
            0x7E02_02FF, a, // v_mov_b32 v1, a
            0x7E04_02FF, b, // v_mov_b32 v2, b
            0xD400_0000 | op << 16, 0x0002_0501, // v_cvt_pk_{u16_u32,i16_i32} v0, v1, v2
        ]);
        let stores = module.calls("dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        assert_eq!(
            module.int_value(stores[0].1[4]),
            Some(i64::from(expected as i32)),
            "opcode {op:#x}, {a:#x}, {b:#x}",
        );
    }
}

#[test]
fn scalar_min_max_scc_records_whether_the_first_operand_won() {
    for (op, a, b, flag) in [
        (6, 193, 128, 1), // signed min(-1, 0)
        (7, 128, 193, 1), // unsigned min(0, u32::MAX)
        (8, 128, 193, 1), // signed max(0, -1)
        (9, 193, 128, 1), // unsigned max(u32::MAX, 0)
        (7, 133, 133, 0), // equal and nonzero
        (9, 129, 130, 0), // second wins and is nonzero
    ] {
        let module = buffer_output_module(&[
            0x8007_0000 | op << 23 | b << 8 | a, // s_min/max s7, a, b
            0x8507_8081, // s_cselect_b32 s7, 1, 0
            0x7E00_0207, // v_mov_b32 v0, s7
        ]);
        let stores = module.calls("dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        assert_eq!(module.int_value(stores[0].1[4]), Some(flag), "opcode {op}, {a}, {b}");
    }
}

#[test]
fn buffer_atomic_sub_lowers_as_add_of_the_negated_dword() {
    let module = buffer_output_module(&[
        0x7E00_0283, // v_mov_b32 v0, 3
        0xE0CC_4000, 0x8002_0000, // buffer_atomic_sub v0, off, s[8:11], 0 glc
    ]);
    let atomic = module.calls("dx.op.atomicBinOp.i32");
    assert_eq!(atomic.len(), 1);
    let (old, args) = atomic[0];
    assert_eq!(module.int_value(args[2]), Some(0)); // DXIL atomic add
    assert_eq!(module.int_value(args[6]), Some(-3));
    let stores = module.calls("dx.op.rawBufferStore.i32");
    assert_eq!(stores.len(), 1);
    assert_eq!(stores[0].1[4], old);
}

#[test]
fn vop3_conversion_modifiers_affect_the_lowering() {
    for (op, first, second, modifier) in [
        (0x0Au32, 1 << 15, 0, "clamp"),
        (0x0B, 1 << 8, 0, "abs"),
        (0x0B, 0, 1 << 29, "neg"),
    ] {
        let vop1 = lower_valu(&[0x7E00_0000 | op << 9 | 0x101]).unwrap().dxil;
        let vop3 = |first: u32, second: u32| {
            lower_valu(&[0xD400_0000 | (0x180 + op) << 16 | first, 0x101 | second])
                .unwrap()
                .dxil
        };
        assert_eq!(vop1, vop3(0, 0), "VOP1/VOP3 control for op {op:#x}");
        assert_ne!(
            vop1,
            vop3(first, second),
            "VOP3 {modifier} was dropped for op {op:#x}"
        );
    }
}

#[test]
fn a_guarded_scalar_write_kills_a_stale_sgpr() {
    // s6 holds a missing value (timestamp) where s0 == 0 and 5 where
    // s0 != 0; the flag in v1 skips the first read on the s0 == 0 path.
    // After that, inside a guarded region (EXEC narrowed without a
    // branch), `v_readfirstlane_b32` overwrites s6 unconditionally before
    // s6 is read again.
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0002, // s_cbranch_scc1 -> join
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7E02_02C1, // v_mov_b32 v1, -1
        0x7D84_02C1, // join: v_cmp_eq_u32 vcc_lo, -1, v1
        0xBF86_0003, // s_cbranch_vccz -> after
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> after
        0xBE84_0380, // s_mov_b32 s4, 0
        0x7DA4_0080, // after: v_cmpx_eq_u32 exec_lo, 0, v0 (narrows EXEC)
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0 (guarded, writes SGPR)
        0x7DA4_0006, // v_cmpx_eq_u32 exec_lo, s6, v0 (reads new s6)
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    lowers(&words, group_ids_xy).expect("guarded v_readfirstlane overwrites stale s6");
    // Without the overwrite, the guarded compare reads the stale s6.
    let mut no_kill = words;
    no_kill[13] = 0xBF80_0000; // s_nop 0
    assert!(lowers(&no_kill, group_ids_xy).is_err());
    // With the flag set on both paths, the earlier read sees the stale s6.
    words[2] = 0x7E02_02C1; // v_mov_b32 v1, -1
    assert!(lowers(&words, group_ids_xy).is_err());
}

#[test]
fn a_stale_sgpr_stays_dead_through_a_loop_that_never_reads_it() {
    // As in `a_guarded_scalar_write_kills_a_stale_sgpr`: s6 holds a missing
    // value (timestamp) where s0 == 0, and the flag in v1 skips its read on
    // that path. The path then runs a loop that does not read s6, as the
    // console code of 52ab310c43b9f99c does with a sampler's stale
    // descriptor dword after the join that only its flag path reads.
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0002, // s_cbranch_scc1 -> join
        0xBE86_0385, // s_mov_b32 s6, 5
        0x7E02_02C1, // v_mov_b32 v1, -1
        0x7D84_02C1, // join: v_cmp_eq_u32 vcc_lo, -1, v1
        0xBF86_0003, // s_cbranch_vccz -> after
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // s_cbranch_scc1 -> after
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // after: s_mov_b32 s5, 0
        0x8105_8105, // loop: s_add_i32 s5, s5, 1
        0xBF0A_8405, // s_cmp_lt_u32 s5, 4
        0xBF85_FFFD, // s_cbranch_scc1 -> loop
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    lowers(&words, group_ids_xy).expect("s6 is dead at the loop's head");
    // A loop that reads s6 reads the stale value on the skipping path.
    words[13] = 0x8105_0605; // s_add_i32 s5, s5, s6
    assert!(lowers(&words, group_ids_xy).is_err());
}

#[test]
fn a_masked_vgpr_write_at_a_loop_head_does_not_kill_the_old_lanes() {
    let words = [
        0xBF82_0000, // s_branch -> loop head
        0x7D84_0080, // head: v_cmp_eq_u32 vcc_lo, 0, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0x7E36_0281, // v_mov_b32 v27, 1 (only active lanes)
        0xBEFE_0306, // s_mov_b32 exec_lo, s6
        0x7E38_031B, // v_mov_b32 v28, v27 (all lanes)
        0xBF82_0000, // s_branch -> latch
        0xBF06_8000, // latch: s_cmp_eq_u32 s0, 0
        0xBF85_FFF8, // s_cbranch_scc1 -> loop head
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [32, 1, 1] }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let mut p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let head = p.blocks.iter().position(|b| b.insts[0].machine.offset == 4).unwrap();
    let latch = p.blocks.iter().position(|b| b.insts[0].machine.offset == 28).unwrap();
    let edge = p.blocks[latch].preds.iter().position(|&b| b == head).unwrap();
    let reg = ir::Reg::V(27);
    assert!(st.guards[head][2].is_some());
    assert!(st.guards[head][4].is_none());
    // The decoded SSA normally adds a synthetic read of the old destination.
    // Exercise the back-edge shortcut even when only operand reads are present.
    p.blocks[head].insts[2].reads.retain(|&(r, _)| r != reg);
    assert!(!ir::LiveIn::of(&p.blocks).contains(head, reg));
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    for (n, b) in ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        lower.rpo[b] = n;
    }
    assert!(lower.rpo[head] < lower.rpo[latch]);
    assert!(!lower.dead_on_edge(latch, edge, reg));
}

#[test]
fn pixel_ordering_seeds_distinct_wave_ids_and_keeps_requested_early_depth() {
    let words = [
        0xBE80_0308u32, // s_mov_b32 s0, s8 (PRIM_MASK)
        0xBE81_0309,    // s_mov_b32 s1, s9 (collision and current wave IDs)
        0xBE82_03EF,    // s_mov_b32 s2, src_pops_exiting_wave_id
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 1,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 1 << 12,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let bad = crate::fxhash::FxHashMap::default();
    let previous = super::super::TEST_EARLY_DEPTH.replace(Some(true));
    let mut lowered = Lower::new(&parts, &bad, LowerMode::Normal);
    super::super::TEST_EARLY_DEPTH.set(previous);
    assert!(lowered.pops);
    assert_ne!(lowered.s.flags & flags::EARLY_DEPTH_STENCIL, 0);
    assert!(lowered.inputs().is_ok());
    let input = |reg| {
        let (_, input) = p.inputs.iter().find(|&&(r, _)| r == ir::Reg::S(reg)).unwrap();
        let Val::I32(value) = lowered.vals[input] else {
            panic!("missing POPS hardware input");
        };
        lowered.s.m.int_value(value).unwrap() as u32
    };
    assert_eq!(input(8), 0);
    let ids = input(9);
    assert_eq!(ids >> 31, 0);
    let collision = ids & 1023;
    let wave = (ids >> 16) & 1023;
    assert_ne!(collision, wave);
    let exit = lowered.operand(&p.blocks[0].insts[2], &crate::gfx10::Operand::Const(239)).unwrap();
    let exit = lowered.s.m.int_value(exit).unwrap() as u32;
    assert!(wave.wrapping_add(!collision) < exit.wrapping_add(!collision));
}

#[test]
fn an_unwound_wave_retry_restores_the_lowering_mode() {
    let failure = std::panic::catch_unwind(|| {
        super::with_local_waves_any(|| {
            assert!(super::LOCAL_WAVES.get());
            assert!(super::LOCAL_ANY.get());
            panic!("failed retry");
        });
    });
    assert!(failure.is_err());
    assert!(!super::LOCAL_WAVES.get());
    assert!(!super::LOCAL_ANY.get());
}

#[test]
fn a_computed_descriptor_address_is_read_from_the_view_address_table() {
    use super::super::{SLOT_VIEW_ADDRESSES, USER_VIEW_COUNT};

    let words = [
        0xBE84_0301, // s_mov_b32 s4, s1 (table)
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8000_0000 | 0x1e << 23 | 6 << 16 | 133 << 8, // s_lshl_b32 s6, s0, 5
        0xF408_0202, 0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6
        0x7E02_0208, // v_mov_b32 v1, s8
        0x7E04_0209, // v_mov_b32 v2, s9
        0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
        0xD834_0000, 0x0000_0200, // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    for kind in [RootType::Table, RootType::ResourceHeap] {
        let layout = || vec![root(RootType::Constants, 0, 0), root(kind, 1, 1)];
        let shader = lower_with(&words, layout(), vec![]).unwrap();
        assert!(shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES));
        assert!(shader.user_data.iter().any(|u| u.root == RootType::Other(USER_VIEW_COUNT)));

        // The descriptor's record count has no host value.
        let mut unsupported = words;
        unsupported[5] = 0x7E02_020A; // v_mov_b32 v1, s10
        assert!(lower_with(&unsupported, layout(), vec![]).is_err());
    }
}

#[test]
fn permlane_checks_the_current_wave_when_fetch_inactive_is_clear() {
    let layout = vec![RootParam { sgprs: 2, ..root(RootType::Constants, 0, 0) }];
    for opcode in [0xD777_0001, 0xD778_0001] {
        for wave64 in [false, true] {
            for opsel in 0..4 {
                let words = [
                    0x7E02_0287, // v_mov_b32 v1, 7
                    opcode | (opsel << 11), 0x0004_0100, // v_permlane[x]16_b32 v1, v0, s0, s1
                    0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
                    S_ENDPGM,
                ];
                let l = lower_wave(&words, layout.clone(), vec![], wave64).unwrap();
                assert!(l.wave_ops);
                assert_eq!(l.module.calls("dx.op.waveActiveBallot").len(), usize::from(opsel & 1 == 0));
            }
        }
    }
}

#[test]
fn title_view_indices_stop_before_the_memory_views() {
    use super::super::{SLOT_MEMORY, USER_VIEW_COUNT};

    // A buffer read through the table at s0 and, with `memory`, a dword
    // of title memory at the 64-bit address in root constants s[2:3].
    let words = |memory: bool| {
        let mut w = vec![
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xE030_2000, 0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
            0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
        ];
        if memory {
            w.extend([
                0xF400_0181, 0xFA00_0000, // s_load_dword s6, s[2:3], null
                0x7E04_0206, // v_mov_b32 v2, s6
                0xD834_0000, 0x0000_0200, // ds_write_b32 v0, v2
            ]);
        }
        w.push(S_ENDPGM);
        w
    };
    let layout = || {
        let constants = RootParam { sgprs: 2, ..root(RootType::Constants, 2, 1) };
        vec![root(RootType::Table, 0, 0), constants]
    };
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    let clamped = |s: &Lowered| s.user_data.iter().any(|u| u.root == RootType::Other(USER_VIEW_COUNT));

    let shader = lower_with(&words(true), layout(), used()).unwrap();
    assert!(shader.root_srvs.contains(&SLOT_MEMORY));
    assert!(clamped(&shader));

    let shader = lower_with(&words(false), layout(), used()).unwrap();
    assert!(!shader.root_srvs.contains(&SLOT_MEMORY));
    assert!(!clamped(&shader));
}

#[test]
fn computed_view_indices_clamp_to_the_host_slot_only_with_the_switch() {
    use super::super::USER_VIEW_COUNT;
    use super::super::bitcode::census::KINDS;

    // A buffer read through the descriptor the table at s0 holds at a byte
    // offset: `computed`, the root constant s2 (a slot number the program
    // is given), else none (the table's first entry).
    let words = |computed: bool| {
        vec![
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, if computed { 0x0400_0000 } else { 0xFA00_0000 }, // s_load_dwordx4 s[8:11], s[4:5], s2|null
            0xE030_2000, 0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
            0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ]
    };
    let layout = || {
        let constants = RootParam { sgprs: 2, ..root(RootType::Constants, 2, 1) };
        vec![root(RootType::Table, 0, 0), constants]
    };
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    let lower = |computed: bool, switch: Option<bool>| {
        let previous = super::super::TEST_HEAP_INDEX_CLAMP.replace(switch);
        let lowered = lower_with(&words(computed), layout(), used()).unwrap();
        super::super::TEST_HEAP_INDEX_CLAMP.set(previous);
        lowered
    };
    // The program has no other `dx.op` math call than a clamp's `UMin`.
    let clamps = |s: &Lowered| s.module.census().counts[KINDS.iter().position(|&k| k == "math_call").unwrap()];
    let asks_count = |s: &Lowered| s.user_data.iter().any(|u| u.root == RootType::Other(USER_VIEW_COUNT));

    // Off (`0`): no clamp.
    let off = lower(true, Some(false));
    assert_eq!(clamps(&off), 0);
    assert!(!asks_count(&off));

    // On (the default): the computed index is clamped (`UMin` with the host's word).
    let on = lower(true, Some(true));
    assert_eq!(lower(true, None).dxil, on.dxil);
    assert_ne!(on.dxil, off.dxil);
    assert_eq!(clamps(&on), 1);
    assert!(asks_count(&on));

    // A fixed place of a table keeps its form with the switch on.
    let fixed_on = lower(false, Some(true));
    assert_eq!(fixed_on.dxil, lower(false, Some(false)).dxil);
    assert_eq!(clamps(&fixed_on), 0);
    assert!(!asks_count(&fixed_on));
}

/// Lowers a pixel program that exports `v0..v3` to render target 0 in
/// compressed form, with `layout` as its root parameters and a 16-bit
/// render target declared as `comp` (9 floats, 5 unsigned integers, 4
/// signed ones). Gives the refusal's reason, if any.
fn compressed_export(layout: Vec<RootParam>, comp: u8) -> Option<&'static str> {
    use super::super::container::SigElement;
    use crate::native::PsInput;
    // exp mrt0 v0, v1, off, off compr done vm; s_endpgm
    let words = [0xF800_1C0F, 0x0000_0201, S_ENDPGM];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout,
        used: vec![],
        io: StageIo::Ps {
            inputs: Vec::<PsInput>::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    let p = ir::build(&native.code, false, 4).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    match lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
        prims: vec![],
        mesh_stride: 0,
    }) {
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(_) => Some("another error"),
        Ok(_) => None,
    }
}

/// A compressed export is taken apart only for a program made from loose
/// pieces: a title's container keeps the refusal, whatever its signature
/// declares.
#[test]
fn a_compressed_export_is_unpacked_only_for_pieces() {
    let ours = |code| RootParam {
        root: RootType::Other(code),
        table_offset_dwords: 0,
        sgprs: 0,
        base_register: 0,
        user_data: 0,
        slot: u8::MAX,
    };
    for comp in [9, 5, 4] {
        assert_eq!(
            compressed_export(vec![], comp),
            Some("a compressed export"),
            "a title's program, comp {comp}"
        );
        // the host's own codes (0x100 range) are not pieces either
        assert_eq!(
            compressed_export(vec![ours(0x101)], comp),
            Some("a compressed export"),
            "a host-computed code, comp {comp}"
        );
        assert_eq!(
            compressed_export(vec![ours(crate::native::PIXEL_PIECES)], comp),
            None,
            "a program made from pieces, comp {comp}"
        );
    }
}

/// `s_pack_ll_b32_b16` joins the low halves of its sources and leaves SCC
/// alone (the compare before it sets SCC, the select after it reads it).
#[test]
fn scalar_pack_takes_low_halves_and_keeps_scc() {
    for (second, want) in [(7u32, 0xDEF0_5678u32 as i32), (8, 0)] {
        let module = buffer_output_module(&[
            0xBE82_03FF, 0x1234_5678, // s_mov_b32 s2, 0x12345678
            0xBE83_03FF, 0x9ABC_DEF0, // s_mov_b32 s3, 0x9abcdef0
            0xBE84_0387,              // s_mov_b32 s4, 7
            0xBE85_0380 | second,     // s_mov_b32 s5, <second>
            0xBF06_0504,              // s_cmp_eq_u32 s4, s5
            0x9907_0302,              // s_pack_ll_b32_b16 s7, s2, s3
            0x8507_8007,              // s_cselect_b32 s7, s7, 0
            0x7E00_0207,              // v_mov_b32 v0, s7
        ]);
        let stores = module.calls("dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        assert_eq!(module.int_value(stores[0].1[4]), Some(i64::from(want)), "s5 = {second}");
    }
}

/// The 2D image store of `store` after v0, v1 (its coordinates) are set to
/// 0 and `setup` has run, from a UAV texture in the table at s0.
fn image_store_module(setup: &[u32], store: [u32; 2]) -> super::super::bitcode::Module {
    let words = [
        &[
            0xBE81_0380, // s_mov_b32 s1, 0
            0xF40C_0200,
            0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
        ][..],
        setup,
        &store,
        &[S_ENDPGM],
    ]
    .concat();
    table_module(&words, 0, 8)
}

/// A store that leaves channels out of its mask writes them as zero: the
/// console clears them, it does not keep the texel's old value, and the
/// enabled channels come from consecutive registers.
#[test]
fn an_image_store_of_some_channels_writes_zero_to_the_rest() {
    // v_mov_b32 v<n>, src
    let mov = |n: u32, src: u32| 0x7E00_0200 | n << 17 | src;
    // dmask 0x9: x from v6 (-2.0), w from v7 (0.5)
    let module = image_store_module(&[mov(6, 245), mov(7, 240)], [0xF020_1908, 0x0002_0600]);
    let stores = module.calls("dx.op.textureStore.f32");
    assert_eq!(stores.len(), 1);
    let args = stores[0].1;
    let channels: Vec<_> = args[5..9].iter().map(|&v| module.float_bits(v)).collect();
    assert_eq!(channels[1..3], [Some(0), Some(0)], "{channels:x?}");
    assert_eq!(channels[0], Some((-2.0f32).to_bits()), "{channels:x?}");
    assert_eq!(channels[3], Some(0.5f32.to_bits()), "{channels:x?}");
    // d16 dmask 0x7: x and y from the halves of v8, z from the low half of v9
    let module = image_store_module(
        &[mov(8, 255), 0x4000_3C00, mov(9, 255), 0x4400],
        [0xF020_1708, 0x8002_0800],
    );
    let stores = module.calls("dx.op.textureStore.f32");
    assert_eq!(stores.len(), 1);
    assert_eq!(module.float_bits(stores[0].1[8]), Some(0), "w is zero");
    let halves: Vec<_> = module
        .calls("dx.op.legacyF16ToF32")
        .iter()
        .map(|(_, a)| module.int_value(a[1]).map(|x| x as u32 & 0xFFFF))
        .collect();
    assert_eq!(halves, [Some(0x3C00), Some(0x4000), Some(0x4400)]);
}

/// A UAV texture in the table at s0.
fn image_uav() -> Vec<UsedResource> {
    vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot: 0,
    }]
}

/// A store of some channels into a view the program also counts in (an
/// image atomic on the same descriptor) stays refused.
#[test]
fn an_image_store_of_some_channels_into_a_counted_view_is_refused() {
    let words = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF40C_0200,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0xF044_3108,
        0x0002_0200, // image_atomic_add v2, v[0:1], s[8:15] dmask:0x1 2D glc
        0xF020_1308,
        0x0002_0200, // image_store v[2:3], v[0:1], s[8:15] dmask:0x3 2D
        S_ENDPGM,
    ];
    let err = lower_with(&words, vec![root(RootType::Table, 0, 0)], image_uav())
        .err()
        .expect("refused");
    assert!(format!("{err:?}").contains("counts in"), "{err:?}");
}

/// A typed buffer store that names fewer than four channels writes the
/// others as zero, as the console does.
#[test]
fn a_typed_buffer_store_of_some_channels_writes_zero_to_the_rest() {
    // buffer_store_format_* v<vdata>, v0, s[8:11], 0 idxen
    let store = |op: u32, vdata: u32| {
        [0xE000_0000 | (op & 0x7F) << 18 | (op >> 7) << 25 | 1 << 13, 0x8002_0000 | vdata << 8]
    };
    let program = |setup: &[u32], op: u32| {
        let words = [
            &[
                0xBE81_0380, // s_mov_b32 s1, 0
                0xF408_0200,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
                0x7E00_0280, // v_mov_b32 v0, 0
            ][..],
            setup,
            &store(op, 2),
            &[S_ENDPGM],
        ]
        .concat();
        table_module(&words, 16, 4)
    };
    // xyz: 1.0, 2.0, 4.0 then a zero w
    let module = program(&[0x7E04_02F2, 0x7E06_02F4, 0x7E08_02F6], 0x06);
    let stores = module.calls("dx.op.bufferStore.f32");
    assert_eq!(stores.len(), 1, "one typed store");
    let channels: Vec<_> = stores[0].1[4..8].iter().map(|&v| module.float_bits(v)).collect();
    assert_eq!(channels[3], Some(0), "{channels:x?}");
    assert_eq!(channels[0], Some(1.0f32.to_bits()), "{channels:x?}");
    // x alone: y, z and w are zero
    let module = program(&[0x7E04_02F2], 0x04);
    let stores = module.calls("dx.op.bufferStore.f32");
    assert_eq!(stores.len(), 1, "one typed store");
    let channels: Vec<_> = stores[0].1[4..8].iter().map(|&v| module.float_bits(v)).collect();
    assert_eq!(channels[1..], [Some(0), Some(0), Some(0)], "{channels:x?}");
}

#[test]
fn a_waterfall_loop_that_sizes_by_a_shifted_index_takes_the_kind_of_the_sampled_one() {
    // As above, but v7 holds the entry's index and each loop shifts the first lane's index
    // left by 5 to the byte offset (`s_lshl_b32`, the title's form), and the sizing loop
    // loads only four dwords, of which dword 2 has no view address: the two loads are of
    // the same descriptor only through the shift.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0203,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x7E04_0D00, // v_cvt_f32_u32 v2, v0
        0x7E06_0302, // v_mov_b32 v3, v2
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x360E_0081, // v_and_b32 v7, 1, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBE97_037E, // s_mov_b32 s23, exec_lo
        0xBE95_037E, // s_mov_b32 s21, exec_lo
        0x7E28_0507, // L1: v_readfirstlane_b32 s20, v7
        0x7DA4_0E14, // v_cmpx_eq_u32 exec_lo, s20, v7
        0x8F14_8514, // s_lshl_b32 s20, s20, 5
        0xF408_0302,
        0x2800_0000, // s_load_dwordx4 s[12:15], s[4:5], s20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD54E_0008,
        0x0278_1A0E, // v_alignbit_b32 v8, s14, s13, 30
        0xBE95_4715, // s_andn2_wrexec_b32 s21, s21
        0xBF89_FFF6, // s_cbranch_execnz L1
        0xBEFE_0317, // s_mov_b32 exec_lo, s23
        0xBE95_037E, // s_mov_b32 s21, exec_lo
        0x7E28_0507, // L2: v_readfirstlane_b32 s20, v7
        0x7DA4_0E14, // v_cmpx_eq_u32 exec_lo, s20, v7
        0x8F14_8514, // s_lshl_b32 s20, s20, 5
        0xF40C_0302,
        0x2800_0000, // s_load_dwordx8 s[12:19], s[4:5], s20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:2D
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBE95_4715, // s_andn2_wrexec_b32 s21, s21
        0xBF89_FFF5, // s_cbranch_execnz L2
        0xBEFE_0317, // s_mov_b32 exec_lo, s23
        0xE070_1000,
        0x800A_0810, // buffer_store_dword v8, v16, s[40:43], 0 offen
        S_ENDPGM,
    ];
    let (layout, used) = texture_and_uav_tables();
    lower_wave(&words, layout, used, false).unwrap();
}


/// Lowers `body`, then exports of `v1` (parameter 0 and the position) and a triangle, as a
/// wave64 mesh program of 64 lanes, whose lane masks are no numbers.
fn mesh(body: &[u32]) -> Result<Lowered, crate::ShaderError> {
    mesh_with(body, lower)
}

fn mesh_with(
    body: &[u32],
    emit: impl FnOnce(&Parts<'_>) -> Result<Lowered, crate::ShaderError>,
) -> Result<Lowered, crate::ShaderError> {
    use crate::emit::container::SigElement;
    use crate::native::{MeshIo, Usage, VsOutput};
    const EXPORTS: &[u32] = &[
        0xF800_020F, 0x0101_0101, // exp param0 v1, v1, v1, v1
        0x7E12_02FF, 0x0020_0400, // v_mov_b32 v9, 0x200400 (corners 0, 1, 2)
        0xF800_0941, 0x0000_0009, // exp prim v9, off, off, off done
        0xF800_08CF, 0x0101_0101, // exp pos0 v1, v1, v1, v1 done
        0xBF81_0000, // s_endpgm
    ];
    let words: Vec<u32> = [body, EXPORTS].concat();
    let element = |name: &str, kind, row| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16: false, pack2: false }],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, true, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    emit(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![element("SV_Position", 3, 0), element("TEXCOORD", 0, 1)],
        prims: vec![],
        mesh_stride: 32,
    })
}

#[test]
fn a_mesh_program_reads_sgprs_past_its_user_data_as_zero() {
    let read = |sgpr: u32| mesh(&[0x7E02_0200 | sgpr]); // v_mov_b32 v1, s<sgpr>
    assert!(read(49).is_ok(), "{:?}", read(49).err());
    let err = read(39).err().expect("refused");
    assert!(err.to_string().contains("a hardware SGPR input"), "{err}");
}

#[test]
fn image_descriptor_null_test_sets_a_format_bit_for_nonzero_width() {
    let mut words = [
        0xBE84_0300, 0xBE85_0380, // s[4:5] = texture table
        0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
        0xBE88_0380, 0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // static sampler
        0xF000_0108, 0x0003_0C02, // image_load v12, v[2:3], s[12:19] dmask:0x1 2D
        0x1018_18F2,              // v_mul_f32 v12, 1.0, v12 (proven float -> Tier 0)
        0xD834_0000, 0x0000_0C00, // ds_write_b32 v0, v12
        0xBF06_800D, // s_cmp_eq_u32 s13, 0
        0x8507_8081, // s_cselect_b32 s7, 1, 0
        0x7E04_0207, // v_mov_b32 v2, s7
        0xD834_0004, 0x0000_0200, // ds_write_b32 v0, v2 offset:4
        S_ENDPGM,
    ];
    for (compare, marker) in [(0xBF06_800D, true), (0xBF06_810D, false)] {
        words[13] = compare; // zero test or comparison against 1
        let (layout, used) = texture_tables();
        let shader = lower_with(&words, layout, used).unwrap();
        assert!(shader.module.calls("dx.op.getDimensions").len() == 1);
        assert_eq!(shader.module.or_with_constant(1 << 20), marker);
        assert_eq!(shader.root_srvs.contains(&crate::emit::SLOT_STRIDES), marker);
    }
}

const SWAPPED_COPIES: &[u32] = &[
    0xD4C4_000A,
    0x0002_0090, // v_cmp_gt_u32 s10, 16, v0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xBE94_0387, // s_mov_b32 s20, 7
    0xBE95_0314, // s_mov_b32 s21, s20
    0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
    0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
    0xBF88_0006, // s_cbranch_execz JOIN
    0x890A_140A, // s_xor_b32 s10, s10, s20
    0x8914_140A, // s_xor_b32 s20, s10, s20
    0x890A_140A, // s_xor_b32 s10, s10, s20 (s10: 7)
    0x8915_0A15, // s_xor_b32 s21, s21, s10
    0x890A_0A15, // s_xor_b32 s10, s21, s10
    0x8915_0A15, // s_xor_b32 s21, s21, s10 (s21: what s10 held, 7)
    0x887E_067E, // JOIN: s_or_b32 exec_lo, exec_lo, s6
    0x7E04_0215, // v_mov_b32 v2, s21
    0xD834_0000,
    0x0000_0201, // ds_write_b32 v1, v2
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_join_of_swapped_copies_of_one_value_is_that_value() {
    if let Err(e) = lower_with(SWAPPED_COPIES, vec![], vec![]) {
        panic!("{e}");
    }
}

#[test]
fn a_join_of_two_different_swapped_values_has_no_common_leaf() {
    let code: Vec<u8> = SWAPPED_COPIES.iter().map(|&w| {
        if w == 0xBE95_0314 { 0xBE95_0388 } else { w }
    }).flat_map(u32::to_le_bytes).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15, threads: [32, 1, 1] }),
        code,
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &[], native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let bad = Default::default();
    let lower = Lower::new(&parts, &bad, LowerMode::Normal);
    let join = p.blocks.iter().flat_map(|b| &b.phis)
        .find(|phi| phi.reg == ir::Reg::S(21)).unwrap();
    assert_eq!(lower.copy_leaf(join.value), None);
}

const MERGE: &[u32] = &[
    0xBE9D_0380, // s_mov_b32 s29, 0
    0xBEC0_0480, // s_mov_b64 s[64:65], 0
    0xBEE4_0480, // s_mov_b64 s[100:101], 0
    0xBE96_047E, // loop: s_mov_b64 s[22:23], exec
    0xBF0D_801D, // s_bitcmp1_b32 s29, 0
    0xBF84_0005, // s_cbranch_scc0 merge
    0x7DA8_0088, // v_cmpx_gt_u32 8, v0
    0xBEC6_3A16, // s_andn2_wrexec_b64 s[70:71], s[22:23]
    0xBF88_0005, // s_cbranch_execz join
    0xBEE4_0440, // s_mov_b64 s[100:101], s[64:65]
    0xBEFE_0446, // s_mov_b64 exec, s[70:71]
    0x7D82_0094, // merge: v_cmp_lt_u32 vcc, 20, v0
    0x8AC0_7E64, // s_andn2_b64 s[64:65], s[100:101], exec
    0x88C0_6A40, // s_or_b64 s[64:65], s[64:65], vcc
    0xBEFE_0416, // join: s_mov_b64 exec, s[22:23]
    0x801D_811D, // s_add_u32 s29, s29, 1
    0xBF06_841D, // s_cmp_eq_u32 s29, 4
    0xBF84_FFF1, // s_cbranch_scc0 loop
    0xD501_0001, // v_cndmask_b32 v1, 0, 1, s[64:65]
    0x0101_0280,
];

fn mesh_merge(body: &[u32], preserves_skip: bool) {
    mesh_with(body, |parts| {
        let bad = Default::default();
        let l = Lower::new(parts, &bad, LowerMode::Normal);
        let preserves = parts.p.blocks.iter().enumerate().any(|(b, block)| {
            block.phis.iter().filter(|phi| phi.reg == ir::Reg::S(64)).any(|phi| {
                phi.args.iter().enumerate().any(|(n, &arg)| {
                    let Some(merge) = l.mask_merge(arg) else { return false };
                    block.preds.iter().zip(&phi.args).enumerate().any(|(k, (&q, &skip))| {
                        k != n && l.pair_high(skip).is_some_and(|hi| {
                            l.merge_keeps_skip(b, q, merge.block, merge.old, [skip, hi])
                        })
                    })
                })
            })
        });
        assert_eq!(preserves, preserves_skip);
        let optimized = parts.p.blocks.iter().enumerate().any(|(b, block)| {
            block.phis.iter().filter(|phi| phi.reg == ir::Reg::S(64)).any(|phi| {
                (0..block.preds.len()).any(|edge| l.merged_mask_on_edge(b, &phi.args, edge).is_some())
            })
        });
        assert_eq!(optimized, preserves_skip);
        lower(parts)
    }).unwrap();
}

#[test]
fn a_mask_merged_under_exec_keeps_the_old_bits_of_the_lanes_that_skip() {
    mesh_merge(MERGE, true);
}

#[test]
fn a_merge_of_another_mask_is_no_merge_of_the_old_one() {
    let body: Vec<_> = MERGE.iter().map(|&w| if w == 0x8AC0_7E64 { 0x8AC0_7E16 } else { w }).collect();
    mesh_merge(&body, false);
}

fn lower_at_title_address(words: &[u32], address: u64) -> Lowered {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam { sgprs: 2, ..root(RootType::Constants, 0, 0) }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 2 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    // Supply concrete root constants after resource tracking so it sees
    // the same input-dependent address as the runtime shader.
    for (reg, value) in [(ir::Reg::S(0), address as u32), (ir::Reg::S(1), (address >> 32) as u32)] {
        let input = p.inputs.iter().find(|(r, _)| *r == reg).unwrap().1;
        lower.vals.insert(input, Val::I32(lower.s.m.i32(value)));
    }
    match lower.run(false) {
        Ok(shader) => shader,
        Err(super::Stop::Fail(e)) => panic!("{e}"),
        Err(super::Stop::Retry(v, why)) => panic!("{v:?}: {why}"),
        Err(super::Stop::Unbank) => panic!("unbank"),
        Err(super::Stop::Unslim) => panic!("unslim"),
    }
}

fn directory_offsets(shader: &Lowered) -> Vec<u32> {
    let mut offsets: Vec<_> = shader.module.calls("dx.op.rawBufferLoad.f32").iter()
        .filter(|(_, args)| shader.module.int_value(args[4]) == Some(3))
        .filter_map(|(_, args)| shader.module.clamped_int_value(args[2]))
        .collect();
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

#[test]
fn global_multi_dword_accesses_use_both_title_pages() {
    for (load, store) in [(0x34, 0x74), (0x3c, 0x7c), (0x38, 0x78)] {
        let words = [
            0x7E00_0200, // v_mov_b32 v0, s0 (title address lo)
            0x7E02_0201, // v_mov_b32 v1, s1 (title address hi)
            0xDC00_8000 | load << 16, 0x047D_0000, // global_load_dwordxN v[4:...], v[0:1], null
            0xDC00_8000 | store << 16, 0x007D_0400, // global_store_dwordxN v[0:1], v[4:...], null
            S_ENDPGM,
        ];
        let shader = lower_at_title_address(&words, 0x003F_FFFC);
        assert_eq!(directory_offsets(&shader), [63 * 8, 64 * 8]);
        let shader = lower_at_title_address(&words, 0x003F_FFC0);
        assert_eq!(directory_offsets(&shader), [63 * 8]);
    }
}

#[test]
fn a_near_global_load_still_splits_words_between_title_pages() {
    let words = [
        0x7E00_0200, // v_mov_b32 v0, s0 (title address lo)
        0x7E02_0201, // v_mov_b32 v1, s1 (title address hi)
        0x7E18_0280, // v_mov_b32 v12, 0
        0xDC30_8000, 0x087D_0000, // global_load_dword v8, v[0:1], null
        0xD834_0000, 0x0000_080C, // ds_write_b32 v12, v8
        0xDC38_8000, 0x047D_0000, // global_load_dwordx4 v[4:7], v[0:1], null
        0xD834_0004, 0x0000_040C, // ds_write_b32 v12, v4 offset:4
        0xD834_0008, 0x0000_050C, // ds_write_b32 v12, v5 offset:8
        0xD834_000C, 0x0000_060C, // ds_write_b32 v12, v6 offset:12
        0xD834_0010, 0x0000_070C, // ds_write_b32 v12, v7 offset:16
        S_ENDPGM,
    ];
    let shader = lower_at_title_address(&words, 0x003F_FFFC);
    assert_eq!(directory_offsets(&shader), [63 * 8, 64 * 8]);
    let shader = lower_at_title_address(&words, 0x003F_FFC0);
    assert_eq!(directory_offsets(&shader), [63 * 8]);
}

#[test]
fn scalar_multi_dword_accesses_use_both_title_pages() {
    for (op, count) in [(1, 2), (2, 4), (3, 8), (4, 16)] {
        let mut words = vec![
            0xF400_0200 | op << 18, 0xFA00_0000, // s_load_dwordxN s[8:...], s[0:1], null
        ];
        for k in 0..count {
            words.extend([
                0x7E02_0208 + k, // v_mov_b32 v1, s[8 + k]
                0xD834_0000 | (4 * k), 0x0000_0100, // ds_write_b32 v0, v1 offset:4*k
            ]);
        }
        words.push(S_ENDPGM);
        let shader = lower_at_title_address(&words, 0x003F_FFFC);
        assert_eq!(directory_offsets(&shader), [63 * 8, 64 * 8]);
        let shader = lower_at_title_address(&words, 0x003F_FFC0);
        assert_eq!(directory_offsets(&shader), [63 * 8]);
    }
}

fn packed_entry<const N: usize>(
    words: &[u32],
    outputs: impl FnOnce(&mut Lower<'_>) -> [super::V; N],
) -> Vec<[u32; N]> {
    use super::super::bitcode::thread_ticket_tests::entry_values;

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code: words.iter().copied().chain([S_ENDPGM]).flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let initial = structure::structure(&p).unwrap();
    let wide = initial.wave_any.iter().enumerate()
        .filter_map(|(b, k)| k.is_some().then_some(b)).collect();
    let st = structure::structure_wide(&p, &wide).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&initial)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        res: &res,
        io: &io,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Packed(64));
    assert!(lower.inputs().is_ok());
    lower.p_inputs();
    for i in 0..p.blocks[0].insts.len() {
        assert!(lower.p_inst(0, i).is_ok());
    }
    let outputs = outputs(&mut lower);
    entry_values(&lower.s.m, lower.s.entry, &[(0, (0..32).collect())], outputs, lower.s.lds_dwords)
}

#[test]
fn packed_ballot_keeps_guest_lanes_in_their_mask_dwords() {
    for (lane, expected) in [(8, [1 << 8, 0]), (40, [0, 1 << 8])] {
        // v_cmp_eq_u32 vcc, lane, v0
        let values = packed_entry(&[0x7d84_0000 | (128 + lane)], |l| {
            let cmp = &l.x.p.blocks[0].insts[0];
            [106, 107].map(|r| l.mask_dword(cmp.write(ir::Reg::S(r)).unwrap()).unwrap())
        });
        assert_eq!(values, vec![expected; 32]);
    }
}

#[test]
fn split_wave_mask_selects_guest_bits_in_both_host_waves() {
    use super::super::bitcode::thread_ticket_tests::entry_values;
    let native = NativeProgram {
        stage: HwStage::Cs, wave64: true, vgprs: 8, layout: vec![], used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code: [0x7E0E_02FAu32, 0xFFFF_B100, S_ENDPGM].into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let previous = super::TEST_HOST_WAVE.replace(Some(32));
    lower_compute_with(&native, |parts| {
        let bad = Default::default();
        let mut l = Lower::new(parts, &bad, LowerMode::Normal);
        assert!(l.halves.is_some() && l.exchange.is_none());
        let (low, high) = (0x80aa_00ffu32, 0x4123_fe01u32);
        let lo = l.s.m.i32(low);
        let hi = l.s.m.i32(high);
        let bit = l.lane_bit(l.s.entry, lo, Some(hi)).unwrap();
        let waves = [(0, (0..32).collect()), (0, (32..64).collect())];
        let got = entry_values(&l.s.m, l.s.entry, &waves, [bit], l.s.lds_dwords);
        let mask = u64::from(low) | (u64::from(high) << 32);
        for (lane, [bit]) in got.into_iter().enumerate() {
            assert_eq!(bit, ((mask >> lane) & 1) as u32, "guest lane {lane}");
        }
        lower(parts)
    }).unwrap();
    super::TEST_HOST_WAVE.set(previous);
}

#[test]
fn packed_readlane_returns_lane_40_to_both_halves() {
    // v_readlane_b32 s6, v0, 40
    let values = packed_entry(&[0x7e02_0300, 0xd760_0006, 0x0001_5100], |l| {
        let value = l.x.p.blocks[0].insts[1].write(ir::Reg::S(6)).unwrap();
        let lo = l.i32_of(value).unwrap();
        l.p_swap();
        let hi = l.i32_of(value).unwrap();
        l.p_swap();
        [lo, hi]
    });
    assert_eq!(values, vec![[40, 40]; 32]);
}

#[test]
fn packed_scc_branch_observes_exec_in_both_halves() {
    for (probe, taken) in [(8, 0), (40, 0), (49, 1)] {
        let values = packed_entry(&[
            0x7d88_00b0, // v_cmp_gt_u32 vcc, 48, v0
            0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
            0x7d84_0000 | (128 + probe), // v_cmp_eq_u32 vcc, probe, v0
            0x8792_7e6a, // s_and_b64 s[18:19], vcc, exec
            0xbf84_0001, // s_cbranch_scc0 to s_endpgm
            0xbf80_0000, // s_nop
        ], |l| {
            let structure::LaneExit::Branch { when, .. } = l.x.st.exits[0] else {
                panic!("expected an SCC branch");
            };
            assert!(l.x.st.is_wave_branch(0));
            [l.wave_wide(0, when).unwrap()]
        });
        assert_eq!(values, vec![[taken]; 32], "guest lane {probe}");
    }
}

// ---- float operations evaluated on the CPU (`bitcode::const_eval_tests`) ----

/// `vgpr(n)`: VGPR n as a VOP source.
const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `op vdst, src0, src1, src2` with `abs` and `neg` (bit k: source k).
const fn vop3_mod(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, abs: u8, neg: u8) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (abs as u32 & 7) << 8 | vdst as u32,
        (neg as u32 & 7) << 29
            | (src0 as u32 & 0x1FF)
            | (src1 as u32 & 0x1FF) << 9
            | (src2 as u32 & 0x1FF) << 18,
    ]
}

/// `v_mov_b32 v<n>, <literal>`.
const fn mov_literal(n: u8, bits: u32) -> [u32; 2] {
    [0x7E00_02FF | (n as u32) << 17, bits]
}

/// The bits of VGPR `dst` after `body` runs with v1, v2, v3 set to `inputs`: the one-block
/// compute program lowered, its value of `dst` evaluated on the CPU (IEEE 754 with
/// subnormals kept, which is where a float compare against zero and a bit test differ).
fn valu_bits(body: &[u32], dst: u8, inputs: [u32; 3]) -> u32 {
    valu_lowered(body, dst, inputs, |m, x| {
        super::super::bitcode::const_eval_tests::constant_bits_given(m, x, &|name, _| {
            assert_eq!(name, "dx.op.threadIdInGroup.i32");
            0 // lane zero
        }) as u32
    })
}

/// [`valu_bits`]'s program lowered, and `look` given its module and the value of `dst`.
fn valu_lowered<R>(
    body: &[u32],
    dst: u8,
    inputs: [u32; 3],
    look: impl FnOnce(&super::super::bitcode::Module, super::super::bitcode::V) -> R,
) -> R {
    let mut words: Vec<u32> = (0..3).flat_map(|k| mov_literal(k as u8 + 1, inputs[k])).collect();
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    assert!(lower.inputs().is_ok());
    for i in 0..p.blocks[0].insts.len() {
        match lower.inst(0, i) {
            Ok(()) => {}
            Err(super::Stop::Fail(err)) => panic!("{err}"),
            Err(super::Stop::Retry(_, why)) => panic!("{why}"),
            Err(super::Stop::Unbank) => panic!("unbank"),
            Err(super::Stop::Unslim) => panic!("unslim"),
        }
    }
    let last = p.blocks[0].insts.iter().rev().find_map(|inst| inst.write(ir::Reg::V(dst)));
    let Some(Val::I32(x)) = last.and_then(|v| lower.vals.get(&v).copied()) else {
        panic!("no value of v{dst}");
    };
    look(&lower.s.m, x)
}

#[test]
fn native_half_fma_rounds_once_and_preserves_denormals() {
    let old = TEST_NATIVE_F16.replace(Some(true));
    let op = vop3_mod(0x34b, 0, vgpr(1), vgpr(2), vgpr(3), 0, 0);
    for (a, b, c, expected) in [
        (0x1001, 0xBBFE, 0x3C01, 0x3C01), // just above the halfway point
        (0x0001, 0x3800, 0, 0),           // halfway to smallest denormal
        (0x0001, 0x3E00, 0, 0x0002),      // ties to even
        (0x03FF, 0x3C00, 0x0001, 0x0400), // joins the normal range
        (0x8001, 0x3800, 0x8000, 0x8000), // negative underflow
        (0x3C00, 0x8000, 0x8000, 0x8000), // signed zero
        (0x3C00, 0x3C00, 0xBC00, 0),      // exact cancellation
        (0x7BFF, 0x3C00, 0x7BFF, 0x7C00), // overflow
    ] {
        assert_eq!(valu_bits(&op, 0, [a, b, c]) & 0xFFFF, expected, "{a:x}*{b:x}+{c:x}");
    }
    let mut clamp = op;
    clamp[0] |= 1 << 15;
    for (inputs, expected) in [
        ([0x3C00, 0x3C00, 0x3C00], 0x3C00),
        ([0xBC00, 0x3C00, 0], 0),
        ([0x0001, 0x3C00, 0], 0x0001),
        ([0x7C00, 0, 0], 0),
    ] {
        assert_eq!(valu_bits(&clamp, 0, inputs) & 0xFFFF, expected);
    }
    let mac = vop2(0x36, 3, vgpr(1), 2);
    assert_eq!(valu_bits(&[mac], 3, [0x1001, 0xBBFE, 0xABCD_3C01]), 0xABCD_3C01);
    let mut high = vop3_mod(0x34b, 3, vgpr(1), vgpr(2), vgpr(3), 0, 0);
    high[0] |= 1 << 11 | 1 << 12 | 1 << 13 | 1 << 14;
    assert_eq!(valu_bits(&high, 3, [0x1001_0000, 0xBBFE_0000, 0x3C01_ABCD]), 0x3C01_ABCD);
    let modified = vop3_mod(0x34b, 0, vgpr(1), vgpr(2), vgpr(3), 1, 1);
    assert_eq!(valu_bits(&modified, 0, [0xBC00, 0x3C00, 0]) & 0xFFFF, 0xBC00);
    TEST_NATIVE_F16.set(old);
}

#[test]
fn native_half_follows_the_host_unless_set() {
    // unset or empty: what the host said (Metal on, a D3D12 adapter by Native16BitShaderOpsSupported)
    for value in [None, Some(""), Some("  ")] {
        assert!(native_f16_choice(value, true), "{value:?}");
        assert!(!native_f16_choice(value, false), "{value:?}");
    }
    // set: the value decides on any host
    for host in [false, true] {
        for value in [Some("1"), Some("on"), Some(" 1 ")] {
            assert!(native_f16_choice(value, host), "{value:?} host={host}");
        }
        for value in [Some("0"), Some("off"), Some("2")] {
            assert!(!native_f16_choice(value, host), "{value:?} host={host}");
        }
    }
}

#[test]
fn native_half_fma_declares_dxil_native_types_only_when_used() {
    let op = vop3_mod(0x34b, 0, vgpr(1), vgpr(2), vgpr(3), 0, 0);
    for enabled in [false, true] {
        let old = TEST_NATIVE_F16.replace(Some(enabled));
        let shader = lower_valu(&op).unwrap();
        TEST_NATIVE_F16.set(old);
        assert_eq!(!shader.module.calls("dx.op.tertiary.f16").is_empty(), enabled);
        let c = crate::Container::parse(&shader.dxil).unwrap();
        let flags = u64::from_le_bytes(c.part(crate::FourCC::SFI0).unwrap().data.try_into().unwrap());
        assert_eq!(flags & 0x40000 != 0, enabled);
    }
}

#[test]
fn half_narrow_one_add_rounds_at_denormal_boundaries() {
    let old = TEST_NATIVE_F16.replace(Some(true));
    let nearest = TEST_F16_NEAREST.replace(Some(true));
    let op = 0x7E00_0000 | 0x00A << 9 | u32::from(vgpr(1));
    for mantissa in 0..1024u32 {
        let tie = (mantissa as f32 + 0.5) * 2f32.powi(-24);
        for (bits, expected) in [
            (tie.to_bits() - 1, mantissa),
            (tie.to_bits(), mantissa + (mantissa & 1)),
            (tie.to_bits() + 1, mantissa + 1),
        ] {
            assert_eq!(valu_bits(&[op], 0, [bits, 0, 0]) & 0xFFFF, expected);
            assert_eq!(valu_bits(&[op], 0, [bits | 0x8000_0000, 0, 0]) & 0xFFFF, expected | 0x8000);
        }
    }
    for (f, expected) in [(1.0, 0x3C00), (65504.0, 0x7BFF), (65520.0, 0x7C00), (f32::INFINITY, 0x7C00)] {
        assert_eq!(valu_bits(&[op], 0, [f.to_bits(), 0, 0]) & 0xFFFF, expected);
    }
    TEST_F16_NEAREST.set(nearest);
    TEST_NATIVE_F16.set(old);
}

/// `v_cvt_f16_f32` of `bits` to nearest under `VICTORY_SHADER_F16_NEAREST_NATIVE` `native`,
/// with native 16-bit operations on and the entry FLOAT_MODE `mode`.
fn f16_nearest_with(native: bool, mode: Option<u8>, bits: u32) -> u32 {
    let op = 0x7E00_0000 | 0x00A << 9 | u32::from(vgpr(1));
    let old = TEST_NATIVE_F16.replace(Some(true));
    let nearest = TEST_F16_NEAREST.replace(Some(true));
    let switch = super::round16::TEST_NATIVE.replace(Some(native));
    let r = crate::emit::with_entry_float_mode(mode, || valu_bits(&[op], 0, [bits, 0, 0]) & 0xFFFF);
    super::round16::TEST_NATIVE.set(switch);
    TEST_F16_NEAREST.set(nearest);
    TEST_NATIVE_F16.set(old);
    r
}

#[test]
fn f16_nearest_native_gives_the_integer_forms_bits() {
    // FLOAT_MODE 0xC0: 16-bit rounding to nearest even, 16-bit denormals kept.
    let rne = Some(0xC0);
    let tie = |mantissa: u32| ((mantissa as f32 + 0.5) * 2f32.powi(-24)).to_bits();
    let mut inputs = vec![
        0, 0x8000_0000, 1.0f32.to_bits(), (-1.0f32).to_bits(), 65504.0f32.to_bits(), 0x477F_EFFF, 65520.0f32.to_bits(),
        f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits(), 1e30f32.to_bits(), (-1e30f32).to_bits(),
        0x3F80_1000, 0x3F80_3000, 0x3F80_1001, // ties to even and just past one
        0x3880_0000, 0x387F_FFFF, 0x3300_0000, 0x3300_0001, 0x3280_0000, // denormal edges
        0x0000_0001, 0x8000_0001, 0x007F_FFFF, // f32 denormals
        0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001, 0xFF80_0001, 0x7FA5_A5A5, 0xFFFF_FFFF, 0x7F80_2000, // NaNs
    ];
    for mantissa in [0, 1, 2, 3, 511, 1022, 1023] {
        inputs.extend([tie(mantissa) - 1, tie(mantissa), tie(mantissa) + 1]);
    }
    for bits in inputs {
        for bits in [bits, bits ^ 0x8000_0000] {
            let integer = f16_nearest_with(false, rne, bits);
            assert_eq!(f16_nearest_with(true, rne, bits), integer, "{bits:#010x}");
        }
    }
    for (f, expected) in [(1.0, 0x3C00), (65504.0, 0x7BFF), (65520.0, 0x7C00), (f32::INFINITY, 0x7C00), (-0.0, 0x8000)] {
        assert_eq!(f16_nearest_with(true, rne, f32::to_bits(f)), expected, "{f}");
    }
    assert_eq!(f16_nearest_with(true, rne, tie(2)), 2, "ties to even");
    assert_eq!(f16_nearest_with(true, rne, tie(3)), 4, "ties to even");
    assert_eq!(f16_nearest_with(true, rne, 0xFFA5_A5A5), 0xFF2D, "the integer form's quiet NaN");
}

#[test]
fn f16_nearest_native_only_where_rounding_is_provably_to_nearest() {
    let op = 0x7E00_0000 | 0x00A << 9 | u32::from(vgpr(1));
    let native_types = |native: bool, mode: Option<u8>| {
        let old = TEST_NATIVE_F16.replace(Some(true));
        let nearest = TEST_F16_NEAREST.replace(Some(true));
        let switch = super::round16::TEST_NATIVE.replace(Some(native));
        let shader = crate::emit::with_entry_float_mode(mode, || lower_valu(&[op]).unwrap());
        super::round16::TEST_NATIVE.set(switch);
        TEST_F16_NEAREST.set(nearest);
        TEST_NATIVE_F16.set(old);
        let c = crate::Container::parse(&shader.dxil).unwrap();
        let flags = u64::from_le_bytes(c.part(crate::FourCC::SFI0).unwrap().data.try_into().unwrap());
        flags & 0x40000 != 0
    };
    assert!(native_types(true, Some(0xC0)), "to nearest, denormals kept: fptrunc to half");
    assert!(!native_types(false, Some(0xC0)), "switch off: the integer form");
    // unknown entry mode; 16-bit rounding toward +infinity; 16-bit denormals flushed
    for mode in [None, Some(0xC4), Some(0xCC), Some(0x00), Some(0x40)] {
        assert!(!native_types(true, mode), "{mode:?}");
    }
}

/// A container made from pieces records its entry FLOAT_MODE under
/// `VICTORY_SHADER_F16_NEAREST_NATIVE` alone (victory-gpu `pipeline/pieces.rs`
/// `records_entry_mode`); with `VICTORY_SHADER_F16_PACKED` off its translation takes the
/// recorded mode and converts with `fptrunc`.
#[test]
fn f16_nearest_native_takes_the_mode_a_pieces_container_records() {
    // a compute packet: 8x8x1 threads, COMPUTE_PGM_RSRC1 with FLOAT_MODE 0xC0
    let mut packet = [0u8; crate::pieces::COMPUTE_PACKET];
    packet[0x0c..0x12].copy_from_slice(&[8, 0, 8, 0, 1, 0]);
    packet[0x14..0x18].copy_from_slice(&(1u32 | 0xC0 << 12).to_le_bytes());
    let mut draft = crate::pieces::compute(&packet, 4, 0x18 + 32).unwrap();
    draft.record_float_mode();
    let mode = crate::emit::entry_float_mode_of(&crate::Container::parse(&draft.bytes).unwrap(), None);
    assert_eq!(mode, Some(0xC0));
    let op = 0x7E00_0000 | 0x00A << 9 | u32::from(vgpr(1)); // v_cvt_f16_f32 v0, v1
    let old = TEST_NATIVE_F16.replace(Some(true));
    let nearest = TEST_F16_NEAREST.replace(Some(true));
    let switch = super::round16::TEST_NATIVE.replace(Some(true));
    let packed = super::f16_packed::TEST_F16_PACKED.replace(Some(false));
    let shader = crate::emit::with_entry_float_mode(mode, || lower_valu(&[op]).unwrap());
    super::f16_packed::TEST_F16_PACKED.set(packed);
    super::round16::TEST_NATIVE.set(switch);
    TEST_F16_NEAREST.set(nearest);
    TEST_NATIVE_F16.set(old);
    let c = crate::Container::parse(&shader.dxil).unwrap();
    let flags = u64::from_le_bytes(c.part(crate::FourCC::SFI0).unwrap().data.try_into().unwrap());
    assert!(flags & 0x40000 != 0, "F16_PACKED off, F16_NEAREST_NATIVE on: fptrunc to half");
}

#[test]
fn f16_nearest_native_keeps_the_integer_form_after_a_denormal_mode_write() {
    let cvt = 0x7E00_0000 | 0x00A << 9 | u32::from(vgpr(1)); // v_cvt_f16_f32 v0, v1
    let native_types = |body: &[u32]| {
        let old = TEST_NATIVE_F16.replace(Some(true));
        let nearest = TEST_F16_NEAREST.replace(Some(true));
        let switch = super::round16::TEST_NATIVE.replace(Some(true));
        let shader = crate::emit::with_entry_float_mode(Some(0xC0), || lower_valu(body).unwrap());
        super::round16::TEST_NATIVE.set(switch);
        TEST_F16_NEAREST.set(nearest);
        TEST_NATIVE_F16.set(old);
        let c = crate::Container::parse(&shader.dxil).unwrap();
        let flags = u64::from_le_bytes(c.part(crate::FourCC::SFI0).unwrap().data.try_into().unwrap());
        flags & 0x40000 != 0
    };
    assert!(native_types(&[cvt]), "no MODE write: fptrunc to half");
    // The entry mode keeps f16 denormals (0xC0), but the program flushes them first.
    assert!(!native_types(&[0xBFA5_0000, cvt]), "s_denorm_mode 0: the integer form");
    // s_setreg_imm32_b32 HW_REG_MODE[7:6], 0 inside a whole-wave section (as
    // `whole_wave_sections_keep_rounding_mode_changes` writes MODE[3:2]).
    let setreg = [0xBE86_3DC1, 0xBA80_0981, 0, 0xBEFE_0306, cvt];
    assert!(!native_types(&setreg), "MODE[7:6] write: the integer form");
}

#[test]
fn div_fixup_zero_operands_override_a_nan_quotient() {
    let op = vop3_mod(0x15f, 0, vgpr(1), vgpr(2), vgpr(3), 0, 0);
    for (den, num, expected) in [
        (1.0f32, -0.0f32, 0x8000_0000), (-1.0, -0.0, 0),
        (-0.0, 2.0, 0xff80_0000), (0.0, 0.0, 0xffc0_0000),
        (f32::NEG_INFINITY, 2.0, 0x8000_0000), (1.0, 2.0, 0x7f80_0000),
    ] {
        assert_eq!(valu_bits(&op, 0, [f32::NAN.to_bits(), den.to_bits(), num.to_bits()]), expected);
    }
}

/// `v_mul_legacy_f32` (Vice-Tay b7a99ac): a zero or subnormal factor makes the product +0
/// whatever the other is, as RDNA2 flushes the subnormals of the legacy multiplies. A float
/// compare against zero misses the subnormals on a host that keeps them.
#[test]
fn v_mul_legacy_f32_treats_subnormals_as_zero() {
    let f = f32::to_bits;
    let (denorm, neg_denorm, min_normal) = (0x0000_0001u32, 0x8040_0000u32, 0x0080_0000u32);
    let cases: &[(u32, u32, u32)] = &[
        // Zero or subnormal times anything, non-finite included, is +0.
        (f(0.0), f(f32::INFINITY), f(0.0)),
        (f(-0.0), f(f32::NAN), f(0.0)),
        (f(f32::NAN), f(0.0), f(0.0)),
        (denorm, f(f32::INFINITY), f(0.0)),
        (f(f32::NAN), neg_denorm, f(0.0)),
        (denorm, f(2.0f32.powi(100)), f(0.0)),
        // The smallest normal is not zero.
        (min_normal, f(2.0), f(f32::MIN_POSITIVE * 2.0)),
        // Ordinary products.
        (f(1.5), f(-4.0), f(-6.0)),
        (f(3.0), f(0.5), f(1.5)),
    ];
    // v_mul_legacy_f32 v0, v1, v2 (VOP3), and its VOP2 encoding
    let vop3 = vop3_mod(0x107, 0, vgpr(1), vgpr(2), 0, 0, 0);
    let vop2 = [vop2(0x07, 0, vgpr(1), 2)];
    for (form, body) in [("VOP3", &vop3[..]), ("VOP2", &vop2[..])] {
        for &(a, b, want) in cases {
            let got = valu_bits(body, 0, [a, b, 0]);
            assert_eq!(got, want, "{form}: v_mul_legacy_f32({a:#010x}, {b:#010x}) = {got:#010x}");
        }
    }
}

/// `v_fmac_f32` in the VOP3 encoding takes `neg[2]` (`-acc`) and `abs[2]` (`|acc|`) on its
/// accumulator, the destination register (Vice-Tay 8fe3ccd). The rows are measured on RDNA2
/// (gfx1031) as published by the AnyPS5 project (`VFmacF32AccumulatorModifiers.cpp`); a NaN
/// compares as any NaN.
#[test]
fn v_fmac_f32_takes_the_accumulator_modifiers() {
    // ([a, b, acc], with neg[2], with abs[2])
    const ROWS: [([u32; 3], u32, u32); 16] = [
        ([0x3F80_0000, 0x4000_0000, 0x3F80_0000], 0x3F80_0000, 0x4040_0000),
        ([0x3F80_0000, 0x4000_0000, 0xBF80_0000], 0x4040_0000, 0x4040_0000),
        ([0x4000_0000, 0x4040_0000, 0xC0C0_0000], 0x4140_0000, 0x4140_0000),
        ([0x4000_0000, 0xC040_0000, 0xC0C0_0000], 0x0000_0000, 0x0000_0000),
        ([0x0000_0000, 0xBF80_0000, 0x0000_0000], 0x8000_0000, 0x0000_0000),
        ([0x0000_0000, 0xBF80_0000, 0x8000_0000], 0x0000_0000, 0x0000_0000),
        ([0x3F80_0000, 0x3F80_0000, 0x7F80_0000], 0xFF80_0000, 0x7F80_0000),
        ([0x3F80_0000, 0x3F80_0000, 0xFF80_0000], 0x7F80_0000, 0x7F80_0000),
        ([0x7F80_0000, 0x3F80_0000, 0xFF80_0000], 0x7F80_0000, 0x7F80_0000),
        ([0x3F80_0000, 0x3F80_0000, 0x7FC0_0001], 0xFFC0_0001, 0x7FC0_0001),
        ([0x3F80_0000, 0x3F80_0000, 0xFFA0_0000], 0x7FA0_0000, 0x7FA0_0000),
        ([0x3F80_0000, 0x3F80_0000, 0x0000_0001], 0x3F80_0000, 0x3F80_0000),
        ([0x0080_0000, 0x3F80_0000, 0x8080_0001], 0x0100_0000, 0x0100_0000),
        ([0x4040_0000, 0x3EAA_AAAB, 0xBF80_0000], 0x4000_0000, 0x4000_0000),
        ([0x7F7F_FFFF, 0x4000_0000, 0xFF7F_FFFF], 0x7F80_0000, 0x7F80_0000),
        ([0xBF80_0000, 0x4000_0000, 0x4000_0000], 0xC080_0000, 0x0000_0000),
    ];
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    for (label, abs, neg) in [("neg[2]", 0, 4), ("abs[2]", 4, 0)] {
        // v_fmac_f32 v3, v1, v2 (VOP3, the modifier on the accumulator v3)
        let body = vop3_mod(0x12B, 3, vgpr(1), vgpr(2), 0, abs, neg);
        for (i, &(inputs, with_neg, with_abs)) in ROWS.iter().enumerate() {
            let want = if neg != 0 { with_neg } else { with_abs };
            let got = valu_bits(&body, 3, inputs);
            assert!(got == want || nan(got) && nan(want), "{label} row {i}: {got:#010x}, want {want:#010x}");
        }
    }
    // Without modifiers (VOP2 and VOP3) the accumulator is taken as it is.
    for body in [vec![vop2(0x2B, 3, vgpr(1), 2)], vop3_mod(0x12B, 3, vgpr(1), vgpr(2), 0, 0, 0).to_vec()] {
        assert_eq!(valu_bits(&body, 3, [0x3F80_0000, 0x4000_0000, 0xBF80_0000]), 0x3F80_0000);
    }
}

/// `v_mad_legacy_f32` and `v_mac_legacy_f32` as RDNA 2 runs them (Vice-Tay 8f40c45,
/// 4f2f58f): fused, as `v_fma_legacy_f32` and `v_fmac_legacy_f32`, with subnormal sources
/// flushed and the legacy rule that a zero factor makes the product +0.
#[test]
fn legacy_multiply_adds_fuse_their_product_and_flush_their_sources() {
    let mad = vop3_mod(0x140, 0, vgpr(1), vgpr(2), vgpr(3), 0, 0);
    // v_mac_legacy_f32 v3, v1, v2
    let mac = [vop2(0x06, 3, vgpr(1), 2)];
    let cases = [
        // (1 + 2^-23) * (1 - 2^-23) - 1 is -2^-46 exactly: kept by one rounding,
        // lost when the product is rounded before the add.
        ([0x3F80_0001, 0x3F7F_FFFE, 0xBF80_0000], 0xA880_0000u32),
        // A subnormal source flushes to zero: subnormal * 1.0 + 0.0 == 0.0.
        ([0x0000_0001, 0x3F80_0000, 0x0000_0000], 0x0000_0000),
        // A flushed subnormal factor is a zero factor, even against +inf.
        ([0x0000_0001, 0x7F80_0000, 0x3F80_0000], 0x3F80_0000),
        // A zero factor gives a +0 product even with an infinite or NaN factor.
        ([0x0000_0000, 0x7F80_0000, 0x3F80_0000], 0x3F80_0000),
        ([0x7FC0_0000, 0x8000_0000, 0x4000_0000], 0x4000_0000),
        // A zero factor's product is +0 whatever the other factor's sign: +0 + -0 is +0.
        ([0x0000_0000, 0xBF80_0000, 0x8000_0000], 0x0000_0000),
        // A subnormal accumulator flushes to the zero of its sign.
        ([0x3F80_0000, 0x0000_0000, 0x8000_0001], 0x0000_0000),
        ([0x3F80_0000, 0x3F80_0000, 0x0000_0001], 0x3F80_0000),
    ];
    for (name, body, dst) in [("v_mad_legacy_f32", &mad[..], 0), ("v_mac_legacy_f32", &mac[..], 3)] {
        for (i, &(inputs, want)) in cases.iter().enumerate() {
            let got = valu_bits(body, dst, inputs);
            assert_eq!(got, want, "{name} case {i}: {got:#010x}, want {want:#010x}");
        }
    }
}

// ---- NaN guards on stores (`super::super::nan_guard`) ----

/// `f` with the shader's NaN guard switch at `on`, on this thread. Infinities
/// a colour export writes are held at ±65504 (`VICTORY_NAN_GUARD_INF`, the
/// default).
fn with_nan_guard<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let previous = super::super::TEST_NAN_GUARD.replace(Some(on));
    let held = super::super::TEST_NAN_GUARD_INF.replace(Some(true));
    let r = f();
    super::super::TEST_NAN_GUARD.set(previous);
    super::super::TEST_NAN_GUARD_INF.set(held);
    r
}

/// What a typed store's four channels hold for these four inputs, in
/// `v2..v5`: `program(setup)` lowers the program; `store` names its call and
/// `first` the argument index of its first channel.
fn stored_channels(
    module: &super::super::bitcode::Module,
    store: &str,
    first: usize,
    view_word: u32,
) -> Vec<u32> {
    use super::super::bitcode::const_eval_tests::constant_bits_given;
    let stores = module.calls(store);
    assert_eq!(stores.len(), 1, "one {store}");
    let given = |name: &str, field: u32| -> u64 {
        assert_eq!((name, field), ("dx.op.rawBufferLoad.f32", 0), "only the view word is read");
        u64::from(view_word)
    };
    stores[0].1[first..first + 4]
        .iter()
        .map(|&v| constant_bits_given(module, v, &given) as u32)
        .collect()
}

/// Inputs of the store tests: an integer's all-ones and three more NaN patterns that are no
/// NaN of the GPU's, then the NaN the GPU makes (either sign), the infinities and a float.
const STORE_INPUTS: [[u32; 4]; 2] = [
    [0xFFFF_FFFF, 0x7FC0_0000, 0xFF80_0000, 0x3F80_0000],
    [0x7F80_0001, 0xFFC0_0000, 0x7F80_0000, 0x7FFF_FFFF],
];
/// (the infinities stored as they are, as on the console)
const STORE_GUARDED: [[u32; 4]; 2] = [
    [0xFFFF_FFFF, 0, 0xFF80_0000, 0x3F80_0000],
    [0x7F80_0001, 0, 0x7F80_0000, 0x7FFF_FFFF],
];

fn setup_v2_to_v5(inputs: [u32; 4]) -> Vec<u32> {
    (0..4).flat_map(|k| mov_literal(2 + k as u8, inputs[k])).collect()
}

/// An image store, whose view's format the translation does not know (it may be an integer
/// one), keeps every bit pattern but the NaN the GPU makes, the infinities too; with
/// `VICTORY_NAN_GUARD=0`, every one. (The guard used to clear every NaN pattern, an integer's
/// all-ones too, and then held the infinities at ±65504.)
#[test]
fn an_image_store_guards_only_the_gpus_nan() {
    for (inputs, guarded) in STORE_INPUTS.into_iter().zip(STORE_GUARDED) {
        for (on, want) in [(true, guarded), (false, inputs)] {
            // image_store v[2:5], v[0:1], s[8:15] dmask:0xf 2D
            let module = with_nan_guard(on, || image_store_module(&setup_v2_to_v5(inputs), [0xF020_1F08, 0x0002_0200]));
            let got = stored_channels(&module, "dx.op.textureStore.f32", 5, 0);
            assert_eq!(got, want, "guard {on}: {inputs:x?}");
        }
    }
}

/// `buffer_store_format_xyzw v[2:5], v0, s[8:11], 0 idxen`.
const TYPED_STORE_XYZW: [u32; 2] = [0xE000_0000 | 0x07 << 18 | 1 << 13, 0x8002_0200];

// ---- Typed buffers by the view's class ----

/// A table's entry 0 of one buffer view of `kind`, at the table in s0.
fn typed_view(kind: ResourceType) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }
}

/// What a read of the host's view word gives: `word`.
fn view_word_is(word: u32) -> impl Fn(&str, u32) -> u64 {
    move |name, field| {
        assert_eq!((name, field), ("dx.op.rawBufferLoad.f32", 0), "only the view word is read");
        u64::from(word)
    }
}

/// The typed buffer loads and stores one run of `module` makes where the
/// host's word for the view is `word`: callee, handle properties, arguments.
fn typed_accesses_run(module: &super::super::bitcode::Module, word: u32) -> Vec<(String, (u32, u32), Vec<super::super::bitcode::V>)> {
    use super::super::bitcode::const_eval_tests::calls_run;
    calls_run(module, &view_word_is(word))
        .into_iter()
        .filter(|(name, ..)| name.starts_with("dx.op.bufferLoad") || name.starts_with("dx.op.bufferStore"))
        .map(|(name, _, args)| {
            let props = module.handle_props(args[1]).expect("an annotated handle");
            (name, props, args)
        })
        .collect()
}

/// Words with a buffer view's stride (16) that the host writes for float,
/// unsigned and signed views, and for no view at all, with the call and
/// handle component type a typed access through it takes.
fn split_cases(load: bool) -> [(u32, &'static str, u32); 4] {
    use super::super::shader::{VIEW_INTEGER, VIEW_SIGNED};
    let (float, int) = if load {
        ("dx.op.bufferLoad.f32", "dx.op.bufferLoad.i32")
    } else {
        ("dx.op.bufferStore.f32", "dx.op.bufferStore.i32")
    };
    [
        (0, float, 0x409),
        (16, float, 0x409),
        (16 | VIEW_INTEGER, int, 0x405),
        (16 | VIEW_INTEGER | VIEW_SIGNED, int, 0x404),
    ]
}

/// Typed buffer stores preserve integer bits and guard floats, through both
/// table and heap views.
#[test]
fn a_typed_buffer_store_goes_through_the_handle_of_its_views_class() {
    use super::super::bitcode::const_eval_tests::constant_bits_given;
    for (inputs, guarded) in STORE_INPUTS.into_iter().zip(STORE_GUARDED) {
        let words = [
            &[
                0xBE81_0380, // s_mov_b32 s1, 0
                0xF408_0200,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
                0x7E00_0280, // v_mov_b32 v0, 0
            ][..],
            &setup_v2_to_v5(inputs),
            &TYPED_STORE_XYZW,
            &[S_ENDPGM],
        ]
        .concat();
        let table = || table_module(&words, 16, 4);
        let heap = || module_with(&words, vec![root(RootType::ResourceHeap, 0, 0)], vec![]);
        for guard in [true, false] {
            let modules = [&table as &dyn Fn() -> super::super::bitcode::Module, &heap]
                .map(|make| with_nan_guard(guard, make));
            for module in modules {
                for (word, name, component) in split_cases(false) {
                    let run = typed_accesses_run(&module, word);
                    assert_eq!(run.len(), 1, "one store a run, view word {word:#x}");
                    let (callee, props, args) = &run[0];
                    assert_eq!((callee.as_str(), *props), (name, (0x100A, component)), "view word {word:#x}");
                    let want = if component == 0x409 && guard { guarded } else { inputs };
                    let got: Vec<u32> =
                        args[4..8].iter().map(|&v| constant_bits_given(&module, v, &view_word_is(word)) as u32).collect();
                    assert_eq!(got, want, "view word {word:#x}: {inputs:x?}");
                }
            }
        }
    }
}

/// Typed buffer loads use the host's view word for both table and heap views.
#[test]
fn a_typed_buffer_load_goes_through_the_handle_of_its_views_class() {
    let words = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0xE000_0000 | 0x03 << 18 | 1 << 13, 0x8002_0200, // buffer_load_format_xyzw v[2:5], v0, s[8:11], 0 idxen
        0xD834_0000, 0x0000_0200, // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    let table = || lower_with(&words, vec![root(RootType::Table, 0, 0)], vec![typed_view(ResourceType::Srv)]).unwrap();
    let heap = || lower_with(&words, vec![root(RootType::ResourceHeap, 0, 0)], vec![]).unwrap();
    for lowered in [&table as &dyn Fn() -> Lowered, &heap].map(|make| make()) {
        assert!(lowered.root_srvs.contains(&crate::emit::SLOT_STRIDES));
        for (word, name, component) in split_cases(true) {
            let run: Vec<_> =
                typed_accesses_run(&lowered.module, word).into_iter().map(|(callee, props, _)| (callee, props)).collect();
            assert_eq!(run, [(name.to_owned(), (10, component))], "view word {word:#x}");
        }
    }
}

/// d16 typed buffer accesses keep their existing single-store lowering.
#[test]
fn d16_typed_buffer_accesses_keep_their_lowering() {
    let words = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0xE200_0000 | 0x03 << 18 | 1 << 13, 0x8002_0200, // buffer_load_format_d16_xyzw v[2:3], v0, s[8:11], 0 idxen
        0xE200_0000 | 0x07 << 18 | 1 << 13, 0x8002_0200, // buffer_store_format_d16_xyzw v[2:3], v0, s[8:11], 0 idxen
        S_ENDPGM,
    ];
    let table = || lower_with(&words, vec![root(RootType::Table, 0, 0)], vec![typed_view(ResourceType::Uav)]).unwrap();
    let heap = || lower_with(&words, vec![root(RootType::ResourceHeap, 0, 0)], vec![]).unwrap();
    for make in [&table as &dyn Fn() -> Lowered, &heap] {
        let on = make();
        assert_eq!(on.module.calls("dx.op.bufferStore.f32").len() + on.module.calls("dx.op.bufferStore.i32").len(), 1);
    }
}

// ---- Colour exports: NaN guard, infinities held, HDR clamp (ProjectLeonida/mandy) ----

/// The four f32 channels a pixel program exporting `inputs` (in `v2..v5`) to render target 0
/// writes, with the NaN guard, its holding of infinities and the HDR clamp switched as given.
fn exported_colour(inputs: [u32; 4], guard: bool, hold: bool, clamp: bool) -> Vec<u32> {
    stored_colours(&colour_export(inputs, guard, hold, clamp, None).module)
}

/// [`exported_colour`] with `VICTORY_SHADER_NAN_LATTICE` `lattice` (`None`: as the process
/// reads it), and the bit tests for NaN and DXIL bytes of the raw lowering (no clean-up
/// passes: `TEST_SHADER_OPT` 0, so the literal channels' tests are not folded away). The
/// colours are those of the translation (with the passes).
fn exported_colour_lowered(
    inputs: [u32; 4],
    guard: bool,
    hold: bool,
    clamp: bool,
    lattice: Option<bool>,
) -> (Vec<u32>, usize, Vec<u8>) {
    let lowered = colour_export(inputs, guard, hold, clamp, lattice);
    let old = crate::emit::TEST_SHADER_OPT.replace(Some(0));
    let raw = colour_export(inputs, guard, hold, clamp, lattice);
    crate::emit::TEST_SHADER_OPT.set(old);
    (stored_colours(&lowered.module), raw.module.nan_tests(), raw.dxil)
}

/// The four f32 channels `module` stores to render target 0.
fn stored_colours(module: &super::super::bitcode::Module) -> Vec<u32> {
    use super::super::bitcode::const_eval_tests::constant_bits;
    let stores = module.calls("dx.op.storeOutput.f32");
    assert_eq!(stores.len(), 4, "one store per channel");
    stores.iter().map(|(_, args)| constant_bits(module, args[4]) as u32).collect()
}

/// The translation of a pixel program exporting `inputs` (see [`exported_colour_lowered`]).
fn colour_export(inputs: [u32; 4], guard: bool, hold: bool, clamp: bool, lattice: Option<bool>) -> Lowered {
    use super::super::container::SigElement;
    use crate::native::PsInput;
    let words = [
        &setup_v2_to_v5(inputs)[..],
        &[0xF800_180F, 0x0504_0302], // exp mrt0 v2, v3, v4, v5 done vm
        &[S_ENDPGM],
    ]
    .concat();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: Vec::<PsInput>::new(), input_addr: 0, db_shader_control: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let switches = (
        super::super::TEST_NAN_GUARD.replace(Some(guard)),
        super::super::TEST_NAN_GUARD_INF.replace(Some(hold)),
        super::super::TEST_HDR_CLAMP.replace(Some(clamp)),
    );
    let old_lattice = super::float_lean::TEST_NAN_LATTICE.replace(lattice);
    let lowered = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
        prims: vec![],
        mesh_stride: 0,
    });
    super::super::TEST_NAN_GUARD.set(switches.0);
    super::super::TEST_NAN_GUARD_INF.set(switches.1);
    super::super::TEST_HDR_CLAMP.set(switches.2);
    super::float_lean::TEST_NAN_LATTICE.set(old_lattice);
    lowered.expect("a pixel program that exports four floats")
}

/// W12-18 (`VICTORY_SHADER_NAN_LATTICE=1`): the HDR clamp leaves out its NaN test (an `and`,
/// a compare and a select per channel) where the NaN guard ran before it, or where the channel
/// is proven never NaN (a literal number or infinity); a channel that may be NaN keeps it and
/// still writes the maximum. The colours are those of the lattice off on every input; off, the
/// lowering is the same bytes as with the switch unset.
#[test]
fn nan_lattice_drops_the_hdr_clamp_nan_test_only_where_no_nan_reaches_it() {
    const HALF: u32 = super::super::bitcode::HALF_MAX_BITS;
    let max = super::super::HDR_MAX.to_bits();
    const INF: u32 = 0x7F80_0000;
    const NAN: u32 = 0x7FC0_0000;
    const NEG_NAN: u32 = 0xFFC0_0000;
    const SNAN: u32 = 0x7F80_0001;
    const BIG: u32 = 0x4780_0000; // 65536.0
    const ONE: u32 = 0x3F80_0000;
    let inputs = [
        [INF, BIG, 0xC800_0000, ONE],
        [NAN, 0xFF80_0000, HALF, 0],
        [NEG_NAN, SNAN, 0x8000_0000, NAN],
    ];
    for input in inputs {
        for (guard, hold) in [(true, true), (true, false), (false, true), (false, false)] {
            let (off, off_tests, off_dxil) = exported_colour_lowered(input, guard, hold, true, Some(false));
            let (on, on_tests, on_dxil) = exported_colour_lowered(input, guard, hold, true, Some(true));
            let what = format!("guard {guard} hold {hold}: {input:x?}");
            assert_eq!(on, off, "{what}: the same colours");
            assert_eq!(off_tests, 4, "{what}: off, one NaN test per channel");
            if guard {
                assert_eq!(on_tests, 0, "{what}: the guard leaves no NaN to test");
                assert_ne!(on_dxil, off_dxil, "{what}");
            }
            assert_eq!(exported_colour_lowered(input, guard, hold, true, Some(false)).2, off_dxil, "{what}: off again");
            if std::env::var_os("VICTORY_SHADER_NAN_LATTICE").is_none() {
                assert_eq!(exported_colour_lowered(input, guard, hold, true, None).2, off_dxil, "{what}: unset is off");
                let translated = |lattice| colour_export(input, guard, hold, true, lattice).dxil;
                assert_eq!(translated(None), translated(Some(false)), "{what}: unset is off, translated");
            }
        }
    }
    // A NaN is 0 with the guard, the lattice on.
    let (on, tests, _) = exported_colour_lowered([NAN, NEG_NAN, SNAN, ONE], true, true, true, Some(true));
    assert_eq!(on, [0, 0, 0, ONE]);
    assert_eq!(tests, 0);
    // No clamp: nothing to leave out.
    let unclamped = |lattice| exported_colour_lowered([NAN, ONE, INF, 0], false, true, false, Some(lattice));
    assert_eq!(unclamped(true).2, unclamped(false).2, "no clamp: the same bytes");
    if super::float_lean::mode() == super::float_lean::Mode::Exact3 {
        // Without the guard, the proven channels (1.0, +inf) lose their test; the NaNs keep it
        // and write the maximum.
        let (on, tests, _) = exported_colour_lowered([NAN, ONE, INF, NEG_NAN], false, true, true, Some(true));
        assert_eq!(on, [max, ONE, max, max]);
        assert_eq!(tests, 2, "the two NaN channels keep their test");
    }
}

/// An infinity a pixel program writes stays the brightest value (±65504, then ±65024 with
/// the clamp) instead of turning black; finite colours past R11G11B10's maximum are held at
/// ±65024; a NaN is 0 with the guard, the maximum without it. Each switch off gives what it
/// gave before (`VICTORY_NAN_GUARD_INF=0`: infinities 0; `VICTORY_HDR_CLAMP=0`: no clamp).
#[test]
fn colour_exports_hold_infinities_and_clamp_to_the_hdr_range() {
    const HALF: u32 = super::super::bitcode::HALF_MAX_BITS;
    let max = super::super::HDR_MAX.to_bits();
    let neg = |bits: u32| bits | 0x8000_0000;
    const INF: u32 = 0x7F80_0000;
    const NAN: u32 = 0x7FC0_0000;
    const BIG: u32 = 0x4780_0000; // 65536.0
    const NEG_BIG: u32 = 0xC800_0000; // -131072.0
    const ONE: u32 = 0x3F80_0000;
    let inputs = [[INF, BIG, NEG_BIG, ONE], [NAN, neg(INF), HALF, 0]];
    // (guard, hold, clamp) -> the two exports
    let cases: [((bool, bool, bool), [[u32; 4]; 2]); 5] = [
        ((true, true, true), [[max, max, neg(max), ONE], [0, neg(max), max, 0]]),
        ((true, false, true), [[0, max, neg(max), ONE], [0, 0, max, 0]]),
        ((true, true, false), [[HALF, BIG, NEG_BIG, ONE], [0, neg(HALF), HALF, 0]]),
        ((false, true, true), [[max, max, neg(max), ONE], [max, neg(max), max, 0]]),
        ((false, false, false), inputs),
    ];
    for ((guard, hold, clamp), want) in cases {
        for (input, want) in inputs.into_iter().zip(want) {
            let got = exported_colour(input, guard, hold, clamp);
            assert_eq!(got, want, "guard {guard} hold {hold} clamp {clamp}: {input:x?}");
        }
    }
}

// ---- Null-view descriptor sizes (ProjectLeonida/mandy f80377682) ----

/// What the bindless size program of
/// `bindless_texture_dimensions_translate_without_sampling_that_descriptor` computes (in v1)
/// from a texture whose view reports `dims` (width, height, depth, levels), with
/// `VICTORY_NULL_VIEW_SIZE` at `floor`.
fn bindless_size_bits(dims: [u32; 4], floor: bool) -> u32 {
    let sop2 = |op: u32, dst: u32, lhs: u32, rhs: u32| 0x8000_0000 | op << 23 | dst << 16 | rhs << 8 | lhs;
    let words = [
        0xBE85_0380,                         // s_mov_b32 s5, 0
        0xF40C_0302, 0xFA00_0000,             // s_load_dwordx8 s[12:19], s[4:5], 0
        sop2(0x20, 1, 13, 158),              // s_lshr_b32 s1, s13, 30
        sop2(0x1e, 2, 14, 130),              // s_lshl_b32 s2, s14, 2
        sop2(0x27, 3, 14, 255), 0x0010_000e, // s_bfe_u32 s3, s14, 14:16
        sop2(0x27, 6, 15, 255), 0x0004_000c, // s_bfe_u32 s6, s15, 12:4
        sop2(0x10, 2, 1, 2),                 // s_or_b32 s2, s1, s2
        sop2(0x00, 3, 2, 3),                 // s_add_u32 s3, s2, s3
        sop2(0x20, 3, 3, 6),                 // s_lshr_b32 s3, s3, s6
        0x7E02_0203,                         // v_mov_b32 v1, s3
        S_ENDPGM,
    ];
    let mut layout = (0..4).map(|n| root(RootType::Constants, n, 0)).collect::<Vec<_>>();
    layout.push(root(RootType::ResourceHeap, 4, 0));
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 6 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
    };
    let previous = super::super::TEST_NULL_VIEW_SIZE.replace(Some(floor));
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    assert!(lower.inputs().is_ok());
    for i in 0..p.blocks[0].insts.len() {
        match lower.inst(0, i) {
            Ok(()) => {}
            Err(super::Stop::Fail(err)) => panic!("{err}"),
            Err(super::Stop::Retry(_, why)) => panic!("{why}"),
            Err(super::Stop::Unbank) => panic!("unbank"),
            Err(super::Stop::Unslim) => panic!("unslim"),
        }
    }
    super::super::TEST_NULL_VIEW_SIZE.set(previous);
    let last = p.blocks[0].insts.iter().rev().find_map(|inst| inst.write(ir::Reg::V(1)));
    let Some(Val::I32(x)) = last.and_then(|v| lower.vals.get(&v).copied()) else {
        panic!("no value of v1");
    };
    let given = |name: &str, field: u32| -> u64 {
        assert_eq!(name, "dx.op.getDimensions", "only the view's size is read");
        u64::from(dims[field as usize])
    };
    super::super::bitcode::const_eval_tests::constant_bits_given(&lower.s.m, x, &given) as u32
}

/// A null view reports no texels and no levels; its descriptor's size fields read as one
/// texel and one level (the fields 0), not 0 - 1 in every bit (65,536 each way). A view that
/// shows a texture reads the same either way.
#[test]
fn the_size_of_a_null_texture_is_one_texel() {
    assert_eq!(bindless_size_bits([0, 0, 0, 0], true), 0);
    assert_ne!(bindless_size_bits([0, 0, 0, 0], false), 0, "the switch off: as before");
    for dims in [[5, 3, 1, 1], [1, 1, 1, 1], [4096, 2048, 1, 13]] {
        assert_eq!(bindless_size_bits(dims, true), bindless_size_bits(dims, false), "{dims:?}");
    }
    assert_ne!(bindless_size_bits([5, 3, 1, 1], true), bindless_size_bits([1, 1, 1, 1], true));
}

/// Both writable texture size queries must name level zero in DXIL.
#[test]
fn writable_image_dimensions_name_level_zero() {
    let prefix = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0xF020_1108, 0x0002_0200, // image_store v2, v[0:1], s[8:15] dmask:0x1 2D
    ];
    let resinfo = [
        0xF038_1308, 0x0002_0402, // image_get_resinfo v[4:5], v2, s[8:15] dmask:0x3 2D
    ];
    let descriptor = [
        0x7E08_0209, // v_mov_b32 v4, s9
        0x7E0A_020A, // v_mov_b32 v5, s10
    ];
    for query in [&resinfo[..], &descriptor[..]] {
        let words = [
            &prefix[..],
            query,
            &[
                0xD834_0000, 0x0000_0400, // ds_write_b32 v0, v4
                0xD834_0004, 0x0000_0500, // ds_write_b32 v0, v5 offset:4
                S_ENDPGM,
            ],
        ]
        .concat();
        let lowered = lower_with(&words, vec![root(RootType::Table, 0, 0)], image_uav()).unwrap();
        let calls = lowered.module.calls("dx.op.getDimensions");
        assert_eq!(calls.len(), 1);
        assert_eq!(lowered.module.int_value(calls[0].1[2]), Some(0));
    }
}

#[test]
fn integer_image_load_dispatches_float_uint_sint_including_d16_and_mip() {
    let mimg = |op: u32, dmask: u32, d16: bool, vdata: u32| -> [u32; 2] {
        [
            0xF000_0000 | (op << 18) | (dmask << 8) | (1 << 3),
            (u32::from(d16) << 31) | (3 << 16) | (vdata << 8),
        ]
    };
    let lower_load = |inst: [u32; 2], consumer: &[u32]| {
        let words = [
            &[
                0xBE84_0300, 0xBE85_0380, // s[4:5] = texture table
                0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
                0x7E00_0280, // v_mov_b32 v0, 0
                0x7E02_0280, // v_mov_b32 v1, 0
                0x7E04_0282, // v_mov_b32 v2, 2 (mip)
            ][..],
            &inst,
            consumer,
            &[0xD834_0000, 0x0000_0400, S_ENDPGM], // ds_write_b32 v0, v4
        ]
        .concat();
        let (layout, used) = texture_tables();
        lower_with(&words, layout, used).unwrap()
    };

    // Regular integer image_load (v_and_b32 v4, 0xff, v4).
    let and_ff = [0x3608_08FF, 0x0000_00FF];
    let shader = lower_load(mimg(0x00, 0x3, false, 4), &and_ff);
    assert!(shader.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    let floads = shader.module.calls("dx.op.textureLoad.f32");
    let iloads = shader.module.calls("dx.op.textureLoad.i32");
    assert_eq!(floads.len(), 1);
    assert_eq!(iloads.len(), 2);
    assert_eq!(shader.module.handle_props(floads[0].1[1]), Some((2, 0x409)));
    let mut iprops: Vec<_> = iloads
        .iter()
        .map(|(_, args)| shader.module.handle_props(args[1]).unwrap())
        .collect();
    iprops.sort_unstable();
    assert_eq!(iprops, vec![(2, 0x404), (2, 0x405)]);

    // d16 image_load with non-float consumer: float uses legacyF32ToF16, int keeps low 16 bits.
    let d16_shader = lower_load(mimg(0x00, 0x3, true, 4), &and_ff);
    assert!(d16_shader.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(d16_shader.module.calls("dx.op.textureLoad.f32").len(), 1);
    assert_eq!(d16_shader.module.calls("dx.op.textureLoad.i32").len(), 2);
    assert_eq!(d16_shader.module.calls("dx.op.legacyF32ToF16").len(), 2);

    // image_load_mip preserves explicit mip operand on both float and integer arms.
    let mip_shader = lower_load(mimg(0x01, 0x1, false, 4), &and_ff);
    assert!(mip_shader.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    let mip_floads = mip_shader.module.calls("dx.op.textureLoad.f32");
    let mip_iloads = mip_shader.module.calls("dx.op.textureLoad.i32");
    assert_eq!(mip_floads.len(), 1);
    assert_eq!(mip_iloads.len(), 2);
    assert_eq!(mip_shader.module.int_value(mip_floads[0].1[2]), Some(2));
    for (_, args) in mip_iloads {
        assert_eq!(mip_shader.module.int_value(args[2]), Some(2));
    }
}

#[test]
fn integer_image_store_handles_partial_dmask_const_zero_and_skips_nan_guard() {
    // 1. CS_SoftwareClear-style CONST_ZERO store with dmask:0xf.
    let mov_zero = |n: u32| 0x7E00_0280 | (n << 17);
    let clear_mod = image_store_module(
        &[mov_zero(2), mov_zero(3), mov_zero(4), mov_zero(5)],
        [0xF020_1F08, 0x0002_0200],
    );
    assert_eq!(clear_mod.calls("dx.op.textureStore.f32").len(), 1);
    let clear_ints = clear_mod.calls("dx.op.textureStore.i32");
    assert_eq!(clear_ints.len(), 2);
    let mut props: Vec<_> = clear_ints
        .iter()
        .map(|(_, args)| clear_mod.handle_props(args[1]).unwrap())
        .collect();
    props.sort_unstable();
    assert_eq!(props, vec![(0x1002, 0x404), (0x1002, 0x405)]);

    // 2. Partial dmask (0x3) with GPU qNaN bit pattern 0x7FC0_0000 and 0xFFFF_FFFF:
    //    integer paths must NOT run nan_guard and must zero disabled channels (z, w = 0).
    let partial_mod = with_nan_guard(true, || {
        let setup = [mov_literal(2, 0x7FC0_0000), mov_literal(3, 0xFFFF_FFFF)].concat();
        image_store_module(&setup, [0xF020_1308, 0x0002_0200])
    });
    assert_eq!(partial_mod.calls("dx.op.textureStore.f32").len(), 1);
    let partial_ints = partial_mod.calls("dx.op.textureStore.i32");
    assert_eq!(partial_ints.len(), 2);
    for (_, args) in partial_ints {
        assert_eq!(partial_mod.int_value(args[5]), Some(0x7FC0_0000));
        assert_eq!(partial_mod.int_value(args[6]), Some(-1));
        assert_eq!(partial_mod.int_value(args[7]), Some(0));
        assert_eq!(partial_mod.int_value(args[8]), Some(0));
    }
}

#[test]
fn integer_image_gather_emits_texture_gather_i32_and_level_loads_i32() {
    let lower_gather = |op: u32| {
        let words = [
            0xBE84_0300, 0xBE85_0380, // s[4:5] = texture table
            0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
            0xBE88_0380, 0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // static sampler s[8:11]
            0x7E00_02F0, // v_mov_b32 v0, 0.5
            0x7E02_02F0, // v_mov_b32 v1, 0.5
            0x7E04_0280, // v_mov_b32 v2, 0.0 (lod & LDS addr 0)
            0xF000_0108 | (op << 18), 0x0043_0400, // image_gather4_* v[4:7], v[0:..], s[12:19], s[8:11] dmask:0x1 2D
            0x3808_0B04, // v_or_b32 v4, v4, v5 (integer consumer keeping all 4 channels live)
            0x380C_0F06, // v_or_b32 v6, v6, v7
            0x3808_0D04, // v_or_b32 v4, v4, v6
            0xD834_0000, 0x0000_0402, // ds_write_b32 v2, v4
            S_ENDPGM,
        ];
        let (layout, used) = texture_tables();
        lower_with(&words, layout, used).unwrap()
    };

    // image_gather4_lz -> textureGather.f32 + 2x textureGather.i32 (0x405, 0x404).
    let lz = lower_gather(0x47);
    assert!(lz.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(lz.module.calls("dx.op.textureGather.f32").len(), 1);
    let ig = lz.module.calls("dx.op.textureGather.i32");
    assert_eq!(ig.len(), 2);
    let mut iprops: Vec<_> = ig
        .iter()
        .map(|(_, args)| lz.module.handle_props(args[1]).unwrap())
        .collect();
    iprops.sort_unstable();
    assert_eq!(iprops, vec![(2, 0x404), (2, 0x405)]);

    // image_gather4_l (2D) -> 4x textureLoad.f32 + 8x textureLoad.i32 (4 UINT + 4 SINT).
    let lvl = lower_gather(0x44);
    assert!(lvl.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(lvl.module.calls("dx.op.textureLoad.f32").len(), 4);
    assert_eq!(lvl.module.calls("dx.op.textureLoad.i32").len(), 8);
}

#[test]
fn tier0_proven_float_image_ops_skip_slot_strides() {
    let (layout, used) = texture_tables();

    // 1. Pure float image_load (v_mul_f32 consumer).
    let load_f = [
        0xBE84_0300, 0xBE85_0380,
        0xF40C_0302, 0xFA00_0000,
        0x7E00_0280, 0x7E02_0280,
        0xF000_0108, 0x0003_0400, // image_load v4, v[0:1], s[12:19] dmask:0x1 2D
        0x1008_08F2,              // v_mul_f32 v4, 1.0, v4
        0xD834_0000, 0x0000_0400,
        S_ENDPGM,
    ];
    let s = lower_with(&load_f, layout.clone(), used.clone()).unwrap();
    assert!(!s.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(s.module.calls("dx.op.textureLoad.f32").len(), 1);
    assert_eq!(s.module.calls("dx.op.textureLoad.i32").len(), 0);

    // 2. BIT_FMASK_ONLY image_load (`v_and_b32(v4, 0x7fff_ffff)` = fabs on float texture).
    let load_fabs = [
        0xBE84_0300, 0xBE85_0380,
        0xF40C_0302, 0xFA00_0000,
        0x7E00_0280, 0x7E02_0280,
        0xF000_0108, 0x0003_0400, // image_load v4
        0x3608_08FF, 0x7FFF_FFFF, // v_and_b32 v4, 0x7fff_ffff, v4
        0xD834_0000, 0x0000_0400,
        S_ENDPGM,
    ];
    let s = lower_with(&load_fabs, layout.clone(), used.clone()).unwrap();
    assert!(!s.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(s.module.calls("dx.op.textureLoad.f32").len(), 1);
    assert_eq!(s.module.calls("dx.op.textureLoad.i32").len(), 0);

    // 3. Pure float image_gather4_lz (v_add_f32 consumer on all 4 channels).
    let gather_f = [
        0xBE84_0300, 0xBE85_0380,
        0xF40C_0302, 0xFA00_0000,
        0xBE88_0380, 0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380,
        0x7E00_02F0, 0x7E02_02F0, 0x7E04_0280, // v0=0.5, v1=0.5, v2=0 (LDS addr)
        0xF11C_0108, 0x0043_0400, // image_gather4_lz v[4:7], v[0:1], s[12:19], s[8:11]
        0x0608_0B04,              // v_add_f32 v4, v4, v5
        0x060C_0F06,              // v_add_f32 v6, v6, v7
        0x0608_0D04,              // v_add_f32 v4, v4, v6
        0xD834_0000, 0x0000_0402, // ds_write_b32 v2, v4
        S_ENDPGM,
    ];
    let s = lower_with(&gather_f, layout, used).unwrap();
    assert!(!s.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(s.module.calls("dx.op.textureGather.f32").len(), 1);
    assert_eq!(s.module.calls("dx.op.textureGather.i32").len(), 0);

    // 4. Pure float image_store (inline float constants -2.0 and 0.5).
    let store_f = [
        0xBE81_0380,
        0xF40C_0200, 0xFA00_0000,
        0x7E00_0280, 0x7E02_0280,
        0x7E0C_02F5, // v_mov_b32 v6, -2.0
        0x7E0E_02F0, // v_mov_b32 v7, 0.5
        0xF020_1908, 0x0002_0600, // image_store dmask:0x9
        S_ENDPGM,
    ];
    let s = lower_with(&store_f, vec![root(RootType::Table, 0, 0)], image_uav()).unwrap();
    assert!(!s.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(s.module.calls("dx.op.textureStore.f32").len(), 1);
    assert_eq!(s.module.calls("dx.op.textureStore.i32").len(), 0);
}

#[test]
fn tier1_vishair_dual_load_and_atomic_umax64_uses_direct_uint_load() {
    let words = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0282, // v_mov_b32 v3, 2
        0xF000_0308, 0x0002_0400, // image_load v[4:5], v[0:1], s[8:15] dmask:0x3 2D
        0xF05C_0308, 0x0002_0200, // image_atomic_umax v[2:3], v[0:1], s[8:15] dmask:0x3 2D
        0xD834_0000, 0x0000_0400, // ds_write_b32 v0, v4
        0xD834_0004, 0x0000_0500, // ds_write_b32 v0, v5 offset:4
        S_ENDPGM,
    ];
    let shader = lower_with(&words, vec![root(RootType::Table, 0, 0)], image_uav()).unwrap();
    assert!(!shader.root_srvs.contains(&crate::emit::SLOT_STRIDES));
    assert_eq!(shader.module.calls("dx.op.textureLoad.f32").len(), 0);
    let iloads = shader.module.calls("dx.op.textureLoad.i32");
    assert_eq!(iloads.len(), 1);
    assert_eq!(shader.module.handle_props(iloads[0].1[1]), Some((0x1002, 0x405)));
    assert!(shader.module.is_undef(iloads[0].1[2]), "UAV textureLoad keeps mip = undef");
    let atomics = shader.module.calls("dx.op.atomicBinOp.i64");
    assert_eq!(atomics.len(), 1);
    assert_eq!(shader.module.handle_props(atomics[0].1[1]), Some((0x1002, 0x107)));
    assert_eq!(shader.module.int_value(atomics[0].1[2]), Some(7), "umax opcode = 7");
}

#[test]
fn view_null_texture_and_integer_bits_are_orthogonal() {
    use super::super::shader::{VIEW_INTEGER, VIEW_NULL_TEXTURE, VIEW_SIGNED, VIEW_STRIDE_BITS};
    const VIEW_CUBE_ARRAY_BIT: u32 = 1 << 29;
    assert_eq!(VIEW_NULL_TEXTURE & VIEW_INTEGER, 0);
    assert_eq!(VIEW_NULL_TEXTURE & VIEW_SIGNED, 0);
    assert_eq!(VIEW_NULL_TEXTURE & VIEW_STRIDE_BITS, 0);
    assert_eq!(VIEW_NULL_TEXTURE & VIEW_CUBE_ARRAY_BIT, 0);
    assert_eq!(VIEW_INTEGER & VIEW_SIGNED, 0);
    assert_eq!((VIEW_INTEGER | VIEW_SIGNED) & VIEW_STRIDE_BITS, 0);

    // Null-texture check must match `VIEW_NULL_TEXTURE | VIEW_INTEGER` via bitmask, not equality.
    let words = [
        0xBE84_0300, 0xBE85_0380,
        0xF40C_0302, 0xFA00_0000,
        0xF000_0108, 0x0003_0C02, // image_load v12
        0x1018_18F2,              // v_mul_f32 v12, 1.0, v12
        0xD834_0000, 0x0000_0C00,
        0xBF06_800D,              // s_cmp_eq_u32 s13, 0 (triggers null test)
        0x8507_8081,              // s_cselect_b32 s7, 1, 0
        0x7E04_0207,              // v_mov_b32 v2, s7
        0xD834_0004, 0x0000_0200,
        S_ENDPGM,
    ];
    let (layout, used) = texture_tables();
    let shader = lower_with(&words, layout, used).unwrap();
    assert_eq!(shader.module.calls("dx.op.rawBufferLoad.f32").len(), 1);
    assert!(
        shader
            .module
            .has_bin_with_constant(super::super::bitcode::Bin::And, i64::from(VIEW_NULL_TEXTURE)),
        "null texture check must use bitmask `(word & VIEW_NULL_TEXTURE) != 0`"
    );
}

#[test]
fn v_cndmask_and_v_mov_sign_modifiers_preserve_bits() {
    // Non-constant inputs from LDS (`v0` is thread id):
    // ds_read_b32 v2, v0; ds_read_b32 v3, v0 offset:4;
    // v_cmp_ne_u32_e32 vcc, 0, v0; v_cndmask_b32_e64 v1, -v2, |v3|, vcc;
    // ds_write_b32 v0, v1
    let words = [
        0xD8D8_0000, 0x0200_0000, // ds_read_b32 v2, v0
        0xD8D8_0004, 0x0300_0000, // ds_read_b32 v3, v0 offset:4
        0x7C00_0000 | (0xC5 << 17) | (0 << 9) | 0x80, // v_cmp_ne_u32_e32 vcc, 0, v0
        (0x35 << 26) | (0x101 << 16) | (2 << 8) | 1, // v_cndmask_b32_e64 v1, abs=0b010 (src1)
        (1 << 29) | (106 << 18) | (259 << 9) | 258,  // neg=0b001 (src0), src2=vcc_lo, src1=v3, src0=v2
        0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let shader = lower_with(&words, vec![], vec![]).unwrap();
    assert!(
        shader
            .module
            .has_bin_with_constant(super::super::bitcode::Bin::And, 0x7FFF_FFFF),
        "abs modifier on v_cndmask_b32 must lower as bitwise And 0x7fff_ffff"
    );
    assert!(
        shader
            .module
            .has_bin_with_constant(super::super::bitcode::Bin::Xor, i64::from(i32::MIN)),
        "neg modifier on v_cndmask_b32 must lower as bitwise Xor 0x8000_0000"
    );
}

#[test]
fn repeated_tier2_image_ops_in_one_ir_block_share_one_slot_strides_load() {
    let before_fallbacks = super::image::float_fallback_count();
    // Two integer-consumed `image_load` ops on the same descriptor `s[12:19]` in
    // one IR block (`join_bb` of the first splits `self.cur` before the second).
    let words = [
        0xBE84_0300, 0xBE85_0380,
        0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
        0x7E00_0280, 0x7E02_0280, // v_mov_b32 v0, 0; v_mov_b32 v1, 0
        0xF000_0108, 0x0003_0C00, // image_load v12, v[0:1], s[12:19] dmask:0x1 dim:2D
        0xF000_0108, 0x0003_0D00, // image_load v13, v[0:1], s[12:19] dmask:0x1 dim:2D
        0x381C_1B0C,              // v_or_b32_e32 v14, v12, v13 (forces both into Tier 2)
        0xD834_0000, 0x0000_0E00, // ds_write_b32 v0, v14
        S_ENDPGM,
    ];
    let (layout, used) = texture_tables();
    let shader = lower_with(&words, layout, used).unwrap();
    assert_eq!(
        shader.module.calls("dx.op.rawBufferLoad.f32").len(),
        1,
        "two Tier-2 image_loads on the same descriptor in one IR block must share 1 SLOT_STRIDES load across join_bb"
    );
    assert_eq!(shader.module.calls("dx.op.textureLoad.f32").len(), 2);
    assert_eq!(shader.module.calls("dx.op.textureLoad.i32").len(), 4);
    assert_eq!(super::image::float_fallback_count(), before_fallbacks);
}

// Synthetic volume-sample fixture adapted from Darner's sample_offsets_tests.rs.
const OFFSET_TEXTURE_SIZE: u32 = 16;
const OFFSET_TEXTURE_BASE: i32 = 8;

// The last case sets every bit outside the three six-bit fields. They
// must not affect either the sign or the value of a component.
const OFFSET_CASES: [([i32; 3], u32); 8] = [
    ([0, 0, 0], 0),
    ([0, 0, 1], 0),
    ([0, 0, -1], 0),
    ([0, 0, -8], 0),
    ([0, 0, 7], 0),
    ([-2, 3, -4], 0),
    ([7, -8, 2], 0),
    ([-2, 3, -4], 0xFFC0_C0C0),
];

fn volume_sample_program(a16: bool) -> NativeProgram {
    let mut words = vec![
        0xBE81_0380, // s_mov_b32 s1, 0: table address's upper half
        0xF40C_0400,
        0xFA00_0000, // s_load_dwordx8 s[16:23], s[0:1], 0: 3D SRV
        0xF408_0300,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[0:1], 32: raw output UAV
        0x7E1E_0280, // v_mov_b32 v15, 0: output byte offset
    ];
    // Point filtering and clamp on all three axes. The sole mip is level 0.
    for (k, word) in [0x92u32, 0, 0, 0].into_iter().enumerate() {
        words.extend([0xBE98_03FF + ((k as u32) << 16), word]);
    }
    for (i, (offset, reserved)) in OFFSET_CASES.iter().enumerate() {
        let mut packed = *reserved;
        for (axis, component) in offset.iter().enumerate() {
            packed |= (*component as u32 & 0x3F) << (axis * 8);
        }
        // v0 is a whole offset word, even with A16 coordinates.
        words.extend([0x7E00_02FF, packed]);
        let coordinates = if a16 {
            // (8.5 / 16) is exactly 0x3840 in f16. X/Y share v1;
            // Z is v2's low half. The unused high half must be ignored.
            vec![0x3840_3840, 0xFFFF_3840]
        } else {
            vec![((OFFSET_TEXTURE_BASE as f32 + 0.5) / OFFSET_TEXTURE_SIZE as f32).to_bits(); 3]
        };
        for (reg, coordinate) in coordinates.into_iter().enumerate() {
            words.extend([0x7E00_02FF | ((reg as u32 + 1) << 17), coordinate]);
        }
        // image_sample_lz_o (opcode 0x37), dim 3D (2), dmask XYZW:
        // offset v0 then coordinates, SRV s16, sampler s24, result v10-v13.
        words.extend([
            0xF000_0F10 | (0x37 << 18),
            0x00C4_0A00 | (u32::from(a16) << 30),
        ]);
        for channel in 0..4u32 {
            // buffer_store_dword v10+channel, v15, s[12:15], 0 offen
            words.extend([
                0xE070_1000 | ((i as u32 * 4 + channel) * 4),
                0x8003_000F | ((10 + channel) << 8),
            ]);
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: [(ResourceType::Srv, 0, 8), (ResourceType::Uav, 8, 4)]
            .map(|(kind, at, dwords)| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: at,
                lower_bound: 0,
                stride: 0,
                dwords,
                user_data: 0,
                slot: 0,
            })
            .to_vec(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    }
}

#[test]
fn volume_samples_apply_all_three_packed_offsets() {
    use super::super::bitcode::const_eval_tests::constant_bits;

    for a16 in [false, true] {
        let shader = lower_compute(&volume_sample_program(a16)).expect("sample offsets translate");
        let samples = shader.module.calls("dx.op.sampleLevel.f32");
        assert_eq!(samples.len(), OFFSET_CASES.len());
        for ((_, args), (expected, reserved)) in samples.iter().zip(OFFSET_CASES) {
            let offsets: [i32; 3] = std::array::from_fn(|axis| {
                constant_bits(&shader.module, args[7 + axis]) as i32
            });
            assert_eq!(offsets, expected, "a16={a16}, reserved={reserved:#x}");
        }
        #[cfg(windows)]
        if let Ok(mut validator) = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        ) {
            validator.validate(&mut shader.dxil.clone()).unwrap();
        }
    }
}

// Adapted from Darner's ds_nop_executes_without_lds_on_hardware_and_warp.
#[test]
fn ds_nop_executes_without_lds() {
    let native = |nop| {
        let mut words = vec![
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3804_00FF, 0x5AFE_0000, // v_or_b32 v2, 0x5AFE0000, v0
        ];
        if nop {
            words.extend([0xD850_0000, 0]); // ds_nop
        }
        words.extend([0xBF8C_C07F, 0xE070_1000, 0x8002_0201, S_ENDPGM]);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![root(RootType::Table, 0, 0)],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 1 << 1, threads: [32, 1, 1] }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        }
    };
    let control = lower_compute(&native(false)).expect("control translates");
    let translated = lower_compute(&native(true)).expect("ds_nop translates");
    assert_eq!(translated.lds_dwords, 0);
    assert_eq!(translated.dxil, control.dxil, "ds_nop makes no change to execution");
    #[cfg(windows)]
    if let Ok(mut validator) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        validator.validate(&mut translated.dxil.clone()).unwrap();
    }
}

// Values and MODE-write sequences adapted from Darner's valu_tests.rs.
#[test]
fn whole_wave_sections_keep_rounding_mode_changes() {
    use super::super::bitcode::const_eval_tests::constant_bits;

    for (input, zero, nearest) in [(0x3F7F_FFFF, 0x3bff, 0x3c00), (0xBF7F_FFFF, 0xbbff, 0xbc00)] {
        for (mode, expected) in [(false, zero), (true, nearest)] {
            let mut body = vec![0xBE86_3DC1, 0xBFA4_000C, 0xBEFE_0306];
            // Restore nearest through s_setreg_imm32_b32 HW_REG_MODE[3:2], 0.
            if mode {
                body.extend([0xBE86_3DC1, 0xBA80_0881, 0, 0xBEFE_0306]);
            }
            body.extend([0x7E00_0280, 0x7E02_02FF, input, 0x7E00_1501]); // v_cvt_f16_f32 v0, v1
            let shader = lower_valu(&body).unwrap();
            let stores = shader.module.calls("dx.op.rawBufferStore.i32");
            assert_eq!(stores.len(), 1);
            let bits = constant_bits(&shader.module, stores[0].1[4]) as u32;
            assert_eq!(bits & 0xffff, expected, "input={input:#x}, nearest={mode}");
        }
    }
}

// Darner's inactive-source semantics for ds_bpermute_b32, evaluated on the emitted SSA.
#[test]
fn backward_permute_inactive_source_reads_zero() {
    use super::super::bitcode::const_eval_tests::bits_with_results;
    let module = lower_valu(&[
        0x7E02_0284, // v_mov_b32 v1, 4 (source lane 1)
        0x7E04_02FF, 0x12345678, // v_mov_b32 v2, data
        0xDACC_0000, 0x0000_0201, // ds_bpermute_b32 v0, v1, v2
    ]).unwrap().module;
    let stores = module.calls("dx.op.rawBufferStore.i32");
    assert_eq!(stores.len(), 1);
    let reads = module.calls("dx.op.waveReadLaneAt.i32");
    assert_eq!(reads.len(), 1);
    let mut supplied = vec![(reads[0].0, 0x12345678)];
    supplied.extend(module.calls("dx.op.waveGetLaneIndex").into_iter().map(|(v, _)| (v, 0)));
    for (mask, expected) in [(1u64, 0), (3, 0x12345678)] {
        let given = |name: &str, field: u32| {
            assert_eq!((name, field), ("dx.op.waveActiveBallot", 0));
            mask
        };
        let stored = bits_with_results(&module, stores[0].1[4], &supplied, &given);
        assert_eq!(stored, expected, "active lanes: {mask:#x}");
    }
}

#[test]
fn packed_backward_permute_stays_in_the_callers_half() {
    let got = packed_entry(&[
        0x3A02_00A0, // v_xor_b32 v1, 32, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0xDACC_0000, 0x0200_0001, // ds_bpermute_b32 v2, v1, v0
    ], |l| {
        let result = l.x.p.blocks[0].insts[2].write(ir::Reg::V(2)).unwrap();
        let low = l.i32_of(result).unwrap();
        l.p_swap();
        let high = l.i32_of(result).unwrap();
        l.p_swap();
        [low, high]
    });
    assert_eq!(got, (0..32).map(|lane| [lane, lane + 32]).collect::<Vec<_>>());
}

// Adapt Darner's forward lane-scatter cases to the packed entry evaluator.
#[test]
fn forward_permute_scatter_is_half_local_and_fills_unwritten_lanes_with_zero() {
    let results = |words: &[u32]| packed_entry(words, |l| {
        let result = l.x.p.blocks[0].insts.iter().find(|i| i.name() == "ds_permute_b32")
            .unwrap().write(ir::Reg::V(2)).unwrap();
        let low = l.i32_of(result).unwrap();
        l.p_swap();
        let high = l.i32_of(result).unwrap();
        l.p_swap();
        [low, high]
    });
    let bijection = results(&[
        0x3A02_00A1, // v_xor_b32 v1, 33, v0: swap each pair, bit 5 must wrap
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0xDAC8_0000, 0x0200_0001, // ds_permute_b32 v2, v1, v0
    ]);
    assert_eq!(bijection, (0..32).map(|lane| [lane ^ 1, (lane ^ 1) + 32]).collect::<Vec<_>>());

    let collisions = results(&[
        0x7E02_0280, // v_mov_b32 v1, 0: send every lane to local lane 0
        0x4A06_0081, // v_add_nc_u32 v3, 1, v0 (nonzero data)
        0xDAC8_0000, 0x0200_0301, // ds_permute_b32 v2, v1, v3
    ]);
    assert!((1..=32).contains(&collisions[0][0]));
    assert!((33..=64).contains(&collisions[0][1]));
    assert_eq!(&collisions[1..], &[[0, 0]; 31]);

    let partial = results(&[
        0x7E04_02C1, // v_mov_b32 v2, -1 (old destination value)
        0x3A02_0081, // v_xor_b32 v1, 1, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x3608_0081, // v_and_b32 v4, 1, v0
        0x7DAA_0880, // v_cmpx_ne_u32 exec, 0, v4 (only odd lanes)
        0xDAC8_0000, 0x0200_0001, // ds_permute_b32 v2, v1, v0
    ]);
    // Odd senders target inactive even destinations. Odd destinations have no
    // active sender and become zero. Even destinations retain their VGPR.
    assert_eq!(partial, (0..32).map(|lane| [if lane & 1 == 0 { u32::MAX } else { 0 }; 2]).collect::<Vec<_>>());
}

/// RDNA2 ISA 12.8, opcode 12: nearest integer with ties towards +infinity.
/// The exact-sum cases were also measured on gfx1036 by Lyrnc:
/// https://github.com/Marvisak/VIctory/pull/605#issuecomment-7123302580
#[test]
fn v_cvt_rpi_i32_f32_rounds_without_an_intermediate_f32_sum() {
    let op = [0x7E00_1901]; // v_cvt_rpi_i32_f32 v0, v1
    let cases: &[(u32, u32)] = &[
        (0x0000_0000, 0x0000_0000), // +0
        (0x8000_0000, 0x0000_0000), // -0
        (0x3EFF_FFFF, 0x0000_0000), // just below 0.5; f32(x + 0.5) rounds to 1
        (0x3F00_0000, 0x0000_0001), // 0.5
        (0x3F00_0001, 0x0000_0001), // just above 0.5
        (0xBEFF_FFFF, 0x0000_0000), // just above -0.5
        (0xBF00_0000, 0x0000_0000), // -0.5
        (0xBF00_0001, 0xFFFF_FFFF), // just below -0.5
        (0x3F80_0000, 0x0000_0001), // 1
        (0xBF80_0000, 0xFFFF_FFFF), // -1
        (0x3FC0_0000, 0x0000_0002), // 1.5
        (0xBFC0_0000, 0xFFFF_FFFF), // -1.5
        (0x4020_0000, 0x0000_0003), // 2.5
        (0xC020_0000, 0xFFFF_FFFE), // -2.5
        (0x4B00_0001, 0x0080_0001), // 2^23 + 1, already integral
        (0x4B00_0003, 0x0080_0003), // 2^23 + 3
        (0x4B7F_FFFF, 0x00FF_FFFF), // 2^24 - 1
        (0xCB00_0001, 0xFF7F_FFFF), // -(2^23 + 1)
        (0xCB7F_FFFF, 0xFF00_0001), // -(2^24 - 1)
        (0x4EFF_FFFF, 0x7FFF_FF80), // largest f32 below 2^31
        (0x4F00_0000, 0x7FFF_FFFF), // 2^31 saturates
        (0xCF00_0000, 0x8000_0000), // -2^31
        (0xCF00_0001, 0x8000_0000), // below -2^31 saturates
        (0x7F7F_FFFF, 0x7FFF_FFFF), // largest finite f32
        (0xFF7F_FFFF, 0x8000_0000), // smallest finite f32
        (0x7F80_0000, 0x7FFF_FFFF), // +infinity
        (0xFF80_0000, 0x8000_0000), // -infinity
    ];
    for &(input, expected) in cases {
        let got = valu_bits(&op, 0, [input, 0, 0]);
        assert_eq!(got, expected, "v_cvt_rpi_i32_f32({input:#010x})");
    }
}

#[test]
fn v_cvt_f32_to_i32_saturates_before_converting() {
    for opcode in [7, 8, 12, 13] {
        let op = [0x7e00_0101 | (opcode << 9)];
        for input in [
            0, 0x8000_0000, 0x3f00_0000, 0xbf00_0000, 0x3fc0_0000, 0xbfc0_0000,
            0x4eff_ffff, 0x4f00_0000, 0x4f7f_ffff, 0x4f80_0000,
            0xcf00_0000, 0xcf00_0001, 0x7f80_0000, 0xff80_0000,
            0x7fc0_0001, 0xffc0_0001, 0x7f7f_ffff, 0xff7f_ffff,
        ] {
            let x = f32::from_bits(input);
            let rounded = match opcode {
                12 => (f64::from(x) + 0.5).floor(),
                13 => f64::from(x).floor(),
                _ => f64::from(x),
            };
            let expected = if opcode == 7 { rounded as u32 } else { rounded as i32 as u32 };
            assert_eq!(valu_bits(&op, 0, [input, 0, 0]), expected, "opcode {opcode}, input {input:#010x}");
        }
    }
}

/// `s_lshl{1..4}_add_u32` set SCC to the carry out of the 64-bit `(a << n) + b`: bits
/// shifted out of `a`, or the add wrapping (after ReVIctory 9c99926, GPL-3.0). A following
/// `s_addc_u32` builds the high half of an address on it.
#[test]
fn scalar_shift_adds_set_scc_to_their_carry() {
    // s_mov_b32 s<sdst>, <literal>
    let s_mov = |sdst: u8, bits: u32| [0xBE80_03FF | u32::from(sdst) << 16, bits];
    // SOP2 `op sdst, src0, src1`
    let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| {
        0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
    };
    let cases = [
        (0u32, 0u32),
        (1, 2),
        (0x0800_0000, 0),
        (0x1000_0000, 0),
        (0x2000_0000, 0),
        (0x4000_0000, 0),
        (0x8000_0000, 0),
        (0x07FF_FFFF, 0x1000_0000),
        (0x0FFF_FFFF, 0x1000_0000),
        (0x3FFF_FFFF, 4),
        (0xFFFF_FFFF, 0),
        (0, 0xFFFF_FFFF),
        (1, 0xFFFF_FFFE),
    ];
    for n in 1..=4u32 {
        for &(a, b) in &cases {
            let mut start: Vec<u32> = s_mov(0, a).into_iter().chain(s_mov(1, b)).collect();
            start.push(sop2(0x2D + n, 2, 0, 1)); // s_lshl<n>_add_u32 s2, s0, s1
            let wide = (u64::from(a) << n) + u64::from(b);
            let mut sum = start.clone();
            sum.push(0x7E00_0202); // v_mov_b32 v0, s2
            assert_eq!(valu_bits(&sum, 0, [0; 3]), wide as u32, "s_lshl{n}_add_u32 {a:#x}, {b:#x}");
            let mut scc = start;
            scc.push(sop2(0x0A, 3, 129, 128)); // s_cselect_b32 s3, 1, 0
            scc.push(0x7E00_0203); // v_mov_b32 v0, s3
            let carry = u32::from(wide >> 32 != 0);
            assert_eq!(valu_bits(&scc, 0, [0; 3]), carry, "SCC of s_lshl{n}_add_u32 {a:#x}, {b:#x}");
        }
    }
}

const NATIVE_FCMP_PREDS: [&[u8]; 16] = {
    use super::super::bitcode::pred;
    [
        &[pred::FALSE], &[pred::OLT], &[pred::OEQ], &[pred::OLE], &[pred::OGT],
        &[pred::OGT, pred::OLT], &[pred::OGE], &[pred::ORD], &[pred::UNO],
        &[pred::ULT], &[pred::UEQ], &[pred::ULE], &[pred::UGT], &[pred::UNE],
        &[pred::UGE], &[pred::TRUE],
    ]
};

/// `TEST_NATIVE_FCMP` for this thread until dropped, restored also when an assertion fails
/// so a failed test leaves no override behind for the next test on its thread.
struct NativeFcmp(Option<bool>);

impl NativeFcmp {
    fn set(native: Option<bool>) -> Self {
        Self(super::super::TEST_NATIVE_FCMP.replace(native))
    }
}

impl Drop for NativeFcmp {
    fn drop(&mut self) {
        super::super::TEST_NATIVE_FCMP.set(self.0);
    }
}

/// By default every `v_cmp_*_f32` tells a NaN by its bits: what decides the result is no float compare
/// whose NaN case matters (ordered and unordered tests, the unordered senses: predicates 7 to
/// 14), as a host compiling under fast math may fold that case away and let a NaN past the
/// title's guards (after ProjectLeonida/mandy a4fcebbf1, GPL-3.0-or-later). The results are
/// IEEE's over NaNs (quiet, signalling, negative), infinities, signed zeros and subnormals.
/// With native comparisons on, check the exact predicate and the same truth table.
#[test]
fn float_compares_tell_a_nan_by_its_bits() {
    use super::super::bitcode::pred;
    let values = [
        0x0000_0000u32, 0x8000_0000, 0x0000_0001, 0x8000_0001,
        0x3F80_0000, 0xBF80_0000, 0x7F80_0000, 0xFF80_0000,
        0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001, 0xFF80_0001,
    ];
    let [one_lo, one_hi] = mov_literal(4, 1);
    for op in 0..16u32 {
        // v_mov_b32 v4, 1; v_cmp_<op>_f32 vcc, v1, v2 (VOPC); v_cndmask_b32 v0, 0, v4, vcc
        let body = [one_lo, one_hi, 0x7C00_0000 | op << 17 | 2 << 9 | u32::from(vgpr(1)), vop2(0x01, 0, 128, 4)];
        for &a in &values {
            for &b in &values {
                let (x, y) = (f32::from_bits(a), f32::from_bits(b));
                let unordered = x.is_nan() || y.is_nan();
                let want = match op {
                    0 => false,
                    1 => x < y,
                    2 => x == y,
                    3 => x <= y,
                    4 => x > y,
                    5 => x < y || x > y,
                    6 => x >= y,
                    7 => !unordered,
                    8 => unordered,
                    9 => !(x >= y),
                    10 => !(x < y || x > y),
                    11 => !(x > y),
                    12 => !(x <= y),
                    13 => x != y,
                    14 => !(x < y),
                    _ => true,
                };
                for native in [false, true] {
                    let fcmp = NativeFcmp::set(Some(native));
                    let (got, mut preds) = valu_lowered(&body, 0, [a, b, 0], |m, v| {
                        use super::super::bitcode::const_eval_tests::{constant_bits, float_compares};
                        (constant_bits(m, v) as u32, float_compares(m, v))
                    });
                    drop(fcmp);
                    assert_eq!(got, u32::from(want), "v_cmp op {op:#x}: {a:#010x}, {b:#010x}, native={native}");
                    assert!(!preds.contains(&pred::ONE));
                    if native {
                        preds.sort_unstable();
                        assert_eq!(preds.as_slice(), NATIVE_FCMP_PREDS[op as usize], "v_cmp op {op:#x}");
                    } else {
                        assert!(preds.iter().all(|p| !(7..=14).contains(p)), "v_cmp op {op:#x} compares by {preds:?}");
                    }
                }
            }
        }
    }
}

/// The f16 VOPC opcodes widen both sources to f32 and use the same predicates.
#[test]
fn native_fcmp_half_compares_match_the_bit_tests() {
    let values = [0, 0x8000, 1, 0x8001, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0xFE01, 0x7C01, 0xFC01];
    let [one_lo, one_hi] = mov_literal(4, 1);
    for op in 0..16u32 {
        let opcode = if op < 8 { 0xC8 + op } else { 0xE0 + op };
        let body = [one_lo, one_hi, 0x7C00_0000 | opcode << 17 | 2 << 9 | u32::from(vgpr(1)), vop2(0x01, 0, 128, 4)];
        for &a in &values {
            for &b in &values {
                let evaluate = |native| {
                    let fcmp = NativeFcmp::set(Some(native));
                    let got = valu_lowered(&body, 0, [a, b, 0], |m, v| {
                        use super::super::bitcode::const_eval_tests::{constant_bits, float_compares};
                        (constant_bits(m, v), float_compares(m, v))
                    });
                    drop(fcmp);
                    got
                };
                let (base, _) = evaluate(false);
                let (native, mut preds) = evaluate(true);
                assert_eq!(native, base, "v_cmp f16 op {op:#x}: {a:#06x}, {b:#06x}");
                preds.sort_unstable();
                assert_eq!(preds.as_slice(), NATIVE_FCMP_PREDS[op as usize], "v_cmp f16 op {op:#x}");
            }
        }
    }
}

/// The default path emits the very same DXIL before and after an opt-in translation.
#[test]
fn native_fcmp_is_opt_in() {
    use super::super::{native_fcmp_effective, native_fcmp_for};
    for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("2")] {
        assert!(!native_fcmp_for(off));
    }
    assert!(native_fcmp_for(Some("1")));
    assert!(native_fcmp_for(Some(" 1 ")));
    let translate = |body: &[u32], native| {
        let fcmp = NativeFcmp::set(native);
        let shader = lower_valu(body).unwrap();
        drop(fcmp);
        shader.dxil
    };
    for op in 0..16u32 {
        let body = [0x7C00_0000 | op << 17 | 2 << 9 | u32::from(vgpr(1)), vop2(0x01, 0, 128, 4)];
        let off = translate(&body, Some(false));
        let on = translate(&body, Some(true));
        if !matches!(op, 0 | 15) {
            assert_ne!(on, off, "v_cmp op {op:#x}");
        } else {
            assert_eq!(on, off, "v_cmp op {op:#x}");
        }
        assert_eq!(translate(&body, Some(false)), off);
        let var = |name: &str| std::env::var(name).ok();
        if !native_fcmp_effective(var("VICTORY_SHADER_NATIVE_FCMP").as_deref(), var("VICTORY_MSC_COMPAT_FLAGS").as_deref()) {
            assert_eq!(translate(&body, None), off);
        }
    }
}

/// `VICTORY_SHADER_NATIVE_FCMP=1` takes effect only with MSC keeping NaN comparisons
/// (`0x200`, DisableNanInfOptimization, in `VICTORY_MSC_COMPAT_FLAGS`, read as `msc_unix.c`
/// reads it): otherwise MSC could fold the `fcmp uno x, x` NaN guards away.
#[test]
fn native_fcmp_needs_nan_preserving_msc() {
    use super::super::{msc_preserves_nan_for, native_fcmp_effective};
    for compat in [None, Some(""), Some("default"), Some("0xd"), Some("0x0d"), Some("bounds"), Some("none"),
                   Some("0x1ff"), Some("0x20d "), Some(" 0x20d"), Some("525"), Some("0x800"), Some("0x"), Some("0x20g")] {
        assert!(!msc_preserves_nan_for(compat), "{compat:?}");
        assert!(!native_fcmp_effective(Some("1"), compat), "{compat:?}");
    }
    for compat in ["0x20d", "0x20D", "0X20d", "0x200", "0x0000020d", "0x7ff"] {
        assert!(msc_preserves_nan_for(Some(compat)), "{compat}");
        assert!(native_fcmp_effective(Some("1"), Some(compat)), "{compat}");
        assert!(native_fcmp_effective(Some(" 1 "), Some(compat)), "{compat}");
        for off in [None, Some(""), Some("0"), Some("true")] {
            assert!(!native_fcmp_effective(off, Some(compat)), "{off:?} {compat}");
        }
    }
}

/// `v_cmp_<op>_f32`/`_f16` (opcode `op`) of `a` and `b`, as RDNA defines it on IEEE values.
fn vopc_reference(op: u32, x: f32, y: f32) -> bool {
    let unordered = x.is_nan() || y.is_nan();
    match op {
        0 => false,
        1 => x < y,
        2 => x == y,
        3 => x <= y,
        4 => x > y,
        5 => x < y || x > y,
        6 => x >= y,
        7 => !unordered,
        8 => unordered,
        9 => !(x >= y),
        10 => !(x < y || x > y),
        11 => !(x > y),
        12 => !(x <= y),
        13 => x != y,
        14 => !(x < y),
        _ => true,
    }
}

/// A half's exact f32 value (subnormal halves are normal f32s).
fn half_value(h: u32) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (h >> 10 & 0x1F, h & 0x3FF);
    sign * match e {
        0 => m as f32 * 2f32.powi(-24),
        0x1F if m == 0 => f32::INFINITY,
        0x1F => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    }
}

/// The bit patterns of Z3's counterexamples to the NATIVE_FCMP mutations (QF_FPBV suite
/// `K/ergo-wave/d-veha12-wave12/formal/native-fcmp-z3`, `out/summary.txt`), every witness:
/// signalling and quiet NaNs of both signs with low and high payloads (M1, M2, M7, M9-M13),
/// +-0 (M3, M4, M14), +Inf as a NaN test edge (M8), the normal finite `0x7bfffff0` (M11) and
/// `0x827fffff` (M12, a normal negative float, exponent 4, not a subnormal), plus the largest
/// subnormal and the largest finite f32. Each op, native and default, gives RDNA's IEEE result;
/// M13/M14 (`x <op> x`, the NaN lattice) also compare one register with itself, lattice on and off.
#[test]
fn z3_native_fcmp_counterexamples() {
    let values = [
        0x0000_0000u32, 0x8000_0000, 0xFFA4_D40D, 0xFFDF_FFFF, 0xFFA0_0000, 0xFFB9_00A8,
        0x7F80_0004, 0x7F80_0400, 0x7F80_0000, 0x7F98_C791, 0x7BFF_FFF0, 0x827F_FFFF,
        0xFF80_0001, 0x007F_FFFF, 0x7F7F_FFFF, 0x286A_0534, 0x7FF5_601E, 0xFF9B_D81B,
        0x7F80_000F, 0x7F80_0001,
    ];
    let [one_lo, one_hi] = mov_literal(4, 1);
    for op in 0..16u32 {
        let body = [one_lo, one_hi, 0x7C00_0000 | op << 17 | 2 << 9 | u32::from(vgpr(1)), vop2(0x01, 0, 128, 4)];
        for &a in &values {
            for &b in &values {
                let want = vopc_reference(op, f32::from_bits(a), f32::from_bits(b));
                for native in [false, true] {
                    let fcmp = NativeFcmp::set(Some(native));
                    let got = valu_lowered(&body, 0, [a, b, 0], |m, v| {
                        super::super::bitcode::const_eval_tests::constant_bits(m, v) as u32
                    });
                    drop(fcmp);
                    assert_eq!(got, u32::from(want), "v_cmp op {op:#x}: {a:#010x}, {b:#010x}, native={native}");
                }
            }
        }
    }
    // M13/M14: `v_cmp_<op> v1, v1` of the smallest +sNaN and of +0, the NaN lattice on and off.
    for op in 0..16u32 {
        let body = [one_lo, one_hi, 0x7C00_0000 | op << 17 | 1 << 9 | u32::from(vgpr(1)), vop2(0x01, 0, 128, 4)];
        for x in [0x7F80_0001u32, 0x0000_0000] {
            let want = vopc_reference(op, f32::from_bits(x), f32::from_bits(x));
            for native in [false, true] {
                for lattice in [false, true] {
                    let fcmp = NativeFcmp::set(Some(native));
                    let old = super::float_lean::TEST_NAN_LATTICE.replace(Some(lattice));
                    let got = valu_lowered(&body, 0, [x, 0, 0], |m, v| {
                        super::super::bitcode::const_eval_tests::constant_bits(m, v) as u32
                    });
                    super::float_lean::TEST_NAN_LATTICE.set(old);
                    drop(fcmp);
                    assert_eq!(got, u32::from(want), "v_cmp op {op:#x}: v1, v1 = {x:#010x}, native={native}, lattice={lattice}");
                }
            }
        }
    }
    // M5/M6: a subnormal half against -0 (no flush on widening), -Inf with itself (ordered).
    let halves = [0x8000u32, 0x0100, 0xFC00, 0x0001, 0x03FF, 0x0000, 0x7C01, 0xFE00];
    for op in 0..16u32 {
        let opcode = if op < 8 { 0xC8 + op } else { 0xE0 + op };
        let body = [one_lo, one_hi, 0x7C00_0000 | opcode << 17 | 2 << 9 | u32::from(vgpr(1)), vop2(0x01, 0, 128, 4)];
        for &a in &halves {
            for &b in &halves {
                let want = vopc_reference(op, half_value(a), half_value(b));
                for native in [false, true] {
                    let fcmp = NativeFcmp::set(Some(native));
                    let got = valu_lowered(&body, 0, [a, b, 0], |m, v| {
                        super::super::bitcode::const_eval_tests::constant_bits(m, v) as u32
                    });
                    drop(fcmp);
                    assert_eq!(got, u32::from(want), "v_cmp f16 op {op:#x}: {a:#06x}, {b:#06x}, native={native}");
                }
            }
        }
    }
    // M9/M10: the gate refuses MSC words without bit 0x200, whatever bits are next to it.
    use super::super::native_fcmp_effective;
    for compat in ["0x0", "0x20", "0x1ff", "0x5ff", "0xd"] {
        assert!(!native_fcmp_effective(Some("1"), Some(compat)), "{compat}");
    }
    assert!(native_fcmp_effective(Some("1"), Some("0x20d")));
}

/// NaN consumers keep their selection semantics with the native `fcmp uno x, x` test.
#[test]
fn native_fcmp_nan_consumers() {
    use super::super::bitcode::{const_eval_tests::{constant_bits, float_compares}, pred};
    for native in [false, true] {
        let fcmp = NativeFcmp::set(Some(native));
        for &(bits, class) in ZERO_TEST_CLASSES {
            with_cs_lower(|l| {
                let x = l.s.m.f32(bits);
                let nan = l.is_nan_f32(x);
                assert_eq!(constant_bits(&l.s.m, nan), u64::from(f32::from_bits(bits).is_nan()), "{class}");
                let preds = float_compares(&l.s.m, nan);
                if native {
                    assert_eq!(preds, [pred::UNO]);
                } else {
                    assert!(preds.is_empty());
                }
            });
            let x = f32::from_bits(bits);
            let max = super::super::HDR_MAX;
            let want = if x.is_nan() { max } else { x.clamp(-max, max) };
            let hdr = zero_test_lowered(false, [bits, 0, 0], |l, [x, ..]| l.clamp_hdr(x, false));
            assert_eq!(hdr, u64::from(want.to_bits()), "clamp_hdr {class}");
            for pos in 0..3 {
                let mut inputs = [1.0f32.to_bits(), 3.0f32.to_bits(), 0];
                inputs.rotate_right((pos + 1) % 3);
                inputs[pos] = bits;
                let want = if x.is_nan() { 1.0 } else { x.max(1.0).min(3.0) };
                let median = zero_test_lowered(false, inputs, |l, [a, b, c]| l.med3(a, b, c));
                assert_eq!(median, u64::from(want.to_bits()), "med3 {class} at {pos}");
                let free = std::array::from_fn(|i| i != pos);
                let median = zero_test_lowered(false, inputs, |l, [a, b, c]| l.med3_free(a, b, c, free));
                assert_eq!(median, u64::from(want.to_bits()), "med3_free {class} at {pos}");
            }
        }
        drop(fcmp);
    }
}

/// Lowers `native` (compute) with the host leaving the sampler's bias out of
/// SampleGrad (`host_sampler_bias`) or not.
fn lower_compute_biased(native: &NativeProgram, host: bool) -> Lowered {
    let previous = super::super::shader::TEST_HOST_SAMPLER_BIAS.replace(Some(host));
    let lowered = lower_compute(native);
    super::super::shader::TEST_HOST_SAMPLER_BIAS.set(previous);
    lowered.unwrap()
}

/// `image_sample_d` of a 2D SRV with gradients ddx (0.5, 0.25) and ddy
/// (-0.125, 1) at (0.3, 0.6), its red channel stored in a UAV. The sampler
/// is immediate with S# word 2 `word2`, or with `None` the first of the
/// sampler table at s1.
fn gradient_sample_program(word2: Option<u32>) -> NativeProgram {
    let mut native = implicit_sample_program(0x20, Some([8, 8, 1]), false, false);
    let mut words = vec![
        0xBE84_0300, 0xBE85_0380, // texture/UAV table in s[4:5]
        0xF40C_0302, 0xFA00_0000, // SRV s[12:19]
        0xF408_0A02, 0xFA00_0040, // UAV s[40:43]
    ];
    match word2 {
        Some(word2) => words.extend([0xBE88_0380, 0xBE89_0380, 0xBE8A_03FF, word2, 0xBE8B_0380]),
        // s[6:7] = sampler table, s_load_dwordx4 s[8:11], s[6:7], 0
        None => words.extend([0xBE86_0301, 0xBE87_0380, 0xF408_0203, 0xFA00_0000]),
    }
    for (vgpr, x) in [(2u32, 0.5f32), (3, 0.25), (4, -0.125), (5, 1.0), (6, 0.3), (7, 0.6)] {
        words.extend([0x7E00_02FF | vgpr << 17, x.to_bits()]);
    }
    words.extend([
        0xF000_0108 | 0x22 << 18, 0x0043_0C02, // image_sample_d v12, v[2:7]
        0xE070_0000, 0x800A_0C00, // store v12
        S_ENDPGM,
    ]);
    native.code = words.into_iter().flat_map(u32::to_le_bytes).collect();
    native
}

/// SampleGrad's ddx and ddy (operands 10, 11 and 13, 14) given the sampler
/// heap's bias read.
fn gradient_operands(shader: &Lowered, heap_bias: f32) -> [f32; 4] {
    use crate::emit::bitcode::const_eval_tests::constant_bits_given;
    let m = &shader.module;
    let calls = m.calls("dx.op.sampleGrad.f32");
    let [(_, args)] = calls.as_slice() else { panic!("expected one gradient sample") };
    [10, 11, 13, 14].map(|k| {
        let bits = constant_bits_given(m, args[k], &|name, n| {
            assert_eq!((name, n), ("dx.op.rawBufferLoad.f32", 0));
            u64::from(heap_bias.to_bits())
        });
        f32::from_bits(bits as u32)
    })
}

#[test]
fn explicit_gradients_take_an_immediate_samplers_bias_once() {
    use crate::emit::SLOT_SAMPLER_HEAP;
    let given = [0.5f32, 0.25, -0.125, 1.0];
    // S# word 2 bits 0-13, signed 5.8.
    for (word2, bias) in [(0, 0.0f32), (0x3E80, -1.5), (0x0080, 0.5), (0x2000, -32.0)] {
        for host in [false, true] {
            let shader = lower_compute_biased(&gradient_sample_program(Some(word2)), host);
            let scale = if host { bias.exp2() } else { 1.0 };
            assert_eq!(gradient_operands(&shader, f32::NAN), given.map(|g| g * scale), "bias {bias}, host {host}");
            assert!(!shader.root_srvs.contains(&SLOT_SAMPLER_HEAP));
            // The folded bias is a constant: 0 adds no code.
            let exp2 = shader.module.calls("dx.op.unary.f32").len();
            assert_eq!(exp2, usize::from(host && bias != 0.0));
        }
    }
}

#[test]
fn explicit_gradients_read_a_heap_samplers_bias_from_the_sampler_heap() {
    use crate::emit::SLOT_SAMPLER_HEAP;
    let given = [0.5f32, 0.25, -0.125, 1.0];
    let off = lower_compute_biased(&gradient_sample_program(None), false);
    assert!(!off.root_srvs.contains(&SLOT_SAMPLER_HEAP));
    assert_eq!(gradient_operands(&off, f32::NAN), given);
    let on = lower_compute_biased(&gradient_sample_program(None), true);
    assert!(on.root_srvs.contains(&SLOT_SAMPLER_HEAP));
    // A NaN read (no sampler there) stays finite: the console's range.
    for (read, bias) in [(-0.5f32, -0.5f32), (2.0, 2.0), (f32::NAN, -32.0), (100.0, 8191.0 / 256.0)] {
        assert_eq!(gradient_operands(&on, read), given.map(|g| g * bias.exp2()), "read {read}");
    }
    // The bias is the float at byte 16 of the sampler's 24-byte entry,
    // through the root SRV of the heap.
    let m = &on.module;
    let loads = m.calls("dx.op.rawBufferLoad.f32");
    let [(_, load)] = loads.as_slice() else { panic!("expected one bias read") };
    let handles = m.calls("dx.op.createHandleFromBinding");
    let binding = handles.iter().find(|(h, _)| {
        m.calls("dx.op.annotateHandle").iter().any(|(a, args)| *a == load[1] && args[1] == *h)
    });
    assert!(binding.is_some(), "the bias read goes through a root SRV");
    let samplers = m.calls("dx.op.createHandleFromHeap");
    let (_, heap) = samplers.iter().find(|(_, args)| m.int_value(args[2]) != Some(0)).expect("a sampler from the heap");
    let entry = constant_entry_offset(m, load[2], heap[1]);
    assert_eq!(entry, Some((24, 16)));
}

/// `offset` as index × stride + byte when it is that sum of `index`.
fn constant_entry_offset(m: &crate::emit::bitcode::Module, offset: super::V, index: super::V) -> Option<(u32, u32)> {
    let (sum, byte) = m.bin_operands(offset, super::Bin::Add)?;
    let (at, stride) = m.bin_operands(sum, super::Bin::Mul)?;
    (at == index).then_some(())?;
    Some((m.int_value(stride)? as u32, m.int_value(byte)? as u32))
}

#[test]
fn implicit_compute_gradients_add_the_samplers_bias_and_level_samples_leave_it_to_the_host() {
    use crate::emit::bitcode::const_eval_tests::{bits_with_results, constant_bits_given};
    // The quad path of an `image_sample_b` (bias 1.5) with an immediate
    // sampler of bias -0.5: both gradients scale by 2^(1.5 - 0.5).
    let with_bias = |threads| {
        let mut native = implicit_sample_program(0x25, Some(threads), false, false);
        let plain = 0xBE8A_0380u32.to_le_bytes();
        let at = native.code.chunks(4).position(|w| w == plain).expect("s10 = 0") * 4;
        let biased: Vec<u8> = [0xBE8A_03FF, 0x3F80].into_iter().flat_map(u32::to_le_bytes).collect();
        native.code.splice(at..at + 4, biased);
        native
    };
    for host in [false, true] {
        let shader = lower_compute_biased(&with_bias([8, 8, 1]), host);
        let m = &shader.module;
        let calls = m.calls("dx.op.sampleGrad.f32");
        let [(_, args)] = calls.as_slice() else { panic!("expected one gradient sample") };
        let scale = if host { 1.0f32.exp2() } else { 1.5f32.exp2() };
        let results = sample_quad_results(m, args, 0);
        let ddx = bits_with_results(m, args[10], &results, &|name, _| {
            assert_eq!(name, "dx.op.waveActiveBallot");
            u64::from(u32::MAX)
        });
        assert_eq!(ddx, u64::from((-2.0 * scale).to_bits()), "host {host}");
        // Without a whole quad the gradients are 0: the level floor is the
        // biases' sum.
        let floor = bits_with_results(m, args[16], &results, &|name, _| match name {
            "dx.op.waveActiveBallot" => 1,
            "dx.op.rawBufferLoad.f32" | "dx.op.cbufferLoadLegacy.i32" => 0,
            _ => panic!("unexpected read {name}"),
        });
        assert_eq!(floor, u64::from(if host { 1.0f32 } else { 1.5 }.to_bits()));
        // Outside a quad the host's SampleLevel adds the sampler's bias.
        let shader = lower_compute_biased(&with_bias([6, 1, 1]), host);
        let m = &shader.module;
        let calls = m.calls("dx.op.sampleLevel.f32");
        let [(_, args)] = calls.as_slice() else { panic!("expected one explicit level") };
        let lod = constant_bits_given(m, args[10], &|name, n| match (name, n) {
            ("dx.op.rawBufferLoad.f32", 0) | ("dx.op.cbufferLoadLegacy.i32", _) => 0,
            _ => panic!("unexpected read {name} {n}"),
        });
        assert_eq!(lod, u64::from(1.5f32.to_bits()));
        assert!(m.calls("dx.op.unary.f32").is_empty());
    }
}

// ---- W7-FP: the zero-or-subnormal test as an ordered float compare ----

/// The key classes of the W7-FP proof, with what each is: signed zeros, the smallest and
/// largest subnormals, the smallest normals, other normals (the no-`abs` mutation fails at
/// -4.0), infinities, quiet and signalling NaNs of both signs.
const ZERO_TEST_CLASSES: &[(u32, &str)] = &[
    (0x0000_0000, "+0"),
    (0x8000_0000, "-0"),
    (0x0000_0001, "+min subnormal"),
    (0x8000_0001, "-min subnormal"),
    (0x007F_FFFF, "+max subnormal"),
    (0x807F_FFFF, "-max subnormal"),
    (0x0080_0000, "+min normal"),
    (0x8080_0000, "-min normal"),
    (0x0080_0001, "+min normal + 1 ulp"),
    (0x3F80_0000, "+1.0"),
    (0xC000_0000, "-2.0"),
    (0xC080_0000, "-4.0"),
    (0x7F7F_FFFF, "+max normal"),
    (0x7F80_0000, "+inf"),
    (0xFF80_0000, "-inf"),
    (0x7FC0_0000, "+qNaN"),
    (0xFFC0_0001, "-qNaN"),
    (0x7F80_0001, "+sNaN"),
    (0x7F88_0000, "+sNaN 0x7f880000"),
    (0xFF80_0001, "-sNaN"),
];

/// The bit test's answer.
fn bit_zero_test(x: u32) -> bool {
    x & 0x7F80_0000 == 0
}

/// `|x| < 0x00800000` as an ordered compare, on a host that keeps subnormals or (`daz`) one
/// that flushes them to the zero of their sign wherever a float operation reads one (the
/// `FAbs` input, the `FAbs` result and the compare's input).
fn fp_zero_test_model(x: u32, daz: bool) -> bool {
    let flush = |f: f32| if daz && f.is_subnormal() { f32::from_bits(f.to_bits() & 0x8000_0000) } else { f };
    let magnitude = flush(flush(f32::from_bits(x)).abs());
    magnitude < f32::from_bits(0x0080_0000)
}

/// W7-FP: the ordered compare is the bit test on every key class and on every exponent with
/// both signs and edge and spread mantissas, with subnormals kept and flushed; each mutation the
/// proof refutes (`<=`, unordered, no `abs`) differs on its counterexample.
#[test]
fn fp_zero_test_is_the_bit_test_with_and_without_flushing() {
    let mut inputs: Vec<u32> = ZERO_TEST_CLASSES.iter().map(|&(x, _)| x).collect();
    for sign in [0, 0x8000_0000u32] {
        for exponent in 0..=0xFFu32 {
            for mantissa in [0, 1, 2, 0x3F_FFFF, 0x40_0000, 0x40_0001, 0x7F_FFFE, 0x7F_FFFF] {
                inputs.push(sign | exponent << 23 | mantissa);
            }
            for k in 0..32u32 {
                inputs.push(sign | exponent << 23 | (k.wrapping_mul(0x9E37_79B9) >> 9));
            }
        }
    }
    for &x in &inputs {
        for daz in [false, true] {
            assert_eq!(fp_zero_test_model(x, daz), bit_zero_test(x), "{x:#010x} daz {daz}");
        }
    }
    // (the first six classes are the zeros and subnormals)
    for (i, &(x, name)) in ZERO_TEST_CLASSES.iter().enumerate() {
        assert_eq!(bit_zero_test(x), i < 6, "{name}");
    }
    let min = f32::from_bits(0x0080_0000);
    let le = |x: u32| f32::from_bits(x).abs() <= min;
    let unordered_lt = |x: u32| !(f32::from_bits(x).abs() >= min);
    let no_abs = |x: u32| f32::from_bits(x) < min;
    assert_ne!(le(0x0080_0000), bit_zero_test(0x0080_0000), "<= at the smallest normal");
    assert_ne!(unordered_lt(0x7F88_0000), bit_zero_test(0x7F88_0000), "unordered at a NaN");
    assert_ne!(no_abs(0xC080_0000), bit_zero_test(0xC080_0000), "no abs at -4.0");
}

/// A compute program's lowering with nothing lowered yet, given to `f`.
fn with_cs_lower<R>(f: impl FnOnce(&mut Lower<'_>) -> R) -> R {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [1, 1, 1] }),
        code: S_ENDPGM.to_le_bytes().to_vec(),
        float_mode: None,
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native, p: &p, st: &st, io: &io, res: &res,
        inputs: vec![], outputs: vec![], prims: vec![], mesh_stride: 0,
    };
    let bad = Default::default();
    let mut lower = Lower::new(&parts, &bad, LowerMode::Normal);
    assert!(lower.inputs().is_ok());
    f(&mut lower)
}

/// What `make` gives of three float inputs that are no literals (thread ID reads, the CPU
/// evaluation given `inputs` for them), with `VICTORY_SHADER_FP_ZERO_TEST` `on` or off.
fn zero_test_lowered(on: bool, inputs: [u32; 3], make: impl FnOnce(&mut Lower<'_>, [super::V; 3]) -> super::V) -> u64 {
    let old = super::float_lean::TEST_FP_ZERO_TEST.replace(Some(on));
    let r = with_cs_lower(|l| {
        let c = l.cur;
        let xs = [0u32, 1, 2].map(|axis| {
            let axis = l.s.m.i32(axis);
            let word = l.s.op(c, "threadIdInGroup.i32", super::Attr::ReadNone, l.s.t.i32, 95, &[axis]);
            l.as_float(word)
        });
        let v = make(l, xs);
        super::super::bitcode::const_eval_tests::constant_bits_given(&l.s.m, v, &|name, axis| {
            assert_eq!(name, "dx.op.threadIdInGroup.i32");
            u64::from(inputs[axis as usize])
        })
    });
    super::float_lean::TEST_FP_ZERO_TEST.set(old);
    r
}

/// W7-FP: the emitted test, evaluated on the CPU (IEEE, subnormals kept), answers as the bit
/// test on every key class with the switch on and off; the legacy multiply, multiply-add and
/// flush built on it give the same bits (signed zeros, NaN payloads and the fused result
/// included) for every pair and triple of key classes.
#[test]
fn fp_zero_test_lowers_to_the_same_values() {
    for &(x, name) in ZERO_TEST_CLASSES {
        for on in [false, true] {
            let z = zero_test_lowered(on, [x, 0, 0], |l, [a, ..]| l.zero_or_subnormal(a));
            assert_eq!(z != 0, bit_zero_test(x), "{name} on {on}");
        }
        let flush = |on| zero_test_lowered(on, [x, 0, 0], |l, [a, ..]| l.ftz(a));
        assert_eq!(flush(true), flush(false), "ftz {name}");
    }
    let picks: Vec<u32> = ZERO_TEST_CLASSES.iter().map(|&(x, _)| x).step_by(2).chain([0x3FC0_0000]).collect();
    for &(a, _) in ZERO_TEST_CLASSES {
        for &b in &picks {
            let mul = |on| zero_test_lowered(on, [a, b, 0], |l, [x, y, _]| l.legacy_mul(x, y));
            assert_eq!(mul(true), mul(false), "legacy mul {a:#x} {b:#x}");
            for acc in [0x8000_0000u32, 0x0000_0001, 0xBF80_0000, 0x7FC0_0000] {
                let fmad = |on| zero_test_lowered(on, [a, b, acc], |l, [x, y, z]| l.legacy_fmad(x, y, z));
                assert_eq!(fmad(true), fmad(false), "legacy fmad {a:#x} {b:#x} {acc:#x}");
            }
        }
    }
}

/// W7-FP in a whole translation: `v_mad_legacy_f32` of root constants has its exponent masks
/// with the switch off and none with it on (float compares instead), and off gives the same
/// DXIL bytes before and after a translation with it on; unset is on (the default).
#[test]
fn fp_zero_test_replaces_the_exponent_masks_only_when_on() {
    let body = vop3_mod(0x140, 0, vgpr(1), vgpr(2), vgpr(3), 0, 0); // v_mad_legacy_f32 v0, v1, v2, v3
    let translate = |on: Option<bool>| {
        let old = super::float_lean::TEST_FP_ZERO_TEST.replace(on);
        let shader = lower_valu(&body).unwrap();
        super::float_lean::TEST_FP_ZERO_TEST.set(old);
        shader
    };
    let off = translate(Some(false));
    let (bits, floats) = off.module.zero_tests();
    assert!(bits > 0, "the masks are there with the switch off");
    assert_eq!(floats, 0);
    let on = translate(Some(true));
    let (bits_on, floats_on) = on.module.zero_tests();
    assert_eq!(bits_on, 0, "no mask with the switch on");
    assert!(floats_on > 0);
    assert_ne!(on.dxil, off.dxil);
    assert_eq!(translate(Some(false)).dxil, off.dxil, "off again: the same bytes");
    if std::env::var_os("VICTORY_SHADER_FP_ZERO_TEST").is_none() {
        assert_eq!(translate(None).dxil, on.dxil, "unset is on");
    }
}

/// `VICTORY_SHADER_FP_ZERO_TEST` is on unset, empty or `1`, and off for `0` or any other value.
#[test]
fn fp_zero_test_switch_is_on_unless_turned_off() {
    use super::float_lean::parse_fp_zero_test as parse;
    for on in [None, Some(""), Some("1"), Some(" 1 ")] {
        assert!(parse(on), "{on:?}");
    }
    for off in [Some("0"), Some("off"), Some("false"), Some("yes")] {
        assert!(!parse(off), "{off:?}");
    }
}

/// [`zero_test_lowered`] with `VICTORY_SHADER_LEGACY_MUL_OPT` `opt` too.
fn legacy_mul_lowered(fp: bool, opt: bool, inputs: [u32; 3], make: impl FnOnce(&mut Lower<'_>, [super::V; 3]) -> super::V) -> u64 {
    let old = super::float_lean::TEST_LEGACY_MUL_OPT.replace(Some(opt));
    let r = zero_test_lowered(fp, inputs, make);
    super::float_lean::TEST_LEGACY_MUL_OPT.set(old);
    r
}

/// `v_mul_legacy_f32` as RDNA2 gives it: +0 when a factor is zero or subnormal, whatever the
/// other is (an infinity or a NaN too); else the IEEE product (the host's NaN payload).
fn rdna_legacy_mul(a: u32, b: u32) -> u32 {
    if bit_zero_test(a) || bit_zero_test(b) { 0 } else { (f32::from_bits(a) * f32::from_bits(b)).to_bits() }
}

/// W11-10: the one-compare test (`fcmp olt FMin(|a|, |b|), 0x00800000`) on the CPU (IEEE
/// minNum, subnormals kept) answers as the two bit tests for every pair of key classes (±0,
/// ±min and max subnormal, ±min normal, ±1.0, ±inf, ±qNaN, ±sNaN among them), and the legacy
/// multiply and multiply-add built on it give the bits of the two-test form and of RDNA2, with
/// `VICTORY_SHADER_FP_ZERO_TEST` on and off.
#[test]
fn legacy_mul_opt_gives_the_same_bits_on_every_class_pair() {
    let classes: Vec<u32> = ZERO_TEST_CLASSES.iter().map(|&(x, _)| x).chain([0xBF80_0000, 0xFF7F_FFFF]).collect();
    for &a in &classes {
        for &b in &classes {
            let want = bit_zero_test(a) || bit_zero_test(b);
            for fp in [false, true] {
                let test = legacy_mul_lowered(fp, true, [a, b, 0], |l, [x, y, _]| l.either_zero_or_subnormal(x, y));
                assert_eq!(test != 0, want, "test {a:#010x} {b:#010x} fp {fp}");
                let mul = |opt| legacy_mul_lowered(fp, opt, [a, b, 0], |l, [x, y, _]| l.legacy_mul(x, y));
                let on = mul(true);
                assert_eq!(on, mul(false), "legacy mul {a:#010x} {b:#010x} fp {fp}");
                assert_eq!(on, u64::from(rdna_legacy_mul(a, b)), "RDNA2 {a:#010x} {b:#010x} fp {fp}");
            }
            for acc in [0x8000_0000u32, 0x0000_0001, 0xBF80_0000, 0x7FC0_0000] {
                let fmad = |opt| legacy_mul_lowered(true, opt, [a, b, acc], |l, [x, y, z]| l.legacy_fmad(x, y, z));
                assert_eq!(fmad(true), fmad(false), "legacy fmad {a:#010x} {b:#010x} {acc:#010x}");
            }
        }
    }
}

/// The one-compare test as a host may run it: FMin as IEEE minNum, on a host that keeps
/// subnormals or flushes them in FMin's compare (`daz`), in its result (`in_result`), or both,
/// and with FMin's choice between equal magnitudes either way (`ties_first`).
fn min_zero_test_model(a: u32, b: u32, daz: bool, in_result: bool, ties_first: bool) -> bool {
    let flush = |f: f32| if f.is_subnormal() { f32::from_bits(f.to_bits() & 0x8000_0000) } else { f };
    let (x, y) = (f32::from_bits(a).abs(), f32::from_bits(b).abs());
    let (fx, fy) = if daz { (flush(x), flush(y)) } else { (x, y) };
    let least = if fx.is_nan() {
        y
    } else if fy.is_nan() || fx < fy || (fx == fy && ties_first) {
        x
    } else {
        y
    };
    let least = if in_result { flush(least) } else { least };
    least < f32::from_bits(0x0080_0000)
}

/// W11-10: the one-compare test is the two bit tests for every pair of the key classes (with
/// -1.0 and the largest negative normal), plus 2^14 scrambled pairs (one word in four near
/// the zero exponent), on every host model of [`min_zero_test_model`]: about 135,000 model
/// calls, quick in a debug build. Each refuted mutation
/// differs on its counterexample: `<=` at the smallest normal, an unordered compare at two
/// NaNs, FMin that returns a NaN at (NaN, 0), FMax at (0, 1.0), no `abs` at (-4.0, 1.0); and the
/// integer form `umin(|a| bits, |b| bits) < 0x00800000` is exact too (but costs more integer
/// operations than the two compares it would replace).
#[test]
fn min_zero_test_is_the_two_bit_tests_on_every_host_model() {
    let inputs: Vec<u32> = ZERO_TEST_CLASSES.iter().map(|&(x, _)| x).chain([0xBF80_0000, 0xFF7F_FFFF]).collect();
    let int_form = |a: u32, b: u32| (a & 0x7FFF_FFFF).min(b & 0x7FFF_FFFF) < 0x0080_0000;
    let check = |a: u32, b: u32| {
        let want = bit_zero_test(a) || bit_zero_test(b);
        for model in 0..8u32 {
            let (daz, in_result, ties_first) = (model & 1 != 0, model & 2 != 0, model & 4 != 0);
            assert_eq!(min_zero_test_model(a, b, daz, in_result, ties_first), want, "{a:#010x} {b:#010x} model {model}");
        }
        assert_eq!(int_form(a, b), want, "umin {a:#010x} {b:#010x}");
    };
    for &a in &inputs {
        for &b in &inputs {
            check(a, b);
        }
    }
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    for _ in 0..1 << 14 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // (the high byte of each half picks a near-zero exponent one time in four)
        let word = |w: u32| if w >> 30 == 0 { w & 0x80FF_FFFF } else { w };
        check(word(state as u32), word((state >> 32) as u32));
    }
    let min = f32::from_bits(0x0080_0000);
    let mag = |x: u32| f32::from_bits(x).abs();
    let le = |a: u32, b: u32| mag(a).min(mag(b)) <= min;
    let unordered = |a: u32, b: u32| !(mag(a).min(mag(b)) >= min);
    let nan_min = |a: u32, b: u32| (if mag(a).is_nan() { mag(a) } else { mag(a).min(mag(b)) }) < min;
    let max = |a: u32, b: u32| mag(a).max(mag(b)) < min;
    let no_abs = |a: u32, b: u32| f32::from_bits(a).min(f32::from_bits(b)) < min;
    let want = |a: u32, b: u32| bit_zero_test(a) || bit_zero_test(b);
    assert_ne!(le(0x0080_0000, 0x3F80_0000), want(0x0080_0000, 0x3F80_0000), "<=");
    assert_ne!(unordered(0x7FC0_0000, 0x7F80_0001), want(0x7FC0_0000, 0x7F80_0001), "unordered");
    assert_ne!(nan_min(0x7FC0_0000, 0), want(0x7FC0_0000, 0), "NaN-propagating FMin");
    assert_ne!(max(0, 0x3F80_0000), want(0, 0x3F80_0000), "FMax");
    assert_ne!(no_abs(0xC080_0000, 0x3F80_0000), want(0xC080_0000, 0x3F80_0000), "no abs");
}

/// W11-10 in a whole translation: `v_mul_legacy_f32` and `v_mad_legacy_f32` of root
/// constants lose one compare and one `or` each with the switch on (one FMin of two FAbs
/// instead, no two-compare test left); off gives the same DXIL bytes before and after a
/// translation with it on, and unset is off. A literal factor keeps its own test, so a
/// multiply by 1.0 translates the same either way.
#[test]
fn legacy_mul_opt_takes_one_compare_only_when_on() {
    let translate = |body: &[u32], opt: Option<bool>| {
        let old = super::float_lean::TEST_LEGACY_MUL_OPT.replace(opt);
        let shader = lower_valu(body).unwrap();
        super::float_lean::TEST_LEGACY_MUL_OPT.set(old);
        shader
    };
    let mul = [0x0E00_0501u32]; // v_mul_legacy_f32 v0, v1, v2
    let mad = vop3_mod(0x140, 0, vgpr(1), vgpr(2), vgpr(3), 0, 0); // v_mad_legacy_f32 v0, v1, v2, v3
    for body in [&mul[..], &mad[..]] {
        let off = translate(body, Some(false));
        let [one_off, cmps_off, ors_off, fmins_off] = off.module.min_zero_test_census();
        assert_eq!(one_off, 0, "{body:x?}");
        assert!(cmps_off >= 2 && ors_off >= 1, "{body:x?}: the two tests and their or");
        let on = translate(body, Some(true));
        let [one_on, cmps_on, ors_on, fmins_on] = on.module.min_zero_test_census();
        assert_eq!(one_on, 1, "{body:x?}");
        assert_eq!(cmps_on, cmps_off - 1, "{body:x?}: one compare fewer");
        assert_eq!(ors_on, ors_off - 1, "{body:x?}: no or");
        assert_eq!(fmins_on, fmins_off + 1, "{body:x?}");
        let tests = |(bits, floats): (usize, usize)| bits + floats;
        let tests_off = tests(off.module.zero_tests());
        assert_eq!(tests(on.module.zero_tests()) + 2, tests_off, "{body:x?}: the two single-factor tests gone");
        assert_ne!(on.dxil, off.dxil);
        assert_eq!(translate(body, Some(false)).dxil, off.dxil, "off again: the same bytes");
        if std::env::var_os("VICTORY_SHADER_LEGACY_MUL_OPT").is_none() {
            assert_eq!(translate(body, None).dxil, off.dxil, "unset is off");
        }
    }
    let literal = [0x0E00_02F2u32]; // v_mul_legacy_f32 v0, 1.0, v1
    let on = translate(&literal, Some(true));
    assert_eq!(on.module.min_zero_test_census()[0], 0);
    assert_eq!(on.dxil, translate(&literal, Some(false)).dxil, "a literal factor keeps its test");
}

/// Astra review of 16f1491b (P2): `v_mad_legacy_f32(0, v2, v3)` with
/// `VICTORY_SHADER_LEGACY_MUL_OPT=1` keeps folding as with it off. [`Lower::legacy_fmad`] (the
/// `VICTORY_FLOAT_LEAN=0` path) flushes its factors, which wraps a literal in a select, so it
/// must decide the one-compare test on the factors before the flushes: a literal factor in
/// either place takes no FMin test, a multiply-add of two non-literals still does; and a whole
/// translation gives the same DXIL bytes on and off in every `VICTORY_FLOAT_LEAN` mode.
#[test]
fn legacy_mul_opt_keeps_literal_factors_of_legacy_fmad() {
    for literal in [0u32, 0x3F80_0000] {
        for literal_first in [true, false] {
            let old = super::float_lean::TEST_LEGACY_MUL_OPT.replace(Some(true));
            let one = with_cs_lower(|l| {
                let c = l.cur;
                let xs = [0u32, 1].map(|axis| {
                    let axis = l.s.m.i32(axis);
                    let word = l.s.op(c, "threadIdInGroup.i32", super::Attr::ReadNone, l.s.t.i32, 95, &[axis]);
                    l.as_float(word)
                });
                let k = l.s.m.i32(literal);
                let k = l.as_float(k);
                let (a, b) = if literal_first { (k, xs[0]) } else { (xs[0], k) };
                l.legacy_fmad(a, b, xs[1]);
                l.s.m.min_zero_test_census()[0]
            });
            super::float_lean::TEST_LEGACY_MUL_OPT.set(old);
            assert_eq!(one, 0, "literal {literal:#010x} first {literal_first}: no one-compare test");
        }
    }
    let old = super::float_lean::TEST_LEGACY_MUL_OPT.replace(Some(true));
    let one = with_cs_lower(|l| {
        let c = l.cur;
        let xs = [0u32, 1, 2].map(|axis| {
            let axis = l.s.m.i32(axis);
            let word = l.s.op(c, "threadIdInGroup.i32", super::Attr::ReadNone, l.s.t.i32, 95, &[axis]);
            l.as_float(word)
        });
        l.legacy_fmad(xs[0], xs[1], xs[2]);
        l.s.m.min_zero_test_census()[0]
    });
    super::float_lean::TEST_LEGACY_MUL_OPT.set(old);
    assert_eq!(one, 1, "two non-literal factors take the one-compare test");
    let body = vop3_mod(0x140, 0, 128, vgpr(2), vgpr(3), 0, 0); // v_mad_legacy_f32 v0, 0, v2, v3
    let translate = |opt: bool| {
        let old = super::float_lean::TEST_LEGACY_MUL_OPT.replace(Some(opt));
        let shader = lower_valu(&body).unwrap();
        super::float_lean::TEST_LEGACY_MUL_OPT.set(old);
        shader
    };
    let on = translate(true);
    assert_eq!(on.module.min_zero_test_census()[0], 0);
    assert_eq!(on.dxil, translate(false).dxil, "a literal 0 factor folds as with the switch off");
}

/// `VICTORY_SHADER_LEGACY_MUL_OPT` is on for `1` only.
#[test]
fn legacy_mul_opt_switch_is_off_unless_1() {
    use super::super::legacy_mul_opt_for as parse;
    for on in [Some("1"), Some(" 1 ")] {
        assert!(parse(on), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2")] {
        assert!(!parse(off), "{off:?}");
    }
}

/// Astra review of 1ab1a7c7 (P2): `fsrc` wraps guest literals in `bitcast i32 -> f32`, so
/// `v_mul_legacy_f32 v0, 0, v1` must still fold to zero under `VICTORY_SHADER_FP_ZERO_TEST=1`
/// with zero `FAbs`/zero-test instructions left behind (both for immediate guest literals and
/// for operands that fold to a constant during `opt.rs` cleanup).
#[test]
fn fp_zero_test_folds_guest_literals_and_post_cleanup_constants() {
    // v_mul_legacy_f32 v0, 0 (inline const 128), v1
    let body = [0x0E00_0280u32]; // VOP2 op=0x07 (v_mul_legacy_f32), vdst=0, vsrc1=1, src0=128 (0)
    let translate = |on: bool| {
        let old = super::float_lean::TEST_FP_ZERO_TEST.replace(Some(on));
        let shader = lower_valu(&body).unwrap();
        super::float_lean::TEST_FP_ZERO_TEST.set(old);
        shader
    };
    let off = translate(false);
    let on = translate(true);
    assert_eq!(on.module.zero_tests(), (0, 0), "0 * v1 must fold away with zero tests");
    assert_eq!(
        on.module.census().counts,
        off.module.census().counts,
        "v_mul_legacy_f32(0, v1) must fold to identical instructions with FP zero test on",
    );

    // Post-cleanup constant: `FAbs` of an operand that becomes constant during `FOLD` still folds
    // `fcmp olt FAbs(const), 0x00800000` (including finite, subnormal, +inf, and NaN under EXEC_SSA)
    // ONLY when `VICTORY_SHADER_FP_ZERO_TEST=1`; when off, ordinary `fcmp olt FAbs(1.0), 2.0` is
    // left untouched so off-mode DXIL stays byte-for-byte identical to base.
    use super::super::bitcode::{Attr, Module, Term, opt};
    let build_abs_cmp = |bits: u32, rhs_bits: u32, expect_true: bool| {
        let mut m = Module::default();
        let entry = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(unary_ty);
        let unary = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let op6 = m.i32(6);
        let x = m.f32(bits);
        let abs = m.call(entry, unary, vec![op6, x]);
        let rhs = m.f32(rhs_bits);
        let cmp = m.cmp(entry, super::pred::OLT, abs, rhs);
        let one = m.i32(1);
        let zero = m.i32(0);
        let sel = m.select(entry, cmp, one, zero);
        let expected = m.i32(u32::from(expect_true));
        let mismatch = m.cmp(entry, super::pred::NE, sel, expected);
        let bad = m.new_block();
        let end = m.new_block();
        let out = m.global("out", i32t, 3);
        m.terminate(entry, Term::CondBr(mismatch, bad, end));
        m.store(bad, out, sel);
        m.terminate(bad, Term::Br(end));
        m.terminate(end, Term::Ret);
        m
    };
    let lds_store = super::super::bitcode::census::KINDS.iter().position(|k| *k == "lds_store").unwrap();
    let old = super::float_lean::TEST_FP_ZERO_TEST.replace(Some(true));
    for (bits, expect_zero_or_subnormal) in [
        (0x0000_0000u32, true),
        (0x8000_0000u32, true),
        (0x0000_0001u32, true),
        (0x0080_0000u32, false),
        (0x3F80_0000u32, false),
        (0x7F80_0000u32, false),
        (0x7FC0_0000u32, false),
    ] {
        let mut m = build_abs_cmp(bits, 0x0080_0000, expect_zero_or_subnormal);
        m.optimise(opt::FOLD | opt::DEAD | opt::EXEC_SSA);
        assert_eq!(m.zero_tests(), (0, 0), "bits={bits:#010x} must fold cmp+FAbs away");
        assert_eq!(m.census().counts[lds_store], 0, "bits={bits:#010x} folded to wrong bool");
    }
    // Off mode: ordinary `|1.0| < 2.0` must NOT be folded by the W7-FP rule.
    super::float_lean::TEST_FP_ZERO_TEST.set(Some(false));
    let mut off_cmp = build_abs_cmp(0x3F80_0000, 0x4000_0000, true);
    off_cmp.optimise(opt::FOLD | opt::DEAD | opt::EXEC_SSA);
    super::float_lean::TEST_FP_ZERO_TEST.set(old);
    assert_eq!(off_cmp.census().counts[lds_store], 1, "off mode must not fold FAbs inside fcmp");
}

/// A compute program that reads dword 0x10 of the constant buffer whose
/// descriptor is at byte 0x20 of the table in s0 and stores it to LDS;
/// `extra` goes before the end.
fn constant_buffer_program(extra: &[u32]) -> Vec<u32> {
    let mut words = vec![
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200, 0xFA00_0020, // s_load_dwordx4 s[8:11], s[0:1], 0x20
        0xF420_0304, 0xFA00_0010, // s_buffer_load_dword s12, s[8:11], 0x10
        0x7E02_020C, // v_mov_b32 v1, s12
        0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
    ];
    words.extend(extra);
    words.push(S_ENDPGM);
    words
}

/// [`constant_buffer_program`] lowered with `VICTORY_SHADER_CONST_WINDOW` at
/// `mode` and the host binding windows or not.
fn lower_windowed(extra: &[u32], mode: super::super::const_window::Mode, host: bool) -> Lowered {
    lower_windowed_as(extra, mode, host, None, ResourceType::Cbv)
}

/// [`lower_windowed`] with `VICTORY_SHADER_CONST_WINDOW_BOUNDED` at `bounded`
/// (`None`: the variable's own value) and the table entry of kind `kind`.
fn lower_windowed_as(
    extra: &[u32],
    mode: super::super::const_window::Mode,
    host: bool,
    bounded: Option<bool>,
    kind: ResourceType,
) -> Lowered {
    use super::super::const_window::{TEST_BOUNDED, TEST_HOST, TEST_MODE};
    let old_bounded = TEST_BOUNDED.replace(bounded);
    let used = vec![UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 8,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    let (m, h) = (TEST_MODE.replace(Some(mode)), TEST_HOST.replace(Some(host)));
    let lowered = lower_with(&constant_buffer_program(extra), vec![root(RootType::Table, 0, 0)], used);
    TEST_MODE.set(m);
    TEST_HOST.set(h);
    TEST_BOUNDED.set(old_bounded);
    lowered.unwrap()
}

#[test]
fn a_bounded_window_reads_constant_memory_alone() {
    use super::super::const_window::{ConstantWindow, Mode, WindowTerm};
    use super::super::shader::{SLOT_CONST_WINDOWS, USER_CONST_WINDOW_HEAP, USER_CONST_WINDOW_ROWS};
    let word = |code: u32| move |u: &super::super::UserData| u.root == RootType::Other(code) && u.slot == 0 && u.dword == 0;
    let on = lower_windowed_as(&[], Mode::On, true, Some(true), ResourceType::Cbv);
    assert_eq!(on.constant_windows, [ConstantWindow {
        slot: SLOT_CONST_WINDOWS,
        terms: vec![WindowTerm { user: 0, shl: 0 }],
        add: 0x20,
        shift: 5,
        bytes: 32,
    }]);
    assert_eq!(on.root_cbvs, [SLOT_CONST_WINDOWS]);
    assert!(on.root_uavs.is_empty());
    // No heap path: no heap handle, no heap word; the window's rows word instead.
    assert!(on.module.calls("dx.op.createHandleFromHeap").is_empty());
    assert!(!on.user_data.iter().any(word(USER_CONST_WINDOW_HEAP)));
    assert_eq!(on.user_data.iter().filter(|u| word(USER_CONST_WINDOW_ROWS)(*u)).count(), 1);
    // The title's row 1 is read once, through the window's root CBV, at a row
    // the rows word bounds (`1 & sext(1 < rows)`, not the constant 1: the
    // module passes keep the bound); the other constant
    // buffer loads are the user data's own, at constant rows.
    let row = |m: &Lowered, at: Option<i64>| {
        m.module.calls("dx.op.cbufferLoadLegacy.i32").iter().filter(|(_, args)| m.module.int_value(args[2]) == at).count()
    };
    assert_eq!(row(&on, None), 1);
    assert_eq!(row(&on, Some(1)), 0);
    // The bound is an integer compare: with the float `ult` predicate the
    // `icmp` is invalid IR, and Metal Shader Converter crashed (SIGSEGV or
    // SIGABRT) on 8 of 12 graphics programs with the bounded windows on.
    assert!(on.module.int_compares_with_float_predicates().is_empty());
    // The fallback window of the same program, as before: row 1 through the
    // window and through the heap branch, and the heap word.
    let fallback = lower_windowed_as(&[], Mode::On, true, Some(false), ResourceType::Cbv);
    assert!(!fallback.module.calls("dx.op.createHandleFromHeap").is_empty());
    assert!(fallback.user_data.iter().any(word(USER_CONST_WINDOW_HEAP)));
    assert!(!fallback.user_data.iter().any(word(USER_CONST_WINDOW_ROWS)));
    assert_eq!(row(&fallback, Some(1)), 2);
    assert_eq!(row(&fallback, None), 0);
    assert!(fallback.module.int_compares_with_float_predicates().is_empty());
}

#[test]
fn bounded_windows_off_leave_every_translation_as_it_was() {
    use super::super::const_window::Mode;
    // Unset and `0` give the translation of the windows without the variable,
    // in every mode, with or without the host.
    for mode in [Mode::Off, Mode::Shadow, Mode::On] {
        for host in [false, true] {
            let before = lower_windowed_as(&[], mode, host, Some(false), ResourceType::Cbv).dxil;
            assert_eq!(lower_windowed_as(&[], mode, host, None, ResourceType::Cbv).dxil, before, "{mode:?} {host}");
            if mode != Mode::On || !host {
                // Shadow keeps the heap read; off or no host has no windows.
                assert_eq!(
                    lower_windowed_as(&[], mode, host, Some(true), ResourceType::Cbv).dxil, before, "{mode:?} {host}"
                );
            }
        }
    }
    // A table SRV keeps its fallback window: the bounded rule is a CBV's.
    let srv = |bounded| lower_windowed_as(&[], Mode::On, true, Some(bounded), ResourceType::Srv);
    let (with, without) = (srv(true), srv(false));
    assert_eq!(with.constant_windows, without.constant_windows);
    assert_eq!(with.dxil, without.dxil);
    assert!(!with.module.calls("dx.op.createHandleFromHeap").is_empty());
    // A scalar cache invalidation still refuses every window.
    let extra = [0xF480_0000u32, 0xFA00_0000];
    let refused = lower_windowed_as(&extra, Mode::On, true, Some(true), ResourceType::Cbv);
    assert!(refused.constant_windows.is_empty());
    assert_eq!(refused.dxil, lower_windowed(&extra, Mode::Off, true).dxil);
}

#[test]
fn a_constant_buffer_load_reads_a_root_window_when_on() {
    use super::super::const_window::{ConstantWindow, Mode, WindowTerm};
    use super::super::shader::{SLOT_CONST_WINDOWS, SLOT_CONST_WINDOW_FAULTS, USER_CONST_WINDOW_HEAP};
    let heap_word = |u: &super::super::UserData| u.root == RootType::Other(USER_CONST_WINDOW_HEAP) && u.slot == 0 && u.dword == 0;
    let off = lower_windowed(&[], Mode::Off, true);
    assert!(off.constant_windows.is_empty());
    assert!(!off.module.calls("dx.op.createHandleFromHeap").is_empty());
    assert!(!off.root_cbvs.contains(&SLOT_CONST_WINDOWS));
    assert!(!off.user_data.iter().any(heap_word));
    // Slot (s0 + 0x20) >> 5 of the heap, read below row 1's end.
    let window = ConstantWindow {
        slot: SLOT_CONST_WINDOWS,
        terms: vec![WindowTerm { user: 0, shl: 0 }],
        add: 0x20,
        shift: 5,
        bytes: 32,
    };
    let on = lower_windowed(&[], Mode::On, true);
    assert_eq!(on.constant_windows, [window.clone()]);
    assert_eq!(on.root_cbvs, [SLOT_CONST_WINDOWS]);
    assert!(on.root_uavs.is_empty());
    // Row 1 through the window, unconditionally, and through the heap as
    // with the windows off, in the branch the host's bit takes (a view
    // shorter than the window, or typed): that word is in the user data.
    assert_eq!(on.module.calls("dx.op.cbufferLoadLegacy.i32").iter()
        .filter(|(_, args)| on.module.int_value(args[2]) == Some(1)).count(), 2);
    assert!(!on.module.calls("dx.op.createHandleFromHeap").is_empty());
    assert_eq!(on.user_data.iter().filter(|u| heap_word(*u)).count(), 1);
    assert!(on.user_data.iter().any(|u| u.index == 0 && u.root == RootType::Table));
    assert_eq!(window.heap_index(|_| 0x4000), (0x4000 + 0x20) >> 5);
    // Shadow: both reads, the heap one kept, mismatches counted.
    let shadow = lower_windowed(&[], Mode::Shadow, true);
    assert_eq!(shadow.constant_windows, [window]);
    assert!(!shadow.module.calls("dx.op.createHandleFromHeap").is_empty());
    assert!(shadow.root_cbvs.contains(&SLOT_CONST_WINDOWS));
    assert_eq!(shadow.root_uavs, [SLOT_CONST_WINDOW_FAULTS]);
    assert_eq!(shadow.module.calls("dx.op.atomicBinOp.i32").len(), 2);
    // Mismatches count only where the host read the window (bit clear).
    assert_eq!(shadow.user_data.iter().filter(|u| heap_word(*u)).count(), 1);
}

#[test]
fn constant_windows_off_or_refused_leave_the_translation_as_it_was() {
    use super::super::const_window::Mode;
    let off = lower_windowed(&[], Mode::Off, true);
    // The host does not bind windows: no change.
    let no_host = lower_windowed(&[], Mode::On, false);
    assert!(no_host.constant_windows.is_empty());
    assert_eq!(no_host.dxil, off.dxil);
    assert_eq!(lower_windowed(&[], Mode::Off, false).dxil, off.dxil);
    // A scalar cache invalidation or write-back anywhere in the program: no window,
    // and the same translation as with windows off.
    for (name, word) in [("s_dcache_inv", 0xF480_0000u32), ("s_dcache_wb", 0xF484_0000)] {
        let extra = [word, 0xFA00_0000];
        let refused = lower_windowed(&extra, Mode::On, true);
        assert!(refused.constant_windows.is_empty(), "{name}");
        assert_eq!(refused.dxil, lower_windowed(&extra, Mode::Off, true).dxil, "{name}");
        assert_eq!(lower_windowed(&extra, Mode::Shadow, true).dxil, refused.dxil, "{name}");
    }
}

/// Wave 9-6 (`VICTORY_SHADER_INT_OPT=1` with `VICTORY_FLOAT_LEAN=3`): a float compare or median
/// source proven never NaN (a converted byte) loses its bit test for NaN, a root constant keeps
/// its own; off, the lowering is the one before, byte for byte.
#[test]
fn int_opt_drops_the_nan_tests_of_sources_proven_never_nan() {
    if super::float_lean::mode() != super::float_lean::Mode::Exact3 {
        return;
    }
    let cvt = 0x7E02_2301; // v_cvt_f32_ubyte0 v1, v1: finite, in [0, 255]
    let compare = [
        cvt,
        0x7C08_0501, // v_cmp_gt_f32 vcc, v1, v2
        vop2(0x01, 0, 128, 3), // v_cndmask_b32 v0, 0, v3, vcc
    ];
    let both_proven = [cvt, 0x7C08_02F2, vop2(0x01, 0, 128, 3)]; // v_cmp_gt_f32 vcc, 1.0, v1
    let [m0, m1] = vop3_mod(0x157, 0, vgpr(1), vgpr(2), 242, 0, 0); // v_med3_f32 v0, v1, v2, 1.0
    let median = [cvt, m0, m1];
    // (the integer NaN tests counted here, whatever VICTORY_SHADER_NATIVE_FCMP says)
    let fcmp = NativeFcmp::set(Some(false));
    let lowered = |body: &[u32], on: bool| {
        let old = crate::emit::TEST_INT_OPT.replace(Some(on));
        let shader = lower_valu(body).unwrap();
        crate::emit::TEST_INT_OPT.set(old);
        shader
    };
    for (body, off, on) in [(&compare[..], 2, 1), (&both_proven[..], 1, 0), (&median[..], 2, 1)] {
        let (before, after) = (lowered(body, false), lowered(body, true));
        assert_eq!(before.module.nan_tests(), off, "{body:x?} off");
        assert_eq!(after.module.nan_tests(), on, "{body:x?} on");
        assert_ne!(after.dxil, before.dxil, "{body:x?}");
        assert_eq!(lowered(body, false).dxil, before.dxil, "{body:x?} off again: the same bytes");
        if std::env::var_os("VICTORY_SHADER_INT_OPT").is_none() {
            let old = crate::emit::TEST_INT_OPT.replace(None);
            assert_eq!(lower_valu(body).unwrap().dxil, before.dxil, "{body:x?} unset is off");
            crate::emit::TEST_INT_OPT.set(old);
        }
        // A translation made again past the host's budget does none of this optional work.
        let degraded = |on: bool| crate::budget::with_test_degraded(|| lowered(body, on));
        let (degraded_off, degraded_on) = (degraded(false), degraded(true));
        assert_eq!(degraded_on.module.nan_tests(), degraded_off.module.nan_tests(), "{body:x?} degraded");
        assert_eq!(degraded_on.dxil, degraded_off.dxil, "{body:x?} degraded: the same bytes");
    }
    drop(fcmp);
}

/// GFX10 VOPC opcodes of the float compares, `f32` (`+ 0xC8` for the `f16` ones up to `o`,
/// `+ 0xE0` from `u`), with the sense of `x <op> y` in IEEE 754 (NaNs unordered).
const SAME_VALUE_COMPARES: [(u8, &str, fn(f32, f32) -> bool); 16] = [
    (0x00, "f", |_, _| false),
    (0x01, "lt", |x, y| x < y),
    (0x02, "eq", |x, y| x == y),
    (0x03, "le", |x, y| x <= y),
    (0x04, "gt", |x, y| x > y),
    (0x05, "lg", |x, y| x < y || x > y),
    (0x06, "ge", |x, y| x >= y),
    (0x07, "o", |x, y| !x.is_nan() && !y.is_nan()),
    (0x08, "u", |x, y| x.is_nan() || y.is_nan()),
    (0x09, "nge", |x, y| x < y || x.is_nan() || y.is_nan()),
    (0x0A, "nlg", |x, y| x == y || x.is_nan() || y.is_nan()),
    (0x0B, "ngt", |x, y| x <= y || x.is_nan() || y.is_nan()),
    (0x0C, "nle", |x, y| x > y || x.is_nan() || y.is_nan()),
    (0x0D, "neq", |x, y| x != y),
    (0x0E, "nlt", |x, y| x >= y || x.is_nan() || y.is_nan()),
    (0x0F, "tru", |_, _| true),
];

/// The f16 VOPC opcode of the f32 one `op`.
const fn f16_compare(op: u8) -> u8 {
    if op < 0x08 { op + 0xC8 } else { op + 0xE0 }
}

/// `v_cmp_<op> vcc, v1, v1; v_cndmask_b32_e64 v0, 0, 1.0, vcc`.
fn same_value_compare_body(op: u8) -> Vec<u32> {
    let mut body = vec![0x7C00_0000 | u32::from(op) << 17 | 1 << 9 | u32::from(vgpr(1))];
    body.extend_from_slice(&vop3_mod(0x101, 0, 128, 242, 106, 0, 0));
    body
}

/// W12-18: with `VICTORY_SHADER_NAN_LATTICE=1` a float compare of a value with itself
/// (`v_cmp_<op>_f32 v1, v1`, and `_f16`) gives what IEEE 754 does for every op on ±0, ±1.0,
/// ±inf, ±qNaN and ±sNaN, as with the switch off; and the outcome table agrees.
#[test]
fn nan_lattice_same_value_compares_match_ieee() {
    let f32_classes = [
        0u32, 0x8000_0000, 0x3F80_0000, 0xBF80_0000, 0x7F80_0000, 0xFF80_0000,
        0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001, 0xFF80_0001,
    ];
    let f16_classes = [0u32, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0xFC01];
    let bits = |body: &[u32], x: u32, lattice: bool| {
        let old = super::float_lean::TEST_NAN_LATTICE.replace(Some(lattice));
        let r = valu_bits(body, 0, [x, 0, 0]);
        super::float_lean::TEST_NAN_LATTICE.set(old);
        r
    };
    for (op, name, sense) in SAME_VALUE_COMPARES {
        let outcome = super::compare::same_value_outcome(name).expect(name);
        for (half, classes) in [(false, &f32_classes), (true, &f16_classes)] {
            let body = same_value_compare_body(if half { f16_compare(op) } else { op });
            for &x in classes {
                let nan = if half { x & 0x7FFF > 0x7C00 } else { x & 0x7FFF_FFFF > 0x7F80_0000 };
                // (x <op> x depends on whether x is a NaN only)
                let value = if half { if nan { f32::NAN } else { 1.0 } } else { f32::from_bits(x) };
                let want = if sense(value, value) { 0x3F80_0000 } else { 0 };
                let what = format!("v_cmp_{name}_{} {x:#x}", if half { "f16" } else { "f32" });
                assert_eq!(bits(&body, x, true), want, "{what}: lattice on");
                assert_eq!(bits(&body, x, false), want, "{what}: lattice off");
                let table = match outcome {
                    super::compare::SameValue::Never => false,
                    super::compare::SameValue::Always => true,
                    super::compare::SameValue::Nan => nan,
                    super::compare::SameValue::NotNan => !nan,
                };
                assert_eq!(table, sense(value, value), "{what}: outcome table");
            }
        }
    }
}

/// W12-18: a compare of a value (a root constant, never proven) with itself takes one NaN test
/// and no fcmp with the lattice on (none for `lt`, `gt`, `lg`, `nlt`, `ngt`, `nlg`) instead of
/// two tests and an fcmp; a compare of two values, or of one value under different modifiers,
/// is the same bytes on and off; off is the same bytes as unset. The ops are counted, and on and
/// off told apart, in the raw lowering (no clean-up passes: `TEST_SHADER_OPT` 0), where the two
/// tests of one register are not merged yet; the other bytes are those of the translation.
#[test]
fn nan_lattice_same_value_compares_take_fewer_ops() {
    let translate = |body: &[u32], lattice: Option<bool>| {
        let old = super::float_lean::TEST_NAN_LATTICE.replace(lattice);
        let shader = lower_valu(body).unwrap();
        super::float_lean::TEST_NAN_LATTICE.set(old);
        shader
    };
    let raw = |body: &[u32], lattice: bool| {
        let old = crate::emit::TEST_SHADER_OPT.replace(Some(0));
        let shader = translate(body, Some(lattice));
        crate::emit::TEST_SHADER_OPT.set(old);
        shader
    };
    for (op, name, _) in SAME_VALUE_COMPARES {
        for half in [false, true] {
            let body = same_value_compare_body(if half { f16_compare(op) } else { op });
            let what = format!("v_cmp_{name} f16 {half}");
            let (off, on) = (translate(&body, Some(false)), translate(&body, Some(true)));
            let (raw_off, raw_on) = (raw(&body, false), raw(&body, true));
            assert_eq!(raw_on.module.float_compares(), 0, "{what}: no fcmp");
            let tests = match super::compare::same_value_outcome(name).expect(name) {
                super::compare::SameValue::Nan | super::compare::SameValue::NotNan => 1,
                _ => 0,
            };
            assert_eq!(raw_on.module.nan_tests(), tests, "{what}");
            assert!(on.module.nan_tests() <= tests && on.module.float_compares() == 0, "{what}: translated");
            if !matches!(name, "f" | "tru") {
                assert_eq!(raw_off.module.nan_tests(), 2, "{what}: off, a test per source");
                if !matches!(name, "o" | "u") {
                    assert!(raw_off.module.float_compares() >= 1, "{what}: off, the fcmp");
                }
                // (clean-up may merge the two tests of one register: the lowering differs)
                assert_ne!(raw_on.dxil, raw_off.dxil, "{what}");
            }
            assert_eq!(translate(&body, Some(false)).dxil, off.dxil, "{what}: off again");
            if std::env::var_os("VICTORY_SHADER_NAN_LATTICE").is_none() {
                assert_eq!(translate(&body, None).dxil, off.dxil, "{what}: unset is off");
            }
        }
    }
    let two_values = [
        0x7C08_0501u32, // v_cmp_gt_f32 vcc, v1, v2
        vop3_mod(0x101, 0, 128, 242, 106, 0, 0)[0],
        vop3_mod(0x101, 0, 128, 242, 106, 0, 0)[1],
    ];
    let mut abs_one = vop3_mod(0x002, 106, vgpr(1), vgpr(1), 0, 1, 0).to_vec(); // v_cmp_eq_f32 vcc, |v1|, v1
    abs_one.extend_from_slice(&vop3_mod(0x101, 0, 128, 242, 106, 0, 0));
    for body in [&two_values[..], &abs_one[..]] {
        assert_eq!(translate(body, Some(true)).dxil, translate(body, Some(false)).dxil, "{body:x?}");
    }
}

/// `VICTORY_SHADER_NAN_LATTICE` is on for `1` only.
#[test]
fn nan_lattice_switch_is_off_unless_1() {
    use super::super::nan_lattice_for as parse;
    for on in [Some("1"), Some(" 1 ")] {
        assert!(parse(on), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2")] {
        assert!(!parse(off), "{off:?}");
    }
}

/// Wave 9-6: `VICTORY_SHADER_INT_OPT=1`'s pass bit reaches the clean-up of a whole translation
/// (`Shader::finish_with_module` keeps it of `shader_opt()`): the five-bit mask `v_lshlrev_b32`
/// puts on its shift amount goes where the amount is `x >> 28` (known below 16), and stays
/// without the bit. A degraded translation runs no clean-up either way.
#[test]
fn int_opt_runs_in_the_finished_shader_clean_up() {
    use crate::emit::bitcode::opt::{DEFAULT, INT_OPT};
    use crate::emit::bitcode::Bin;
    assert_eq!(super::super::shader::FINISH_PASSES & INT_OPT, INT_OPT, "in the clean-up's passes");
    // (the default passes, whatever this process's switches say: no EXT_FOLD)
    let base = DEFAULT;
    let body = [
        vop2(0x16, 1, 128 + 28, 1), // v_lshrrev_b32 v1, 28, v1
        vop2(0x1A, 0, 256 + 1, 2),  // v_lshlrev_b32 v0, v1, v2
    ];
    let finished = |passes: u32| {
        let old = crate::emit::TEST_SHADER_OPT.replace(Some(passes));
        let shader = lower_valu(&body).unwrap();
        crate::emit::TEST_SHADER_OPT.set(old);
        shader
    };
    let (off, on) = (finished(base), finished(base | INT_OPT));
    assert!(off.module.has_bin_with_constant(Bin::And, 31), "off: the shift amount's mask stays");
    assert!(!on.module.has_bin_with_constant(Bin::And, 31), "on: the shift amount's mask goes");
    assert_ne!(on.dxil, off.dxil);
    let degraded = |passes: u32| crate::budget::with_test_degraded(|| finished(passes)).dxil;
    assert_eq!(degraded(base | INT_OPT), degraded(base), "degraded: no clean-up");
}

// ---- VICTORY_SHADER_F16_PACKED: the console's f16 arithmetic on DXIL `half` ----

/// VOP3P `op vdst, src0, src1, src2`: `opsel`/`opsel_hi` bit k picks the half source k
/// gives the low/high result, `neg`/`neg_hi` bit k negates it there.
#[allow(clippy::too_many_arguments)]
const fn vop3p(op: u8, vdst: u8, srcs: [u16; 3], opsel: u8, opsel_hi: u8, neg: u8, neg_hi: u8, clamp: bool) -> [u32; 2] {
    [
        0xCC00_0000
            | (op as u32) << 16
            | (clamp as u32) << 15
            | (opsel_hi as u32 >> 2 & 1) << 14
            | (opsel as u32 & 7) << 11
            | (neg_hi as u32 & 7) << 8
            | vdst as u32,
        (neg as u32 & 7) << 29
            | (opsel_hi as u32 & 3) << 27
            | (srcs[2] as u32 & 0x1FF) << 18
            | (srcs[1] as u32 & 0x1FF) << 9
            | (srcs[0] as u32 & 0x1FF),
    ]
}

const PK_SRCS: [u16; 3] = [vgpr(1), vgpr(2), vgpr(3)];

/// The RDNA entry FLOAT_MODE of a program that rounds to nearest even and keeps f16/f64
/// denormals (flushing f32 ones): what the half form needs of a program with no MODE write.
const NEAREST_ENTRY: u8 = 0xC0;

/// `body`'s v0 (from v1..v3 = `inputs`) with native 16-bit operations `native` and the
/// switch `packed`, from [`NEAREST_ENTRY`], and whether the module widens halves to f32
/// (`legacyF16ToF32`).
fn f16_packed_run(body: &[u32], inputs: [u32; 3], native: bool, packed: bool) -> (u32, bool) {
    f16_packed_run_from(body, inputs, native, packed, Some(NEAREST_ENTRY))
}

/// [`f16_packed_run`] from the entry FLOAT_MODE `entry` (`None`: unknown).
fn f16_packed_run_from(
    body: &[u32],
    inputs: [u32; 3],
    native: bool,
    packed: bool,
    entry: Option<u8>,
) -> (u32, bool) {
    let old_native = TEST_NATIVE_F16.replace(Some(native));
    let old_packed = super::f16_packed::TEST_F16_PACKED.replace(Some(packed));
    let (bits, widens) = crate::emit::with_entry_float_mode(entry, || {
        let bits = valu_bits(body, 0, inputs);
        let widens = valu_lowered(body, 0, inputs, |m, _| !m.calls("dx.op.legacyF16ToF32").is_empty());
        (bits, widens)
    });
    super::f16_packed::TEST_F16_PACKED.set(old_packed);
    TEST_NATIVE_F16.set(old_native);
    (bits, widens)
}

#[test]
fn f16_packed_ops_compute_on_native_half_without_widening() {
    // (op, inputs, expected): low half first, both halves of each register.
    let cases: &[(u8, [u32; 3], u32)] = &[
        // v_pk_add_f16: 2 + -1, 1 + 0.5
        (0x0f, [0x3C00_4000, 0x3800_BC00, 0], 0x3E00_3C00),
        // ties to even: 1 + 2^-11 stays 1; (1 + 2^-10) + 2^-11 rounds up to 1 + 2^-9
        (0x0f, [0x3C01_3C00, 0x1000_1000, 0], 0x3C02_3C00),
        // denormals kept; overflow to infinity
        (0x0f, [0x7BFF_0001, 0x7BFF_0001, 0], 0x7C00_0002),
        // -0 + -0 is -0; +0 + -0 is +0
        (0x0f, [0x0000_8000, 0x8000_8000, 0], 0x0000_8000),
        // v_pk_mul_f16: 1.5 * 1.5; half the smallest denormal ties to +0
        (0x10, [0x3E00_0001, 0x3E00_3800, 0], 0x4080_0000),
        // v_pk_min_f16 / v_pk_max_f16: -0 below +0
        (0x11, [0x3C00_8000, 0xBC00_0000, 0], 0xBC00_8000),
        (0x12, [0x3C00_8000, 0xBC00_0000, 0], 0x3C00_0000),
    ];
    for &(op, inputs, expected) in cases {
        let body = vop3p(op, 0, PK_SRCS, 0, 7, 0, 0, false);
        let (bits, widens) = f16_packed_run(&body, inputs, true, true);
        assert_eq!(bits, expected, "op {op:#x} {inputs:08x?}");
        assert!(!widens, "op {op:#x} widened a half to f32");
    }
}

#[test]
fn f16_packed_fma_keeps_the_f32_form_unless_float_lean_is_all() {
    // FMad.f16 may compute the product and the sum apart, each rounded to half:
    // 0x3C01 * 0x3BFE + 0xBC00 is 0x8010 fused (the console) and 0x0000 apart. The f32 form
    // forms the product exactly, so it is the console's whether the host fuses or not.
    let fma = vop3p(0x0e, 0, PK_SRCS, 0, 7, 0, 0, false);
    let cases: &[([u32; 3], u32)] = &[
        ([0x0000_3C01, 0x0000_3BFE, 0x0000_BC00], 0x0000_8010),
        // BareMetalVI #759 cases. High: 1 * 1 + -1 cancels to +0. Low: 0x1001 * 0xBBFE +
        // 0x3C01 is 1 + 2^-11 + 2^-31, which a single rounding takes to 0x3C01; the f32 form
        // rounds to 1 + 2^-11 first, then that tie goes to even 0x3C00, as with the switch off.
        ([0x3C00_1001, 0x3C00_BBFE, 0xBC00_3C01], 0x0000_3C00),
    ];
    let old_fma = super::f16_packed::TEST_F16_FMA.replace(Some(false));
    for &(inputs, expected) in cases {
        let (bits, widens) = f16_packed_run(&fma, inputs, true, true);
        assert_eq!(bits, expected, "{inputs:08x?}");
        assert!(widens, "{inputs:08x?}: v_pk_fma_f16 keeps the f32 form");
        let off = f16_packed_run(&fma, inputs, true, false).0;
        assert_eq!(bits, off, "{inputs:08x?}: as with the switch off");
    }
    super::f16_packed::TEST_F16_FMA.set(old_fma);
    let dxil = |packed, fma_half| {
        let old_native = TEST_NATIVE_F16.replace(Some(true));
        let old = super::f16_packed::TEST_F16_PACKED.replace(Some(packed));
        let old_fma = super::f16_packed::TEST_F16_FMA.replace(Some(fma_half));
        let shader = crate::emit::with_entry_float_mode(Some(NEAREST_ENTRY), || lower_valu(&fma).unwrap());
        super::f16_packed::TEST_F16_FMA.set(old_fma);
        super::f16_packed::TEST_F16_PACKED.set(old);
        TEST_NATIVE_F16.set(old_native);
        shader
    };
    let strict = dxil(true, false);
    assert!(strict.module.calls("dx.op.tertiary.f16").is_empty(), "no FMad.f16 when exact");
    assert_eq!(strict.dxil, dxil(false, false).dxil, "the f32 form, byte for byte");
    let lean = dxil(true, true);
    assert!(!lean.module.calls("dx.op.tertiary.f16").is_empty(), "FMad.f16 under VICTORY_FLOAT_LEAN=all");
    assert!(lean.module.calls("dx.op.legacyF16ToF32").is_empty());
}

#[test]
fn f16_packed_needs_an_entry_float_mode_known_to_round_to_nearest() {
    use super::round16::Mode as M;
    use super::f16_packed::rounds_to_nearest;
    // A MODE write that sets nearest even (s_round_mode leaves the denormal bits): only with
    // an entry known to keep f16 denormals.
    assert!(!rounds_to_nearest(M::Explicit(0), None));
    assert!(rounds_to_nearest(M::Explicit(0), Some(NEAREST_ENTRY)));
    assert!(rounds_to_nearest(M::Explicit(0), Some(0xCC)));
    assert!(!rounds_to_nearest(M::Explicit(0), Some(0x0C)));
    assert!(!rounds_to_nearest(M::Explicit(3), Some(NEAREST_ENTRY)));
    assert!(!rounds_to_nearest(M::Unknown, Some(NEAREST_ENTRY)));
    // No MODE write: the entry decides, and an unknown one is not taken as nearest.
    assert!(!rounds_to_nearest(M::Default, None));
    assert!(rounds_to_nearest(M::Default, Some(NEAREST_ENTRY)));
    assert!(rounds_to_nearest(M::Default, Some(0xF3)), "f32 rounding and denormals do not matter");
    assert!(!rounds_to_nearest(M::Default, Some(0xCC)), "f16 toward zero");
    assert!(!rounds_to_nearest(M::Default, Some(0xC4)), "f16 toward +inf");
    assert!(!rounds_to_nearest(M::Default, Some(0x80)), "f16 input denormals flushed");

    // (1 + 2^-10) + 2^-11 is 1 + 2^-9 to nearest even and 1 + 2^-10 toward zero: a program
    // that starts rounding toward zero (or from an unknown mode) keeps the f32 form, the same
    // DXIL as with the switch off.
    let add = vop3p(0x0f, 0, PK_SRCS, 0, 7, 0, 0, false);
    let inputs = [0x3C01_3C00, 0x1000_1000, 0];
    for entry in [None, Some(0xCC), Some(0xC4), Some(0x00)] {
        let (bits, widens) = f16_packed_run_from(&add, inputs, true, true, entry);
        assert!(widens, "entry {entry:x?}: the f32 form");
        assert_eq!(bits, f16_packed_run_from(&add, inputs, true, false, entry).0, "entry {entry:x?}");
        let dxil = |packed| {
            let old_native = TEST_NATIVE_F16.replace(Some(true));
            let old = super::f16_packed::TEST_F16_PACKED.replace(Some(packed));
            let shader = crate::emit::with_entry_float_mode(entry, || lower_valu(&add).unwrap());
            super::f16_packed::TEST_F16_PACKED.set(old);
            TEST_NATIVE_F16.set(old_native);
            shader.dxil
        };
        assert_eq!(dxil(true), dxil(false), "entry {entry:x?}");
    }
    for entry in [NEAREST_ENTRY, 0xF0, 0xC3] {
        let (bits, widens) = f16_packed_run_from(&add, inputs, true, true, Some(entry));
        assert_eq!(bits, 0x3C02_3C00, "entry {entry:#x}");
        assert!(!widens, "entry {entry:#x}: on half");
    }
}

#[test]
fn f16_packed_takes_the_entry_float_mode_of_an_fssm_record() {
    // v0 = (1 + 2^-10) + 2^-11 on both halves, exported to mrt0: a pixel program with no
    // MODE write, so only the entry FLOAT_MODE its FSSM record carries allows the half form.
    let mut words = [mov_literal(1, 0x3C01_3C00), mov_literal(2, 0x1000_1000), mov_literal(3, 0)].concat();
    words.extend(vop3p(0x0f, 0, PK_SRCS, 0, 7, 0, 0, false));
    words.extend([0xF800_1801, 0, S_ENDPGM]); // exp mrt0 v0, off, off, off done vm
    let dxil = |mode: u32, packed: bool| {
        let container = crate::native::tests::pixel_container_with_float_mode(&words, mode);
        let old_native = TEST_NATIVE_F16.replace(Some(true));
        let old = super::f16_packed::TEST_F16_PACKED.replace(Some(packed));
        let shader = crate::emit::translate(&container);
        super::f16_packed::TEST_F16_PACKED.set(old);
        TEST_NATIVE_F16.set(old_native);
        shader.unwrap().dxil
    };
    // nearest even with f16 denormals kept: on half
    assert_ne!(dxil(u32::from(NEAREST_ENTRY), true), dxil(u32::from(NEAREST_ENTRY), false));
    // f16 toward zero, f16 denormals flushed, or a word the record does not vouch for: the
    // f32 form, the same DXIL as with the switch off
    for mode in [0xCC, 0x00, 0x1C0] {
        assert_eq!(dxil(mode, true), dxil(mode, false), "mode {mode:#x}");
    }
}

#[test]
fn f16_packed_honours_op_sel_neg_and_clamp() {
    let inputs = [0x4000_C000, 0x4000_3C00, 0];
    // op_sel: the low result reads src0's high half (2 + 1); op_sel_hi src1 low (2 + 1)
    let swapped = vop3p(0x0f, 0, PK_SRCS, 0b001, 0b101, 0, 0, false);
    assert_eq!(f16_packed_run(&swapped, inputs, true, true).0, 0x4200_4200);
    // neg_hi on src1: high = 2 - 2; neg on src0: low = 2 + 1
    let negated = vop3p(0x0f, 0, PK_SRCS, 0, 7, 0b001, 0b010, false);
    assert_eq!(f16_packed_run(&negated, inputs, true, true).0, 0x0000_4200);
    // clamp: -2 + 1 to 0, 2 + 2 to 1
    let clamped = vop3p(0x0f, 0, PK_SRCS, 0, 7, 0, 0, true);
    assert_eq!(f16_packed_run(&clamped, inputs, true, true).0, 0x3C00_0000);
}

#[test]
fn f16_packed_scalar_ops_match_the_f32_form() {
    // VOP3 v_{add,sub,subrev,mul,max,min}_f16 v0, -v1, v2 (|v2| for the second pass), against
    // the f32 form. The CPU model of that form's `legacyF32ToF16` neither overflows nor keeps
    // the sign of a zero it rounds to, so the pairs stay finite and zeros compare unsigned.
    let pairs: &[[u32; 3]] = &[
        [0x3C00, 0x1000, 0],
        [0x3C01, 0x1000, 0],
        [0x0001, 0x8001, 0],
        [0x8000, 0x0000, 0],
        [0x3E00, 0xBE00, 0],
        [0x0001, 0x3800, 0],
        [0x5640, 0x4B66, 0],
    ];
    let unsigned_zero = |x: u32| if x & 0x7FFF == 0 { 0 } else { x & 0xFFFF };
    for op in [0x132u16, 0x133, 0x134, 0x135, 0x139, 0x13a] {
        for abs in [0u8, 0b10] {
            let body = vop3_mod(op, 0, vgpr(1), vgpr(2), 0x80, abs, 0b01);
            for &inputs in pairs {
                let (native, widens) = f16_packed_run(&body, inputs, true, true);
                let (wide, _) = f16_packed_run(&body, inputs, true, false);
                assert_eq!(unsigned_zero(native), unsigned_zero(wide), "op {op:#x} abs {abs} {inputs:04x?}");
                assert!(!widens, "op {op:#x} widened");
            }
        }
    }
}

#[test]
fn f16_packed_off_or_without_native_half_keeps_the_f32_form() {
    let add = vop3p(0x0f, 0, PK_SRCS, 0, 7, 0, 0, false);
    let inputs = [0x3C01_3C00, 0x1000_1000, 0];
    for (native, packed) in [(true, false), (false, true), (false, false)] {
        let (bits, widens) = f16_packed_run(&add, inputs, native, packed);
        assert_eq!(bits, 0x3C02_3C00, "native {native} packed {packed}");
        assert!(widens, "native {native} packed {packed}: the f32 form widens");
    }
    // Without native halves the switch changes nothing at all: the same DXIL.
    let dxil = |packed| {
        let old_native = TEST_NATIVE_F16.replace(Some(false));
        let old = super::f16_packed::TEST_F16_PACKED.replace(Some(packed));
        let shader = lower_valu(&add).unwrap();
        super::f16_packed::TEST_F16_PACKED.set(old);
        TEST_NATIVE_F16.set(old_native);
        shader.dxil
    };
    assert_eq!(dxil(false), dxil(true));
}

#[test]
fn f16_packed_emits_valid_native_half_dxil() {
    for (op, call) in [(0x12u8, "dx.op.binary.f16"), (0x0e, "dx.op.tertiary.f16")] {
        let body = vop3p(op, 0, PK_SRCS, 0, 7, 0, 0, true);
        for packed in [false, true] {
            let old_native = TEST_NATIVE_F16.replace(Some(true));
            let old = super::f16_packed::TEST_F16_PACKED.replace(Some(packed));
            // FMad.f16 only as VICTORY_FLOAT_LEAN=all allows it.
            let old_fma = super::f16_packed::TEST_F16_FMA.replace(Some(true));
            let shader = crate::emit::with_entry_float_mode(Some(NEAREST_ENTRY), || lower_valu(&body).unwrap());
            super::f16_packed::TEST_F16_FMA.set(old_fma);
            super::f16_packed::TEST_F16_PACKED.set(old);
            TEST_NATIVE_F16.set(old_native);
            assert_eq!(!shader.module.calls(call).is_empty(), packed, "{call}");
            assert_eq!(!shader.module.calls("dx.op.unary.f16").is_empty(), packed, "clamp as Saturate.f16");
            assert_eq!(shader.module.calls("dx.op.legacyF16ToF32").is_empty(), packed);
            assert_eq!(shader.module.calls("dx.op.legacyF32ToF16").is_empty(), packed);
            let c = crate::Container::parse(&shader.dxil).unwrap();
            let flags = u64::from_le_bytes(c.part(crate::FourCC::SFI0).unwrap().data.try_into().unwrap());
            assert_eq!(flags & 0x40000 != 0, packed, "native 16-bit ops declared only when used");
        }
    }
}

// ---- SPILL_DIET_V2: a class test against a constant mask (`lower/class_mask.rs`) ----

/// `v_cmp_class_f32` of v1 (modifiers `abs`, `neg`) against the literal mask in v2, its lane
/// bit as 0 or 1 in v0, and the raw lowering's instruction count, with the clean-up passes
/// (and so the switch) `passes`.
fn class_lowered(x: u32, mask: u32, abs: u8, neg: u8, passes: u32) -> (u32, u32) {
    let old = crate::emit::TEST_SHADER_OPT.replace(Some(passes));
    let mut body = vop3_mod(0x088, 6, 257, 258, 0, abs, neg).to_vec(); // v_cmp_class_f32 s6, v1, v2
    body.extend(vop3_mod(0x101, 0, 0x80, 0x81, 6, 0, 0)); // v_cndmask_b32 v0, 0, 1, s6
    let got = valu_bits(&body, 0, [x, mask, 0]);
    let total = valu_lowered(&body, 0, [x, mask, 0], |m, _| m.census().counts[0]);
    crate::emit::TEST_SHADER_OPT.set(old);
    (got, total)
}

/// With the diet on, a class test against a literal mask gives the general lowering's answer
/// for every class end of both signs (and the operand modifiers), in fewer instructions.
#[test]
fn spill_diet_v2_class_tests_of_literal_masks_answer_as_before_in_fewer_ops() {
    use super::super::bitcode::opt::SPILL_DIET_V2;
    let xs = [
        0x0000_0000, 0x0000_0001, 0x007F_FFFF, 0x0080_0000, 0x3F80_0000, 0x7F7F_FFFF, 0x7F80_0000,
        0x7F80_0001, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0x807F_FFFF,
        0x8080_0000, 0xBF80_0000, 0xFF7F_FFFF, 0xFF80_0000, 0xFF80_0001, 0xFFBF_FFFF, 0xFFC0_0000,
        0xFFFF_FFFF,
    ];
    let masks = [0x003, 0x001, 0x002, 0x204, 0x1F8, 0x3FC, 0x040, 0x020, 0x3FF, 0x000, 0x0F0, 0x30F, 0x155];
    for &mask in &masks {
        for (abs, neg) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            for &x in &xs {
                let (off, n_off) = class_lowered(x, mask, abs, neg, 0);
                let (on, n_on) = class_lowered(x, mask, abs, neg, SPILL_DIET_V2);
                let operand = (if abs != 0 { x & 0x7FFF_FFFF } else { x }) ^ (if neg != 0 { 0x8000_0000 } else { 0 });
                let want = u32::from(super::class_mask::reference(operand, mask));
                assert_eq!(off, want, "off: mask {mask:#x} x {x:#010x} abs {abs} neg {neg}");
                assert_eq!(on, want, "on: mask {mask:#x} x {x:#010x} abs {abs} neg {neg}");
                assert!(n_on < n_off, "mask {mask:#x}: {n_on} instructions on, {n_off} off");
            }
        }
    }
}

#[test]
fn agx_fp16_sat_mask24_and_fma_f16_lowering() {
    use super::super::bitcode::Bin;
    use super::super::bitcode::view::OpView;
    use crate::emit::{AgxFp16SatOpt, with_agx_fp16_sat_opt};

    // VOP2 encodings: (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0 (VGPR k = 256 + k).
    let vop2 = |op: u32, vdst: u32, vsrc1: u32, src0: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    // v_mul_u32_u24 v4, v1, v2 (op 0x0b) and v_mul_i32_i24 v4, v1, v2 (op 0x09)
    let mul_u24 = [vop2(0x00b, 4, 2, 256 + 1)];
    let mul_i24 = [vop2(0x009, 4, 2, 256 + 1)];

    // High bits set AND bit 23 set so skipping the mask OR swapping signedness gives a different product:
    // u24: (0x8180_0002 & 0x00FF_FFFF) * 3 = 0x0080_0002 * 3 = 0x0180_0006
    //      (unmasked: 0x8480_0006; swapped to signed: 0xFE80_0006)
    // i24: sext24(0x0180_0002) * 3 = 0xFF80_0002 * 3 = 0xFE80_0006
    //      (unmasked: 0x0480_0006; swapped to unsigned: 0x0180_0006)
    for mode in [AgxFp16SatOpt::Off, AgxFp16SatOpt::Sat] {
        with_agx_fp16_sat_opt(mode, || {
            let u = valu_bits(&mul_u24, 4, [0x8180_0002, 3, 0]);
            assert_eq!(u, 0x0180_0006, "v_mul_u32_u24 under {mode:?}");
            let s = valu_bits(&mul_i24, 4, [0x0180_0002, 3, 0]);
            assert_eq!(s, 0xFE80_0006, "v_mul_i32_i24 under {mode:?}");
        });
    }

    // Known-24 elision in Lower::mask24: v0 is threadIdInGroup.x (< 1024, both u24 and i24)
    // and v2 is 3 (known u24 and i24).
    let mul_u24_known = [vop2(0x00b, 4, 2, 256)];
    let mul_i24_known = [vop2(0x009, 4, 2, 256)];
    let count_shifts = |body: &[u32], mode: AgxFp16SatOpt| {
        with_agx_fp16_sat_opt(mode, || {
            valu_lowered(body, 4, [0, 3, 0], |m, _| {
                m.view_body(0)
                    .iter()
                    .filter(|&&i| {
                        matches!(
                            m.view_inst(i).1,
                            OpView::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, _)
                        )
                    })
                    .count()
            })
        })
    };
    assert_eq!(count_shifts(&mul_u24_known, AgxFp16SatOpt::Off), 4, "u24 off emits both shift pairs");
    assert_eq!(count_shifts(&mul_u24_known, AgxFp16SatOpt::Sat), 0, "u24 sat elides both shift pairs");
    assert_eq!(count_shifts(&mul_i24_known, AgxFp16SatOpt::Off), 4, "i24 off emits both shift pairs");
    assert_eq!(count_shifts(&mul_i24_known, AgxFp16SatOpt::Sat), 0, "i24 sat elides both shift pairs");

    // v_pk_fma_f16 lowers to FMad.f16 (dx.op.tertiary.f16) under AgxFp16SatOpt::Fp16 without
    // needing VICTORY_FLOAT_LEAN=all.
    let fma = vop3p(0x0e, 0, PK_SRCS, 0, 7, 0, 0, false);
    let lower_fma = |mode: AgxFp16SatOpt| {
        let old_native = TEST_NATIVE_F16.replace(Some(true));
        let old_packed = super::f16_packed::TEST_F16_PACKED.replace(None);
        let old_fma = super::f16_packed::TEST_F16_FMA.replace(None);
        let shader = with_agx_fp16_sat_opt(mode, || {
            crate::emit::with_entry_float_mode(Some(NEAREST_ENTRY), || lower_valu(&fma).unwrap())
        });
        super::f16_packed::TEST_F16_FMA.set(old_fma);
        super::f16_packed::TEST_F16_PACKED.set(old_packed);
        TEST_NATIVE_F16.set(old_native);
        shader
    };
    let fma_off = lower_fma(AgxFp16SatOpt::Off);
    assert!(fma_off.module.calls("dx.op.tertiary.f16").is_empty(), "off keeps f32 form");
    let fma_fp16 = lower_fma(AgxFp16SatOpt::Fp16);
    assert!(!fma_fp16.module.calls("dx.op.tertiary.f16").is_empty(), "fp16 emits FMad.f16");
    assert!(fma_fp16.module.calls("dx.op.legacyF16ToF32").is_empty(), "fp16 does not widen to f32");
}

/// `VICTORY_SHADER_CVT_LEAN=1` (`lower/cvt_lean.rs`): `v_cvt_u32_f32` lowered both ways gives
/// the console's saturating conversion at every edge of either form and their neighbours (the
/// evaluator also refuses an `fptoui` out of range), in four instructions fewer.
#[test]
fn lean_unsigned_conversion_is_the_general_one_in_fewer_instructions() {
    // v_cvt_u32_f32 v0, v1
    let body = [0x7E00_0000 | 0x007 << 9 | u32::from(vgpr(1))];
    let lowered = |lean: bool, x: u32| {
        let old = crate::emit::TEST_CVT_LEAN.replace(Some(lean));
        let (got, insts) = valu_lowered(&body, 0, [x, 0, 0], |m, v| {
            let got =
                super::super::bitcode::const_eval_tests::constant_bits_given(m, v, &|name, _| {
                    assert_eq!(name, "dx.op.threadIdInGroup.i32");
                    0
                }) as u32;
            (got, m.census().counts[0])
        });
        crate::emit::TEST_CVT_LEAN.set(old);
        (got, insts)
    };
    for x in super::cvt_lean::edges() {
        let want = super::cvt_lean::console(x);
        let ((general, n_general), (lean, n_lean)) = (lowered(false, x), lowered(true, x));
        assert_eq!(general, want, "general v_cvt_u32_f32({x:#010x})");
        assert_eq!(lean, want, "lean v_cvt_u32_f32({x:#010x})");
        assert_eq!(
            n_general - n_lean,
            4,
            "{x:#010x}: {n_general} and {n_lean} instructions"
        );
    }
}
