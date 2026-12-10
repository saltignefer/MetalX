//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use crate::fxhash::FxHashSet;

#[cfg(windows)]
use super::host::{Dispatch, Host, Root, View};
#[cfg(windows)]
use super::validator;
use super::{HostShader, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, gfx10, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
#[cfg(windows)]
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
pub(super) fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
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
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

pub(super) fn emit_on_wave32(native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    let st = structure::structure(p)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(p, native)?;
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes)?;
    let previous = lower::TEST_HOST_WAVE.replace(Some(32));
    let result = super::emit(&c, native, p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(previous);
    result
}

#[test]
fn a_host_wave_loop_can_revisit_its_branch_after_the_other_half_leaves() {
    let native = native_of(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBF87_FFFE, // s_cbranch_vccnz back to the compare
    ], true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let loops = lower::loop_branches(&p, &st);
    assert_eq!(loops.len(), 1);
    let latch = *loops.iter().next().unwrap();

    let independent = structure::structure_wide_host(&p, &st.wide, &loops, st.limited).unwrap();
    assert!(!lower::all_lane_blocks(&independent).unwrap()[latch]);

    let together = structure::structure_wide(&p, &loops).unwrap();
    assert!(lower::all_lane_blocks(&together).unwrap()[latch]);
}

#[test]
fn a_zero_joined_flag_hides_stale_descriptor_dwords() {
    let mut words = [
        0xbe94_0408, // save s[8:11]'s descriptor for the store
        0xbe96_040a,
        0xbf07_8000, // s_cmp_lg_u32 s0, 0
        0xbf84_0003, // s_cbranch_scc0 ELSE
        0xb00b_0007, // s_movk_i32 s11, 7
        0xbe86_04c1, // s_mov_b64 s[6:7], -1
        0xbf82_0001, // s_branch JOIN
        0xbe86_0480, // ELSE: s_mov_b64 s[6:7], 0
        0xd4c2_006a, 0x0001_0e0b, // JOIN: v_cmp_eq_u32_e64 vcc, s11, 7
        0x87ea_066a, // s_and_b64 vcc, vcc, s[6:7]
        0xbf86_0004, // s_cbranch_vccz END
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_020b, // v_mov_b32 v2, s11
        0xe070_1000, 0x8005_0201, // buffer_store_dword v2, v1, s[20:23], 0 offen
    ];
    let run = |words: &[u32]| {
        let native = native_of(words, true, 64);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        lowered_counted(&native, &p, &FxHashSet::default(), 64, false)
    };
    run(&words).expect("the descriptor on the zero-mask edge is dead");
    // Test the form where SCC, rather than VCCZ, makes the whole-wave decision.
    words[11] = 0xbf84_0004;
    run(&words).expect("the zero mask leaves SCC clear for the entire wave");
    words[10] = 0xbf80_0000; // s_nop, so the v_cmp result can observe the descriptor
    words[11] = 0xbf86_0004;
    let live = run(&words).map(|_| ());
    assert!(matches!(&live, Err(ShaderError::Unsupported { what, .. })
        if what.contains("descriptor")), "a live descriptor word needs its exact value: {live:?}");
}

fn wave_scc_stores(on_set: bool) -> NativeProgram {
    let (branch, fallthrough, taken) = if on_set {
        (0xbf85_0004, 1, 2)
    } else {
        (0xbf84_0004, 2, 1)
    };
    native_of(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7d88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
        0xbf88_000a, // s_cbranch_execz restore
        0x7d84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0x8792_7e6a, // s_and_b64 s[18:19], vcc, exec
        branch,
        0x7e04_0280 | fallthrough,
        0xe070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xbf82_0003, // s_branch restore
        0x7e04_0280 | taken,
        0xe070_1000, 0x8002_0201,
        0xbefe_040c, // s_mov_b64 exec, s[12:13]
    ], true, 64)
}

#[test]
fn both_arms_of_a_wave_wide_scc_branch_keep_their_store_guards() {
    for on_set in [false, true] {
        let native = wave_scc_stores(on_set);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let form = ir::without_skips(&p, false, false).unwrap();
        let st = structure::structure(&form).unwrap();
        let guards: Vec<_> = form.blocks.iter().zip(&st.guards)
            .flat_map(|(b, guards)| b.insts.iter().zip(guards))
            .filter(|(inst, _)| inst.name() == "buffer_store_dword")
            .map(|(_, guard)| guard.expect("each store must still test EXEC"))
            .collect();
        assert_eq!(guards.len(), 2);
        assert_eq!(guards[0], guards[1], "SCC must not narrow either arm's EXEC");
        let shader = emit_on_wave32(&native, &p).unwrap();
        #[cfg(windows)]
        {
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            for (active, probe) in [(16, 4), (52, 40), (52, 60), (0, 0)] {
                let Some(got) = whole_uav(&shader, [active, probe], 64) else { continue };
                let expected: Vec<_> = (0..64).map(|lane| {
                    if lane < active { 1 + u32::from(probe < active) } else { 0 }
                }).collect();
                assert_eq!(got, expected, "SCC1={on_set}, {active} active lanes, probe {probe}");
            }
        }
        let _ = shader;
    }
}

#[test]
fn a_guarded_first_lane_read_with_no_other_wave_ops_uses_both_halves() {
    let native = native_of(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7d86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
        0x7e20_0500, // v_readfirstlane_b32 s16, v0
        0xbefe_040c, // s_mov_b64 exec, s[12:13]
        0x7e04_0210, // v_mov_b32 v2, s16
        0xe070_1000, 0x8002_0201,
    ], true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (shader, width) = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).unwrap();
    assert_eq!(width, Some(32), "the first lane alone can require split-wave lowering");
    #[cfg(windows)]
    {
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        for first in [1, 31, 32, 48, 63] {
            let Some(got) = whole_uav(&shader, [first, 0], 64) else { return };
            assert_eq!(got, [first; 64]);
        }
    }
    let _ = shader;
}

#[test]
fn a_first_lane_read_seen_only_under_its_exec_translates_inside_divergence() {
    let native = native_of(&[
        0xd765_0003, 0x0001_00c1, // v_mbcnt_lo_u32_b32 v3, -1, 0
        0xd766_0003, 0x0002_06c1, // v_mbcnt_hi_u32_b32 v3, -1, v3
        0x3402_0682, // v_lshlrev_b32 v1, 2, v3
        0x7d88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
        0xbf88_0007, // s_cbranch_execz restore
        0x7d84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0x87fe_6a7e, // s_and_b64 exec, exec, vcc
        0xd503_0002, 0x0001_e401, // v_add_f32_e64 v2, s1, 1.0
        0x7e20_0502, // v_readfirstlane_b32 s16, v2
        0x7e04_0210, // v_mov_b32 v2, s16
        0xbf82_0000, // s_branch restore
        0xbefe_040c, // s_mov_b64 exec, s[12:13]
        0xe070_1000, 0x8002_0201,
    ], true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (_, width) = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).unwrap();
    assert_eq!(width, Some(32));
}

#[test]
fn a_local_wave_broadcasts_its_atomic_reservation() {
    let native = native_of(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7d88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
        0xbf88_000e, // s_cbranch_execz END
        0xbe92_107e, // s_bcnt1_i32_b64 s18, exec
        0xbe94_147e, // s_ff1_i32_b64 s20, exec
        0xd765_0003, 0x0001_00c1, // v_mbcnt_lo_u32_b32 v3, -1, 0
        0xd766_0003, 0x0002_06c1, // v_mbcnt_hi_u32_b32 v3, -1, v3
        0x7d84_0614, // v_cmp_eq_u32 vcc, s20, v3
        0xbe8e_246a, // s_and_saveexec_b64 s[14:15], vcc
        0x7e04_0212, // v_mov_b32 v2, s18
        0xe0c8_4000, 0x8002_0200, // buffer_atomic_add v2, off, s[8:11], 0 glc
        0xbefe_040e, // s_mov_b64 exec, s[14:15]
        0x7e20_0502, // v_readfirstlane_b32 s16, v2
        0x7e04_0210, // v_mov_b32 v2, s16
        0xe070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ], true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    lower::wave_local(&p, &st).expect("local allocation idiom");
    let translate = |idiom| lower::with_local_waves(idiom, || {
        lowered_counted(&native, &p, &FxHashSet::default(), 32, false).map(|(_, width)| width)
    });
    assert_eq!(translate(true).unwrap(), Some(32));
    assert!(matches!(translate(false), Err(ShaderError::Unsupported { what, .. })
        if what == "a first-lane read where not every lane runs"));
}

#[test]
fn divergent_ballots_include_both_halves_and_allow_a_short_final_wave() {
    for threads in [64, 96, 97, 128] {
        let native = native_of(&[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x7d88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
            0xbf88_0005, // s_cbranch_execz END
            0x7d88_0001, // v_cmp_gt_u32 vcc, s1, v0
            0xbe90_106a, // s_bcnt1_i32_b64 s16, vcc
            0x7e04_0210, // v_mov_b32 v2, s16
            0xe070_1000, 0x8002_0201,
        ], true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let shader = emit_on_wave32(&native, &p).unwrap();
        #[cfg(windows)]
        {
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                v.validate(&mut shader.dxil.clone()).unwrap();
            }
            for (active, limit) in [(51, 39), (threads, 97), (threads, 67)] {
                let Some(got) = whole_uav(&shader, [active, limit], threads) else { continue };
                let expected: Vec<_> = (0..threads).map(|lane| {
                    let base = lane & !63;
                    if lane < active {
                        (base..base + 64).filter(|&i| i < limit.min(active).min(threads)).count() as u32
                    } else {
                        0
                    }
                }).collect();
                assert_eq!(got, expected, "{threads} threads, {active} active, {limit} ballot limit");
            }
        }
        let _ = shader;
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
#[cfg(windows)]
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &FxHashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, 32, false).map(|(shader, _)| shader)
}

fn lowered_counted(
    native: &NativeProgram, p: &ir::Program, wide: &FxHashSet<usize>, host_wave: u32, counted: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        half_views: lowered.half_views,
        constant_windows: lowered.constant_windows,
    };
    Ok((shader, lowered.wave_size))
}

#[cfg(windows)]
#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &FxHashSet::default()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[cfg(windows)]
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &FxHashSet::default());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[cfg(windows)]
#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

#[cfg(windows)]
fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &FxHashSet::default());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = FxHashSet::from_iter([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
#[cfg(windows)]
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    whole_uav(shader, constants, 1).map(|out| out[0])
}

#[cfg(windows)]
fn whole_uav<const N: usize>(
    shader: &HostShader,
    constants: [u32; N],
    dwords: u32,
) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0) = (u.root, u.slot)
            && let Some(&constant) = constants.get(u.dword as usize)
        {
            ud[u.index as usize] = constant;
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    out.into_iter().next()
}

/// A 64-bit mask the program does not track, read as a number by a select, in a console wave of
/// 64 that runs as two host waves of 32 (the DPP move makes it take the console's lanes, so the
/// halves form): `v_cndmask_b32` reads s[2:3] (root constants), so each lane takes its own bit of
/// it, lanes 32-63 the high dword's. Their host lane numbers are 0-31 in the second host wave, so
/// they must be numbered by their console lane, not by the host lane.
#[test]
fn lanes_past_32_take_the_high_dword_of_a_mask_held_as_a_number() {
    let words = [
        0x7E0E_02FA,
        0xFFFF_B100, // v_mov_b32_dpp v7, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        0xD501_0005,
        0x0009_0280, // v_cndmask_b32 v5, 0, 1, s[2:3]
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8002_0506, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let (shader, wave_size) = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).expect("lower");
    assert_eq!(wave_size, Some(32));
    assert!(!shader.dxil.is_empty());
    #[cfg(windows)]
    for (lo, hi) in [(0x5555_0F0F, 0xA0F0_1234), (u32::MAX, 0), (0, u32::MAX)] {
        let Some(out) = whole_uav(&shader, [0, 0, lo, hi], 64) else {
            return;
        };
        for lane in 0..64u32 {
            let bit = if lane < 32 {
                (lo >> lane) & 1
            } else {
                (hi >> (lane - 32)) & 1
            };
            assert_eq!(
                out[lane as usize], bit,
                "lane {lane} of the mask {hi:08x}{lo:08x}"
            );
        }
    }
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[cfg(windows)]
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &FxHashSet::default()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[cfg(windows)]
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &FxHashSet::default());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &FxHashSet::from_iter([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[cfg(windows)]
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native_of(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ], true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (shader, _) = lowered_counted(&native, &p, &FxHashSet::default(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The first `s0` threads store 2 if their console wave contains active thread `s1`, or 1 otherwise.
/// A console wave with no active threads jumps to the end through a far jump.
fn far_early_out(extra: &[u32], at_target: &[u32], threads: u32) -> NativeProgram {
    let gate: [u32; 8] = [
        0x7D84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0xBE90_106A, // s_bcnt1_i32_b64 s16, vcc
        0xBF06_8010, // s_cmp_eq_u32 s16, 0
        0x8511_8281, // s_cselect_b32 s17, 1, 2
        0x7E02_0211, // v_mov_b32 v1, s17
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xE070_1000,
        0x8002_0102, // buffer_store_dword v1, v2, s[8:11], 0 offen
    ];
    let jump = [
        0xBE8E_1F00, // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + gate.len() as u32), // s_add_u32 s14, s14, offset to the end
        0x820F_800F, // s_addc_u32 s15, s15, 0
        0xBE80_200E, // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | (extra.len() + jump.len()) as u32, // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(extra);
    words.extend_from_slice(&jump);
    words.extend_from_slice(&gate);
    words.extend_from_slice(at_target);
    native_of(&words, true, threads)
}

#[test]
fn a_far_early_out_allows_the_gate_to_count_both_wave_halves() {
    for threads in [64, 128] {
        let shader = lower_far_early_out(threads);
        let container = crate::dxbc::Container::parse(&shader.dxil).unwrap();
        assert!(container.part(crate::dxbc::FourCC::DXIL).is_some());

        #[cfg(windows)]
        check_far_early_out_on_the_card(&shader, threads);
    }
}

fn lower_far_early_out(threads: u32) -> HostShader {
    let native = far_early_out(&[], &[], threads);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    lower::take_needs();
    let direct = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).map(|(_, width)| width);
    assert!(
        matches!(direct, Ok(Some(64)))
            || matches!(&direct, Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what)),
        "{direct:?}"
    );
    lower::take_needs();
    let without_exit = ir::without_early_outs(&p, &[]).expect("recover the far early-out");
    assert_eq!(ir::without_skips(&p, false, false), Some(without_exit.clone()));
    let result = if threads == 64 {
        lowered_counted(&native, &without_exit, &FxHashSet::default(), 32, false)
    } else {
        let container = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&container).unwrap();
        let st = structure::structure(&without_exit).unwrap();
        let res = resource::track(&without_exit, &native.layout, native.stage, Some(&st)).unwrap();
        let previous = lower::TEST_HOST_WAVE.replace(Some(32));
        let result = super::schedule_wave64(&c, &native, &without_exit, &st, &res);
        lower::TEST_HOST_WAVE.set(previous);
        result
    };
    let (shader, width) = result.unwrap();
    assert_eq!(width, Some(32));
    shader
}

#[cfg(windows)]
fn check_far_early_out_on_the_card(shader: &HostShader, threads: u32) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let _device = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, failing) in [(threads, 40), (threads, threads - 1), (40, 50), (40, 10), (33, 32), (1, 0), (0, 5)] {
        let Some(got) = whole_uav(shader, [below, failing], threads) else { return };
        let expected: Vec<u32> = (0..threads)
            .map(|t| {
                if t < below {
                    1 + u32::from(failing < below && failing / 64 == t / 64)
                } else {
                    0
                }
            })
            .collect();
        assert_eq!(got, expected, "{below} active threads, thread {failing} fails");
    }
}

#[test]
fn a_far_jump_that_does_work_is_kept() {
    for native in [
        far_early_out(&[0xBE94_0385], &[], 64), // s_mov_b32 s20, 5 in the jump's block
        far_early_out(&[], &[0x7E06_0281], 64), // v_mov_b32 v3, 1 at the target
        far_early_out(&[], &[0xBF8A_0000], 64), // s_barrier at the target
    ] {
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        assert!(ir::without_early_outs(&p, &[]).is_none());
        assert!(ir::without_skips(&p, false, false).is_none());
        assert!(ir::without_skips(&p, true, false).is_none());
    }
}

/// 64 threads, one console wave, 512 bytes of LDS; the threads from s0 up are live. Thread 0,
/// if it is live, sets the LDS up (dword 0 = 0, dword 1 = all ones) as the water's tiled light
/// does; every live thread then takes the minimum of dword 1 and its own index (an LDS
/// atomic), reads it back and stores it to dword 0 of the UAV.
fn nearest_live_thread() -> NativeProgram {
    let mut native = native(&[
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0C_02C1, // v_mov_b32 v6, -1
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        0xD838_0100,
        0x0006_0505, // ds_write2_b32 v5, v5, v6 offset1:1
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD81C_0004,
        0x0000_0005, // ds_min_u32 v5, v0 offset:4
        0xD8D8_0004,
        0x0700_0005, // ds_read_b32 v7, v5 offset:4
        0x7E00_0307, // v_mov_b32 v0, v7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// A group whose thread 0 is not live does not run the program's own set-up of its LDS. Run
/// as two host waves, every thread stores that set-up at the group's start
/// (`lower::lds_start`), so the group does not work with what the host's memory held.
#[test]
fn a_groups_lds_starts_as_the_programs_first_store_leaves_it() {
    let native = nearest_live_thread();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(lower::lds_start(&p), [(0, 0), (1, u32::MAX)]);
    let shader_of = |on: bool| {
        let was = lower::TEST_LDS_START.replace(Some(on));
        let result = lowered_counted(&native, &p, &FxHashSet::default(), 32, false);
        let (shader, wave) = result.expect("lower");
        lower::TEST_LDS_START.set(was);
        assert_eq!(wave, Some(32));
        shader
    };
    let (with, without) = (shader_of(true), shader_of(false));
    assert_ne!(with.dxil, without.dxil, "two stores more in the entry block");
    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        for shader in [&with, &without] {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }
    #[cfg(windows)]
    {
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for s0 in [0, 1, 37, 63] {
            let Some(out) = on_the_card(&with, [s0, 0]) else {
                return;
            };
            assert_eq!(out, s0, "the threads below {s0} are not live");
        }
    }
}

/// Only a plain store of constants that stands before every other LDS access is a set-up.
#[test]
fn an_lds_start_is_a_first_store_of_constants_only() {
    let start = |words: &[u32]| {
        let mut native = native(words);
        if let StageIo::Cs(cs) = &mut native.io {
            cs.rsrc2 |= 1 << 15;
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        lower::lds_start(&p)
    };
    // an atomic first: the program counts on what is there
    assert!(start(&[
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0C_02C1, // v_mov_b32 v6, -1
        0xD81C_0004,
        0x0000_0005, // ds_min_u32 v5, v0 offset:4
        0xD838_0100,
        0x0006_0505, // ds_write2_b32 v5, v5, v6 offset1:1
    ])
    .is_empty());
    // a thread's own value: not a constant
    assert!(start(&[
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD834_0000,
        0x0000_0005, // ds_write_b32 v5, v0
    ])
    .is_empty());
    // one dword, at a byte offset
    assert_eq!(
        start(&[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E0C_02C1, // v_mov_b32 v6, -1
            0xD834_0008,
            0x0000_0605, // ds_write_b32 v5, v6 offset:8
        ]),
        [(2, u32::MAX)]
    );
    // no LDS access at all
    assert!(start(&[0x7E0A_0280]).is_empty());
}

/// `if (t < s0) { for (s6 = 1; s6 < s1; s6++) {} }`: with no lane below s0 the console does not
/// run the loop. Its skip stays in either retry form, including wave-wide lowering.
#[test]
fn a_skip_around_a_loop_on_a_scalar_test_is_kept_for_the_wave_to_take() {
    let native = native(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz past the loop
        0xBE86_0380, // s_mov_b32 s6, 0
        0x8106_8106, // loop: s_add_i32 s6, s6, 1
        0xBF09_0106, // s_cmp_ge_u32 s6, s1
        0xBF84_FFFD, // s_cbranch_scc0 loop
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let skips = |p: &ir::Program| {
        p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "s_cbranch_execz").count()
    };
    assert_eq!(skips(&p), 1);
    assert!(ir::without_skips(&p, true, false).is_none(), "the continuation can loop");
    assert!(ir::without_skips(&p, true, true).is_none(), "kept: the loop goes round on s6 < s1");
}

/// A select by a mask the code holds as a number (`s_cselect_b32` of a root
/// constant or zero, on a compare) takes the lane's own bit of it, which needs
/// the console's lane numbers. A program made from pieces gets them; it used
/// to reach the select with the host's lanes (the debug assertion of
/// `cross_lane`, and wrong lanes in a release build).
#[test]
fn a_select_by_a_number_in_a_program_made_from_pieces_has_console_lanes() {
    let mut native = native_of(
        &[
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0x8506_8002, // s_cselect_b32 s6, s2, 0
            0xD501_0001,
            0x001A_0702, // v_cndmask_b32 v1, v2, v3, s6
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
        ],
        false,
        32,
    );
    native.layout.push(RootParam {
        root: RootType::Other(crate::native::COMPUTE_PIECES),
        table_offset_dwords: 0,
        sgprs: 0,
        base_register: 0,
        user_data: 0,
        slot: u8::MAX,
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    lowered_counted(&native, &p, &FxHashSet::default(), 32, false).expect("lower");
}

/// A lane-mask merge that starts from VCC as it was on entry: the edge that skips the write
/// of VCC is taken only with no lanes left, so the merge ANDs it with an empty EXEC and VCC is
/// never read for its value. VCC is not set at wave launch, so a program made from pieces
/// reads it as zero there; a title's program is decided as it was.
#[test]
fn vcc_read_on_entry_past_an_empty_exec_reads_as_zero_in_a_program_made_from_pieces() {
    let mut native = native_of(
        &[
            0x7DAA_0080, // v_cmpx_ne_u32 exec, 0, v0
            0xBF88_0001, // s_cbranch_execz to the merge
            0xBEEA_047E, // s_mov_b64 vcc, exec
            0x878C_7E6A, // s_and_b64 s[12:13], vcc, exec
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xBF88_0002, // s_cbranch_execz past the store
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        ],
        true,
        64,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let refused = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).unwrap_err();
    assert!(
        matches!(refused, ShaderError::Unsupported { what: "a hardware SGPR input", .. }),
        "{refused:?}"
    );
    native.layout.push(RootParam {
        root: RootType::Other(crate::native::COMPUTE_PIECES),
        table_offset_dwords: 0,
        sgprs: 0,
        base_register: 0,
        user_data: 0,
        slot: u8::MAX,
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let (_shader, _) = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).expect("lower");
    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = _shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

fn native_lds64(body: &[u32], lds_blocks: u32) -> NativeProgram {
    let mut prog = native_of(body, true, 64);
    if let StageIo::Cs(cs) = &mut prog.io {
        cs.rsrc2 |= lds_blocks << 15;
    }
    prog
}

fn ds_enc_w(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | (u32::from(off1) << 8) | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn buffer_store_uav(vdata: u8, vaddr_bytes: u8) -> [u32; 2] {
    [
        0x38u32 << 26 | 0x1Cu32 << 18 | 0x1000,
        0x80u32 << 24 | 2u32 << 16 | (u32::from(vdata) << 8) | u32::from(vaddr_bytes),
    ]
}

fn run_wave32_lds_on_hardware(
    label: &str,
    native: &NativeProgram,
    constants: [u32; 2],
    uav_dwords: u32,
) -> Option<Vec<u32>> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered_res = super::lds::with_lds_analyze(true, || {
        lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    });
    lower::TEST_HOST_WAVE.set(was);
    let low = lowered_res.expect("wave32 lower failed");
    assert_eq!(low.wave_size, Some(32), "{label}: expected recovered WaveSize(32)");
    #[cfg(not(windows))]
    {
        let _ = (low, res, constants, uav_dwords);
        eprintln!("{label}: lowered to WaveSize(32); no D3D12 device here, not run");
        None
    }
    #[cfg(windows)]
    {
        on_the_card_lds(label, low, &res, constants, uav_dwords)
    }
}

#[cfg(windows)]
fn on_the_card_lds(
    label: &str,
    low: lower::Lowered,
    res: &resource::Resources,
    constants: [u32; 2],
    uav_dwords: u32,
) -> Option<Vec<u32>> {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = low.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: low.dxil,
        user_data: low.user_data,
        samplers: low.samplers,
        static_samplers: Vec::new(),
        root_cbvs: low.root_cbvs,
        root_srvs: low.root_srvs,
        root_uavs: low.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: low.half_views,
        constant_windows: low.constant_windows,
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = match Host::new(false) {
        Ok(h) => h,
        Err(e) => {
            if std::env::var_os("VICTORY_REQUIRE_HW_GPU").is_some() {
                panic!("hardware SM 6.6 D3D12 device required (VICTORY_REQUIRE_HW_GPU=1): {e}");
            }
            eprintln!("no SM 6.6 hardware device; not run");
            return None;
        }
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .expect("hardware GPU must accept recovered WaveSize(32) pipeline");
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(uav_dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("{label}: hardware dispatch failed: {e}"));
    eprintln!("{label}: ran recovered WaveSize(32) on hardware D3D12 device (no skip)");
    Some(out.into_iter().next().unwrap())
}

/// Refinement A hardware GPU test: inside a per-lane branch across both 32-lane halves of a
/// console Wave64 group, writes `[16, 20)` while reading `[4, 12)`, plus a post-branch read
/// of `[16, 20)`. Executes on hardware D3D12 with bit-exact 64-lane + barrier semantics.
#[test]
fn lds_disjoint_ranges_in_lane_branch_execute_wave32_on_hardware() {
    // Init (all block): lds[tid * 4] = (tid + 1) * 10
    // Inside if (v0 < s0): ds_write_b32(16, s1), r4 = ds_read_b32(4), r8 = ds_read_b32(8),
    //   uav[tid] = r4 + r8 + tid;
    // After branch (all block): uav[64 + tid] = ds_read_b32(16)
    let v_mov_s = |d: u8, s: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(s);
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    let v_add_k = |d: u8, k: u8, s: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };
    let v_add_vv = |d: u8, a: u8, b: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    };
    let v_mul24_k = |d: u8, k: u8, s: u8| {
        0x1600_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };

    let mut inner = vec![
        v_mov_k(2, 0),
        v_mov_s(3, 1), // v3 = s1
    ];
    inner.extend(ds_enc_w(0x0d, 16, 0, 2, 3, 0, 0)); // ds_write_b32 addr=0+16, data=v3
    inner.extend(ds_enc_w(0x36, 4, 0, 2, 0, 0, 4)); // v4 = ds_read_b32 addr=0+4 (=20)
    inner.extend(ds_enc_w(0x36, 8, 0, 2, 0, 0, 5)); // v5 = ds_read_b32 addr=0+8 (=30)
    inner.push(v_add_vv(6, 4, 5));
    inner.push(v_add_vv(6, 6, 0)); // v6 = 20 + 30 + tid
    inner.push(v_lshlrev_k(7, 2, 0)); // v7 = tid * 4
    inner.extend(buffer_store_uav(6, 7));

    let mut words = vec![
        v_lshlrev_k(2, 2, 0),     // v2 = tid * 4
        v_add_k(3, 1, 0),         // v3 = tid + 1
        v_mul24_k(3, 10, 3),      // v3 = (tid + 1) * 10
    ];
    words.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0)); // lds[tid * 4] = v3
    words.extend([
        0x7D88_0000,                        // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                        // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | (inner.len() as u32), // s_cbranch_execz
    ]);
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(v_mov_k(2, 0));
    words.extend(ds_enc_w(0x36, 16, 0, 2, 0, 0, 8)); // v8 = lds[16]
    words.push(v_lshlrev_k(7, 2, 0));
    words.push(0x4A0E_0EFF);
    words.push(256); // v_add_nc_u32 v7, 256, v7
    words.extend(buffer_store_uav(8, 7));

    let native = native_lds64(&words, 1);
    // Default (`VICTORY_LDS_ANALYZE` unset) preserves legacy `lds_meetings` refusal.
    {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let default_low = super::lds::with_lds_analyze(false, || {
            lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
        })
        .expect("default lower");
        lower::TEST_HOST_WAVE.set(was);
        assert_eq!(default_low.wave_size, Some(64));
    }
    for &(active, secret) in &[(48u32, 0xCAFE_1234u32), (64, 0xABCD_5678), (12, 0x9988_7766)] {
        let Some(out) = run_wave32_lds_on_hardware("lds_disjoint_ranges", &native, [active, secret], 128) else {
            return;
        };
        for tid in 0..64u32 {
            let expected_branch = if tid < active { 50 + tid } else { 0 };
            assert_eq!(out[tid as usize], expected_branch, "tid={tid}, active={active}");
            assert_eq!(out[(64 + tid) as usize], secret, "post-barrier tid={tid}, active={active}");
        }
    }
}

/// Refinement A hardware GPU test with dual-offset `ds_write2_b32`/`ds_read2_b32` and
/// 128-bit `ds_write_b128`/`ds_read_b128` inside a divergent branch across both halves.
#[test]
fn lds_dual_and_b128_disjoint_execute_wave32_on_hardware() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    let v_add_k = |d: u8, k: u8, s: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };
    let v_add_vv = |d: u8, a: u8, b: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    };

    // Init all: lds[tid * 4] = tid + 10 (fills [0..256)).
    // Branch (v0 < s0):
    //   ds_write2_b32 off0=64 (256), off1=65 (260), data0=v3(=11), data1=v4(=22) -> [256, 264)
    //   ds_read2_b32 v[8:9], addr=0, off0=2 (8), off1=3 (12) -> [8, 16) (= 12, 13)
    //   ds_write_b128 addr=0+272, v[10:13] (= 1, 2, 3, 4) -> [272, 288)
    //   ds_read_b128 v[12:15], addr=0+16 (= 14, 15, 16, 17) -> [16, 32)
    //   uav[tid] = v8 + v9 + v12 + v15 = 12 + 13 + 14 + 17 = 56
    // After branch: uav[64 + tid] = lds[256] + lds[260] + lds[272] + lds[284] = 11 + 22 + 1 + 4 = 38.
    let mut inner = vec![
        v_mov_k(2, 0),
        v_mov_k(3, 11),
        v_mov_k(4, 22),
        v_mov_k(10, 1),
        v_mov_k(11, 2),
        v_mov_k(12, 3),
        v_mov_k(13, 4),
    ];
    inner.extend(ds_enc_w(0x0e, 64, 65, 2, 3, 4, 0)); // ds_write2_b32
    inner.extend(ds_enc_w(0x37, 2, 3, 2, 0, 0, 8)); // ds_read2_b32 -> v[8:9]
    inner.extend(ds_enc_w(0xdf, 272u16 as u8, (272u16 >> 8) as u8, 2, 10, 0, 0)); // ds_write_b128
    inner.extend(ds_enc_w(0xff, 16, 0, 2, 0, 0, 12)); // ds_read_b128 -> v[12:15]
    inner.push(v_add_vv(6, 8, 9));
    inner.push(v_add_vv(6, 6, 12));
    inner.push(v_add_vv(6, 6, 15));
    inner.push(v_lshlrev_k(7, 2, 0));
    inner.extend(buffer_store_uav(6, 7));

    let mut words = vec![v_lshlrev_k(2, 2, 0), v_add_k(3, 10, 0)];
    words.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0));
    words.extend([
        0x7D88_0000,
        0xBE8C_246A,
        0xBF88_0000 | (inner.len() as u32),
    ]);
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C);
    words.push(v_mov_k(2, 0));
    words.extend(ds_enc_w(0x37, 64, 65, 2, 0, 0, 8)); // v[8:9] = [11, 22]
    words.extend(ds_enc_w(0xff, 272u16 as u8, (272u16 >> 8) as u8, 2, 0, 0, 12)); // v[12:15] = [1, 2, 3, 4]
    words.push(v_add_vv(6, 8, 9));
    words.push(v_add_vv(6, 6, 12));
    words.push(v_add_vv(6, 6, 15));
    words.push(v_lshlrev_k(7, 2, 0));
    words.push(0x4A0E_0EFF);
    words.push(256);
    words.extend(buffer_store_uav(6, 7));

    let native = native_lds64(&words, 2);
    let Some(out) = run_wave32_lds_on_hardware("lds_dual_and_b128_disjoint", &native, [44, 0], 128) else {
        return;
    };
    for tid in 0..64u32 {
        assert_eq!(out[tid as usize], if tid < 44 { 56 } else { 0 }, "tid={tid}");
        assert_eq!(out[(64 + tid) as usize], 38, "post tid={tid}");
    }
}

/// Refinement B hardware GPU test: lane-private 8-byte struct (`tid * 8 + 0`, `tid * 8 + 4`)
/// with a returning atomic `ds_add_rtn_u32` and private read/write inside a divergent branch
/// on hardware D3D12, compared against exact Wave64 results.
#[test]
fn lds_lane_private_with_rtn_atomic_executes_wave32_on_hardware() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };
    let v_add_lit = |d: u8, lit: u32, s: u8| {
        [
            0x4A00_00FF | (u32::from(d) << 17) | (u32::from(s) << 9),
            lit,
        ]
    };
    let v_add_vv = |d: u8, a: u8, b: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(b) << 9) | (256 + u32::from(a))
    };
    let v_mul24_k = |d: u8, k: u8, s: u8| {
        0x1600_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };

    // Init all: lds[tid * 8 + 0] = 100 + tid, lds[tid * 8 + 4] = 200 + tid * 3.
    // Inside if (v0 < s0):
    //   old = ds_add_rtn_u32(tid * 8 + 0, 50)
    //   b   = ds_read_b32(tid * 8 + 4)
    //   ds_write_b32(tid * 8 + 4, old + b)
    //   uav[tid] = old
    // After branch (all):
    //   uav[64 + tid]  = lds[tid * 8 + 0]
    //   uav[128 + tid] = lds[tid * 8 + 4]
    let mut inner = vec![v_lshlrev_k(2, 3, 0), v_mov_k(3, 50)];
    inner.extend(ds_enc_w(0x20, 0, 0, 2, 3, 0, 4)); // v4 = ds_add_rtn_u32
    inner.extend(ds_enc_w(0x36, 4, 0, 2, 0, 0, 5)); // v5 = lds[tid*8 + 4]
    inner.push(v_add_vv(6, 4, 5));
    inner.extend(ds_enc_w(0x0d, 4, 0, 2, 6, 0, 0)); // lds[tid*8 + 4] = old + b
    inner.push(v_lshlrev_k(7, 2, 0));
    inner.extend(buffer_store_uav(4, 7));

    let mut words = vec![v_lshlrev_k(2, 3, 0)];
    words.extend(v_add_lit(3, 100, 0));
    words.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0));
    words.push(v_mul24_k(4, 3, 0));
    words.extend(v_add_lit(4, 200, 4));
    words.extend(ds_enc_w(0x0d, 4, 0, 2, 4, 0, 0));
    words.extend([
        0x7D88_0000,
        0xBE8C_246A,
        0xBF88_0000 | (inner.len() as u32),
    ]);
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C);
    words.push(v_lshlrev_k(2, 3, 0));
    words.extend(ds_enc_w(0x36, 0, 0, 2, 0, 0, 8));
    words.extend(ds_enc_w(0x36, 4, 0, 2, 0, 0, 9));
    words.push(v_lshlrev_k(7, 2, 0));
    words.extend(v_add_lit(7, 256, 7));
    words.extend(buffer_store_uav(8, 7));
    words.push(v_lshlrev_k(7, 2, 0));
    words.extend(v_add_lit(7, 512, 7));
    words.extend(buffer_store_uav(9, 7));

    let native = native_lds64(&words, 2);
    for &active in &[40u32, 64] {
        let Some(out) = run_wave32_lds_on_hardware("lds_lane_private_rtn_atomic", &native, [active, 0], 192) else {
            return;
        };
        for tid in 0..64u32 {
            let active_lane = tid < active;
            let expected_old = if active_lane { 100 + tid } else { 0 };
            let expected_slot0 = if active_lane { 150 + tid } else { 100 + tid };
            let expected_slot1 = if active_lane {
                300 + 4 * tid
            } else {
                200 + 3 * tid
            };
            assert_eq!(out[tid as usize], expected_old, "old tid={tid}");
            assert_eq!(out[(64 + tid) as usize], expected_slot0, "slot0 tid={tid}");
            assert_eq!(out[(128 + tid) as usize], expected_slot1, "slot1 tid={tid}");
        }
    }
}

/// Negative Wave64 hardware test: when a divergent region contains a returning atomic at a
/// shared uniform address, lowering keeps `WaveSize(64)` and does NOT unsafely lower to 32.
#[test]
fn lds_shared_returning_atomic_stays_wave64() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let mut inner = vec![v_mov_k(2, 0), v_mov_k(3, 1)];
    inner.extend(ds_enc_w(0x20, 0, 0, 2, 3, 0, 4));
    inner.extend([0x38u32 << 26 | 0x1Cu32 << 18, 0x80u32 << 24 | 2u32 << 16 | (4 << 8)]);
    let mut words = vec![
        0x7D88_0000,
        0xBE8C_246A,
        0xBF88_0000 | (inner.len() as u32),
    ];
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C);
    let native = native_lds64(&words, 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let low = super::lds::with_lds_analyze(true, || {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    })
    .expect("lower");
    lower::TEST_HOST_WAVE.set(was);
    assert_eq!(low.wave_size, Some(64));
}

/// Negative end-to-end test documenting the write-only exception:
/// in a 64-lane group inside `if (v0 < s0)`, `lds[(tid & 31) * 4] = 1` followed
/// by `lds[((tid + 1) & 31) * 4] = 2`, then a barrier and read of `lds[0]`.
/// `VICTORY_LDS_ANALYZE=1` refuses these unresolved writes (`WaveSize(64)`) so
/// the two 32-lane host halves cannot invert store order; `VICTORY_LDS_WRITE_ONLY_OK=1`
/// explicitly opts into the legacy write-only shortcut (`WaveSize(32)`).
#[test]
fn lds_unresolved_write_only_refused_under_analyze_and_allowed_under_write_only_ok() {
    let v_mov_k = |d: u8, k: u8| 0x7E00_0200 | (u32::from(d) << 17) | u32::from(128 + k);
    let v_and_kv = |d: u8, k: u8, s: u8| {
        0x3600_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };
    let v_add_kv = |d: u8, k: u8, s: u8| {
        0x4A00_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + k)
    };
    let v_lshlrev_k = |d: u8, sh: u8, s: u8| {
        0x3400_0000 | (u32::from(d) << 17) | (u32::from(s) << 9) | u32::from(128 + sh)
    };

    let mut inner = vec![
        v_and_kv(2, 31, 0),    // v2 = tid & 31
        v_lshlrev_k(2, 2, 2),  // v2 = (tid & 31) * 4
        v_mov_k(3, 1),
        v_add_kv(4, 1, 0),     // v4 = tid + 1
        v_and_kv(4, 31, 4),    // v4 = (tid + 1) & 31
        v_lshlrev_k(4, 2, 4),  // v4 = ((tid + 1) & 31) * 4
        v_mov_k(5, 2),
    ];
    inner.extend(ds_enc_w(0x0d, 0, 0, 2, 3, 0, 0)); // lds[(tid & 31) * 4] = 1
    inner.extend(ds_enc_w(0x0d, 0, 0, 4, 5, 0, 0)); // lds[((tid + 1) & 31) * 4] = 2

    let mut words = vec![
        0x7D88_0000,                        // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                        // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | (inner.len() as u32), // s_cbranch_execz
    ];
    words.extend_from_slice(&inner);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(0xBF8A_0000); // s_barrier
    words.push(v_mov_k(2, 0));
    words.extend(ds_enc_w(0x36, 0, 0, 2, 0, 0, 6)); // v6 = lds[0]
    words.push(v_lshlrev_k(7, 2, 0));
    words.extend(buffer_store_uav(6, 7));

    let native = native_lds64(&words, 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lower_mode = |analyze_on: bool, write_only_ok: bool| {
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let out = super::lds::with_lds_analyze(analyze_on, || {
            super::lds::with_lds_write_only_ok(write_only_ok, || {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
            })
        })
        .expect("lower");
        lower::TEST_HOST_WAVE.set(was);
        out
    };

    // 1. Default (`VICTORY_LDS_ANALYZE=0`): keeps legacy `lds_meetings` decision (Wave32).
    assert_eq!(lower_mode(false, false).wave_size, Some(32));
    // 2. Strict analysis (`VICTORY_LDS_ANALYZE=1`, `VICTORY_LDS_WRITE_ONLY_OK=0`): refuses (Wave64).
    assert_eq!(lower_mode(true, false).wave_size, Some(64));
    // 3. Explicit override (`VICTORY_LDS_ANALYZE=1`, `VICTORY_LDS_WRITE_ONLY_OK=1`): lowers to Wave32
    //    and validates/executes on D3D12 hardware or WARP (either 1 or 2 is observed depending on half order).
    let low = lower_mode(true, true);
    assert_eq!(low.wave_size, Some(32));
    #[cfg(not(windows))]
    let _ = (low, res);
    #[cfg(windows)]
    {
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = low.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: low.dxil,
            user_data: low.user_data,
            samplers: low.samplers,
            static_samplers: Vec::new(),
            root_cbvs: low.root_cbvs,
            root_srvs: low.root_srvs,
            root_uavs: low.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: low.half_views,
            constant_windows: low.constant_windows,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let host = match Host::new(false).or_else(|_| Host::new(true)) {
            Ok(h) => h,
            Err(_) => return,
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            return;
        };
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = 64;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch");
        assert!(
            out[0].iter().all(|&w| w == 1 || w == 2),
            "expected write-only override to read 1 or 2, got {:?}",
            &out[0][..8]
        );
    }
}

/// A register-index waterfall as the console compiler writes one for a
/// per-lane `v[3 + index]`: `v3..v10` hold `k * 1000 + thread id`, the index
/// is `(thread id >> 2) & 7`, and the loop reads one index left
/// (`v_readfirstlane_b32 s38, v28`), runs the lanes holding it with
/// `m0 = s38` and `v_movrels_b32 v31, v3`, drops them, and loops while any
/// lane is left. Every lane stores `v31`: `index * 1000 + thread id`.
/// `with_swizzle` asks for console lanes as well (so the program runs in
/// halves); `after` is put after the loop, `body` before the loop's
/// `s_xor_b64`.
fn index_waterfall(with_swizzle: bool, body: &[u32], after: &[u32]) -> Vec<u32> {
    let mut w = Vec::new();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    if with_swizzle {
        w.extend([
            0xD8D4_80E4,
            0x0100_0000, // ds_swizzle_b32 v1, v0 quad_perm:[0,1,2,3]
        ]);
    }
    for k in 0..8u32 {
        // v_add_nc_u32 v(3 + k), k * 1000, v0
        w.extend([0x4A00_00FF | (3 + k) << 17, k * 1000]);
    }
    w.extend([
        0x2C38_0082, // v_lshrrev_b32 v28, 2, v0
        0x3638_3887, // v_and_b32 v28, 7, v28
        0xBEA4_047E, // s_mov_b64 s[36:37], exec
    ]);
    let looped = [
        &[
            0x7E4C_051C, // v_readfirstlane_b32 s38, v28
            0x7D84_3826, // v_cmp_eq_u32 vcc, s38, v28
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBEFC_0326, // s_mov_b32 m0, s38
            0x7E3E_8703, // v_movrels_b32 v31, v3
        ][..],
        body,
        &[0x89FE_067E], // s_xor_b64 exec, exec, s[6:7]
    ]
    .concat();
    let back = -(looped.len() as i32 + 1);
    w.extend(&looped);
    w.push(0xBF89_0000 | (back as u32 & 0xFFFF)); // s_cbranch_execnz (the read)
    w.push(0xBEFE_0424); // s_mov_b64 exec, s[36:37]
    w.extend(after);
    w.extend([0xE070_1000, 0x8002_1F10]); // store v31 through s[8:11]
    w
}

#[test]
fn a_register_index_waterfall_runs_locally_in_each_half() {
    let width = |words: &[u32], threads| {
        let mut native = native_of(words, true, threads);
        native.vgprs = 32;
        let p = ir::build(&native.code, true, native.vgprs).unwrap();
        lowered_counted(&native, &p, &FxHashSet::default(), 32, false).map(|(_, width)| width)
    };
    for threads in [64, 128] {
        assert_eq!(width(&index_waterfall(false, &[], &[]), threads).unwrap(), None);
        assert_eq!(width(&index_waterfall(true, &[], &[]), threads).unwrap(), Some(32));
        for words in [
            index_waterfall(false, &[], &[0x7E3E_0226]), // read s38 after loop
            index_waterfall(false, &[0x8032_8132], &[]), // scalar work inside loop
        ] {
            assert!(!matches!(width(&words, threads), Ok(None)));
        }
    }
}

#[test]
fn packed_wave64_emits_host_dimensions_and_a_wave32_requirement() {
    let mut native = wave_scc_stores(true);
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).unwrap();

    for (guest, host) in [([64, 1, 1], 32), ([32, 4, 1], 64)] {
        let StageIo::Cs(cs) = &mut native.io else { unreachable!() };
        cs.threads = guest;
        let (shader, wave) = super::pack_wave64(&c, &native, &p, &st, &io, &res, 0).unwrap();
        assert_eq!(wave, Some(32));
        let container = crate::Container::parse(&shader.dxil).unwrap();
        let psv = container.part(crate::FourCC::PSV0).unwrap().data;
        let word = |offset| u32::from_le_bytes(psv[offset..offset + 4].try_into().unwrap());
        // The first dword is the runtime info length.
        assert_eq!([word(40), word(44), word(48)], [host, 1, 1]);
        assert_eq!([word(20), word(24)], [32, 32]);
        assert!(matches!(
            super::pack_wave64(&c, &native, &p, &st, &io, &res, shader.dxil.len()),
            Err(ShaderError::Unsupported { what: super::PACKED_TOO_BIG, .. })
        ));
    }

    let StageIo::Cs(cs) = &mut native.io else { unreachable!() };
    cs.threads = [48, 1, 1];
    assert!(matches!(
        super::pack_wave64(&c, &native, &p, &st, &io, &res, 0),
        Err(ShaderError::Unsupported { what: lower::PACKED_UNSUPPORTED, .. })
    ));
}

#[test]
fn a_non_wave_refusal_replaces_a_generic_wave_error() {
    let wave = || ShaderError::Unsupported { offset: 0, what: super::HOST_WAVE_TOO_WIDE };
    let real = || ShaderError::Unsupported { offset: 64, what: "s_memtime" };
    let refusals = super::Refusals::default();
    refusals.retried(&Err::<(), _>(ShaderError::Unsupported { offset: 16, what: lower::LANE_MASK }));
    assert_eq!(refusals.reported(Err::<(), _>(wave())), Err(wave()));
    refusals.retried(&Err::<(), _>(real()));
    assert_eq!(refusals.reported(Err::<(), _>(wave())), Err(real()));
}

const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x8002_0010 | (vdata as u32) << 8]
}

fn emit_reduction_body(w: &mut Vec<u32>, op: u32, ident: u32) {
    let vop2 = |word: u32| word & !(0x3F << 25) | op << 25;
    w.extend([
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
    ]);
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([
            vop2(0x0602_02FA),
            0xFF00_0001 | control << 8, // op v1, v1, v1 row_xmask
        ]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // op v1, v2, v1
        0xD760_000E,
        0x0001_4101,       // v_readlane_b32 s14, v1, 32
        vop2(0x0602_020E), // op v1, s14, v1
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
}

fn counted_in_halves() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7E1E_0202, // v_mov_b32 v15, s2
        0x341E_1E8B, // v_lshlrev_b32 v15, 11, v15
        0x4A20_1F10, // v_add_nc_u32 v16, v16, v15
        0x4A10_0081, // v_add_nc_u32 v8, 1, v0
        0x4A06_0081, // v_add_nc_u32 v3, 1, v0
    ]);
    emit_reduction_body(&mut w, 0x25, 0x80); // v_add_nc_u32, 0: the sum in s15
    w.extend([
        0x7E0E_020F, // v_mov_b32 v7, s15
        0xBE9A_107E, // s_bcnt1_i32_b64 s26, exec
        0x7E02_021A, // v_mov_b32 v1, s26
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7E04_0214, // v_mov_b32 v2, s20
        0x7E2C_0215, // v_mov_b32 v22, s21
        0x7E0C_0508, // v_readfirstlane_b32 s6, v8
        0x7E08_0206, // v_mov_b32 v4, s6
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xD834_0000,
        0x0000_0805, // ds_write_b32 v5, v8
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x2C12_0081, // v_lshrrev_b32 v9, 1, v0
        0x3412_1282, // v_lshlrev_b32 v9, 2, v9
        0xD8D8_0000,
        0x0A00_0009, // ds_read_b32 v10, v9
        S_WAITCNT_LGKM,
        0x7E24_02FF,
        0x0000_1000, // v_mov_b32 v18, 0x1000
        0x7E26_0281, // v_mov_b32 v19, 1
        0x7E18_0280, // v_mov_b32 v12, 0
        0x7E1A_0280, // v_mov_b32 v13, 0
        0x361C_0087, // v_and_b32 v14, 7, v0
        0xBEA4_047E, // s_mov_b64 s[36:37], exec
        0xBF82_0005, // s_branch (the test)
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0
        0x4A1A_1A06, // v_add_nc_u32 v13, s6, v13
        0x4A18_1881, // v_add_nc_u32 v12, 1, v12
        0xE0C8_1000,
        0x8002_1312, // buffer_atomic_add v19, v18, s[8:11], 0 offen
        0x7D82_1D0C, // v_cmp_lt_u32 vcc, v12, v14
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        0xBF89_FFF8, // s_cbranch_execnz (the body)
        0xBEFE_0424, // s_mov_b64 exec, s[36:37]
    ]);
    for (vdata, slot) in [
        (1, 0),
        (2, 1),
        (22, 2),
        (4, 3),
        (10, 4),
        (7, 5),
        (13, 6),
        (12, 7),
    ] {
        w.extend(store(vdata, 4 * slot));
    }
    w
}

/// A builder-style compute program with a spilled descriptor table at dword 16.
fn native_with_dispatch_count(body: &[u32], wave64: bool, threads: u32, lds: bool) -> NativeProgram {
    let mut n = native_of(&[], wave64, threads);
    let mut words = vec![
        0x8701_FF01, 0x0000_00FF, // s_and_b32 s1, s1, 0xff
        0xF400_0100, 0xFA00_0000, // s_load_dword s4, s[0:1], 0 (the table's base)
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    n.code = words.into_iter().flat_map(u32::to_le_bytes).collect();
    n.vgprs = 32;
    n.io = StageIo::Cs(ComputeIo {
        rsrc2: 2 << 1 | 1 << 7 | u32::from(lds) << 15,
        threads: [threads, 1, 1],
    });
    n.layout.remove(0);
    n.layout[0].user_data = 16;
    n.used[0].user_data = 16;
    n
}

#[test]
fn the_program_counted_in_halves_is_what_its_comments_say() {
    let mut words = counted_in_halves();
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let text: Vec<String> = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect();
    let want = [
        "v_lshlrev_b32 v16, 5, v0",
        "v_mov_b32 v15, s2",
        "v_lshlrev_b32 v15, 11, v15",
        "v_add_nc_u32 v16, v16, v15",
        "v_add_nc_u32 v8, 1, v0",
        "v_add_nc_u32 v3, 1, v0",
        "s_or_saveexec_b64 s[12:13], -1",
        "v_cndmask_b32 v1, 0, v3, s[12:13]",
        "v_add_nc_u32 v1, v1, v1 ",
        "v_add_nc_u32 v1, v1, v1 ",
        "v_add_nc_u32 v1, v1, v1 ",
        "v_add_nc_u32 v1, v1, v1 ",
        "v_permlanex16_b32 v2, v1, 0, 0",
        "v_add_nc_u32 v1, v2, v1",
        "v_readlane_b32 s14, v1, 32",
        "v_add_nc_u32 v1, s14, v1",
        "v_readlane_b32 s15, v1, 0",
        "s_mov_b64 exec, s[12:13]",
        "v_mov_b32 v7, s15",
        "s_bcnt1_i32_b64 s26, exec",
        "v_mov_b32 v1, s26",
        "s_mov_b64 s[20:21], exec",
        "v_mov_b32 v2, s20",
        "v_mov_b32 v22, s21",
        "v_readfirstlane_b32 s6, v8",
        "v_mov_b32 v4, s6",
        "v_lshlrev_b32 v5, 2, v0",
        "ds_write_b32 v5, v8",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_lshrrev_b32 v9, 1, v0",
        "v_lshlrev_b32 v9, 2, v9",
        "ds_read_b32 v10, v9",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32 v18, lit(0x00001000)",
        "v_mov_b32 v19, 1",
        "v_mov_b32 v12, 0",
        "v_mov_b32 v13, 0",
        "v_and_b32 v14, 7, v0",
        "s_mov_b64 s[36:37], exec",
        "s_branch",
        "v_readfirstlane_b32 s6, v0",
        "v_add_nc_u32 v13, s6, v13",
        "v_add_nc_u32 v12, 1, v12",
        "buffer_atomic_add v19, v18, s[8:11], 0 offen",
        "v_cmp_lt_u32 vcc, v12, v14",
        "s_and_b64 exec, exec, vcc",
        "s_cbranch_execnz",
        "s_mov_b64 exec, s[36:37]",
    ];
    for (n, want) in want.iter().enumerate() {
        let got = &text[n];
        assert!(got.starts_with(want), "{n}: {got:?}, not {want:?}");
    }
}

#[test]
fn a_program_with_barriers_keeps_the_lanes_past_a_count_out_of_exec() {
    let native = native_with_dispatch_count(&counted_in_halves(), true, 64, true);
    let p = crate::spill::build(&native).unwrap();
    let shader = emit_on_wave32(&native, &p).expect("wave64 with a partial group on a wave32 host");
    assert_eq!(
        shader.user_data.iter().find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
            .map(|u| (u.slot, u.dword)),
        Some((0, 64))
    );

    let native = native_with_dispatch_count(&[0xBF8A_0000, 0xE070_0000, 0x8002_0000], false, 32, false);
    let p = crate::spill::build(&native).unwrap();
    let shader = emit_on_wave32(&native, &p).expect("wave32 with a group barrier");
    assert!(shader.user_data.iter().any(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X)));
}

#[test]
fn a_first_lane_read_of_mac_requires_an_alike_old_destination() {
    for mac in [0x3E04_0AF4, 0x5604_0AF4] { // v_mac/v_fmac_f32 v2, 2.0, v5
        for (initial, expected) in [
            (0x7E04_02F4, None),     // v_mov_b32 v2, 2.0
            (0x7E04_0D00, Some(32)), // v_cvt_f32_u32 v2, v0
        ] {
            let native = native_of(&[
                0x3402_0082, // v_lshlrev_b32 v1, 2, v0
                0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
                0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
                initial,
                0x7E0A_02F4, // v_mov_b32 v5, 2.0
                mac,
                0x7E20_0502, // v_readfirstlane_b32 s16, v2
                0x7E04_0210, // v_mov_b32 v2, s16
                0xE070_1000, 0x8002_0201, // store v2 at v1
                0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            ], true, 64);
            let p = ir::build(&native.code, true, native.vgprs).unwrap();
            let (_, width) = lowered_counted(&native, &p, &FxHashSet::default(), 32, false).unwrap();
            assert_eq!(width, expected);
        }
    }
}

/// Three ballot counts in code every lane runs: a console wave of 64 split into two host
/// waves exchanges each count. With `VICTORY_SHADER_EXCHANGE_BANKS` the exchanges alternate
/// between scratch banks and drop the completions a later publication covers; unset and
/// `0` give the same module.
#[test]
fn exchange_banks_drop_covered_completions_and_nothing_when_off() {
    let native = native_of(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7d88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xbe90_106a, // s_bcnt1_i32_b64 s16, vcc
        0x7d88_0001, // v_cmp_gt_u32 vcc, s1, v0
        0xbe91_106a, // s_bcnt1_i32_b64 s17, vcc
        0x7d88_0002, // v_cmp_gt_u32 vcc, s2, v0
        0xbe92_106a, // s_bcnt1_i32_b64 s18, vcc
        0x7e04_0210, // v_mov_b32 v2, s16
        0xe070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0x7e04_0211, // v_mov_b32 v2, s17
        0xe070_1004, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen offset:4
        0x7e04_0212, // v_mov_b32 v2, s18
        0xe070_1008, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen offset:8
    ], true, 64);
    let (unset, unset_lds, unset_dxil, _) = lower_split_banked(&native, None);
    let (off, _, off_dxil, off_m) = lower_split_banked(&native, Some(0));
    let (on, on_lds, _, on_m) = lower_split_banked(&native, Some(3));
    assert_eq!((unset, &unset_dxil), (off, &off_dxil));
    assert!(on < off, "banked {on} vs {off} barriers");
    assert_eq!(on_lds, unset_lds - 2 + 3 * 64, "three banks of one dword per lane");
    // The layout: without banks a host wave's lanes all store to the dword of their half
    // (console lane >> 5); with them each lane stores to its own dword, the single-writer
    // model the banks are proved in.
    use super::bitcode::Bin;
    let (off_lanes, on_lanes) = (off_m.lds_store_lanes(), on_m.lds_store_lanes());
    // (the other LDS store is the wave ticket's)
    let count = |lanes: &[Option<(Bin, i64)>], lane| lanes.iter().filter(|l| **l == Some(lane)).count();
    assert_eq!(count(&off_lanes, (Bin::LShr, 5)), 3, "{off_lanes:?}");
    assert_eq!(count(&on_lanes, (Bin::And, 63)), 3, "{on_lanes:?}");
    assert_eq!(off_lanes.len(), on_lanes.len());
    assert_eq!(count(&on_lanes, (Bin::LShr, 5)), 0, "{on_lanes:?}");
}

/// One wave64 split into host waves: (barriers, LDS dwords, DXIL, module) with
/// `VICTORY_SHADER_EXCHANGE_BANKS` = `banks`.
fn lower_split_banked(native: &NativeProgram, banks: Option<u32>) -> (u32, u32, Vec<u8>, super::bitcode::Module) {
    use super::bitcode::xcl_banks::TEST_EXCHANGE_BANKS;
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure_wide(&p, &FxHashSet::default()).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    let was = TEST_EXCHANGE_BANKS.replace(banks);
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower_counted(&lower::Parts {
        native, p: &p, st: &st, io: &io, res: &res,
        inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0,
    }, false);
    lower::TEST_HOST_WAVE.set(wave);
    TEST_EXCHANGE_BANKS.set(was);
    let lowered = lowered.unwrap();
    assert_eq!(lowered.wave_size, Some(32));
    let barrier = super::census::KINDS.iter().position(|k| *k == "barrier").unwrap();
    (lowered.module.census().counts[barrier], lowered.lds_dwords, lowered.dxil, lowered.module)
}

/// The three ballot counts of `exchange_banks_drop_covered_completions_and_nothing_when_off`
/// under `VICTORY_SHADER_WAVE32_LDS_V2` (W12-220): the barriers of
/// `VICTORY_SHADER_EXCHANGE_BANKS=1` in the compact banks, 48 dwords past one per lane
/// instead of two more banks of 64.
#[test]
fn wave32_lds_v2_drops_the_banks_completions_in_48_dwords() {
    let native = native_of(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7d88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xbe90_106a, // s_bcnt1_i32_b64 s16, vcc
        0x7d88_0001, // v_cmp_gt_u32 vcc, s1, v0
        0xbe91_106a, // s_bcnt1_i32_b64 s17, vcc
        0x7d88_0002, // v_cmp_gt_u32 vcc, s2, v0
        0xbe92_106a, // s_bcnt1_i32_b64 s18, vcc
        0x7e04_0210, // v_mov_b32 v2, s16
        0xe070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0x7e04_0211, // v_mov_b32 v2, s17
        0xe070_1004, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen offset:4
        0x7e04_0212, // v_mov_b32 v2, s18
        0xe070_1008, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen offset:8
    ], true, 64);
    let (off, off_lds, off_dxil, _) = lower_split_banked(&native, None);
    let (banks, _, _, _) = lower_split_banked(&native, Some(3));
    let lds_v2 = |on| super::wave32_lds_v2::with(on, || lower_split_banked(&native, None));
    let (on, on_lds, on_dxil, _) = lds_v2(true);
    let (again, _, again_dxil, _) = lds_v2(false);
    assert_eq!((again, &again_dxil), (off, &off_dxil), "off is the lowering without the switch");
    assert!(on < off, "compact banks {on} vs {off} barriers");
    assert_eq!(on, banks, "the barriers of three banks");
    assert_eq!(on_lds, off_lds - 2 + 64 + 48, "one dword per lane and three banks of 16");
    assert!(on_dxil != off_dxil);
}

/// A split wave64 whose only cross-half access is a raw `v_readlane_b32`: the compact banks
/// remove nothing either, so the lowering is the one without the switch, byte for byte.
#[test]
fn wave32_lds_v2_that_removes_nothing_leaves_the_lowering_as_off() {
    let native = native_of(&[
        0xD760_0010, 0x0201_4700, // v_readlane_b32 s16, v0, 35
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0210, // v_mov_b32 v2, s16
        0xe070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ], true, 64);
    let (off, off_lds, off_dxil, _) = lower_split_banked(&native, None);
    let (on, on_lds, on_dxil, _) =
        super::wave32_lds_v2::with(true, || lower_split_banked(&native, None));
    assert_eq!((on, on_lds), (off, off_lds));
    assert!(on_dxil == off_dxil, "DXIL differs on refusal");
}

/// A split wave64 whose only cross-half access is a raw `v_readlane_b32`: the banks remove
/// nothing, so the lowering is the one without them, byte for byte (LDS size and the wave
/// ticket's address included).
#[test]
fn exchange_banks_that_remove_nothing_leave_the_lowering_as_off() {
    let native = native_of(&[
        0xD760_0010, 0x0201_4700, // v_readlane_b32 s16, v0, 35
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0210, // v_mov_b32 v2, s16
        0xe070_1000, 0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ], true, 64);
    let (off, off_lds, off_dxil, _) = lower_split_banked(&native, Some(0));
    let (on, on_lds, on_dxil, _) = lower_split_banked(&native, Some(3));
    assert!(off >= 2, "the lane read goes through the scratch ({off} barriers)");
    assert_eq!((on, on_lds), (off, off_lds));
    assert!(on_dxil == off_dxil, "DXIL differs on refusal");
}
