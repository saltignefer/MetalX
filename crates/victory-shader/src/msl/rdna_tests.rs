//! The printer on modules the real pipeline makes from RDNA2 machine code (decode,
//! structure, resources, lowering): wave32 compute programs as the console runs them,
//! offered to the printer by the emitter itself while [`super::capture`] runs.

use super::{Binding, Kernel, Location, Root, capture};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

const S_ENDPGM: u32 = 0xBF81_0000;

fn root(root: RootType, sgprs: u32, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    }
}

/// A wave32 program of 32 threads with `lds` bytes of LDS, 4 root constants in s0..s3 and a
/// raw UAV table in s4 whose descriptor it loads to s[8:11], then `body`.
fn program(body: &[u32], lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            root(RootType::Constants, 4, 0, 0),
            root(RootType::Table, 1, 4, 1),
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
            rsrc2: 5 << 1 | (lds / 512) << 15,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

/// The kernel the emitter offered for `native`, and its source over a layout with every
/// root it reads.
fn direct(native: &NativeProgram) -> (Kernel, String) {
    let (lowered, offered) = capture(|| crate::emit::lower_compute_module(native));
    let (_, wave) = lowered.unwrap_or_else(|e| panic!("lowering: {e}"));
    assert!(matches!(wave, None | Some(32)), "wave {wave:?}");
    let kernel = offered
        .into_iter()
        .last()
        .expect("the emitter offers the compute module")
        .1
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(kernel.threads, [32, 1, 1]);
    let mut at = 64;
    let layout: Vec<Location> = kernel
        .roots()
        .iter()
        .map(|&r| {
            let binding = match r {
                Root::UserData => {
                    return Location {
                        binding: Binding::UserData,
                        offset: 0,
                    };
                }
                Root::Cbv(n) => Binding::RootCbv(n),
                Root::Srv(n) => Binding::RootSrv(n),
                Root::Uav(n) => Binding::RootUav(n),
                Root::StaticSamplers => Binding::StaticSamplers,
            };
            at += 8;
            Location {
                binding,
                offset: at - 8,
            }
        })
        .collect();
    let source = kernel.source(&layout, super::MathMode::Safe).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        source.matches('{').count(),
        source.matches('}').count(),
        "balanced braces:\n{source}"
    );
    (kernel, source)
}

/// Integer and float ALU on the thread ID and a root constant, stored through the table
/// view at the thread's dword.
#[test]
fn alu_through_a_table_uav() {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3606_00BE, // v_and_b32 v3, 62, v0
        0x4A06_0600, // v_add_nc_u32 v3, s0, v3
        0x7E04_0300, // v_mov_b32 v2, v0
        0x1008_04FF,
        0x4040_0000, // v_mul_f32 v4, 3.0, v2
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
        0xE070_1004,
        0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen offset:4
    ];
    let (kernel, s) = direct(&program(&body, 0));
    assert!(
        kernel.roots().contains(&Root::UserData),
        "{:?}",
        kernel.roots()
    );
    for want in [
        "VM_UD_OFF",
        "vm_heap_buf(res, ",
        "vm_st(vm_b, ",
        "as_type<float>(0x40400000u)",
        " * ",
        " + ",
    ] {
        assert!(s.contains(want), "{want}:\n{s}");
    }
}

/// LDS, a group barrier, a first-lane read and a store under an EXEC branch: each lane
/// writes its ID, reads its neighbour's after the barrier, adds lane 0's ID and stores the
/// sum if its ID is below s0.
#[test]
fn lds_barrier_wave_op_and_exec_branch() {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xBF8A_0000, // s_barrier
        0x3A04_0081, // v_xor_b32 v2, 1, v0
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2
        0xD8D8_0000,
        0x0300_0002, // ds_read_b32 v3, v2
        0x7E0E_0500, // v_readfirstlane_b32 s7, v0
        0x4A06_0607, // v_add_nc_u32 v3, s7, v3
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBF88_0002, // s_cbranch_execz over the store
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
    ];
    let (_, s) = direct(&program(&body, 512));
    for want in [
        "threadgroup uint vm_g",
        "threadgroup_barrier(",
        "simd_",
        "if (",
        "vm_st(vm_b, ",
    ] {
        assert!(s.contains(want), "{want}:\n{s}");
    }
}

/// Two scalar loops sharing one latch (`lower_tests::loops_sharing_a_latch`, here as a
/// wave32 program): structured loops with an exit out of both.
#[test]
fn nested_scalar_loops_with_a_shared_latch() {
    let words = [
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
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
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [32, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        float_mode: None,
    };
    let (kernel, s) = direct(&native);
    assert!(
        kernel.roots().is_empty() || kernel.roots() == [Root::UserData],
        "{:?}",
        kernel.roots()
    );
    for want in ["while (true) {", "continue;", "threadgroup uint vm_g"] {
        assert!(s.contains(want), "{want}:\n{s}");
    }
}
