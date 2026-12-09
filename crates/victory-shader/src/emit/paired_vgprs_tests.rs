//! `VICTORY_WAVE64_PAIRED_VGPR_CAP` ([`super::paired_vgprs`]): the live-VGPR estimate, the
//! cap's spill cliff, and the form a digest-listed program takes under it.

use super::paired_vgprs::{
    DEFAULT_CAP, HEADROOM, TEST_CAP, initialized, live, parse, under_cap,
};
use super::{
    HostShader, Paired, PairedCost, TEST_PAIRED, TEST_PAIRED_COST, TEST_PAIRED_DIGESTS, lower,
};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, FourCC, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A wave64 compute program of 128 threads declaring `vgprs`: each lane writes its thread ID
/// to LDS; after a group barrier the lanes below s0 add lane 43's ID to the dword of their
/// partner a console wave away and store it to the UAV in s[8:11]. It uses v0..v3, at most
/// three live at once (v3 is first written inside the lane branch).
fn program(vgprs: u16) -> NativeProgram {
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xBF8A_0000, // s_barrier
        0x3A04_00C0, // v_xor_b32 v2, 64, v0
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2
        0xD760_0007,
        256 | (128 + 43) << 9, // v_readlane_b32 s7, v0, 43
        0x7D88_0000,           // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,           // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0005,           // s_cbranch_execz to the restore
        0xD8D8_0000,
        0x0300_0002, // ds_read_b32 v3, v2
        0x4A06_0607, // v_add_nc_u32 v3, s7, v3
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        S_ENDPGM,
    ];
    let root = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs,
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
            rsrc2: 5 << 1 | 1 << 15,
            threads: [128, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

/// The thread group's width the host is given for `native` (64 paired, 128 otherwise), with
/// its digest explicitly listed, on a host of 32-lane waves, under `cost` and `cap`.
fn group_width(native: &NativeProgram, cost: PairedCost, cap: Option<u32>) -> u32 {
    width(native, cost, cap, true)
}

/// [`group_width`], with the digest listed or not (`listed`).
fn width(native: &NativeProgram, cost: PairedCost, cap: Option<u32>, listed: bool) -> u32 {
    let digest = [0xab; 16];
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    let mut bytes = crate::dxbc::build(&[]);
    bytes[4..20].copy_from_slice(&digest);
    let c = Container::parse(&bytes).unwrap();
    let saved = (
        lower::TEST_HOST_WAVE.replace(Some(32)),
        TEST_PAIRED.replace(Some(Paired::Auto)),
        TEST_PAIRED_DIGESTS.replace(Some(if listed { vec![digest] } else { Vec::new() })),
        TEST_PAIRED_COST.replace(Some(cost)),
        TEST_CAP.replace(Some(cap)),
    );
    let shader: Result<HostShader, _> = super::emit(&c, native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(saved.0);
    TEST_PAIRED.set(saved.1);
    TEST_PAIRED_DIGESTS.set(saved.2);
    TEST_PAIRED_COST.set(saved.3);
    TEST_CAP.set(saved.4);
    let shader = shader.expect("translates");
    let c = Container::parse(&shader.dxil).unwrap();
    let psv = c.part(FourCC::PSV0).unwrap().data;
    u32::from_le_bytes(psv[40..44].try_into().unwrap())
}

#[test]
fn cap_values() {
    for off in ["", "0", " ", "off", "-1", "15", "257", "x"] {
        assert_eq!(parse(off), None, "{off:?}");
    }
    assert_eq!(parse("1"), Some(DEFAULT_CAP));
    assert_eq!(parse(" on "), Some(128));
    assert_eq!(parse("96"), Some(96));
    assert_eq!(parse("16"), Some(HEADROOM));
    assert_eq!(parse("256"), Some(256));
}

/// The spill cliff: twice the live VGPRs and the headroom within the cap. ShadowMasks_HairOnly
/// with all 74 declared VGPRs live is over 128 (148 + 16); 56 live is the most under 128.
#[test]
fn cap_is_the_paired_spill_cliff() {
    assert!(!under_cap(DEFAULT_CAP, 74), "HairOnly: 148 + 16 > 128");
    assert!(!under_cap(DEFAULT_CAP, 57), "114 + 16 > 128");
    assert!(under_cap(DEFAULT_CAP, 56), "112 + 16 = 128");
    assert!(under_cap(DEFAULT_CAP, 24), "VecMatMul");
    assert!(under_cap(256, 120));
    assert!(!under_cap(HEADROOM, 1));
    assert!(under_cap(HEADROOM, 0));
}

/// A wave64 compute program of `words` declaring `vgprs`, with `ids` thread ID VGPRs.
fn compute(words: &[u32], vgprs: u16, ids: u32) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (ids - 1) << 11,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

/// The live estimate of `native` under its per-lane form, from the VGPRs its ABI sets.
fn live_in(native: &NativeProgram) -> u16 {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    live(&p, &st, &initialized(&p, native))
}

/// The live estimate of `words` (wave64 compute, `vgprs` declared, thread IDs in v0-v2).
fn live_of(words: &[u32], vgprs: u16) -> u16 {
    live_in(&compute(words, vgprs, 3))
}

/// The estimate counts registers live at once, not the declared count, and leaves out the
/// old destination value of a write every lane that keeps running replaces whole (v3, first
/// written inside the lane branch: lanes outside it never get there).
#[test]
fn live_counts_the_programs_demand_not_its_allocation() {
    for vgprs in [4, 16, 74] {
        assert_eq!(live_in(&program(vgprs)), 3, "{vgprs} declared");
    }
    // never above the declared count
    let native = program(4);
    let mut p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    p.vgprs = 2;
    assert_eq!(live(&p, &st, &initialized(&p, &native)), 2);
}

/// An accumulator reads its destination: `v_fmac_f32 v2, v0, v1` with v0, v1 and v2 set on
/// entry and only v2 read after needs all three before it (the lowering reads the old v2).
#[test]
fn live_counts_an_accumulator() {
    assert_eq!(
        live_of(
            &[
                0x5604_0300, // v_fmac_f32 v2, v0, v1
                0x7E06_0302, // v_mov_b32 v3, v2
                S_ENDPGM,
            ],
            4,
        ),
        3
    );
}

/// A value overwritten under a narrowed EXEC stays live for the lanes outside it and is
/// read once EXEC is restored: v2 is live from its first write to the last read (3 at the
/// compare: v0, v2, v3). With EXEC whole the second write replaces v2, which is dead
/// between the writes (2 at most).
#[test]
fn live_keeps_a_value_overwritten_under_narrowed_exec() {
    let words = |compare| {
        [
            0x7E04_0281, // v_mov_b32 v2, 1
            0x7E06_0282, // v_mov_b32 v3, 2
            compare,     // v_cmpx_eq_u32 exec, 0, v0 or v_cmp_eq_u32 vcc, 0, v0
            0x7E04_0303, // v_mov_b32 v2, v3 (old v2 kept outside EXEC)
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x7E02_0302, // v_mov_b32 v1, v2
            S_ENDPGM,
        ]
    };
    assert_eq!(live_of(&words(0x7DA4_0080), 4), 3, "narrowed");
    assert_eq!(live_of(&words(0x7D84_0080), 4), 2, "whole");
}

/// The thread IDs the compute ABI sets are live from entry even when their first write is
/// under a narrowed EXEC and nothing reads them before: the lanes outside EXEC keep v0 and v1,
/// read once EXEC is restored, so v0, v1 and v2 are live at the compare (3). With EXEC whole
/// the writes replace them and v2 alone is live there (2 at most: v0 and v1 at the add).
#[test]
fn live_keeps_thread_ids_overwritten_under_narrowed_exec() {
    let words = |compare| {
        [
            compare,     // v_cmpx_eq_u32 exec, 0, v2 or v_cmp_eq_u32 vcc, 0, v2
            0x7E00_0281, // v_mov_b32 v0, 1 (old thread ID kept outside EXEC)
            0x7E02_0282, // v_mov_b32 v1, 2
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0x4A06_0300, // v_add_nc_u32 v3, v0, v1
            S_ENDPGM,
        ]
    };
    assert_eq!(live_of(&words(0x7DA4_0480), 4), 3, "narrowed");
    assert_eq!(live_of(&words(0x7D84_0480), 4), 2, "whole");
    // one thread ID VGPR: v1 is undefined on entry, its old value is not counted
    assert_eq!(live_in(&compute(&words(0x7DA4_0480), 4, 1)), 2, "v0 only");
}

/// `v_permlane16_b32`/`v_permlanex16_b32` with FI and BOUND_CTRL clear keep the old
/// destination in lanes whose source lane is off, with no EXEC guard: v1 stays live from its
/// first write to the read after the permute (v1 and v2 at the permute: 2). With FI set
/// (`op_sel` bit 0) every lane is written and v1 is dead until then (1), as for a `v_mov_b32`.
#[test]
fn live_keeps_a_permlane_destination() {
    let words = |permute: [u32; 2]| {
        [
            0x7E02_0285, // v_mov_b32 v1, 5
            0x7E04_0287, // v_mov_b32 v2, 7
            permute[0],
            permute[1], // v_permlane(x)16_b32 v1, v2, s0, s1
            0x7E06_0301, // v_mov_b32 v3, v1
            S_ENDPGM,
        ]
    };
    for op in [0xD777_0001, 0xD778_0001] {
        assert_eq!(live_of(&words([op, 0x0004_0102]), 4), 2, "{op:#x}");
        assert_eq!(live_of(&words([op | 1 << 11, 0x0004_0102]), 4), 1, "{op:#x} fi");
    }
    // v_mov_b32 v1, v2 and a padding s_nop
    assert_eq!(live_of(&words([0x7E02_0302, 0xBF80_0000]), 4), 1, "mov");
}

/// Off, the declared count decides as before; with the cap, the live estimate does, both
/// ways: a program declaring 74 VGPRs with 3 live stays paired, and one whose live estimate
/// is over a cap is not paired first even though its digest is listed (cost off or `2`).
#[test]
fn listed_digests_pair_first_only_under_the_cap() {
    let (paired, not) = (64, 128);
    // without the cap: an explicit digest is paired first whatever its registers (off, 2, 3)
    for cost in [PairedCost::Off, PairedCost::V2, PairedCost::V3] {
        assert_eq!(group_width(&program(74), cost, None), paired, "{cost:?}");
    }
    // V1 doubles the declared 74: 148 > 128
    assert_eq!(group_width(&program(74), PairedCost::V1, None), not);
    for cost in [PairedCost::Off, PairedCost::V1, PairedCost::V2] {
        // 3 live: 6 + 16 <= 128, whatever the declared count
        assert_eq!(
            group_width(&program(74), cost, Some(DEFAULT_CAP)),
            paired,
            "{cost:?}"
        );
        // a cap the 3 live registers paired do not fit: 6 + 16 > 21
        assert_eq!(group_width(&program(74), cost, Some(21)), not, "{cost:?}");
        assert_eq!(group_width(&program(4), cost, Some(22)), paired, "{cost:?}");
    }
    // `3` pairs a listed program first exactly as `2` does: 3 live under the cap
    assert_eq!(group_width(&program(74), PairedCost::V3, Some(DEFAULT_CAP)), paired);
    assert_eq!(group_width(&program(4), PairedCost::V3, Some(22)), paired);
}

/// `VICTORY_WAVE64_PAIRED_COST=3` changes no form where the paired registers fit: a program
/// no list names, of 4 VGPRs (8 + 16 <= 128, no excess to trade), takes the form `2` gives
/// it, with and without the cap.
#[test]
fn cost_3_keeps_the_form_of_programs_that_fit() {
    for cap in [None, Some(DEFAULT_CAP)] {
        assert_eq!(
            width(&program(4), PairedCost::V3, cap, false),
            width(&program(4), PairedCost::V2, cap, false),
            "{cap:?}"
        );
    }
}
