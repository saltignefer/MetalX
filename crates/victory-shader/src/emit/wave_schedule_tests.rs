use super::*;
use crate::native::{ComputeIo, ResourceType, RootParam, StageIo, UsedResource};

/// Two console waves branch separately. Only lane 63 of the lower wave
/// writes LDS, reads it back and writes a second dword. The upper wave
/// reaches s_barrier first. Both waves then add the second dword to their
/// own lane 63's value and write one result per thread.
fn relocation_pattern() -> NativeProgram {
    let words = [
        0x8F02_8901, // s_lshl_b32 s2, s1, 9 (group byte offset)
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A06_0602, // v_add_nc_u32 v3, s2, v3
        0x4A04_00FF,
        100,         // v_add_nc_u32 v2, 100, v0
        0x7D88_00C0, // v_cmp_gt_u32 vcc, 64, v0
        0xBF86_0012, // s_cbranch_vccz upper_wave
        0x7D84_00BF, // v_cmp_eq_u32 vcc, 63, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_000B, // s_cbranch_execz restore
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A08_08FF,
        1000, // v_add_nc_u32 v4, 1000, v4
        0xD834_0004,
        0x0000_0401, // ds_write_b32 v1, v4 offset:4
        0xBEFE_0404, // restore: s_mov_b64 exec, s[4:5]
        0xD760_0006,
        0x0001_7F02, // v_readlane_b32 s6, v2, 63
        0xBF82_0002, // s_branch join
        0xD760_0006,
        0x0001_7F02, // upper_wave: v_readlane_b32 s6, v2, 63
        0xBF8C_C07F, // join: s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD8D8_0004,
        0x0500_0001, // ds_read_b32 v5, v1 offset:4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A0A_0A06, // v_add_nc_u32 v5, s6, v5
        0xE070_1000,
        0x8002_0503, // buffer_store_dword v5, v3, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        code: words.iter().flat_map(|&w: &u32| w.to_le_bytes()).collect(),
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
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
        io: StageIo::Cs(ComputeIo {
            rsrc2: (1 << 15) | (1 << 7) | (1 << 1), // 512 B of LDS, group X, one user SGPR
            threads: [128, 1, 1],
        }),
        float_mode: None,
    }
}

fn translate_pattern() -> HostShader {
    let native = relocation_pattern();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let mut bytes = [0; 32];
    bytes[..4].copy_from_slice(b"DXBC");
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&32u32.to_le_bytes());
    let c = Container::parse(&bytes).unwrap();
    let previous = lower::TEST_HOST_WAVE.replace(Some(32));
    // (the scheduled form without lean parts, whatever VICTORY_WAVE64_SCHEDULED_LEAN says)
    let lean = super::TEST_SCHEDULED_LEAN.replace(Some(Default::default()));
    let selected = emit(&c, &native, &p, &st, &io, &res);
    let scheduled = schedule_wave64(&c, &native, &p, &st, &res);
    super::TEST_SCHEDULED_LEAN.set(lean);
    lower::TEST_HOST_WAVE.set(previous);

    let (expected, width) = scheduled.unwrap();
    assert_eq!(width, Some(32));
    let selected = selected.unwrap();
    assert_eq!(selected.dxil, expected.dxil);
    selected
}

#[test]
fn wave64_lane_read_and_ordered_divergent_lds_select_wave32() {
    let shader = translate_pattern();
    let c = Container::parse(&shader.dxil).unwrap();
    assert!(c.part(FourCC::DXIL).is_some());
    assert_eq!(shader.user_data_dwords(), 4);
}

#[test]
fn scheduled_wave64_keeps_lane_proofs_for_descriptor_loads() {
    let mut native = relocation_pattern();
    let words: [u32; 18] = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0x7D88_00C0, // v_cmp_gt_u32 vcc, 64, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0002, // s_cbranch_execz restore
        0xF408_0200,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        0xBEFE_0404, // restore: s_mov_b64 exec, s[4:5]
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0006, // s_cbranch_execz done
        0xD760_0006,
        0x0001_7F00, // v_readlane_b32 s6, v0, 63
        0x7E04_0206, // v_mov_b32 v2, s6
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xE070_1000,
        0x8002_0203, // buffer_store_dword v2, v3, s[8:11], 0 offen
        0xBEFE_0404, // done: s_mov_b64 exec, s[4:5]
        0xBF8A_0000, // s_barrier
        0xBF81_0000, // s_endpgm
    ];
    native.code = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    assert!(matches!(res.descriptors[0].source, resource::Source::Loaded { .. }));
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).unwrap();

    let previous = lower::TEST_HOST_WAVE.replace(Some(32));
    let scheduled = schedule_wave64(&c, &native, &p, &st, &res);
    lower::TEST_HOST_WAVE.set(previous);
    assert_eq!(scheduled.unwrap().1, Some(32));
}

#[cfg(windows)]
#[test]
fn wave64_lane_read_and_threadgroup_barrier_match_console_values() {
    use super::host::{Dispatch, Host, Root, View};

    let shader = translate_pattern();
    if let Ok(mut validator) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        validator.validate(&mut shader.dxil.clone()).unwrap();
    }
    let _device = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: this feature queries the corresponding option struct by pointer and size.
    let features = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    if features.is_err()
        || !options.WaveOps.as_bool()
        || !(options.WaveLaneCountMin..=options.WaveLaneCountMax).contains(&32)
    {
        return;
    }
    let (root, pipeline) = host.compute_pipeline(&shader).unwrap();
    let groups = 8;
    let values = host
        .dispatch(
            &root,
            &pipeline,
            &Dispatch {
                roots: vec![(
                    0,
                    Root::Constants(vec![0; shader.user_data_dwords() as usize]),
                )],
                views: &[View::RawUav(groups * 128)],
                samplers: &[],
                groups: [groups as u32, 1, 1],
            },
        )
        .unwrap();

    for (i, &value) in values[0].iter().enumerate() {
        let from_lane_63 = if i % 128 < 64 { 163 } else { 227 };
        assert_eq!(value, 1163 + from_lane_63, "thread {i}");
    }
}

#[test]
fn scheduled_lean_parts_parse() {
    use super::{ScheduledLean, parse_scheduled_lean};
    assert_eq!(parse_scheduled_lean(""), ScheduledLean::default());
    assert_eq!(parse_scheduled_lean("0"), ScheduledLean::default());
    let all = ScheduledLean { smem: true, skips: true, pieces: true };
    assert_eq!(parse_scheduled_lean("1"), all);
    assert_eq!(parse_scheduled_lean("all"), all);
    assert_eq!(
        parse_scheduled_lean("smem, pieces"),
        ScheduledLean { smem: true, pieces: true, ..Default::default() }
    );
}

#[test]
fn slot_diet_parts_parse() {
    use super::{SlotDiet, parse_slot_diet};
    let all = SlotDiet { load: true, colour: true, exit: true, remat: true };
    assert_eq!(parse_slot_diet(""), all);
    assert_eq!(parse_slot_diet("0"), SlotDiet::default());
    assert_eq!(parse_slot_diet("1"), all);
    assert_eq!(parse_slot_diet("all"), all);
    assert_eq!(
        parse_slot_diet("load, exit"),
        SlotDiet { load: true, exit: true, ..Default::default() }
    );
}

/// DESIGN-M1C §S2's rule on its table: the ML graph ops pay paired, ShadowMasks_HairOnly
/// (74 VGPRs) does not fit, lightAtlas_Sprite (129) neither, and a program with few slots
/// and barriers stays scheduled.
#[test]
fn paired_cost_rule_follows_the_design_table() {
    use super::bitcode::census::FormStats;
    use super::{paired_fits, paired_pays};
    let dispatcher = FormStats { slots: 189, barriers: 4 };
    assert!(paired_pays(24, dispatcher), "VecMatMul");
    assert!(paired_pays(15, FormStats { slots: 92, barriers: 4 }), "TransposeVecMatMul");
    assert!(paired_pays(24, FormStats { slots: 0, barriers: 61 }), "an S1 program with many exchanges");
    assert!(!paired_pays(24, FormStats { slots: 15, barriers: 31 }), "little to save");
    assert!(!paired_pays(57, dispatcher), "114 > 112 registers paired");
    assert!(paired_pays(56, dispatcher));
    assert!(!paired_fits(74), "HairOnly: 148 > 128");
    assert!(!paired_fits(129), "lightAtlas_Sprite");
    assert!(paired_fits(64));
}

/// `VICTORY_WAVE64_PAIRED_COST=1` keeps the barrier limit for every scheduled form; `2` lifts
/// it for an S2 dispatcher (BatchCullPreSkinnedMeshlets: 15 console barriers, 69 slots, a
/// 4-barrier dispatcher), not for an S1 form.
#[test]
fn paired_barrier_limit_by_cost_version() {
    use super::bitcode::census::FormStats;
    use super::{PairedCost, paired_barriers_pay};
    let paired = FormStats { slots: 0, barriers: 15 };
    let s2 = FormStats { slots: 69, barriers: 4 };
    let s1 = FormStats { slots: 15, barriers: 4 };
    for cost in [PairedCost::Off, PairedCost::V1] {
        assert!(!paired_barriers_pay(cost, paired, s2), "{cost:?}: 15 > 2 * 4");
        assert!(!paired_barriers_pay(cost, paired, s1), "{cost:?}");
        let eight = FormStats { slots: 0, barriers: 8 };
        assert!(paired_barriers_pay(cost, eight, s2), "{cost:?}: 8 <= 2 * 4");
    }
    assert!(paired_barriers_pay(PairedCost::V2, paired, s2), "S2 dispatcher");
    let s2_least = FormStats { slots: 16, barriers: 4 };
    assert!(paired_barriers_pay(PairedCost::V2, paired, s2_least), "16 slots: S2");
    assert!(!paired_barriers_pay(PairedCost::V2, paired, s1), "S1: 15 > 2 * 4");
    assert!(paired_barriers_pay(PairedCost::V2, FormStats { slots: 0, barriers: 8 }, s1));
}

/// A container a digest list chose is paired first: always with the cost rule off; under
/// `1` only while it fits; under `2` an explicit digest always, a wide one only while it fits.
#[test]
fn paired_first_by_digest_by_cost_version() {
    use super::{PairedChoice, PairedCost, paired_first_by_digest};
    let (explicit, wide) = (Some(PairedChoice::Explicit), Some(PairedChoice::Wide));
    for cost in [PairedCost::Off, PairedCost::V1, PairedCost::V2] {
        assert!(!paired_first_by_digest(cost, None, 24), "{cost:?}: not listed");
        for choice in [explicit, wide] {
            assert!(paired_first_by_digest(cost, choice, 64), "{cost:?} {choice:?}: 128 fits");
        }
    }
    for choice in [explicit, wide] {
        assert!(paired_first_by_digest(PairedCost::Off, choice, 129), "{choice:?}");
        assert!(!paired_first_by_digest(PairedCost::V1, choice, 74), "{choice:?}: 148 > 128");
    }
    assert!(paired_first_by_digest(PairedCost::V2, explicit, 74), "explicit: an A/B asked for it");
    assert!(paired_first_by_digest(PairedCost::V2, explicit, 129), "explicit lightAtlas_Sprite");
    assert!(!paired_first_by_digest(PairedCost::V2, wide, 74), "wide HairOnly: 148 > 128");
}

/// `VICTORY_WAVE64_PAIRED_COST=3`: the register ceiling traded against the scheduled form's
/// slots. With no excess it is §S2's rule exactly; CS_ShadowRenderTiledCascadesCB (72
/// declared VGPRs: 144 + 16 is 32 past 128) pairs once its dispatcher keeps 32 slots;
/// ShadowMasks_HairOnly (74: 36 past) needs 36; an S1 program (no slots) still has to fit.
#[test]
fn paired_cost_3_trades_the_register_ceiling_for_scheduled_slots() {
    use super::bitcode::census::FormStats;
    use super::{HOST_GPRS, paired_excess, paired_pays, paired_spill_pays};
    assert_eq!(paired_excess(56, HOST_GPRS), 0, "112 + 16 = 128");
    assert_eq!(paired_excess(57, HOST_GPRS), 2);
    assert_eq!(paired_excess(72, HOST_GPRS), 32, "CascadesCB");
    assert_eq!(paired_excess(74, HOST_GPRS), 36, "HairOnly");
    assert_eq!(paired_excess(72, 96), 64, "against a lower VGPR cap");
    assert_eq!(paired_excess(0, HOST_GPRS), 0);
    // with no excess, V3 is V2's rule on every form
    for regs in [0, 15, 24, 40, 56] {
        for slots in [0, 15, 16, 31, 32, 189] {
            for barriers in [0, 4, 31, 32, 146] {
                let form = FormStats { slots, barriers };
                assert_eq!(
                    paired_spill_pays(regs, HOST_GPRS, form, false),
                    paired_pays(regs, form),
                    "{regs} {form:?}"
                );
            }
        }
    }
    // a cap above the host's: no excess is still V2's rule
    assert_eq!(paired_excess(72, 160), 0, "144 + 16 = 160");
    let form = FormStats { slots: 16, barriers: 4 };
    assert!(!paired_pays(72, form), "V2: 144 > 112");
    assert_eq!(paired_spill_pays(72, 160, form, false), paired_pays(72, form), "cap 160");
    let s2 = |slots| FormStats { slots, barriers: 4 };
    assert!(!paired_pays(72, s2(189)), "V2: 144 > 112");
    assert!(paired_spill_pays(72, HOST_GPRS, s2(32), false), "CascadesCB: 32 spilled <= 32 slots");
    assert!(!paired_spill_pays(72, HOST_GPRS, s2(31), false), "31 slots: pairing spills more");
    assert!(paired_spill_pays(74, HOST_GPRS, s2(36), false));
    assert!(!paired_spill_pays(74, HOST_GPRS, s2(35), false), "HairOnly: 36 > 35");
    assert!(!paired_spill_pays(72, 96, s2(32), false), "a lower cap counts: 64 > 32");
    // S1: barriers alone never buy registers
    let s1 = FormStats { slots: 0, barriers: 146 };
    assert!(paired_spill_pays(56, HOST_GPRS, s1, false));
    assert!(!paired_spill_pays(57, HOST_GPRS, s1, false), "an S1 exchange program has no slots to trade");
    // still little to save: no form worth leaving
    assert!(!paired_spill_pays(8, HOST_GPRS, FormStats { slots: 15, barriers: 31 }, false));
}

#[test]
fn paired_cost_3_loop_guard_refuses_spills() {
    use super::bitcode::census::FormStats;
    use super::{HOST_GPRS, paired_no_loop_spill_for, paired_spill_pays};
    let scheduled = FormStats { slots: 189, barriers: 4 };
    for setting in [None, Some(""), Some("0"), Some("off"), Some("2")] {
        assert!(!paired_no_loop_spill_for(setting));
    }
    for setting in [Some("1"), Some(" 1 ")] {
        assert!(paired_no_loop_spill_for(setting));
        for has_loop in [false, true] {
            let forbid_spill = paired_no_loop_spill_for(setting) && has_loop;
            assert!(paired_spill_pays(56, HOST_GPRS, scheduled, forbid_spill));
            for regs in [57, 72, 74] {
                assert_eq!(paired_spill_pays(regs, HOST_GPRS, scheduled, forbid_spill), !has_loop);
            }
            assert_eq!(paired_spill_pays(56, 96, scheduled, forbid_spill), !has_loop);
            assert_eq!(paired_spill_pays(74, 160, scheduled, forbid_spill), !has_loop);
        }
    }
}

#[test]
fn paired_cost_3_loop_guard_refuses_automatic_digest_preference() {
    use super::{
        HOST_GPRS, PairedChoice, PairedCost, paired_auto_first_by_digest, paired_excess,
        paired_no_loop_spill_for, paired_vgpr_cap_of,
    };
    let wide = Some(PairedChoice::Wide);
    let cap = paired_vgpr_cap_of(None);
    assert_eq!(cap, None);
    assert_eq!(paired_excess(64, HOST_GPRS), 16);
    for has_loop in [false, true] {
        let forbid_spill = paired_no_loop_spill_for(Some("1")) && has_loop;
        assert_eq!(
            paired_auto_first_by_digest(PairedCost::V3, wide, 64, cap, forbid_spill),
            !has_loop,
        );
        assert!(paired_auto_first_by_digest(PairedCost::V3, wide, 56, cap, forbid_spill));
    }
    assert!(paired_auto_first_by_digest(PairedCost::V3, wide, 64, cap, false));
}

/// Exercise the automatic digest preference through the emitter, including its own loop
/// detection. The settings are cached process-wide, so each arm needs a fresh test process.
#[test]
fn wide_digest_loop_spill_guard_selects_the_form() {
    const CHILD: &str = "VICTORY_TEST_WIDE_DIGEST_LOOP_SPILL";
    const DIGEST: &str = "ba31885d78ed710c552561498461f687";
    let Ok(setting) = std::env::var(CHILD) else {
        let (_, module) = module_path!().split_once("::").unwrap();
        let test = format!("{module}::wide_digest_loop_spill_guard_selects_the_form");
        for setting in ["1", "0"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"])
                .env(CHILD, setting)
                .env("VICTORY_WAVE64_PAIRED", "2")
                .env("VICTORY_WAVE64_PAIRED_COST", "3")
                .env("VICTORY_WAVE64_PAIRED_DIGESTS", "")
                .env("VICTORY_WAVE64_PAIRED_WIDE", "2")
                .env("VICTORY_WAVE64_PAIRED_WIDE_DIGESTS", DIGEST)
                .env("VICTORY_WAVE64_PAIRED_NO_LOOP_SPILL", setting)
                .env_remove("VICTORY_WAVE64_PAIRED_VGPR_CAP")
                .env("VICTORY_GROUP_SYNC", "2")
                .env("VICTORY_WAVE64_SCHEDULED_LEAN", "0")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "guard={setting}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr),
            );
        }
        return;
    };

    let mut native = relocation_pattern();
    native.vgprs = 64;
    let words: [u32; 19] = [
        0x8F02_8901, // s_lshl_b32 s2, s1, 9 (group byte offset)
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        0xBE86_0380, // s_mov_b32 s6, 0
        0x8106_8106, // loop: s_add_i32 s6, s6, 1
        0xBF09_8406, // s_cmp_ge_u32 s6, 4
        0xBF84_FFFD, // s_cbranch_scc0 loop
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x4A06_0602, // v_add_nc_u32 v3, s2, v3
        0xD760_0007,
        0x0001_7F00, // v_readlane_b32 s7, v0, 63
        0x7E04_0206, // v_mov_b32 v2, s6
        0x4A0A_0407, // v_add_nc_u32 v5, s7, v2
        0xBF8A_0000, // s_barrier
        0xE070_1000,
        0x8002_0503, // buffer_store_dword v5, v3, s[8:11], 0 offen
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF81_0000, // s_endpgm
    ];
    native.code = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    assert!(ir::has_loop(&p));
    let st = structure::structure(&p).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let mut bytes = crate::dxbc::build(&[]);
    let digest = parse_paired_digests(DIGEST)[0];
    bytes[4..20].copy_from_slice(&digest);
    let c = Container::parse(&bytes).unwrap();
    assert_eq!(paired_choice(&c.digest), Some(PairedChoice::Wide));
    assert_eq!(paired_vgprs::cap(), None);
    let previous = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = exact_loop::with_on(false, || emit(&c, &native, &p, &st, &io, &res));
    lower::TEST_HOST_WAVE.set(previous);
    let shader = shader.unwrap();
    let c = Container::parse(&shader.dxil).unwrap();
    let psv = c.part(FourCC::PSV0).unwrap().data;
    let width = u32::from_le_bytes(psv[40..44].try_into().unwrap());
    assert_eq!(width, if setting == "1" { 128 } else { 64 }, "guard={setting}");
}

/// `3` keeps `2`'s digest-first and barrier rules: an explicit digest first whatever its
/// registers, a wide one only while it fits, an S2 dispatcher's barriers not counted.
#[test]
fn paired_cost_3_keeps_the_v2_digest_and_barrier_rules() {
    use super::bitcode::census::FormStats;
    use super::{PairedChoice, PairedCost, paired_barriers_pay, paired_first_by_digest};
    let (explicit, wide) = (Some(PairedChoice::Explicit), Some(PairedChoice::Wide));
    for (choice, regs) in [(None, 24), (explicit, 74), (explicit, 129), (wide, 74), (wide, 64)] {
        assert_eq!(
            paired_first_by_digest(PairedCost::V3, choice, regs),
            paired_first_by_digest(PairedCost::V2, choice, regs),
            "{choice:?} {regs}"
        );
    }
    let paired = FormStats { slots: 0, barriers: 15 };
    for scheduled in [FormStats { slots: 69, barriers: 4 }, FormStats { slots: 15, barriers: 4 }] {
        assert_eq!(
            paired_barriers_pay(PairedCost::V3, paired, scheduled),
            paired_barriers_pay(PairedCost::V2, paired, scheduled),
            "{scheduled:?}"
        );
    }
}

/// The LDS preference for paired lanes keeps §S2's register ceiling with the cost rule on: a
/// program of 65 (or 57) VGPRs whose dispatcher runs out of LDS stays scheduled.
#[test]
fn lds_preference_keeps_the_paired_register_ceiling() {
    use super::paired_for_lds;
    assert!(paired_for_lds(false, 65, false), "cost rule off: as before");
    assert!(!paired_for_lds(true, 65, false), "130 > 112 registers paired");
    assert!(!paired_for_lds(true, 57, false), "114 > 112 registers paired");
    assert!(paired_for_lds(true, 56, false));
    assert!(!paired_for_lds(true, 24, true), "the dispatcher fits");
    assert!(!paired_for_lds(false, 24, true));
}

/// The form counts the paired cost rule reads from a written module.
#[test]
fn form_stats_count_slots_and_barriers() {
    use super::bitcode::census::{FormStats, last_form};
    use super::{TEST_PAIRED_COST, TEST_SCHEDULED_LEAN};
    let native = relocation_pattern();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let mut bytes = [0; 32];
    bytes[..4].copy_from_slice(b"DXBC");
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&32u32.to_le_bytes());
    let c = Container::parse(&bytes).unwrap();
    let before = TEST_PAIRED_COST.replace(Some(super::PairedCost::V1));
    let host = lower::TEST_HOST_WAVE.replace(Some(32));
    let lean = TEST_SCHEDULED_LEAN.replace(Some(Default::default()));
    // (the scheduled form alone: the cost rule picks between forms only in `emit`)
    let scheduled = schedule_wave64(&c, &native, &p, &st, &res);
    let stats = last_form();
    TEST_SCHEDULED_LEAN.set(lean);
    lower::TEST_HOST_WAVE.set(host);
    TEST_PAIRED_COST.set(before);
    let (shader, _) = scheduled.unwrap();
    assert!(Container::parse(&shader.dxil).unwrap().part(FourCC::DXIL).is_some());
    // (two console waves in one group: the dispatcher meets at group barriers)
    assert_ne!(stats, FormStats::default());
    assert!(stats.barriers > 0);
}

/// Every part of the slot diet translates the split-wave pattern (two console waves, LDS, a
/// lane read, a group barrier, a value read after the barrier) to 32-lane waves, and the
/// selected form is still the scheduled one (`translate_pattern` checks both).
#[test]
fn slot_diet_translates_the_split_wave_pattern() {
    use super::{SlotDiet, TEST_SLOT_DIET};
    for diet in [
        SlotDiet { load: true, ..Default::default() },
        SlotDiet { colour: true, ..Default::default() },
        SlotDiet { exit: true, ..Default::default() },
        SlotDiet { remat: true, ..Default::default() },
        SlotDiet { load: true, colour: true, exit: true, remat: true },
    ] {
        let before = TEST_SLOT_DIET.replace(Some(diet));
        let shader = translate_pattern();
        TEST_SLOT_DIET.set(before);
        assert!(Container::parse(&shader.dxil).unwrap().part(FourCC::DXIL).is_some(), "{diet:?}");
    }
}

/// Every part of the leaner scheduled form translates the split-wave pattern (two console
/// waves, LDS, a lane read, a group barrier) to 32-lane waves. (Its blocks are all cut by
/// group meetings, so merged pieces change nothing here: `bitcode::wave_schedule` tests them.)
#[test]
fn scheduled_lean_translates_the_split_wave_pattern() {
    use super::{ScheduledLean, TEST_SCHEDULED_LEAN};
    let native = relocation_pattern();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).unwrap();
    let previous = lower::TEST_HOST_WAVE.replace(Some(32));
    let with = |lean: ScheduledLean| {
        let before = TEST_SCHEDULED_LEAN.replace(Some(lean));
        let r = schedule_wave64(&c, &native, &p, &st, &res);
        TEST_SCHEDULED_LEAN.set(before);
        let (shader, wave) = r.unwrap();
        assert_eq!(wave, Some(32));
        shader.dxil
    };
    let off = with(ScheduledLean::default());
    let smem = with(ScheduledLean { smem: true, ..Default::default() });
    with(ScheduledLean { pieces: true, ..Default::default() });
    with(ScheduledLean { smem: true, skips: true, pieces: true });
    lower::TEST_HOST_WAVE.set(previous);
    // (the pattern's only scalar load is a descriptor's, not a buffer's: nothing to leave out)
    assert_eq!(smem, off);
}
