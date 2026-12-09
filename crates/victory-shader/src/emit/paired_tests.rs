//! Console wave64 compute programs on a host of 32-lane waves in the paired form
//! ([`super::emit_paired`]): each host lane carries two console lanes. Translated on the CPU;
//! the thread group, wave size and LDS are read back from what the host is given.

use super::{
    HostShader, Paired, PairedChoice, TEST_PAIRED, TEST_PAIRED_DIGESTS, WIDE_DIGESTS, choice_in,
    lower, paired_lists, paired_selection, parse_paired_digests,
};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, FourCC, ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A wave64 compute program of `threads` threads with `lds` bytes of LDS, 4 root constants
/// in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32], threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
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
        vgprs: 16,
        layout: vec![root(RootType::Constants, 4, 0, 0), root(RootType::Table, 1, 4, 1)],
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
            // 5 user SGPRs (s0..s4), LDS in 512-byte units.
            rsrc2: 5 << 1 | (lds / 512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

/// Each lane writes its thread ID to its LDS dword; after a group barrier the lanes below
/// s0 add lane 43's ID (a scalar) to the dword of their partner one console half-wave away
/// (`partner` = 32 or 64, an inline constant) and store that at their own dword of the UAV.
fn shared(threads: u32, partner: u32, lds: u32) -> NativeProgram {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xBF8A_0000, // s_barrier
        0x3A04_0000 | partner, // v_xor_b32 v2, partner, v0
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2
        0xD760_0007,
        256 | (128 + 43) << 9, // v_readlane_b32 s7, v0, 43
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0005, // s_cbranch_execz to the restore
        0xD8D8_0000,
        0x0300_0002, // ds_read_b32 v3, v2
        0x4A06_0607, // v_add_nc_u32 v3, s7, v3
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    native(&body, threads, lds)
}

/// A lane gather across the halves (`ds_bpermute`, lane t reads lane t ^ 32) and a
/// first-lane read inside a lane branch.
fn gather() -> NativeProgram {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3A04_00A0, // v_xor_b32 v2, 32, v0
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2
        0xDACC_0000,
        0x0300_0002, // ds_bpermute_b32 v3, v2, v0
        0x7D82_0000, // v_cmp_lt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz to the restore
        0x7E0E_0500, // v_readfirstlane_b32 s7, v0
        0x4A06_0607, // v_add_nc_u32 v3, s7, v3
        0xE070_1000,
        0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    native(&body, 64, 0)
}

/// `native` as the host is given it with a host of `host_wave` lanes, paired as `mode` says
/// (without `VICTORY_WAVE64_PAIRED_COST`'s rule, whose own tests are in `wave_schedule_tests`).
fn emit(native: &NativeProgram, host_wave: u32, mode: Paired) -> Result<HostShader, ShaderError> {
    emit_with_digest(native, host_wave, mode, [0; 16])
}

fn emit_with_digest(native: &NativeProgram, host_wave: u32, mode: Paired, digest: [u8; 16]) -> Result<HostShader, ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let mut bytes = crate::dxbc::build(&[]);
    bytes[4..20].copy_from_slice(&digest);
    let c = Container::parse(&bytes)?;
    let (wave, paired) = (lower::TEST_HOST_WAVE.replace(Some(host_wave)), TEST_PAIRED.replace(Some(mode)));
    let cost = super::TEST_PAIRED_COST.replace(Some(super::PairedCost::Off));
    let result = super::emit(&c, native, &p, &st, &io, &res);
    super::TEST_PAIRED_COST.set(cost);
    lower::TEST_HOST_WAVE.set(wave);
    TEST_PAIRED.set(paired);
    result
}

/// The paired form alone ([`super::emit_paired`]) on a host of 32-lane waves.
fn paired(native: &NativeProgram) -> Result<(HostShader, Option<u32>), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes)?;
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let result = super::emit_paired(&c, native, &p, &st, &res);
    lower::TEST_HOST_WAVE.set(wave);
    result
}

/// The wave sizes the shader asks for (smallest, largest) and its thread group, from its
/// pipeline state validation part.
fn shape(shader: &HostShader) -> [u32; 5] {
    let c = Container::parse(&shader.dxil).unwrap();
    let psv = c.part(FourCC::PSV0).unwrap().data;
    [20, 24, 40, 44, 48].map(|at| u32::from_le_bytes(psv[at..at + 4].try_into().unwrap()))
}

/// The group-shared dwords of `native`'s paired form: the program's own and any the
/// translation adds.
fn paired_lds(native: &NativeProgram) -> u32 {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let wide = st.wave_any.iter().enumerate().filter_map(|(b, k)| k.is_some().then_some(b)).collect();
    let st = structure::structure_wide(&p, &wide).unwrap();
    let io = io::raise(&p, native).unwrap();
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).unwrap();
    let lds = std::cell::Cell::new(None);
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let result = lower::with_paired(|| {
        super::emit_program_with(&c, native, &p, &st, &io, &res, |parts| {
            let l = lower::lower(parts)?;
            lds.set(Some(l.lds_dwords));
            Ok(l)
        })
    });
    lower::TEST_HOST_WAVE.set(wave);
    assert_eq!(result.expect("paired translation").1, Some(32));
    lds.get().unwrap()
}

#[test]
fn paired_lanes_halve_the_group_and_keep_the_waves() {
    for (threads, partner) in [(64, 160), (128, 192)] {
        let (shader, wave) = paired(&shared(threads, partner, 512)).expect("paired translation");
        assert_eq!(wave, Some(32), "{threads} threads");
        assert_eq!(shape(&shader), [32, 32, threads / 2, 1, 1], "{threads} threads");
        // The program's 512 bytes and nothing more; a group of several console waves
        // numbers them in its first dword before the program starts.
        assert_eq!(paired_lds(&shared(threads, partner, 512)), 128, "{threads} threads");
    }
    let (shader, wave) = paired(&gather()).expect("a gather across the halves");
    assert_eq!(wave, Some(32));
    assert_eq!(shape(&shader), [32, 32, 32, 1, 1]);
}

#[test]
fn paired_lanes_need_whole_console_waves() {
    // 96 threads: the second console wave would be half a wave.
    assert!(paired(&shared(96, 192, 512)).is_err());
}

#[test]
fn the_paired_form_is_only_for_hosts_of_32_lane_waves() {
    let program = shared(128, 192, 512);
    for mode in [Paired::Off, Paired::Auto, Paired::First] {
        let shader = emit(&program, 64, mode).expect("a wave64 host");
        assert_eq!(shape(&shader), [64, 64, 128, 1, 1], "{mode:?}");
    }
    let first = emit(&program, 32, Paired::First).expect("paired first");
    assert_eq!(shape(&first), [32, 32, 64, 1, 1]);
    let off = emit(&program, 32, Paired::Off).expect("the other forms");
    assert_eq!(shape(&off)[2], 128);
}

#[test]
fn a_full_lds_group_takes_the_paired_form_where_the_scheduled_one_would_not_fit() {
    // 1024 threads with all 32 KiB of LDS: the scheduled form's exchange area (a dword per
    // lane) would take the group past the host's 32 KiB.
    let program = shared(1024, 192, 32 * 1024);
    assert!(!lower::scheduled_dispatch_fits(&program));
    assert!(lower::scheduled_dispatch_fits(&shared(1024, 192, 512)));
    let auto = emit(&program, 32, Paired::Auto).expect("translates");
    assert_eq!(shape(&auto), [32, 32, 512, 1, 1]);
    assert_eq!(paired_lds(&program), 8192);
}

/// A face program (`emit::LDS_PAST_HEADER`) gets all 32 KiB of LDS, so the scheduled form's
/// dispatcher (its `@wave_status`, a dword per console wave) does not fit beside it: AGX refused
/// 32776..32832 bytes for these programs and dropped every dispatch. No form the translation
/// makes for one asks for more than 32 KiB, and one of them translates it.
#[test]
fn a_face_program_with_all_the_lds_never_asks_past_32_kib() {
    crate::emit::with_lds_past_header(true, || {
        // one console wave: no dispatcher, nothing beside the array
        assert!(lower::scheduled_dispatch_fits(&shared(64, 160, 512)));
    });
    for threads in [128, 256, 512, 1024] {
        let program = shared(threads, 192, 512);
        assert!(lower::scheduled_dispatch_fits(&program), "{threads} threads by the header alone");
        crate::emit::with_lds_past_header(true, || {
            assert!(!lower::scheduled_dispatch_fits(&program), "{threads} threads");
            for mode in [Paired::Auto, Paired::Off] {
                let before = lower::TEST_MOST_THREADGROUP_BYTES.replace(0);
                let shader = emit(&program, 32, mode);
                let asked = lower::TEST_MOST_THREADGROUP_BYTES.replace(before);
                // (nothing beside `@lds` in any form tried)
                assert!(asked <= 32 * 1024, "{threads} threads, {mode:?}: {asked} bytes");
                if mode == Paired::Auto {
                    shader.unwrap_or_else(|e| panic!("{threads} threads: {e}"));
                    // (the form translated has `@lds` at the whole 32 KiB)
                    assert_eq!(asked, 32 * 1024, "{threads} threads");
                }
            }
        });
    }
}

#[test]
fn selected_digests_prefer_paired_only_in_auto_mode() {
    let selected = [0xab; 16];
    let other = [0xcd; 16];
    let program = shared(128, 192, 512);
    let defaults = TEST_PAIRED_DIGESTS.replace(Some(Vec::new()));
    let normal = emit_with_digest(&program, 32, Paired::Auto, selected).unwrap();
    assert_eq!(shape(&normal)[2], 128);

    TEST_PAIRED_DIGESTS.set(Some(parse_paired_digests(
        " ABABABABABABABABABABABABABABABAB ,invalid,abababababababababababababababab",
    )));
    let paired = emit_with_digest(&program, 32, Paired::Auto, selected).unwrap();
    assert_eq!(shape(&paired)[2], 64);
    assert_eq!(shape(&emit_with_digest(&program, 32, Paired::Auto, other).unwrap())[2], 128);
    assert_eq!(shape(&emit_with_digest(&program, 32, Paired::Off, selected).unwrap())[2], 128);
    assert_eq!(shape(&emit_with_digest(&program, 32, Paired::First, other).unwrap())[2], 64);
    assert_eq!(shape(&emit_with_digest(&program, 64, Paired::Auto, selected).unwrap())[2], 128);
    TEST_PAIRED_DIGESTS.set(defaults);
}

#[test]
fn wide_pairing_adds_only_the_supplied_digests_when_enabled() {
    let base = "abababababababababababababababab";
    let extra = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd,abababababababababababababababab";
    for off in ["", "0", "1"] {
        assert_eq!(paired_selection(base, Some(off), Some(extra)), vec![[0xab; 16]]);
    }
    assert_eq!(paired_selection(base, Some("2"), Some(extra)), vec![[0xab; 16], [0xcd; 16]]);
    assert_eq!(paired_selection(base, None, Some(extra)), vec![[0xab; 16], [0xcd; 16]]);
    assert_eq!(paired_selection("", Some("2"), Some(extra)), vec![[0xab; 16], [0xcd; 16]]);
    assert_eq!(paired_selection(base, Some("2"), Some("")), vec![[0xab; 16]]);
}

/// The explicit list and the wide one stay apart, so `VICTORY_WAVE64_PAIRED_COST=2` can
/// treat them differently; a digest in both reads as explicit.
#[test]
fn explicit_and_wide_digests_stay_apart() {
    let (explicit, wide) = paired_lists(
        "abababababababababababababababab",
        None,
        Some("cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd,abababababababababababababababab"),
    );
    assert_eq!(explicit, vec![[0xab; 16]]);
    assert_eq!(wide, vec![[0xab; 16], [0xcd; 16]]);
    assert_eq!(choice_in(&explicit, &wide, &[0xab; 16]), Some(PairedChoice::Explicit));
    assert_eq!(choice_in(&explicit, &wide, &[0xcd; 16]), Some(PairedChoice::Wide));
    assert_eq!(choice_in(&explicit, &wide, &[0xef; 16]), None);
    let (explicit, wide) = paired_lists("", Some("0"), Some("cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"));
    assert!(explicit.is_empty() && wide.is_empty());
}

#[test]
fn wide_pairing_defaults_to_the_measured_digests() {
    let wide = parse_paired_digests(WIDE_DIGESTS);
    assert_eq!(wide.len(), 3);
    assert_eq!(paired_selection("", None, None), wide);
    assert_eq!(paired_selection("", Some("2"), None), wide);
    assert!(paired_selection("", Some("0"), None).is_empty());
}

#[test]
fn digest_list_ignores_empty_zero_and_malformed_entries() {
    let lists = [
        "", ", ,", "00000000000000000000000000000000",
        "+123456789abcdef0123456789abcdef0", "abababababababababababababababa",
        "abababababababababababababababaz",
    ];
    for list in lists {
        assert!(parse_paired_digests(list).is_empty(), "{list}");
    }
    assert_eq!(parse_paired_digests("abcd0123abcd0123abcd0123abcd0123, ABCD0123ABCD0123ABCD0123ABCD0123, 1234567890abcdef1234567890abcdef"), vec![
        0x1234567890abcdef1234567890abcdef_u128.to_be_bytes(),
        0xabcd0123abcd0123abcd0123abcd0123_u128.to_be_bytes(),
    ]);
}
