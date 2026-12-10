//! The lifted node test (`VICTORY_RT_LIFT`, [`crate::rays`]) on synthetic
//! compute programs of the title's forms: a 64-bit node test over title
//! memory with the title's constant descriptor, and a global load of 16
//! bytes from an address the program computes; the wave-coherent form's two
//! 32-bit node tests (top and bottom level, a base the program computes) and
//! its scalar load of the node's children. Lowered only (no card): what the
//! lift emits, that the lift off emits what it did before, and, when
//! `metal-shaderconverter` is on PATH, that the converter takes the lifted
//! programs and makes Metal intersection queries of them.

use super::lower::intersect::rayquery::{TEST_SITE_FLAGS, ray_flag};
use super::lower::{self, Lowered};
use super::{RtMode, TEST_RT_LIFT, USER_RT_BASE};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::rays::census::{self, Verdict};
use crate::rays::flags::SiteFlags;
use crate::{ir, resource, structure};

const THREADS: u32 = 32;

/// How the synthetic program differs from the title's form.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// The title's per-lane traversal: `image_bvh64_intersect_ray`.
    Mixed,
    /// The wave-coherent one's node test, `image_bvh_intersect_ray`, in a
    /// program that is not in the console's lanes (reads no other lane).
    Shared,
    /// The wave-coherent family's form: a lane count (the console's lanes),
    /// the top level's node test on a base the program computes, the scalar
    /// load of the node's children, the bottom level's node test.
    SharedWave,
    /// The 64-bit form with descriptor dword 2 not the title's.
    OtherSize,
    /// The 64-bit form returning three dwords (dmask 7).
    Partial,
}

/// Per thread: the node test's twelve operand dwords from a raw buffer,
/// the node test, a 16-byte global load from its result in v13, v14 plus 48
/// (as the title reads a node's metadata after its test), and both results
/// stored.
fn program(form: Form) -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
    ];
    if form == Form::SharedWave {
        w.extend([0xD765_001A, 0x0001_00C1]); // v_mbcnt_lo_u32_b32 v26, -1, 0
    }
    // The title's descriptor: dword 0 zero (the wave-coherent form: a base
    // the program computes), box sorting, no size limit, a ray-tracing
    // structure returning barycentrics.
    if form == Form::SharedWave {
        w.push(0x7E30_0501); // v_readfirstlane_b32 s24, v1
    } else {
        w.extend([0xBE98_03FF, 0]); // s_mov_b32 s24, 0
    }
    w.push(0xBE99_0B81); // s_brev_b32 s25, 1
    if form == Form::OtherSize {
        w.extend([0xBE9A_03FF, 0x0010_0000]); // s_mov_b32 s26, 0x100000
    } else {
        w.push(0xBE9A_03C1); // s_mov_b32 s26, -1
    }
    w.extend([0xBE9B_03FF, 0x8900_03FF]); // s_mov_b32 s27, 0x890003ff
    let first = 0x0000_0D01 | (24 >> 2) << 16;
    match form {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[24:27]
        Form::Mixed | Form::OtherSize => {
            w.extend([0xF19C_9F07, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A])
        }
        // dmask 7
        Form::Partial => w.extend([0xF19C_9707, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]),
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[24:27]
        Form::Shared => w.extend(SHARED_TEST),
        Form::SharedWave => {
            w.extend(SHARED_TEST);
            w.extend([
                0x7E20_0501, // v_readfirstlane_b32 s16, v1
                0x7E22_0502, // v_readfirstlane_b32 s17, v2
                0xF408_0708,
                0xFA00_0000, // s_load_dwordx4 s[28:31], s[16:17], 0x0
            ]);
            w.extend(SHARED_TEST);
        }
    }
    w.extend([
        // global_load_dwordx4 v[17:20], v[13:14], off offset:48
        0xDC38_8030,
        0x117D_000D,
        if form == Form::SharedWave { 0x342A_0086 } else { 0x342A_0085 }, // v_lshlrev_b32 v21, 5 (6), v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xE078_1010,
        0x8003_1115, // buffer_store_dwordx4 v[17:20], v21, s[12:15], 0 offen offset:16
    ]);
    if form == Form::SharedWave {
        w.extend([
            0x7E2C_021C, // v_mov_b32 v22, s28
            0x7E2E_021D, // v_mov_b32 v23, s29
            0x7E30_021E, // v_mov_b32 v24, s30
            0x7E32_021F, // v_mov_b32 v25, s31
            0xE078_1020,
            0x8003_1615, // buffer_store_dwordx4 v[22:25], v21, s[12:15], 0 offen offset:32
        ]);
    }
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// `image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[24:27]`.
const SHARED_TEST: [u32; 5] = [
    0xF198_9F07,
    0x0000_0D01 | (24 >> 2) << 16,
    0x0605_0403,
    0x0A09_0807,
    0x0000_0C0B,
];

fn native(words: &[u32], wave64: bool) -> NativeProgram {
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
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
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            // (A wave64 form takes whole console waves.)
            threads: [if wave64 { 2 * THREADS } else { THREADS }, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

struct Built {
    lowered: Lowered,
    res: resource::Resources,
    p: ir::Program,
}

/// How the program is lowered: as the console's lanes are, one a host
/// thread, or in a wave64 form that gives a host thread two of them.
#[derive(Clone, Copy, PartialEq)]
enum Lanes {
    One,
    /// `VICTORY_WAVE64_PAIRED=1`'s form ([`lower::with_paired`]).
    Paired,
    /// The packed form ([`lower::lower_packed`]).
    Packed,
}

/// Lowers the program with the lift `on` or off.
fn build(form: Form, on: bool) -> Built {
    build_in(form, on, Lanes::One).expect("lowers")
}

/// [`build`], with the program's lanes as `lanes` says.
fn build_in(form: Form, on: bool, lanes: Lanes) -> Result<Built, crate::ShaderError> {
    let mode = if on { RtMode::On } else { RtMode::Off };
    build_with(form, mode, lanes, None)
}

/// [`build`] in `mode`, every lifted site with `flags` (`None`: the
/// analysis's, [`crate::rays::flags::site_flags`]).
fn build_with(
    form: Form,
    mode: RtMode,
    lanes: Lanes,
    flags: Option<Option<SiteFlags>>,
) -> Result<Built, crate::ShaderError> {
    let native = native(&program(form), lanes != Lanes::One);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    let io = crate::io::raise(&p, &native).expect("io::raise");
    let parts = lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    TEST_RT_LIFT.set(Some(mode));
    TEST_SITE_FLAGS.set(flags);
    let lowered = match lanes {
        Lanes::One => lower::lower(&parts),
        Lanes::Paired => lower::with_paired(|| lower::lower(&parts)),
        Lanes::Packed => lower::lower_packed(&parts),
    };
    TEST_RT_LIFT.set(None);
    TEST_SITE_FLAGS.set(None);
    Ok(Built {
        lowered: lowered?,
        res,
        p,
    })
}

/// The ray query's operations and how often the module calls each.
fn query_calls(l: &Lowered) -> Vec<(&'static str, usize)> {
    [
        "dx.op.allocateRayQuery",
        "dx.op.rayQuery_TraceRayInline",
        "dx.op.rayQuery_Proceed.i1",
        "dx.op.rayQuery_CommitNonOpaqueTriangleHit",
        "dx.op.rayQuery_StateScalar.i32",
        "dx.op.waveActiveOp.i32",
        "dx.op.rayQuery_StateScalar.f32",
        "dx.op.rayQuery_StateScalar.i1",
        "dx.op.rayQuery_StateVector.f32",
    ]
    .into_iter()
    .map(|name| (name, l.module.calls(name).len()))
    .collect()
}

/// The `SFI0` feature dword of a DXIL container.
fn features(dxil: &[u8]) -> u64 {
    let c = crate::Container::parse(dxil).expect("a container");
    let part = c.part(crate::FourCC(*b"SFI0")).expect("SFI0");
    u64::from_le_bytes(part.data[..8].try_into().unwrap())
}

#[test]
fn the_title_form_is_lifted_and_answers_from_a_ray_query() {
    let b = build(Form::Mixed, true);
    let l = &b.lowered;
    assert_eq!(l.rt.lifted, 1, "{:?}", l.rt);
    assert!(l.rt.refused.is_empty(), "{:?}", l.rt);
    let calls: crate::fxhash::FxHashMap<_, _> = query_calls(l).into_iter().collect();
    // One query for the program, one trace and one step for the node test,
    // a commit; the candidate's instance, geometry and primitive (the last
    // two for the global load, the only one), distance, facing and weights.
    assert_eq!(calls["dx.op.allocateRayQuery"], 1);
    assert_eq!(calls["dx.op.rayQuery_TraceRayInline"], 1);
    assert_eq!(calls["dx.op.rayQuery_Proceed.i1"], 1);
    assert_eq!(calls["dx.op.rayQuery_CommitNonOpaqueTriangleHit"], 1);
    assert_eq!(calls["dx.op.rayQuery_StateScalar.i32"], 3);
    assert!(calls["dx.op.rayQuery_StateScalar.f32"] >= 1);
    assert_eq!(calls["dx.op.rayQuery_StateScalar.i1"], 1);
    assert_eq!(calls["dx.op.rayQuery_StateVector.f32"], 2);
    // The host's structures: from the heap at the host's word (C4).
    assert!(
        l.user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_RT_BASE))
    );
    // Declared: inline ray tracing (RaytracingTier1_1).
    assert_ne!(features(&l.dxil) & 0x10_0000, 0);
    // The console's node test stays for nodes that are no host image.
    assert!(!l.module.calls("dx.op.rawBufferLoad.f32").is_empty());
}

#[test]
fn with_the_lift_off_the_program_is_lowered_as_before() {
    let off = build(Form::Mixed, false);
    assert!(off.lowered.rt.is_empty());
    assert!(query_calls(&off.lowered).iter().all(|&(_, n)| n == 0));
    assert!(
        !off.lowered
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_RT_BASE))
    );
    assert_eq!(features(&off.lowered.dxil) & 0x10_0000, 0);
    // The same bytes as a second lowering with the switch unset.
    let again = build(Form::Mixed, false);
    assert_eq!(off.lowered.dxil, again.lowered.dxil);
    // And the lift, on, changes them.
    let on = build(Form::Mixed, true);
    assert_ne!(off.lowered.dxil, on.lowered.dxil);
}

/// The census of the program's node tests, without lowering it.
fn census_of(form: Form) -> Vec<(resource::Site, usize, Verdict)> {
    let native = native(&program(form), false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    census::sites(&p, &res, HwStage::Cs)
}

#[test]
fn node_tests_the_lift_does_not_take_are_named_and_left_alone() {
    // (A partial result is refused by the console's node test too: the
    // program does not translate either way.)
    let partial = census_of(Form::Partial);
    assert_eq!(partial.len(), 1);
    assert_eq!(partial[0].2, Verdict::Refuse(census::NARROW));
    // (The wave-coherent node test outside the console's lanes: the census
    // takes it, the lowering leaves it, its lanes cannot elect for the wave.)
    for (form, census_says, why) in [
        (Form::Shared, Verdict::Lift, super::lower::intersect::rayquery::NOT_ONE_WAVE),
        (Form::OtherSize, Verdict::Refuse(census::DESCRIPTOR), census::DESCRIPTOR),
    ] {
        let b = build(form, true);
        let sites = census::sites(&b.p, &b.res, HwStage::Cs);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].2, census_says);
        assert_eq!(b.lowered.rt.lifted, 0);
        assert_eq!(b.lowered.rt.refused.len(), 1);
        assert_eq!(b.lowered.rt.refused[0].1, why);
        assert!(
            query_calls(&b.lowered).iter().all(|&(_, n)| n == 0),
            "{why}"
        );
        // The same program as with the lift off.
        let off = build(form, false);
        assert_eq!(off.lowered.dxil, b.lowered.dxil, "{why}");
    }
}

#[test]
fn the_census_reads_the_title_descriptor_as_numbers() {
    let b = build(Form::Mixed, false);
    assert_eq!(b.res.bvh_words.len(), 1);
    assert_eq!(b.res.bvh_words[0].1, crate::rays::abi::DESCRIPTOR.map(Some));
    let sites = census::sites(&b.p, &b.res, HwStage::Cs);
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].2, Verdict::Lift);
    assert!(census::any_lifted(&b.p, &b.res, HwStage::Cs));
    // Not in another stage.
    assert_eq!(
        census::verdict(&b.p, &b.res, HwStage::Ps, sites[0].0),
        Verdict::Refuse(census::NOT_COMPUTE)
    );
}

#[test]
fn a_host_thread_with_two_console_lanes_takes_the_console_node_test() {
    // `VICTORY_WAVE64_PAIRED=1`'s form and the packed one: a ray query is a
    // host thread's, and the thread carries two console lanes.
    for lanes in [Lanes::Paired, Lanes::Packed] {
        let on = build_in(Form::Mixed, true, lanes).expect("lowers");
        let l = &on.lowered;
        assert_eq!(l.rt.lifted, 0, "{:?}", l.rt);
        assert_eq!(l.rt.refused.len(), 1, "{:?}", l.rt);
        assert_eq!(
            l.rt.refused[0].1,
            super::lower::intersect::rayquery::TWO_LANES
        );
        assert!(query_calls(l).iter().all(|&(_, n)| n == 0));
        assert!(
            !l.user_data
                .iter()
                .any(|u| u.root == RootType::Other(USER_RT_BASE))
        );
        assert_eq!(features(&l.dxil) & 0x10_0000, 0);
        // The same program as with the lift off: the console's node test.
        let off = build_in(Form::Mixed, false, lanes).expect("lowers with the lift off");
        assert_eq!(off.lowered.dxil, l.dxil);
    }
}

/// `TraceRayInline`'s operands (after the opcode): the query, the
/// structure, flags, mask, origin, TMin, direction, TMax.
const TMAX: usize = 12;

#[test]
fn the_traced_extent_is_zero_where_it_is_not_above_zero() {
    use super::bitcode::const_eval_tests::{constant_bits, constant_bits_given};
    use super::lower::intersect::rayquery::trace_extent;
    let max = f32::MAX.to_bits();
    // (the extent's bits, TMax's)
    let cases = [
        (1f32.to_bits(), 1f32.to_bits()),
        (1000.5f32.to_bits(), 1000.5f32.to_bits()),
        (max, max),
        (f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
        (1, 1), // the least subnormal
        (0, 0),
        (0x8000_0000, 0), // -0
        ((-1f32).to_bits(), 0),
        ((-1e30f32).to_bits(), 0),
        (f32::NEG_INFINITY.to_bits(), 0),
        (0x7fc0_0000, 0), // the GPU's NaN
        (0xffc0_0000, 0),
        (0x7f80_0001, 0),
        (0xffff_ffff, 0),
    ];
    let mut m = super::bitcode::Module::default();
    let b = m.new_block();
    let f32t = m.float();
    for (bits, tmax) in cases {
        let i = m.i32(bits);
        let x = m.cast(b, super::bitcode::Cast::Bitcast, i, f32t);
        let t = trace_extent(&mut m, b, x);
        assert_eq!(constant_bits(&m, t) as u32, tmax, "extent {bits:#010x}");
    }
    m.terminate(b, super::bitcode::Term::Ret);

    // And in the lifted program: the ray's extent is the record's dword 2 (v3).
    let l = build(Form::Mixed, true).lowered;
    let traces = l.module.calls("dx.op.rayQuery_TraceRayInline");
    assert_eq!(traces.len(), 1);
    let tmax = traces[0].1[TMAX];
    for (bits, expected) in cases {
        let given = |name: &str, field: u32| -> u64 {
            assert!(name.starts_with("dx.op.rawBufferLoad"), "TMax reads {name}");
            assert_eq!(field, 2, "TMax reads only the extent");
            u64::from(bits)
        };
        assert_eq!(
            constant_bits_given(&l.module, tmax, &given) as u32,
            expected,
            "extent {bits:#010x}"
        );
    }
}

#[test]
fn only_a_host_image_stub_is_taken_and_only_a_given_node_is_the_candidate() {
    use super::bitcode::const_eval_tests::constant_bits;
    use super::lower::intersect::rayquery::{gives_triangle, names_image};
    use crate::rays::abi::{STUB_MAGIC, TOP_SLOTS};
    let mut m = super::bitcode::Module::default();
    let b = m.new_block();
    // A stub: 'VRT1' and a slot the host keeps; anything else, the console's test.
    for (magic, slot, ours) in [
        (STUB_MAGIC, 0, true),
        (STUB_MAGIC, 1, true),
        (STUB_MAGIC, TOP_SLOTS, true),
        (STUB_MAGIC, TOP_SLOTS + 1, false),
        (STUB_MAGIC, 0x8000_0000, false),
        (STUB_MAGIC, u32::MAX, false),
        (0, 0, false),
        (u32::MAX, 1, false),
        (STUB_MAGIC ^ 1 << 24, 0, false), // 'VRT0'
        (STUB_MAGIC.swap_bytes(), 1, false),
    ] {
        let (mv, sv) = (m.i32(magic), m.i32(slot));
        let v = names_image(&mut m, b, mv, sv);
        assert_eq!(
            constant_bits(&m, v) != 0,
            ours,
            "magic {magic:#010x} slot {slot:#x}"
        );
    }
    // A triangle node is the candidate only where the state is its address
    // (a stale 0 or 1 never is, not even at a node at 0 or 1).
    let node = [0x1234_5640u32, 0x12];
    for (state, at, kind, ours) in [
        (node, node, 0, true),
        (node, node, 1, false),
        (node, [node[0] + 64, node[1]], 0, false),
        (node, [node[0], node[1] + 1], 0, false),
        ([1, node[1]], [1, node[1]], 0, false),
        ([0, node[1]], [0, node[1]], 0, false),
        ([1, 0], node, 0, false),
    ] {
        let s = state.map(|w| m.i32(w));
        let n = at.map(|w| m.i32(w));
        let k = m.i32(kind);
        let v = gives_triangle(&mut m, b, s, n, k);
        assert_eq!(
            constant_bits(&m, v) != 0,
            ours,
            "state {state:x?} node {at:x?} kind {kind}"
        );
    }
    m.terminate(b, super::bitcode::Term::Ret);
}

#[test]
fn only_a_load_s_dwords_in_the_given_triangle_node_are_replaced() {
    use super::bitcode::const_eval_tests::constant_bits;
    use super::lower::intersect::rayquery::{reads_triangle_node, triangle_node_dword};
    let mut m = super::bitcode::Module::default();
    let b = m.new_block();
    let node = [0x1000_0140u32, 0x12];
    let metadata = [0xa0u32, 0xa1, 0xa2, 0xa3];
    let loaded = [0xb0u32, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7];
    // (state, load address, dwords, what the load gives: none, its own dwords)
    let cases: [([u32; 2], [u32; 2], usize, Option<Vec<u32>>); 13] = [
        // The title's read of the metadata, 48 bytes into the node.
        (node, [node[0] + 48, node[1]], 4, Some(metadata.to_vec())),
        (node, [node[0] + 52, node[1]], 2, Some(vec![0xa1, 0xa2])),
        // The node's vertex bytes: zeros.
        (node, [node[0], node[1]], 1, Some(vec![0])),
        // Straddling the node's end or its start: the bytes outside are the load's.
        (
            node,
            [node[0] + 60, node[1]],
            4,
            Some(vec![0xa3, 0xb1, 0xb2, 0xb3]),
        ),
        (
            node,
            [node[0] - 8, node[1]],
            4,
            Some(vec![0xb0, 0xb1, 0, 0]),
        ),
        (
            node,
            [node[0] + 40, node[1]],
            8,
            Some(vec![0, 0, 0xa0, 0xa1, 0xa2, 0xa3, 0xb6, 0xb7]),
        ),
        // Just outside the window [state, state + 64), or another 4 GiB.
        (node, [node[0] + 64, node[1]], 4, None),
        (node, [node[0] - 16, node[1]], 4, None),
        (node, [node[0] - 4, node[1]], 1, None),
        (node, [node[0] + 48, node[1] + 1], 4, None),
        (node, [node[0] + 48, 0], 4, None),
        // No node given: nothing traced (0) or a candidate waiting (1).
        ([0, node[1]], [48, node[1]], 4, None),
        ([1, node[1]], [49, node[1]], 4, None),
    ];
    for (state, at, count, gives) in cases {
        let s = state.map(|w| m.i32(w));
        let a = at.map(|w| m.i32(w));
        let (ours, start) = reads_triangle_node(&mut m, b, a, count as u32, s);
        let what = format!("state {state:x?} load {at:x?} x{count}");
        assert_eq!(constant_bits(&m, ours) != 0, gives.is_some(), "{what}");
        let Some(gives) = gives else { continue };
        let md = metadata.map(|w| m.i32(w));
        let got: Vec<u32> = (0..count)
            .map(|n| {
                let l = m.i32(loaded[n]);
                let v = triangle_node_dword(&mut m, b, start, n as u32, l, md);
                constant_bits(&m, v) as u32
            })
            .collect();
        assert_eq!(got, gives, "{what}");
    }
    m.terminate(b, super::bitcode::Term::Ret);
}

/// `metal-shaderconverter` 4.x on PATH, if any.
fn converter() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join("metal-shaderconverter"))
        .find(|p| p.is_file())
}

#[test]
fn the_metal_shader_converter_takes_the_lifted_program() {
    let Some(msc) = converter() else {
        eprintln!("skipped: no metal-shaderconverter on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-rt-lift-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dxil = dir.join("lifted.dxil");
    let lib = dir.join("lifted.metallib");
    std::fs::write(&dxil, &build(Form::Mixed, true).lowered.dxil).unwrap();
    // As the bridge compiles (`msc_unix.c`): Apple7, bounds checks, LOD clamp and bias.
    let out = std::process::Command::new(&msc)
        .args([
            "--minimum-gpu-family=Apple7",
            "--minimum-os-build-version=15.0.0",
        ])
        .args(["--boundsCheck", "--textureMinLODClamp", "--samplerLODBias"])
        .arg(format!("-o={}", lib.display()))
        .arg(&dxil)
        .output()
        .expect("runs metal-shaderconverter");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(std::fs::metadata(&lib).is_ok_and(|m| m.len() > 0));
    // The converter's output as AIR, where the toolchain has a disassembler.
    if let Ok(air) = std::process::Command::new("xcrun")
        .args(["metal-objdump", "-d"])
        .arg(&lib)
        .output()
        && air.status.success()
    {
        let air = String::from_utf8_lossy(&air.stdout);
        let calls = |name: &str| {
            air.lines()
                .filter(|l| l.contains("call") && l.contains(name))
                .count()
        };
        assert_eq!(calls("@air.reset_intersection_query"), 1);
        assert_eq!(calls("@air.next_intersection_query"), 1);
        assert_eq!(
            calls("@air.commit_triangle_intersection_intersection_query"),
            1
        );
        // A query, not one closest-hit call.
        assert_eq!(calls("@air.intersect."), 0);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The `dx.op` code (operand 0) of each call of `name`.
fn op_codes(l: &Lowered, name: &str) -> Vec<u32> {
    use super::bitcode::const_eval_tests::constant_bits;
    l.module
        .calls(name)
        .iter()
        .map(|(_, args)| constant_bits(&l.module, args[0]) as u32)
        .collect()
}

#[test]
fn census_counts_shared() {
    // The wave-coherent form (as `LaserLight`): one traversal, a top-level
    // node test (A) and a bottom-level one (B), both 32-bit on a base the
    // program computes; the census takes both.
    let native = native(&program(Form::SharedWave), false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    let sites = census::sites(&p, &res, HwStage::Cs);
    assert_eq!(sites.len(), 2);
    for &(site, _, verdict) in &sites {
        assert_eq!(verdict, Verdict::Lift);
        assert!(census::shared(&p, site));
    }
    // Dword 0 is computed, the others the title's.
    let words: Vec<_> = res.bvh_words.iter().map(|w| w.1).collect();
    assert_eq!(words.len(), 2);
    for w in words {
        assert_eq!(w[0], None);
        assert_eq!(w[1..], crate::rays::abi::DESCRIPTOR[1..].iter().copied().map(Some).collect::<Vec<_>>()[..]);
    }
    // A 32-bit node test whose descriptor is not the title's stays refused.
    let b = build(Form::SharedWave, true);
    assert_eq!(b.lowered.rt.lifted, 2, "{:?}", b.lowered.rt);
    assert!(b.lowered.rt.refused.is_empty(), "{:?}", b.lowered.rt);
}

#[test]
fn a_wave_coherent_program_elects_an_instance_for_the_wave() {
    let b = build(Form::SharedWave, true);
    let l = &b.lowered;
    let calls: crate::fxhash::FxHashMap<_, _> = query_calls(l).into_iter().collect();
    // One query; per node test a trace, a step, a commit and the election
    // (the instance index's minimum, the root's address high and low).
    assert_eq!(calls["dx.op.allocateRayQuery"], 1);
    assert_eq!(calls["dx.op.rayQuery_TraceRayInline"], 2);
    assert_eq!(calls["dx.op.rayQuery_Proceed.i1"], 2);
    assert_eq!(calls["dx.op.rayQuery_CommitNonOpaqueTriangleHit"], 2);
    assert_eq!(calls["dx.op.waveActiveOp.i32"], 6);
    // Without a site's flags (M1's): every triangle a candidate, no
    // committed hit read; the candidate's instance at each node test, its
    // geometry and primitive for the global load.
    let scalar = op_codes(l, "dx.op.rayQuery_StateScalar.i32");
    assert_eq!(scalar.iter().filter(|&&c| c == 201).count(), 2);
    assert_eq!(scalar.iter().filter(|&&c| c == 203).count(), 1);
    assert_eq!(scalar.iter().filter(|&&c| c == 204).count(), 1);
    assert!(scalar.iter().all(|&c| c < 205), "{scalar:?}");
    // The minimum over the instance indices, unsigned; the maxima of the root.
    use super::bitcode::const_eval_tests::constant_bits;
    let kinds: Vec<(u64, u64)> = l
        .module
        .calls("dx.op.waveActiveOp.i32")
        .iter()
        .map(|(_, a)| (constant_bits(&l.module, a[2]), constant_bits(&l.module, a[3])))
        .collect();
    assert_eq!(kinds.iter().filter(|&&k| k == (2, 1)).count(), 2, "{kinds:?}");
    assert_eq!(kinds.iter().filter(|&&k| k == (3, 1)).count(), 4, "{kinds:?}");
    // Allocated as M1: FORCE_NON_OPAQUE | SKIP_PROCEDURAL, traced with no
    // more flags and every instance.
    let allocated = op_codes_arg(l, "dx.op.allocateRayQuery", 1);
    assert_eq!(allocated, vec![0x202]);
    assert_eq!(op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", FLAGS), vec![0, 0]);
    assert_eq!(op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", MASK), vec![0xff, 0xff]);
    // With the lift off, as before; on, not.
    let off = build(Form::SharedWave, false);
    assert!(off.lowered.rt.is_empty());
    assert!(query_calls(&off.lowered).iter().all(|&(_, n)| n == 0));
    assert_eq!(off.lowered.dxil, build(Form::SharedWave, false).lowered.dxil);
    assert_ne!(off.lowered.dxil, l.dxil);
}

/// `TraceRayInline`'s flags and mask operands (with the opcode at 0).
const FLAGS: usize = 3;
const MASK: usize = 4;

/// Operand `n` of each call of `name`, a constant.
fn op_codes_arg(l: &Lowered, name: &str, n: usize) -> Vec<u32> {
    use super::bitcode::const_eval_tests::constant_bits;
    l.module
        .calls(name)
        .iter()
        .map(|(_, args)| constant_bits(&l.module, args[n]) as u32)
        .collect()
}

/// A site's flags on the opaque path: first hit, back faces culled, the
/// title's mask literal.
const OPAQUE_PATH: SiteFlags = SiteFlags {
    ray_flags: 0x10,
    mask: 0xa0,
    first_hit: true,
    opaque_path: true,
    mask_value: None,
};

#[test]
fn the_opaque_path_traces_with_the_site_s_flags_and_shows_the_committed_hit() {
    use super::lower::intersect::rayquery::op;
    for form in [Form::SharedWave, Form::Mixed] {
        let b = build_with(form, RtMode::On, Lanes::One, Some(Some(OPAQUE_PATH))).expect("lowers");
        let l = &b.lowered;
        let sites = if form == Form::Mixed { 1 } else { 2 };
        assert_eq!(l.rt.lifted, sites);
        // Allocated with what every site has (no FORCE_NON_OPAQUE); traced
        // with the site's culling, the first hit ending the search, its mask.
        assert_eq!(op_codes_arg(l, "dx.op.allocateRayQuery", 1), vec![ray_flag::SKIP_PROCEDURAL_PRIMITIVES]);
        let traced = 0x10 | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        assert_eq!(op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", FLAGS), vec![traced; sites as usize]);
        assert_eq!(op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", MASK), vec![0xa0; sites as usize]);
        // Once the query is done, its committed hit: the status, its
        // instance, geometry and primitive (each site's step, to tell it from
        // the triangle the title committed: each site's commit reads the
        // candidate's); the triangle and the load read it where shown.
        let scalar = op_codes(l, "dx.op.rayQuery_StateScalar.i32");
        let count = |c: u32| scalar.iter().filter(|&&x| x == c).count();
        let n = sites as usize;
        assert_eq!(count(184), n, "{scalar:?}");
        assert_eq!(count(207), n, "{scalar:?}");
        assert_eq!((count(209), count(210)), (1 + n, 1 + n), "{scalar:?}");
        assert_eq!(count(201), 2 * n, "{scalar:?}");
        assert_eq!((count(203), count(204)), (1 + n, 1 + n), "{scalar:?}");
        let mut fronts = op_codes(l, "dx.op.rayQuery_StateScalar.i1");
        fronts.sort_unstable();
        assert_eq!(fronts, [op::CANDIDATE_FRONT_FACE, op::COMMITTED_FRONT_FACE]);
        let floats = op_codes(l, "dx.op.rayQuery_StateScalar.f32");
        assert!(floats.contains(&200) && floats.contains(&199), "{floats:?}");
        let vectors = op_codes(l, "dx.op.rayQuery_StateVector.f32");
        assert_eq!(vectors.iter().filter(|&&c| c == 194).count(), 2, "{vectors:?}");
        assert_eq!(vectors.iter().filter(|&&c| c == 193).count(), 2, "{vectors:?}");
    }
}

/// `VICTORY_SHADER_RT_M2_PROVE_V2`'s run-time mask: the trace's mask is the
/// value's low byte, the site's flags as they are; a value the lowering has
/// no register of traces M1's query.
#[test]
fn a_run_time_mask_traces_the_values_low_byte() {
    use super::bitcode::const_eval_tests::constant_bits_given;
    for form in [Form::SharedWave, Form::Mixed] {
        // A value made before the traversal: the first scalar input.
        let p = build_with(form, RtMode::On, Lanes::One, Some(Some(OPAQUE_PATH))).expect("lowers").p;
        let &(_, value) = p.inputs.iter().find(|i| matches!(i.0, ir::Reg::S(_))).expect("a scalar input");
        let flags = SiteFlags {
            mask: 0xff,
            mask_value: Some(value),
            ..OPAQUE_PATH
        };
        let b = build_with(form, RtMode::On, Lanes::One, Some(Some(flags))).expect("lowers");
        let l = &b.lowered;
        let traced = 0x10 | ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        assert_eq!(op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", FLAGS), vec![traced; l.rt.lifted as usize]);
        for (_, args) in l.module.calls("dx.op.rayQuery_TraceRayInline") {
            for given in [0x1234_56a5u64, 0xffff_ff00, 0x7f] {
                let mask = constant_bits_given(&l.module, args[MASK], &|_, _| given) as u32;
                assert_eq!(mask, given as u32 & 0xff, "{given:#x}");
            }
        }
        // Without a register of the value: M1's query, every instance.
        let flags = SiteFlags {
            mask_value: Some(ir::Value(u32::MAX - 1)),
            ..flags
        };
        let b = build_with(form, RtMode::On, Lanes::One, Some(Some(flags))).expect("lowers");
        let l = &b.lowered;
        assert_eq!(op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", MASK), vec![0xff; l.rt.lifted as usize]);
        let m1 = op_codes_arg(l, "dx.op.rayQuery_TraceRayInline", FLAGS)
            .into_iter()
            .chain(op_codes_arg(l, "dx.op.allocateRayQuery", 1))
            .fold(0, |all, f| all | f);
        assert_eq!(m1 & crate::rays::flags::ray::FORCE_NON_OPAQUE, crate::rays::flags::ray::FORCE_NON_OPAQUE);
    }
}

#[test]
fn the_committed_hit_s_indices_are_read_only_past_its_triangle_hit_test() {
    use super::bitcode::Term;
    use super::bitcode::const_eval_tests::constant_bits;
    use super::lower::intersect::rayquery::op;
    let indices = [op::COMMITTED_INSTANCE_INDEX, op::COMMITTED_GEOMETRY_INDEX, op::COMMITTED_PRIMITIVE_INDEX];
    for form in [Form::SharedWave, Form::Mixed] {
        let mixed = form == Form::Mixed;
        let b = build_with(form, RtMode::On, Lanes::One, Some(Some(OPAQUE_PATH))).expect("lowers");
        let m = &b.lowered.module;
        let codes: Vec<(usize, u32)> = m
            .calls_in_blocks("dx.op.rayQuery_StateScalar.i32")
            .into_iter()
            .map(|(blk, args)| (blk, constant_bits(m, args[0]) as u32))
            .collect();
        let status: crate::fxhash::FxHashSet<usize> = codes.iter().filter(|c| c.1 == op::COMMITTED_STATUS).map(|c| c.0).collect();
        assert!(!status.is_empty());
        let terms = m.terms();
        // A query that committed nothing has no committed instance: each
        // read of it sits in a block only the status test's true edge
        // enters, never in the block that reads the status.
        let instance: Vec<usize> =
            codes.iter().filter(|c| c.1 == op::COMMITTED_INSTANCE_INDEX).map(|c| c.0).collect();
        assert!(!instance.is_empty());
        for &blk in &instance {
            assert!(!status.contains(&blk), "mixed {mixed}: CommittedInstanceIndex beside CommittedStatus");
            let preds: Vec<(usize, Term)> = terms
                .iter()
                .enumerate()
                .filter_map(|(p, t)| t.map(|t| (p, t)))
                .filter(|(_, t)| match *t {
                    Term::Br(x) => x == blk,
                    Term::CondBr(_, x, y) => x == blk || y == blk,
                    Term::Ret => false,
                })
                .collect();
            assert_eq!(preds.len(), 1, "mixed {mixed}: {preds:?}");
            let (pred, term) = preds[0];
            assert!(status.contains(&pred), "mixed {mixed}: not entered from the status test");
            assert!(matches!(term, Term::CondBr(_, x, y) if x == blk && y != blk), "{term:?}");
            for &(c_blk, code) in &codes {
                assert!(!(c_blk == pred && indices.contains(&code)), "mixed {mixed}: {code} before the branch");
            }
        }
        // No block reads the status and any committed index together.
        for &(blk, code) in &codes {
            assert!(!(status.contains(&blk) && indices.contains(&code)), "mixed {mixed}: {code} in a status block");
        }
    }
}

#[test]
fn triangle_results_restore_raw_facing_for_the_titles_cull_test() {
    use super::bitcode::const_eval_tests::constant_bits;
    use super::bitcode::{Module, Term};
    use super::lower::intersect::rayquery::triangle_denominator;
    use crate::rays::flags::Cull;

    let mut m = Module::default();
    let b = m.new_block();
    for ccw in [false, true] {
        for cull_disabled in [false, true] {
            // A contribution index with bit 1 set must not affect facing.
            let flags = 0xab_1232 | (u32::from(ccw) << 25) | (u32::from(cull_disabled) << 24);
            let flags = m.i32(flags);
            for winding in [false, true] {
                // Both query front-face reads report the adjusted winding.
                let metal_front = winding ^ ccw;
                let query_front = m.bool(metal_front);
                let den = triangle_denominator(&mut m, b, query_front, flags);
                let den = f32::from_bits(constant_bits(&m, den) as u32);
                assert_eq!(den, if winding { 1.0 } else { -1.0 }, "CCW {ccw}");
                for cull in [Cull::None, Cull::Back, Cull::Front] {
                    let accepts = |front: bool| {
                        cull_disabled || match cull {
                            Cull::None => true,
                            Cull::Back => front,
                            Cull::Front => !front,
                        }
                    };
                    let candidate_accepted = accepts((den > 0.0) ^ ccw);
                    // Hardware rejects opaque culled faces before committing.
                    // Every committed hit must pass the title's test too.
                    let hardware_accepts = accepts(metal_front);
                    let committed_accepted = hardware_accepts && candidate_accepted;
                    assert_eq!(candidate_accepted, hardware_accepts, "{cull:?}, CCW {ccw}");
                    assert_eq!(committed_accepted, hardware_accepts, "{cull:?}, CCW {ccw}");
                }
            }
        }
    }
    m.terminate(b, Term::Ret);
}

#[test]
fn c5_opaque_bit() {
    use super::bitcode::const_eval_tests::constant_bits;
    use super::lower::intersect::rayquery::geometry_dword;
    let mut m = super::bitcode::Module::default();
    let b = m.new_block();
    for (geometry, opaque) in [(0u32, 0u32), (0, 1), (7, 0), (7, 1), (0xff_ffff, 0), (0xff_ffff, 1)] {
        let (g, o) = (m.i32(geometry), m.i32(opaque));
        let v = geometry_dword(&mut m, b, g, o);
        let want = crate::rays::abi::triangle_dwords(geometry, 0, opaque == 1)[0];
        assert_eq!(constant_bits(&m, v) as u32, want, "geometry {geometry} opaque {opaque}");
        assert_eq!(want & 1, opaque);
    }
    m.terminate(b, super::bitcode::Term::Ret);
    // A program without the opaque path never shows a committed hit: its
    // candidates' bit 0 is the constant 0 (no shown flag is kept).
    let l = build(Form::Mixed, true).lowered;
    assert!(op_codes(&l, "dx.op.rayQuery_StateScalar.i32").iter().all(|&c| c != 184 && c < 205));
}

#[test]
fn a_triangle_the_title_committed_itself_is_never_shown_again_as_opaque() {
    use super::bitcode::const_eval_tests::constant_bits;
    use super::lower::intersect::rayquery::{op, shows_committed};
    let mut m = super::bitcode::Module::default();
    let b = m.new_block();
    let mut shows = |status: u32, permits: Option<u32>, explicit: [u32; 3], committed: [u32; 3]| {
        let status = m.i32(status);
        let permits = permits.map(|p| m.i32(p));
        let explicit = explicit.map(|x| m.i32(x));
        let committed = committed.map(|x| m.i32(x));
        let v = shows_committed(&mut m, b, status, permits, explicit, committed);
        constant_bits(&m, v) != 0
    };
    let hit = op::COMMITTED_TRIANGLE_HIT;
    // (instance, geometry, primitive) of the non-opaque triangle the title
    // committed (`CommitNonOpaqueTriangleHit`), then `Proceed()` false with
    // that triangle still committed: the title has it, never `C5 opaque=1`.
    let non_opaque = [3, 1, 40];
    for permits in [None, Some(1)] {
        assert!(!shows(hit, permits, non_opaque, non_opaque));
        // A closer opaque triangle the hardware committed after it: another
        // instance, geometry or primitive (one triangle has one opacity).
        for opaque in [[4, 1, 40], [3, 0, 40], [3, 1, 41], [9, 9, 9]] {
            assert!(shows(hit, permits, non_opaque, opaque), "{opaque:?}");
        }
        // No commit of the title's since the trace: the hardware's hit.
        assert!(shows(hit, permits, [u32::MAX, 0, 0], [0, 0, 0]));
        assert!(shows(hit, permits, [u32::MAX, 1, 40], [3, 1, 40]));
        // No triangle committed.
        assert!(!shows(0, permits, [u32::MAX, 0, 0], [0, 0, 0]));
    }
    // A trace that judges every triangle: its hit is the title's own.
    assert!(!shows(hit, Some(0), [u32::MAX, 0, 0], [0, 0, 0]));
    assert!(!shows(hit, Some(0), non_opaque, [4, 1, 40]));
    m.terminate(b, super::bitcode::Term::Ret);
}

#[test]
fn the_children_of_the_elected_root_only_are_the_election_s() {
    use super::bitcode::const_eval_tests::constant_bits;
    use super::lower::intersect::rayquery::children_of_election;
    let mut m = super::bitcode::Module::default();
    let b = m.new_block();
    let root = [0x1234_5600u32 + 0x100, 0x12];
    for (at, elected, ours) in [
        (root, 3, true),
        (root, 0, true),
        (root, u32::MAX - 1, true),
        // No election yet (or none with a vote).
        (root, u32::MAX, false),
        // Another node (an instance's +48, the next 4 GiB).
        ([root[0] + 0x80 + 48, root[1]], 3, false),
        ([root[0] + 16, root[1]], 3, false),
        ([root[0], root[1] + 1], 3, false),
        ([root[0], 0], 3, false),
    ] {
        let a = at.map(|w| m.i32(w));
        let r = root.map(|w| m.i32(w));
        let e = m.i32(elected);
        let v = children_of_election(&mut m, b, a, r, e);
        assert_eq!(constant_bits(&m, v) != 0, ours, "at {at:x?} elected {elected:#x}");
    }
    m.terminate(b, super::bitcode::Term::Ret);
}

#[test]
fn the_slim_lift_has_no_console_node_test() {
    for form in [Form::SharedWave, Form::Mixed] {
        let on = build_with(form, RtMode::On, Lanes::One, None).expect("lowers");
        let slim = build_with(form, RtMode::Slim, Lanes::One, None).expect("lowers slim");
        assert_eq!(slim.lowered.rt, on.lowered.rt);
        assert!(slim.lowered.dxil.len() < on.lowered.dxil.len());
        // (the console's box and triangle tests take the IEEE min and max
        // ops 35 and 36 and the 16-bit box's widening, 131)
        let unary = |l: &Lowered, c: u32| {
            ["dx.op.binary.f32", "dx.op.unary.f32", "dx.op.legacyF16ToF32"]
                .iter()
                .map(|n| op_codes(l, n).iter().filter(|&&x| x == c).count())
                .sum::<usize>()
        };
        assert!(unary(&on.lowered, 131) > 0);
        assert_eq!(unary(&slim.lowered, 131), 0);
        // With the lift off, slim is nothing either.
        let off = build_with(form, RtMode::Off, Lanes::One, None).expect("lowers off");
        assert!(off.lowered.rt.is_empty());
    }
}

/// `metal-shaderconverter` on a lifted program: it converts, with one
/// reset, next and commit of an intersection query per node test and no
/// closest-hit call; with `waves`, the wave's minimum is a SIMD one.
fn converts(dxil: &[u8], name: &str, sites: usize, waves: bool) {
    let Some(msc) = converter() else {
        eprintln!("skipped: no metal-shaderconverter on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("victory-rt-lift-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, lib) = (dir.join("lifted.dxil"), dir.join("lifted.metallib"));
    std::fs::write(&input, dxil).unwrap();
    let out = std::process::Command::new(&msc)
        .args(["--minimum-gpu-family=Apple7", "--minimum-os-build-version=15.0.0"])
        .args(["--boundsCheck", "--textureMinLODClamp", "--samplerLODBias"])
        .arg(format!("-o={}", lib.display()))
        .arg(&input)
        .output()
        .expect("runs metal-shaderconverter");
    assert!(out.status.success(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
    assert!(std::fs::metadata(&lib).is_ok_and(|m| m.len() > 0));
    if let Ok(air) = std::process::Command::new("xcrun")
        .args(["metal-objdump", "-d"])
        .arg(&lib)
        .output()
        && air.status.success()
    {
        let air = String::from_utf8_lossy(&air.stdout);
        let calls = |what: &str| air.lines().filter(|l| l.contains("call") && l.contains(what)).count();
        assert_eq!(calls("@air.reset_intersection_query"), sites, "{name}");
        assert_eq!(calls("@air.next_intersection_query"), sites, "{name}");
        assert_eq!(calls("@air.commit_triangle_intersection_intersection_query"), sites, "{name}");
        assert_eq!(calls("@air.intersect."), 0, "{name}");
        if waves {
            assert!(calls("simd_min") > 0, "{name}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn msc_accepts_shared() {
    let stub = build(Form::SharedWave, true).lowered.dxil;
    converts(&stub, "shared", 2, true);
    let opaque = build_with(Form::SharedWave, RtMode::On, Lanes::One, Some(Some(OPAQUE_PATH)))
        .expect("lowers")
        .lowered
        .dxil;
    converts(&opaque, "shared-opaque", 2, true);
    let slim = build_with(Form::SharedWave, RtMode::Slim, Lanes::One, None)
        .expect("lowers")
        .lowered
        .dxil;
    converts(&slim, "shared-slim", 2, true);
    let mixed = build_with(Form::Mixed, RtMode::On, Lanes::One, Some(Some(OPAQUE_PATH)))
        .expect("lowers")
        .lowered
        .dxil;
    converts(&mixed, "mixed-opaque", 1, false);
}

/// `VICTORY_SHADER_RT_OPT=1` ([`crate::msl::Options::rays`]): the lifted query prints as a
/// Metal `intersection_query`, its trace with the `intersection_params` of its constant
/// flags (M1's here: triangles only, every one non-opaque), from the heap's structure
/// entry; without the switch the program is refused at the allocation, as before.
#[test]
fn direct_msl_prints_the_lifted_query_with_its_flags_params() {
    use crate::msl::{self, Binding, Location, MathMode, Root};
    for (form, traces) in [(Form::Mixed, 1), (Form::SharedWave, 2)] {
        let b = build(form, true);
        let print = |rays| {
            msl::with_options(msl::Options { rays, ..Default::default() }, || {
                msl::print(&b.lowered.module, [THREADS, 1, 1], None)
            })
        };
        let off = print(false).expect_err("refused without the switch");
        assert!(off.0.contains("allocateRayQuery"), "{off:?}");
        let k = print(true).expect("prints");
        let layout: Vec<Location> = k
            .roots()
            .iter()
            .zip(0u32..)
            .map(|(r, n)| Location {
                binding: match *r {
                    Root::UserData => Binding::UserData,
                    Root::Cbv(s) => Binding::RootCbv(s),
                    Root::Srv(s) => Binding::RootSrv(s),
                    Root::Uav(s) => Binding::RootUav(s),
                    Root::StaticSamplers => Binding::StaticSamplers,
                },
                offset: 8 * n,
            })
            .collect();
        let src = k.source(&layout, MathMode::Safe).expect("source");
        assert_eq!(src.matches("#include <metal_raytracing>").count(), 1);
        assert_eq!(src.matches(crate::msl::rays::QUERY_TYPE).count(), 1, "one query");
        assert_eq!(src.matches(".reset(raytracing::ray(").count(), traces);
        assert_eq!(src.matches("vm_heap_as(res, ").count(), traces, "each trace's structure");
        assert_eq!(
            src.matches("vm_p.assume_geometry_type(raytracing::geometry_type::triangle); vm_p.force_opacity(raytracing::forced_opacity::non_opaque);").count(),
            traces
        );
        assert!(!src.contains("accept_any_intersection"), "M1 ends no search itself");
        assert!(!src.contains("set_triangle_cull_mode"), "M1 culls nothing: the title does");
        assert_eq!(src.matches(".next()").count(), traces);
        assert_eq!(src.matches(".commit_triangle_intersection();").count(), traces);
        assert!(src.contains(".get_candidate_instance_id()"));
        assert!(src.contains(".get_candidate_geometry_id()"));
        assert!(src.contains(".get_candidate_primitive_id()"));
        if form == Form::Mixed {
            assert!(src.contains(".get_candidate_triangle_distance()"));
            assert!(src.contains(".is_candidate_triangle_front_facing()"));
            assert!(src.contains(".get_candidate_triangle_barycentric_coord()[0]"));
            assert!(src.contains(".get_candidate_triangle_barycentric_coord()[1]"));
        }
        assert_eq!(src.matches(") & 0xffu), vm_p);").count(), traces, "the 8-bit instance inclusion mask");
        // A zero direction is traced along +z with mask 0: a valid ray that misses everything.
        assert_eq!(src.matches(crate::msl::rays::ZERO_DIR).count(), traces);
        // Bits, not a float compare: ±0.0 is zero and a NaN component is not, under fast math too.
        assert_eq!(src.matches("& 0x7fffffffu) == 0u;").count(), traces);
        assert!(!src.contains("vm_rdir == 0.0f"));
        assert_eq!(src.matches("vm_rzero ? float3(0.0f, 0.0f, 1.0f) : vm_rdir, ").count(), traces);
        assert_eq!(src.matches("vm_rzero ? 0u : ((").count(), traces);
    }
}

/// A trace with flags the printer does not set (a site with run-time flags, or flags past
/// the printed set) is refused: the program keeps MSC's pipeline.
#[test]
fn direct_msl_refuses_ray_flags_it_does_not_print() {
    let b = build_with(
        Form::Mixed,
        RtMode::On,
        Lanes::One,
        Some(Some(SiteFlags { ray_flags: 0x100 | 0x200, mask: 0xff, first_hit: false, opaque_path: true, mask_value: None })),
    )
    .expect("lowers");
    let k = crate::msl::with_options(crate::msl::Options { rays: true, ..Default::default() }, || {
        crate::msl::print(&b.lowered.module, [THREADS, 1, 1], None)
    });
    let why = k.expect_err("SKIP_TRIANGLES is not printed");
    assert!(why.0.contains("SKIP_TRIANGLES"), "{why:?}");
}

/// Golden MSL ([`crate::golden_tests`]) of the lifted query under `VICTORY_SHADER_RT_OPT=1`:
/// the whole source of the per-lane form. The query is Metal's `intersection_query` (the
/// title's loop sees every candidate); nothing prints an `intersector`.
#[test]
fn golden_direct_msl_ray_query() {
    use crate::msl::{self, Binding, Location, MathMode, Root};
    crate::agx_exchange_slim::with(crate::agx_exchange_slim::Mode::Off, || {
        let b = build(Form::Mixed, true);
        let k = msl::with_options(msl::Options { rays: true, ..Default::default() }, || {
            msl::print(&b.lowered.module, [THREADS, 1, 1], None)
        })
        .expect("prints");
        let layout: Vec<Location> = k
            .roots()
            .iter()
            .zip(0u32..)
            .map(|(r, n)| Location {
                binding: match *r {
                    Root::UserData => Binding::UserData,
                    Root::Cbv(s) => Binding::RootCbv(s),
                    Root::Srv(s) => Binding::RootSrv(s),
                    Root::Uav(s) => Binding::RootUav(s),
                    Root::StaticSamplers => Binding::StaticSamplers,
                },
                offset: 8 * n,
            })
            .collect();
        let src = k.source(&layout, MathMode::Safe).expect("source");
        assert!(src.contains(crate::msl::rays::QUERY_TYPE), "{src}");
        assert!(!src.contains("intersector"), "{src}");
        crate::golden_tests::Golden::default().section("Mixed", &src).check("msl/ray_query.metal");
    });
}
