//! Tests of `halves.rs` (typed buffer accesses that move 16-bit halves as
//! unsigned integers): which table places a program names for the host,
//! and the user-data word through which the host gives each its twin.

use super::super::UserData;
use super::super::shader::USER_HALF_TWIN;
use super::{Lowered, Parts, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], offset` (soffset null).
const fn s_load_dwordx4(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// The same load with its offset in SGPR `soffset` (picked at run time).
const fn s_load_dwordx4_picked(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (soffset as u32) << 25,
    ]
}

/// VOP1 `op vdst, src0` (`src0`: 256..511 = VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 idxen`.
const fn mubuf_idxen(op: u32, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | op << 18 | 1 << 13,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0`.
const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18, 0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8]
}

const LOAD_FORMAT_X: u32 = 0x00;
const LOAD_FORMAT_D16_X: u32 = 0x80;
const LOAD_FORMAT_D16_XYZW: u32 = 0x83;
const STORE_FORMAT_D16_XYZW: u32 = 0x87;
const V_CVT_F32_F16: u16 = 0x0B;
const V_ADD_F32: u8 = 0x03;

/// A compute program of `words` whose table (root parameter 1, from user
/// data 4) has the used-resource entries `used` (kind, table dword,
/// stride).
fn lowered(words: &[u32], used: &[(ResourceType, u32, u32)]) -> Lowered {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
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
        used: used
            .iter()
            .map(|&(kind, table_offset_dwords, stride)| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords,
                lower_bound: table_offset_dwords / 8,
                stride,
                dwords: 4,
                user_data: 4,
                slot: 1,
            })
            .collect(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower(&Parts {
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
    .expect("lower")
}

/// The places the program asks the host's twin word for, in order.
fn twin_words(l: &Lowered) -> Vec<(u8, u32)> {
    let mut words: Vec<&UserData> =
        l.user_data.iter().filter(|u| u.root == RootType::Other(USER_HALF_TWIN)).collect();
    words.sort_by_key(|u| (u.slot, u.dword));
    words.iter().map(|u| (u.slot, u.dword)).collect()
}

/// `s_mov_b32 s5, 0x80` (the table's high half), then the descriptors at
/// table bytes `first` and `second` into s[8:11] and s[12:15].
fn two_descriptors(first: u32, second: u32) -> Vec<u32> {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4, first));
    words.extend_from_slice(&s_load_dwordx4(12, 4, second));
    words
}

/// A program that moves a typed buffer's 16-bit channels (a d16 load from
/// the table's first view, a d16 store to its second) names both places
/// for the host and asks for the twin word of each; one that moves none
/// names nothing.
#[test]
fn d16_accesses_through_a_table_name_their_places_and_twin_words() {
    let mut words = two_descriptors(0, 0x20);
    words.extend_from_slice(&mubuf_idxen(LOAD_FORMAT_D16_XYZW, 1, 0, 8));
    words.extend_from_slice(&mubuf_idxen(STORE_FORMAT_D16_XYZW, 1, 0, 12));
    words.push(S_ENDPGM);
    let used = [(ResourceType::Srv, 0, 4), (ResourceType::Uav, 8, 4)];
    let l = lowered(&words, &used);
    assert_eq!(l.half_views, [(1, 0), (1, 8)]);
    assert_eq!(twin_words(&l), l.half_views);

    // A raw copy through the same table: no halves, nothing named.
    let mut raw = two_descriptors(0, 0x20);
    raw.extend_from_slice(&mubuf_idxen(0x0C, 1, 0, 8)); // buffer_load_dword
    raw.extend_from_slice(&buffer_store_dword(1, 12));
    raw.push(S_ENDPGM);
    let r = lowered(&raw, &used);
    assert!(r.half_views.is_empty());
    assert!(twin_words(&r).is_empty());
    assert_ne!(l.dxil, r.dxil);
}

/// The places named are the descriptors the program loads, not the start
/// of the range their used-resource entry describes: a load at byte 0x20
/// names dword 8 though its entry starts at 0. A descriptor picked at run
/// time (the load's offset in an SGPR) names nothing and keeps the float
/// path for every place of its table: which slot it reads, and in which
/// format, is known only then.
#[test]
fn half_places_are_the_descriptors_the_program_loads() {
    let used = [(ResourceType::Srv, 0, 4), (ResourceType::Uav, 16, 4)];
    let mut fixed = two_descriptors(0x20, 0x40);
    fixed.extend_from_slice(&mubuf_idxen(LOAD_FORMAT_D16_XYZW, 1, 0, 8));
    fixed.extend_from_slice(&mubuf_idxen(STORE_FORMAT_D16_XYZW, 1, 0, 12));
    fixed.push(S_ENDPGM);
    assert_eq!(lowered(&fixed, &used).half_views, [(1, 8), (1, 16)]);

    // `v_readfirstlane_b32 s20, v0`, then the first load at s20.
    let mut runtime = vec![s_mov_b32(5, 0x80), vop1(0x02, 20, vgpr(0))];
    runtime.extend_from_slice(&s_load_dwordx4_picked(8, 4, 20));
    runtime.extend_from_slice(&s_load_dwordx4(12, 4, 0x40));
    runtime.extend_from_slice(&mubuf_idxen(LOAD_FORMAT_D16_XYZW, 1, 0, 8));
    runtime.extend_from_slice(&mubuf_idxen(STORE_FORMAT_D16_XYZW, 1, 0, 12));
    runtime.push(S_ENDPGM);
    let l = lowered(&runtime, &used);
    assert!(l.half_views.is_empty());
    assert!(twin_words(&l).is_empty());
}

/// A format load of whole dwords whose result the program reads only one
/// half of as a half float (`v_cvt_f32_f16`) moves 16-bit integers (the
/// head program reads the face network's output so, from an `R16_UINT`
/// view): it names its view. Used as a whole float (`v_add_f32`), or beside
/// a load of the same view used so, it names nothing; nor does a d16 load
/// beside such a whole float read, which would see the unsigned twin.
#[test]
fn a_format_load_read_as_halves_names_its_view() {
    let used = [(ResourceType::Srv, 0, 4), (ResourceType::Uav, 8, 0)];
    let program = |body: &[u32]| {
        let mut words = two_descriptors(0, 0x20);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(2, 12));
        words.push(S_ENDPGM);
        lowered(&words, &used)
    };
    let load = mubuf_idxen(LOAD_FORMAT_X, 1, 0, 8);
    let half = vop1(V_CVT_F32_F16, 2, vgpr(1));
    let as_halves = program(&[&load[..], &[half]].concat());
    assert_eq!(as_halves.half_views, [(1, 0)]);
    assert_eq!(twin_words(&as_halves), [(1, 0)]);

    let as_float = program(&[&load[..], &[vop2(V_ADD_F32, 2, vgpr(1), 1)]].concat());
    assert!(as_float.half_views.is_empty());
    assert_ne!(as_halves.dxil, as_float.dxil);

    let mut beside = load.to_vec();
    beside.extend_from_slice(&mubuf_idxen(LOAD_FORMAT_X, 3, 0, 8));
    beside.push(half);
    beside.push(vop2(V_ADD_F32, 2, vgpr(3), 2));
    assert!(program(&beside).half_views.is_empty());

    // Behind a branch, as the head program has it: where the lanes meet
    // again the value goes on through a phi, and a later write of v1 under
    // EXEC reads it only to keep it in the lanes it leaves alone.
    const SAVE_EXEC: u32 = 0xBE90_037E; // s_mov_b32 s16, exec_lo
    const ONLY_LANE_0: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 exec_lo, 0, v0
    const SKIP_3: u32 = 0xBF88_0003; // s_cbranch_execz over the next 3 words
    const RESTORE_EXEC: u32 = 0xBEFE_0310; // s_mov_b32 exec_lo, s16
    let zero = vop1(0x01, 2, 128); // v_mov_b32 v2, 0
    let rewrite = vop1(0x01, 1, 128); // v_mov_b32 v1, 0
    let branched = program(
        &[
            &[zero, SAVE_EXEC, ONLY_LANE_0, SKIP_3][..],
            &load,
            &[half, RESTORE_EXEC, SAVE_EXEC, ONLY_LANE_0, rewrite, RESTORE_EXEC],
        ]
        .concat(),
    );
    assert_eq!(branched.half_views, [(1, 0)]);

    // A d16 load names its place where it is the only access there...
    let d16 = mubuf_idxen(LOAD_FORMAT_D16_X, 1, 0, 8);
    assert_eq!(program(&[&d16[..], &[half]].concat()).half_views, [(1, 0)]);
    // ...and not beside a whole float read through the same place.
    let mut d16_beside = d16.to_vec();
    d16_beside.extend_from_slice(&mubuf_idxen(LOAD_FORMAT_X, 3, 0, 8));
    d16_beside.push(half);
    d16_beside.push(vop2(V_ADD_F32, 2, vgpr(3), 2));
    assert!(program(&d16_beside).half_views.is_empty());
}

/// Half-moving format loads keep their unsigned twin; whole-value reads split by view class.
#[test]
fn half_moves_keep_their_unsigned_view() {
    let used = [(ResourceType::Srv, 0, 4), (ResourceType::Uav, 8, 0)];
    let program = |body: &[u32]| {
        let mut words = two_descriptors(0, 0x20);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(2, 12));
        words.push(S_ENDPGM);
        lowered(&words, &used)
    };
    let as_halves = [&mubuf_idxen(LOAD_FORMAT_X, 1, 0, 8)[..], &[vop1(V_CVT_F32_F16, 2, vgpr(1))]].concat();
    let halves = program(&as_halves);
    assert_eq!(halves.half_views, [(1, 0)]);
    assert_eq!(halves.module.calls("dx.op.bufferLoad.i32").len(), 1);
    assert!(halves.module.calls("dx.op.bufferLoad.f32").is_empty());

    let as_float = [&mubuf_idxen(LOAD_FORMAT_X, 1, 0, 8)[..], &[vop2(V_ADD_F32, 2, vgpr(1), 1)]].concat();
    let float = program(&as_float);
    assert_eq!(float.module.calls("dx.op.bufferLoad.f32").len(), 1);
    assert_eq!(float.module.calls("dx.op.bufferLoad.i32").len(), 2);
}
