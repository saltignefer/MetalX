//! `VICTORY_SHADER_VEC_RAW_LOAD`: the wide arm runs only where every dword lies inside the
//! view (Astra's Z3 counterexamples among the cases), the per-dword arm everywhere else, and
//! off is the old DXIL. On by default.

use super::super::{Lowered, Parts, lower};
use super::{TEST_ON, fits, may_fit, parse};
use crate::emit::bitcode::const_eval_tests::{calls_run, constant_bits_given};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const RAW_LOAD: &str = "dx.op.rawBufferLoad.f32";
const DIMENSIONS: &str = "dx.op.getDimensions";
/// `s_buffer_load_dword{x2,x4,x8,x16}` opcodes and their dwords.
const OPS: [(u32, u32); 4] = [(9, 2), (10, 4), (11, 8), (12, 16)];

fn root(root: RootType, user_data: u8, sgprs: u32) -> RootParam {
    RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot: 0 }
}

/// A table SRV whose entry 0 the table at s[`user_data`] holds.
fn table_srv(user_data: u8) -> UsedResource {
    UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data,
        slot: 0,
    }
}

/// `v_mov_b32 v[1+k], s[sgpr+k]` and `ds_write_b32 v0, v[1+k] offset:4k` for each of `n`
/// dwords, so every loaded dword is needed.
fn keep_sgprs(w: &mut Vec<u32>, sgpr: u32, n: u32) {
    for k in 0..n {
        w.push(0x7E00_0200 | (1 + k) << 17 | (sgpr + k));
        w.extend([0xD834_0000 | 4 * k, (1 + k) << 8]);
    }
}

/// Lowers with the switch `on` (`None`: as the environment says).
fn lower_in(
    on: Option<bool>,
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Lowered {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | sgprs.max(2) << 1, threads: [1, 1, 1] }),
        code,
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
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let previous = TEST_ON.replace(on);
    let lowered = lower(&parts);
    TEST_ON.set(previous);
    lowered.unwrap()
}

/// `s_buffer_load_dword* s[16:..], s[8:11], offset` (21-bit signed) through the table SRV at
/// s0: a constant address.
fn constant_address(op: u32, n: u32, offset: u32) -> (Vec<u32>, Vec<RootParam>, Vec<UsedResource>) {
    let mut w = vec![
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF408_0200, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
        // s_buffer_load_dword* s[16:..], s[8:11], offset
        0xF400_0404 | op << 18, 0xFA00_0000 | (offset & 0x1F_FFFF),
    ];
    keep_sgprs(&mut w, 16, n);
    w.push(S_ENDPGM);
    (w, vec![root(RootType::Table, 0, 1)], vec![table_srv(0)])
}

/// `s_buffer_load_dword* s[16:..], s[8:11], s0` through the table SRV at s2, s0 a root
/// constant: an address known only at run time.
fn root_constant_address(op: u32, n: u32) -> (Vec<u32>, Vec<RootParam>, Vec<UsedResource>) {
    let mut w = vec![
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0201, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[2:3], 0
        0xF400_0404 | op << 18, 0x0000_0000, // s_buffer_load_dword* s[16:..], s[8:11], s0
    ];
    keep_sgprs(&mut w, 16, n);
    w.push(S_ENDPGM);
    let layout = vec![root(RootType::Constants, 0, 2), root(RootType::Table, 2, 1)];
    (w, layout, vec![table_srv(2)])
}

/// The raw loads one run of `s` makes, as (mask, byte), sorted: the view `size` bytes long,
/// every other value read (the root constant) `at`.
fn run_loads(s: &Lowered, size: u32, at: u32) -> Vec<(u64, u64)> {
    let given = move |name: &str, _: u32| -> u64 {
        if name == DIMENSIONS { u64::from(size) } else { u64::from(at) }
    };
    let mut loads: Vec<(u64, u64)> = calls_run(&s.module, &given)
        .into_iter()
        .filter(|(name, ..)| name.as_str() == RAW_LOAD)
        .map(|(_, _, args)| {
            assert_eq!(constant_bits_given(&s.module, args[5], &given), 4, "align 4");
            let mask = constant_bits_given(&s.module, args[4], &given);
            (mask, constant_bits_given(&s.module, args[2], &given))
        })
        .collect();
    loads.sort_unstable();
    loads
}

/// The per-dword form: `n` mask-1 loads at `at + 4k` (32-bit), sorted as [`run_loads`].
fn per_dword(at: u32, n: u32) -> Vec<(u64, u64)> {
    let mut loads: Vec<(u64, u64)> =
        (0..n).map(|k| (1, u64::from(at.wrapping_add(4 * k)))).collect();
    loads.sort_unstable();
    loads
}

/// The wide form: a load per four dwords at `at + 16j`, sorted as [`run_loads`].
fn wide(at: u32, n: u32) -> Vec<(u64, u64)> {
    let mut loads: Vec<(u64, u64)> = (0..n)
        .step_by(4)
        .map(|first| ((1u64 << (n - first).min(4)) - 1, u64::from(at.wrapping_add(4 * first))))
        .collect();
    loads.sort_unstable();
    loads
}

/// The dword bytes a list of loads reads, sorted.
fn dwords(loads: &[(u64, u64)]) -> Vec<u64> {
    let mut d: Vec<u64> = loads
        .iter()
        .flat_map(|&(mask, byte)| (0..u64::from(mask.count_ones())).map(move |k| byte + 4 * k))
        .collect();
    d.sort_unstable();
    d
}

#[test]
fn on_unless_turned_off() {
    assert!(parse(None), "unset: the default");
    assert!(parse(Some("")), "empty: the default");
    assert!(parse(Some("1")));
    assert!(!parse(Some("0")));
    assert!(!parse(Some("off")));
    assert!(!parse(Some("yes")));
}

/// The fast-arm condition is `at + bytes ≤ size` in widened arithmetic, with `at` aligned,
/// including Astra's counterexamples to the unguarded forms.
#[test]
fn fits_is_the_widened_in_bounds_test() {
    // Z3 SAT mutations: a partial trailing record, and a 32-bit end that wraps.
    assert!(!fits(0, 12, 16));
    assert!(!fits(0xFFFF_FFFC, 12, 16));
    assert!(!fits(0xFFFF_FFFC, u32::MAX, 8));
    assert!(fits(0, 16, 16));
    assert!(fits(0xFFFF_FFEC, 0xFFFF_FFFC, 16));
    let edges: &[u32] = &[
        0, 1, 2, 3, 4, 8, 12, 16, 0x10, 0x12, 0x20, 0x40, 0x7FFF_FFFC, 0x8000_0000, 0xFFFF_FFC0,
        0xFFFF_FFEC, 0xFFFF_FFF0, 0xFFFF_FFF8, 0xFFFF_FFFC, 0xFFFF_FFFE, 0xFFFF_FFFF,
    ];
    for &at in edges {
        for &size in edges {
            for bytes in [8u32, 16, 32, 64] {
                let widened = u64::from(at) + u64::from(bytes) <= u64::from(size);
                let aligned = at.is_multiple_of(4);
                assert_eq!(fits(at, size, bytes), widened && aligned, "{at:#x} {size:#x} {bytes}");
                // A constant address `may_fit` refuses never fits any view.
                if !may_fit(at, bytes) {
                    assert!(!fits(at, size, bytes), "{at:#x} {size:#x} {bytes}");
                }
            }
        }
    }
    assert!(!may_fit(0xFFFF_FFFC, 8));
    assert!(!may_fit(0xFFFF_FFF0, 16));
    assert!(may_fit(0xFFFF_FFF0, 12));
    assert!(!may_fit(0x12, 8));
}

#[test]
fn on_is_the_default() {
    if std::env::var_os("VICTORY_SHADER_VEC_RAW_LOAD").is_some() {
        return;
    }
    let (w, layout, used) = constant_address(11, 8, 0x10);
    let on = lower_in(Some(true), &w, layout.clone(), used.clone());
    assert!(lower_in(None, &w, layout, used).dxil == on.dxil);
}

/// A constant address: the view's size picks the arm. Exactly fitting, the dwords go four a
/// load; one dword short (a partial trailing record), or a null view (size 0), each dword
/// goes alone, as off.
#[test]
fn a_table_srv_reads_wide_only_where_the_view_holds_every_dword() {
    const AT: u32 = 0x10;
    for (op, n) in OPS {
        let (w, layout, used) = constant_address(op, n, AT);
        let (off, on) = (
            lower_in(Some(false), &w, layout.clone(), used.clone()),
            lower_in(Some(true), &w, layout, used),
        );
        assert!(off.module.calls(DIMENSIONS).is_empty(), "x{n} off reads no size");
        assert_eq!(on.module.calls(DIMENSIONS).len(), 1, "x{n} on reads the size once");
        // Both arms, one handle: the size's and every load's.
        let raw = on.module.calls(RAW_LOAD);
        assert_eq!(raw.len(), n as usize + n.div_ceil(4) as usize, "x{n}: both arms");
        let h = on.module.calls(DIMENSIONS)[0].1[1];
        assert!(raw.iter().all(|(_, args)| args[1] == h), "x{n}: one handle");
        let bytes = 4 * n;
        for size in [0, 12, AT + bytes - 4, AT + bytes, AT + bytes + 4, 0x8000_0000, u32::MAX] {
            assert_eq!(run_loads(&off, size, 0), per_dword(AT, n), "x{n} off, size {size:#x}");
            let expected = if fits(AT, size, bytes) { wide(AT, n) } else { per_dword(AT, n) };
            let got = run_loads(&on, size, 0);
            assert_eq!(got, expected, "x{n} on, size {size:#x}");
            assert_eq!(dwords(&got), dwords(&per_dword(AT, n)), "x{n} size {size:#x}: same dwords");
        }
        assert_eq!(run_loads(&on, AT + bytes, 0), wide(AT, n), "x{n}: exactly fits");
        assert_eq!(run_loads(&on, AT + bytes - 4, 0), per_dword(AT, n), "x{n}: one dword short");
        assert_eq!(run_loads(&on, 0, 0), per_dword(AT, n), "x{n}: null view");
    }
}

/// A single dword has nothing to join: as off.
#[test]
fn a_single_dword_is_as_before() {
    let (w, layout, used) = constant_address(8, 1, 0x10);
    let off = lower_in(Some(false), &w, layout.clone(), used.clone());
    assert!(lower_in(Some(true), &w, layout, used).dxil == off.dxil);
}

/// A constant address that is misaligned, or whose last byte is past 2^32 (`0xfffffffc + 4`
/// wraps to 0 in the per-dword form), never fits: the per-dword form alone, byte for byte.
#[test]
fn constant_addresses_that_never_fit_stay_per_dword() {
    // (offset as the 21-bit field, opcode, dwords)
    let cases = [
        (0x1F_FFFC, 9, 2),  // 0xfffffffc: the second dword at 0
        (0x1F_FFF8, 10, 4), // 0xfffffff8: dwords 2 and 3 at 0 and 4
        (0x1F_FFF0, 10, 4), // 0xfffffff0: the end is 2^32
        (0x12, 9, 2),       // misaligned
        (0x12, 11, 8),
    ];
    for (offset, op, n) in cases {
        let (w, layout, used) = constant_address(op, n, offset);
        let off = lower_in(Some(false), &w, layout.clone(), used.clone());
        let on = lower_in(Some(true), &w, layout, used);
        assert!(on.dxil == off.dxil, "offset {offset:#x} x{n}");
        assert!(on.module.calls(DIMENSIONS).is_empty());
    }
}

/// An address known only at run time: bounds, alignment and wrap are tested there.
#[test]
fn a_run_time_address_is_tested_for_bounds_alignment_and_wrap() {
    // (address, view size, takes the wide arm) for four dwords (16 bytes)
    let x4 = [
        (0x10, 0x20, true),
        (0, 16, true),
        (0xFFFF_FFEC, 0xFFFF_FFFC, true),
        (0, 12, false),                  // partial trailing record (Z3 counterexample)
        (0xFFFF_FFFC, 12, false),        // 32-bit end wraps (Z3 counterexample)
        (0xFFFF_FFFC, u32::MAX, false),  // wraps under the largest view
        (0xFFFF_FFF0, u32::MAX, false),  // end 2^32
        (0x12, 0x100, false),            // misaligned
        (0x10, 0, false),                // null view
    ];
    let (w, layout, used) = root_constant_address(10, 4);
    let (off, on) = (
        lower_in(Some(false), &w, layout.clone(), used.clone()),
        lower_in(Some(true), &w, layout, used),
    );
    for (at, size, fast) in x4 {
        assert_eq!(fits(at, size, 16), fast, "{at:#x} {size:#x}");
        let expected = if fast { wide(at, 4) } else { per_dword(at, 4) };
        assert_eq!(run_loads(&on, size, at), expected, "{at:#x} {size:#x}");
        assert_eq!(run_loads(&off, size, at), per_dword(at, 4), "off {at:#x} {size:#x}");
    }
    // x2, x8, x16 by the model.
    for (op, n) in [(9, 2), (11, 8), (12, 16)] {
        let (w, layout, used) = root_constant_address(op, n);
        let on = lower_in(Some(true), &w, layout, used);
        for (at, size, _) in x4 {
            let expected = if fits(at, size, 4 * n) { wide(at, n) } else { per_dword(at, n) };
            assert_eq!(run_loads(&on, size, at), expected, "x{n} {at:#x} {size:#x}");
        }
    }
}

/// An unclassified `ResourceHeap` slot (which can hold a raw UAV with stride 1 just like a
/// raw SRV) must stay on the per-dword path, byte-identical to off.
#[test]
fn unclassified_resource_heap_slot_stays_per_dword() {
    // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0; s_buffer_load_dwordx4 s[16:19], s[8:11], 0
    let mut w = vec![
        0xBE81_0380,
        0xF408_0200, 0xFA00_0000,
        0xF400_0404 | 10 << 18, 0xFA00_0000,
    ];
    keep_sgprs(&mut w, 16, 4);
    w.push(S_ENDPGM);
    let layout = vec![root(RootType::ResourceHeap, 0, 1)];
    let off = lower_in(Some(false), &w, layout.clone(), vec![]);
    let on = lower_in(Some(true), &w, layout, vec![]);
    assert!(on.dxil == off.dxil, "unclassified ResourceHeap slot must stay byte-identical to off");
    assert!(on.module.calls(DIMENSIONS).is_empty());
}

/// A `Source::Built` direct root SRV (which has no view length under `VICTORY_ROOT_SRV_DIRECT=1`)
/// must stay on the per-dword path, byte-identical to off.
#[test]
fn built_root_srv_stays_per_dword() {
    // Root descriptor VA in s[0:1]; build 4-dword buffer descriptor in s[8:11] and load x4.
    let mut w = vec![
        0xBE88_0300, // s_mov_b32 s8, s0
        0xBE89_0301, // s_mov_b32 s9, s1
        0xBE8A_03FF, 0x0000_0100, // s_mov_b32 s10, 0x100
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF400_0404 | 10 << 18, 0xFA00_0000, // s_buffer_load_dwordx4 s[16:19], s[8:11], 0
    ];
    keep_sgprs(&mut w, 16, 4);
    w.push(S_ENDPGM);
    let layout = vec![root(RootType::Descriptor, 0, 2)];
    let used = vec![UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Descriptor,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    let off = lower_in(Some(false), &w, layout.clone(), used.clone());
    let on = lower_in(Some(true), &w, layout, used);
    assert!(on.dxil == off.dxil, "Source::Built root SRV must stay byte-identical to off");
    assert!(on.module.calls(DIMENSIONS).is_empty());
}
