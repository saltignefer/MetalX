//! The fragment printer on pixel modules built by hand: the signature as MSC links it, the
//! pixel-only operations, the linkage check against a producer, and the fallbacks.

use super::PixelStage;
use super::fragment::{Varying, print};
use super::{
    DiscardArms, Fragment, MathMode, capture_fragments, fragment_for, offer_fragment, producer_varyings,
    take_discard_arms, with_discard_return,
};
use crate::emit::bitcode::{Attr, Bin, Cast, Module, Term, Ty, V};
use crate::emit::container::{self, SigElement};

struct B {
    m: Module,
    void: Ty,
    i1: Ty,
    i8: Ty,
    i32: Ty,
    f32: Ty,
    handle: Ty,
    props: Ty,
    res_ret: Ty,
}

impl B {
    fn new() -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        assert_eq!(m.new_block(), 0);
        B { m, void, i1, i8, i32, f32, handle, props, res_ret }
    }

    fn op(&mut self, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
        let mut params = vec![self.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self.m.function(&format!("dx.op.{name}"), fty, Some(Attr::ReadNone), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(0, f, all)
    }

    fn heap(&mut self, index: u32, sampler: bool, p0: u32, p1: u32) -> V {
        let index = self.m.i32(index);
        let (s, n) = (self.m.bool(sampler), self.m.bool(false));
        let handle = self.handle;
        let h = self.op("createHandleFromHeap", handle, 218, &[index, s, n]);
        let p = [self.m.i32(p0), self.m.i32(p1)];
        let p = self.m.aggregate(self.props, &p);
        self.op("annotateHandle", handle, 216, &[h, p])
    }

    /// `loadInput` of element `id`, column `col`, as `ty`.
    fn input(&mut self, ty: Ty, id: u32, col: u8) -> V {
        let suffix = if ty == self.f32 { "f32" } else if ty == self.i1 { "i1" } else { "i32" };
        let args = [self.m.i32(id), self.m.i32(0), self.m.i8(col), self.m.undef(self.i32)];
        self.op(&format!("loadInput.{suffix}"), ty, 4, &args)
    }

    /// `storeOutput` of `value` to element `id`, column `col`.
    fn output(&mut self, id: u32, col: u8, value: V) {
        let ty = self.m.type_of(value);
        let suffix = if ty == self.f32 { "f32" } else { "i32" };
        let args = [self.m.i32(id), self.m.i32(0), self.m.i8(col), value];
        let void = self.void;
        self.op(&format!("storeOutput.{suffix}"), void, 5, &args);
    }

    fn fragment(&mut self, inputs: &[SigElement], outputs: &[SigElement]) -> Fragment {
        self.m.terminate(0, Term::Ret);
        print(&self.m, inputs, outputs, PixelStage { wave: Some(32), ..PixelStage::default() }).unwrap_or_else(|e| panic!("{e}"))
    }
}

fn element(name: &str, index: u32, kind: u8, comp: u8, interp: u8, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp,
        row: Some(index),
        col: 0,
        cols,
        usage: (1 << cols) - 1,
        half: false,
    }
}

fn position() -> SigElement {
    element("SV_Position", 0, 3, 9, 4, 4)
}

fn target(index: u32, comp: u8) -> SigElement {
    element("SV_Target", index, 16, comp, 0, 4)
}

fn source(f: &Fragment) -> String {
    let s = f.source(&[], MathMode::Safe).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.matches('{').count(), s.matches('}').count(), "balanced braces:\n{s}");
    s
}

#[test]
fn varyings_link_by_msc_user_names_and_targets_are_four_wide() {
    let mut b = B::new();
    let f32 = b.f32;
    let u = b.input(f32, 1, 1);
    let x = b.input(f32, 0, 0);
    b.output(0, 0, u);
    b.output(0, 3, x);
    let inputs = [position(), element("TEXCOORD", 3, 0, 9, 2, 2)];
    let f = b.fragment(&inputs, &[target(0, 9)]);
    assert!(f.roots().is_empty());
    assert_eq!(f.varyings(), [Varying { name: "texcoord3".into(), ty: "float2".into() }]);
    let s = source(&f);
    assert!(s.contains("struct VmIn {\n    float2 v1 [[user(texcoord3), center_perspective]];\n};"), "{s}");
    assert!(s.contains("struct VmOut {\n    float4 c0 [[color(0)]];\n};"), "{s}");
    assert!(s.contains("fragment VmOut vm_main(\n    VmIn vm_vary [[stage_in]],\n    float4 vm_pos [[position]],\n"), "{s}");
    // The three buffers MSC's fragment functions take, at the same indices as compute's.
    assert!(s.contains("    constant uchar* res [[buffer(0)]],\n    constant uchar* smp [[buffer(1)]],\n    constant uchar* top [[buffer(2)]],\n"), "{s}");
    assert!(s.contains("VmOut vm_out = {};"), "{s}");
    assert!(s.contains(" = vm_vary.v1[1];"), "{s}");
    assert!(s.contains(" = vm_pos[0];"), "{s}");
    assert!(s.contains("vm_out.c0[0] = as_type<float>(as_type<uint>(v"), "{s}");
    assert!(s.contains("vm_out.c0[3] = "), "{s}");
    assert!(s.contains("return vm_out;"), "{s}");
    assert!(!s.contains("kernel void"), "{s}");
    assert!(!s.contains("max_total_threads_per_threadgroup"), "{s}");
}

#[test]
fn fragment_sources_ask_for_safe_math_unless_fast_is_given() {
    let mut b = B::new();
    let f32 = b.f32;
    let u = b.input(f32, 1, 1);
    b.output(0, 0, u);
    let inputs = [position(), element("TEXCOORD", 3, 0, 9, 2, 2)];
    let f = b.fragment(&inputs, &[target(0, 9)]);
    let safe = f.source(&[], MathMode::Safe).unwrap_or_else(|e| panic!("{e}"));
    let fast = f.source(&[], MathMode::Fast).unwrap_or_else(|e| panic!("{e}"));
    assert!(safe.starts_with(
        "#include <metal_stdlib>\n#if __METAL_VERSION__ < 320\n#error \"math_mode(safe) needs MSL 3.2\"\n#endif\n#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\nusing namespace metal;\n"
    ), "{safe}");
    assert!(fast.starts_with(
        "#include <metal_stdlib>\n#pragma METAL fp math_mode(fast)\n#pragma METAL fp contract(on)\nusing namespace metal;\n"
    ), "{fast}");
    assert!(!fast.contains("math_mode(safe)") && !fast.contains("contract(off)"), "{fast}");
    assert!(!safe.contains("math_mode(fast)") && !safe.contains("contract(on)"), "{safe}");
    assert!(fast.contains("fragment VmOut vm_main("), "{fast}");
    // Only the pragmas differ.
    assert_eq!(safe.replace(MathMode::Safe.pragmas(), ""), fast.replace(MathMode::Fast.pragmas(), ""));
}

#[test]
fn flat_integers_front_face_depth_discard_and_helper_lanes() {
    let mut b = B::new();
    let (i1, i32, f32) = (b.i1, b.i32, b.f32);
    let c = b.input(i32, 0, 0);
    let ff = b.input(i1, 1, 0);
    let z = b.input(f32, 2, 2);
    let helper = b.op("isHelperLane.i1", i1, 221, &[]);
    let kill = b.m.bin(0, Bin::And, ff, helper);
    let void = b.void;
    b.op("discard", void, 82, &[kill]);
    b.output(0, 1, c);
    b.output(1, 0, z);
    let inputs = [
        element("COLOR", 1, 0, 5, 1, 1),
        element("SV_IsFrontFace", 0, 13, 5, 1, 1),
        position(),
    ];
    let f = b.fragment(&inputs, &[target(1, 5), element("SV_Depth", 0, 17, 9, 0, 1)]);
    let s = source(&f);
    assert!(s.contains("    uint v0 [[user(color1), flat]];\n"), "{s}");
    assert!(s.contains("    bool vm_ff [[front_facing]],\n"), "{s}");
    assert!(s.contains("    uint4 c1 [[color(1)]];\n    float depth [[depth(any)]];\n"), "{s}");
    assert!(s.contains(" = vm_vary.v0;"), "{s}");
    assert!(s.contains(" = vm_ff;"), "{s}");
    assert!(s.contains(") { discard_fragment(); }"), "{s}");
    assert!(s.contains(" = simd_is_helper_thread();"), "{s}");
    assert!(s.contains("vm_out.c1[1] = v"), "{s}");
    assert!(s.contains("vm_out.depth = as_type<float>(as_type<uint>(v"), "{s}");
}

/// Lean (`with_fragment_lean`, W12-227): the same fragment with the lean prelude, its body
/// unchanged but for declarations moved into it; outside the scope the plain one prints.
#[test]
fn lean_fragments_take_the_lean_prelude() {
    let mut b = B::new();
    let (i1, i32, f32) = (b.i1, b.i32, b.f32);
    let c = b.input(i32, 0, 0);
    let ff = b.input(i1, 1, 0);
    let z = b.input(f32, 2, 2);
    let helper = b.op("isHelperLane.i1", i1, 221, &[]);
    let kill = b.m.bin(0, Bin::And, ff, helper);
    let void = b.void;
    b.op("discard", void, 82, &[kill]);
    b.output(0, 1, c);
    b.output(1, 0, z);
    let inputs = [
        element("COLOR", 1, 0, 5, 1, 1),
        element("SV_IsFrontFace", 0, 13, 5, 1, 1),
        position(),
    ];
    let outputs = [target(1, 5), element("SV_Depth", 0, 17, 9, 0, 1)];
    let plain = source(&b.fragment(&inputs, &outputs));
    let lean = source(&super::with_fragment_lean(true, || b.fragment(&inputs, &outputs)));
    assert!(!plain.contains("vm_zero_u4"), "{plain}");
    assert!(lean.contains("constant uint4 vm_zero_u4 = uint4(0u);"), "{lean}");
    assert!(lean.contains(") { discard_fragment(); }"), "{lean}");
    assert_eq!(source(&b.fragment(&inputs, &outputs)), plain, "the scope restores the plain form");
}

/// Fast bounds (`with_fragment_fast_bounds`, W12-242): a fragment's row reads call `vm_crow` and
/// its source takes the row helper; outside the scope the plain one prints.
#[test]
fn fast_bounds_fragments_read_rows_whole() {
    let mut b = B::new();
    let i32 = b.i32;
    let heap = b.heap(3, false, 13, 256);
    let row = b.m.i32(1);
    let cbuf_ret = b.m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
    let r = b.op("cbufferLoadLegacy.i32", cbuf_ret, 59, &[heap, row]);
    let x = b.m.extract(0, r, 2);
    b.output(0, 1, x);
    let outputs = [target(1, 5)];
    let plain = source(&b.fragment(&[position()], &outputs));
    let fast = source(&super::with_fragment_fast_bounds(true, || b.fragment(&[position()], &outputs)));
    assert!(plain.contains("uint4 vm_v = vm_cld4(vm_b, ulong(vm_o));"), "{plain}");
    assert!(fast.contains("uint4 vm_v = vm_crow(vm_b, ulong(vm_o));"), "{fast}");
    assert!(fast.contains(super::fast_bounds::ROWS_WIDE), "{fast}");
    let back = fast.replacen(super::fast_bounds::ROWS_WIDE, "", 1).replace("vm_crow(", "vm_cld4(");
    assert_eq!(back, plain);
    assert_eq!(source(&b.fragment(&[position()], &outputs)), plain, "the scope restores the plain form");
}

#[test]
fn a_pixel_program_without_outputs_returns_void() {
    let mut b = B::new();
    let f = b.fragment(&[], &[]);
    let s = source(&f);
    assert!(s.contains("fragment void vm_main(\n    constant uchar* res"), "{s}");
    assert!(!s.contains("VmIn"), "{s}");
    assert!(!s.contains("vm_out"), "{s}");
    assert!(s.contains("\nreturn;\n"), "{s}");
}

#[test]
fn implicit_lod_samples_print_in_fragments_only() {
    let mut b = B::new();
    let (res_ret, fu, iu) = (b.res_ret, b.m.undef(b.f32), b.m.undef(b.i32));
    let image = b.heap(5, false, 2, 0x409);
    let smp = b.heap(3, true, 14, 0);
    let (x, y) = (b.m.f32(1.0f32.to_bits()), b.m.f32(0.5f32.to_bits()));
    let r = b.op("sample.f32", res_ret, 60, &[image, smp, x, y, fu, fu, iu, iu, iu, fu]);
    let bias = b.m.f32(2.0f32.to_bits());
    let clamp = b.m.f32(1.0f32.to_bits());
    let q = b.op("sampleBias.f32", res_ret, 61, &[image, smp, x, y, fu, fu, iu, iu, iu, bias, clamp]);
    let (r0, q0) = (b.m.extract(0, r, 0), b.m.extract(0, q, 0));
    b.output(0, 0, r0);
    b.output(0, 1, q0);
    let f = b.fragment(&[], &[target(0, 9)]);
    let s = source(&f);
    let xy = "float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u))";
    assert!(s.contains(&format!("vm_t.sample(vm_s, {xy});")), "{s}");
    assert!(
        s.contains(&format!("vm_t.sample(vm_s, {xy}, bias(as_type<float>(0x40000000u)), min_lod_clamp(as_type<float>(0x3f800000u)));")),
        "{s}"
    );
    // MSC passes neither the sampler's bias nor the view's minimum LOD to implicit samples.
    assert!(!s.contains("vm_min_lod(res, "), "{s}");
    assert!(!s.contains("vm_smp_bias(smp, "), "{s}");
    // The same module is no kernel.
    let why = super::print(&b.m, [32, 1, 1], None).unwrap_err();
    assert!(why.0.contains("opcode 60"), "{why}");
}

/// `sampleCmp` (64) of `image` with `cmp` against reference `reference` at `coords`, with
/// `offsets` and `clamp`; its first channel.
fn sample_cmp(b: &mut B, image: V, cmp: V, coords: [V; 4], offsets: [V; 3], reference: V, clamp: V) -> V {
    let res_ret = b.res_ret;
    let mut args = vec![image, cmp];
    args.extend(coords);
    args.extend(offsets);
    args.extend([reference, clamp]);
    let r = b.op("sampleCmp.f32", res_ret, 64, &args);
    b.m.extract(0, r, 0)
}

#[test]
fn implicit_lod_comparisons_print_sample_compare_in_fragments_only() {
    let mut b = B::new();
    let (fu, iu) = (b.m.undef(b.f32), b.m.undef(b.i32));
    let shadow = b.heap(5, false, 2, 0x409);
    let layers = b.heap(6, false, 7, 0x409);
    let cube = b.heap(7, false, 5, 0x409);
    let row = b.heap(8, false, 1, 0x409);
    let cmp = b.heap(3, true, 14 | 0x8000, 0);
    let (x, y, z) = (b.m.f32(1.0f32.to_bits()), b.m.f32(0.5f32.to_bits()), b.m.f32(0.25f32.to_bits()));
    let slice = b.m.f32(2.0f32.to_bits());
    let reference = b.m.f32(0.75f32.to_bits());
    let (one, minus_two) = (b.m.i32(1), b.m.i32(-2i32 as u32));
    let plain = sample_cmp(&mut b, shadow, cmp, [x, y, fu, fu], [iu, iu, iu], reference, fu);
    let shifted = sample_cmp(&mut b, shadow, cmp, [x, y, fu, fu], [one, minus_two, iu], reference, fu);
    let layered = sample_cmp(&mut b, layers, cmp, [x, y, slice, fu], [iu, iu, iu], reference, fu);
    let faced = sample_cmp(&mut b, cube, cmp, [x, y, z, fu], [iu, iu, iu], reference, fu);
    let rowed = sample_cmp(&mut b, row, cmp, [x, fu, fu, fu], [one, iu, iu], reference, fu);
    for (k, v) in [plain, shifted, layered, faced].into_iter().enumerate() {
        b.output(0, k as u8, v);
    }
    b.output(1, 0, rowed);
    let f = b.fragment(&[], &[target(0, 9), target(1, 9)]);
    let s = source(&f);
    let xy = "float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u))";
    let r = "as_type<float>(0x3f400000u)";
    assert!(s.contains("vm_tex<depth2d<float, access::sample>>(res, 0x5u);"), "{s}");
    assert!(s.contains(&format!("float4 vm_r = float4(vm_t.sample_compare(vm_s, {xy}, {r}));")), "{s}");
    assert!(s.contains(&format!("float4 vm_r = float4(vm_t.sample_compare(vm_s, {xy}, {r}, int2(1, -2)));")), "{s}");
    // An array's slice is the layer argument, a cube's coordinate its direction.
    assert!(s.contains("vm_tex<depth2d_array<float, access::sample>>(res, 0x6u);"), "{s}");
    assert!(s.contains("uint vm_a = vm_layer(as_type<float>(0x40000000u), vm_t.get_array_size());"), "{s}");
    assert!(s.contains(&format!("vm_t.sample_compare(vm_s, {xy}, vm_a, {r})")), "{s}");
    assert!(s.contains("vm_tex<depthcube<float, access::sample>>(res, 0x7u);"), "{s}");
    let xyz = "float3(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u), as_type<float>(0x3e800000u))";
    assert!(s.contains(&format!("vm_t.sample_compare(vm_s, {xyz}, {r})")), "{s}");
    // A Texture1D is the centre row of its height-one host texture, offset along u alone.
    let u = "float2(as_type<float>(0x3f800000u), 0.5f)";
    assert!(s.contains(&format!("vm_t.sample_compare(vm_s, {u}, {r}, int2(1, 0))")), "{s}");
    // As MSC: neither the sampler's bias nor the view's minimum LOD, and no level.
    assert!(!s.contains("vm_min_lod(res, "), "{s}");
    assert!(!s.contains("vm_smp_bias(smp, "), "{s}");
    assert!(!s.contains("level("), "{s}");
    // The same module is no kernel.
    let why = super::print(&b.m, [32, 1, 1], None).unwrap_err();
    assert!(why.0.contains("opcode 64"), "{why}");
}

/// W12-160c: a `sampleCmp` with a defined clamp (`image_sample_c_cl`, or the view's minimum
/// LOD under `VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD=1`) prints as `sample_compare` with
/// `min_lod_clamp` before the offset (MSL 2.2+ lod_options of depth textures), not a fallback.
#[test]
fn sample_cmp_with_a_clamp_prints_min_lod_clamp() {
    let mut b = B::new();
    let iu = b.m.undef(b.i32);
    let fu = b.m.undef(b.f32);
    let shadow = b.heap(5, false, 2, 0x409);
    let layers = b.heap(6, false, 7, 0x409);
    let cube = b.heap(7, false, 5, 0x409);
    let cmp = b.heap(3, true, 14 | 0x8000, 0);
    let (x, y, z) = (b.m.f32(1.0f32.to_bits()), b.m.f32(0.5f32.to_bits()), b.m.f32(0.25f32.to_bits()));
    let (reference, cl) = (b.m.f32(0.75f32.to_bits()), b.m.f32(2.0f32.to_bits()));
    let (one, minus_two) = (b.m.i32(1), b.m.i32(-2i32 as u32));
    let plain = sample_cmp(&mut b, shadow, cmp, [x, y, fu, fu], [iu, iu, iu], reference, cl);
    let shifted = sample_cmp(&mut b, shadow, cmp, [x, y, fu, fu], [one, minus_two, iu], reference, cl);
    let layered = sample_cmp(&mut b, layers, cmp, [x, y, cl, fu], [iu, iu, iu], reference, cl);
    let faced = sample_cmp(&mut b, cube, cmp, [x, y, z, fu], [iu, iu, iu], reference, cl);
    for (k, v) in [plain, shifted, layered, faced].into_iter().enumerate() {
        b.output(0, k as u8, v);
    }
    let f = b.fragment(&[], &[target(0, 9)]);
    let s = source(&f);
    let xy = "float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u))";
    let xyz = "float3(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u), as_type<float>(0x3e800000u))";
    let (r, m) = ("as_type<float>(0x3f400000u)", "min_lod_clamp(as_type<float>(0x40000000u))");
    assert!(s.contains(&format!("float4 vm_r = float4(vm_t.sample_compare(vm_s, {xy}, {r}, {m}));")), "{s}");
    assert!(s.contains(&format!("vm_t.sample_compare(vm_s, {xy}, {r}, {m}, int2(1, -2))")), "{s}");
    assert!(s.contains(&format!("vm_t.sample_compare(vm_s, {xy}, vm_a, {r}, {m})")), "{s}");
    assert!(s.contains(&format!("vm_t.sample_compare(vm_s, {xyz}, {r}, {m})")), "{s}");
    assert!(!s.contains("level("), "{s}");
}

#[test]
fn sample_cmp_outside_the_subset_falls_back() {
    let refused = |make: &dyn Fn(&mut B) -> V| {
        let mut b = B::new();
        let v = make(&mut b);
        b.output(0, 0, v);
        b.m.terminate(0, Term::Ret);
        print(&b.m, &[], &[target(0, 9)], PixelStage::default()).unwrap_err().0
    };
    let parts = |b: &mut B| {
        let (fu, iu) = (b.m.undef(b.f32), b.m.undef(b.i32));
        let x = b.m.f32(1.0f32.to_bits());
        (fu, iu, x)
    };
    // A 3D texture has no comparison form; nor does an integer one.
    let why = refused(&|b: &mut B| {
        let (fu, iu, x) = parts(b);
        let (image, cmp) = (b.heap(5, false, 4, 0x409), b.heap(3, true, 14 | 0x8000, 0));
        sample_cmp(b, image, cmp, [x, x, x, fu], [iu, iu, iu], x, fu)
    });
    assert!(why.contains("opcode 64 on resource kind 4"), "{why}");
    let why = refused(&|b: &mut B| {
        let (fu, iu, x) = parts(b);
        let (image, cmp) = (b.heap(5, false, 2, 0x405), b.heap(3, true, 14 | 0x8000, 0));
        sample_cmp(b, image, cmp, [x, x, fu, fu], [iu, iu, iu], x, fu)
    });
    assert!(why.contains("on a uint texture"), "{why}");
}

/// `calculateLOD` (81) of `image` with `smp` at `coords`, clamped or not.
fn calculate_lod(b: &mut B, image: V, smp: V, coords: [V; 3], clamped: bool) -> V {
    let f32 = b.f32;
    let c = b.m.bool(clamped);
    b.op("calculateLOD.f32", f32, 81, &[image, smp, coords[0], coords[1], coords[2], c])
}

#[test]
fn level_of_detail_queries_print_calculate_lod_in_fragments_only() {
    let mut b = B::new();
    let fu = b.m.undef(b.f32);
    let flat = b.heap(5, false, 2, 0x409);
    let layers = b.heap(6, false, 7, 0x409);
    let cube = b.heap(7, false, 5, 0x409);
    let row = b.heap(8, false, 1, 0x409);
    let volume = b.heap(9, false, 4, 0x409);
    let smp = b.heap(3, true, 14, 0);
    let (x, y, z) = (b.m.f32(1.0f32.to_bits()), b.m.f32(0.5f32.to_bits()), b.m.f32(0.25f32.to_bits()));
    let lods = [
        calculate_lod(&mut b, flat, smp, [x, y, fu], true),
        calculate_lod(&mut b, flat, smp, [x, y, fu], false),
        // The emitter passes only the spatial coordinates of an array.
        calculate_lod(&mut b, layers, smp, [x, y, fu], true),
        calculate_lod(&mut b, cube, smp, [x, y, z], false),
        calculate_lod(&mut b, row, smp, [x, fu, fu], true),
        calculate_lod(&mut b, volume, smp, [x, y, z], true),
    ];
    for (k, &v) in lods.iter().enumerate() {
        b.output(k as u32 / 4, (k % 4) as u8, v);
    }
    let f = b.fragment(&[], &[target(0, 9), target(1, 9)]);
    let s = source(&f);
    let xy = "float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u))";
    let xyz = "float3(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u), as_type<float>(0x3e800000u))";
    let printed = |n: usize, call: &str, coord: &str| {
        let V::Inst(i) = lods[n] else { unreachable!() };
        format!("v{i} = vm_t.{call}(vm_s, {coord});")
    };
    assert!(s.contains("vm_tex<texture2d<float, access::sample>>(res, 0x5u);"), "{s}");
    assert!(s.contains(&printed(0, "calculate_clamped_lod", xy)), "{s}");
    assert!(s.contains(&printed(1, "calculate_unclamped_lod", xy)), "{s}");
    assert!(s.contains("vm_tex<texture2d_array<float, access::sample>>(res, 0x6u);"), "{s}");
    assert!(s.contains(&printed(2, "calculate_clamped_lod", xy)), "{s}");
    assert!(s.contains("vm_tex<texturecube<float, access::sample>>(res, 0x7u);"), "{s}");
    assert!(s.contains(&printed(3, "calculate_unclamped_lod", xyz)), "{s}");
    assert!(s.contains("vm_tex<texture2d<float, access::sample>>(res, 0x8u);"), "{s}");
    assert!(s.contains(&printed(4, "calculate_clamped_lod", "float2(as_type<float>(0x3f800000u), 0.5f)")), "{s}");
    assert!(s.contains("vm_tex<texture3d<float, access::sample>>(res, 0x9u);"), "{s}");
    assert!(s.contains(&printed(5, "calculate_clamped_lod", xyz)), "{s}");
    // As the implicit samples it reports: no sampler bias, no view minimum LOD.
    assert!(!s.contains("vm_min_lod(res, "), "{s}");
    assert!(!s.contains("vm_smp_bias(smp, "), "{s}");
    assert!(!s.contains("get_array_size"), "{s}");
    // The same module is no kernel.
    let why = super::print(&b.m, [32, 1, 1], None).unwrap_err();
    assert!(why.0.contains("opcode 81"), "{why}");
}

#[test]
fn calculate_lod_outside_the_subset_falls_back() {
    let refused = |p0: u32, p1: u32, clamped: Option<bool>| {
        let mut b = B::new();
        let fu = b.m.undef(b.f32);
        let x = b.m.f32(1.0f32.to_bits());
        let image = b.heap(5, false, p0, p1);
        let smp = b.heap(3, true, 14, 0);
        let lod = match clamped {
            Some(c) => calculate_lod(&mut b, image, smp, [x, x, fu], c),
            None => {
                // A clamp flag that is not a constant.
                let i1 = b.i1;
                let c = b.input(i1, 0, 0);
                let f32 = b.f32;
                b.op("calculateLOD.f32", f32, 81, &[image, smp, x, x, fu, c])
            }
        };
        b.output(0, 0, lod);
        b.m.terminate(0, Term::Ret);
        let ff = element("SV_IsFrontFace", 0, 13, 5, 1, 1);
        print(&b.m, &[ff], &[target(0, 9)], PixelStage::default()).unwrap_err().0
    };
    assert!(refused(2 | 0x1000, 0x409, Some(true)).contains("UAV"));
    assert!(refused(2, 0x405, Some(true)).contains("calculateLOD on a uint texture"));
    assert!(refused(3, 0x409, Some(true)).contains("calculateLOD on resource kind 3"));
    assert!(refused(2, 0x409, None).contains("clamp flag is not a constant"));
}

#[test]
fn signatures_outside_the_subset_fall_back() {
    let refused = |inputs: &[SigElement], outputs: &[SigElement]| {
        let mut b = B::new();
        b.m.terminate(0, Term::Ret);
        print(&b.m, inputs, outputs, PixelStage::default()).unwrap_err().0
    };
    let noperspective = element("SV_Barycentrics", 0, 28, 9, 4, 3);
    assert!(refused(&[noperspective], &[]).contains("SV_Barycentrics with interpolation mode 4"));
    assert!(refused(&[element("SV_CullDistance", 0, 7, 9, 2, 1)], &[]).contains("kind 7"));
    assert!(refused(&[element("TEXCOORD", 0, 0, 5, 2, 1)], &[]).contains("interpolated integer"));
    assert!(refused(&[element("TEXCOORD", 0, 0, 9, 0, 1)], &[]).contains("interpolation mode 0"));
    assert!(refused(&[element("SV_Position", 0, 3, 9, 5, 4)], &[]).contains("SV_Position"));
    assert!(refused(&[element("SV_PrimitiveID", 0, 10, 5, 1, 1)], &[]).contains("kind 10"));
    assert!(refused(&[], &[element("SV_Coverage", 0, 14, 5, 0, 1)]).contains("kind 14"));
    // Conservative depth and coverage outputs stay on MSC (see the module notes).
    assert!(refused(&[], &[element("SV_DepthLessEqual", 0, 18, 9, 0, 1)]).contains("kind 18"));
    assert!(refused(&[], &[element("SV_DepthGreaterEqual", 0, 19, 9, 0, 1)]).contains("kind 19"));
    assert!(refused(&[], &[element("SV_StencilRef", 0, 20, 5, 0, 1)]).contains("kind 20"));
    let twice = [element("TEXCOORD", 0, 0, 9, 2, 2), element("texcoord", 0, 0, 9, 2, 2)];
    assert!(refused(&twice, &[]).contains("two inputs"));
    assert!(refused(&[element("TEX-COORD", 0, 0, 9, 2, 2)], &[]).contains("semantic name"));
    // Wave64 and compute-only operations.
    let mut b = B::new();
    b.m.terminate(0, Term::Ret);
    assert!(print(&b.m, &[], &[], PixelStage { wave: Some(64), ..PixelStage::default() }).unwrap_err().0.contains("wave size 64"));
    let mut b = B::new();
    let i32 = b.i32;
    let zero = b.m.i32(0);
    let tid = b.op("threadId.i32", i32, 93, &[zero]);
    b.output(0, 0, tid);
    b.m.terminate(0, Term::Ret);
    assert!(print(&b.m, &[], &[target(0, 5)], PixelStage::default()).unwrap_err().0.contains("in a pixel program"));
    // An input element the signature does not have.
    let mut b = B::new();
    let f32 = b.f32;
    let x = b.input(f32, 4, 0);
    b.output(0, 0, x);
    b.m.terminate(0, Term::Ret);
    assert!(print(&b.m, &[position()], &[target(0, 9)], PixelStage::default()).unwrap_err().0.contains("signature element 4"));
}

#[test]
fn links_with_needs_every_varying_written_at_its_type() {
    let mut b = B::new();
    let f32 = b.f32;
    let x = b.input(f32, 0, 0);
    b.output(0, 0, x);
    let f = b.fragment(&[element("TEXCOORD", 1, 0, 9, 2, 3)], &[target(0, 9)]);
    let v = |name: &str, ty: &str| Varying { name: name.into(), ty: ty.into() };
    assert!(f.links_with(&[v("color0", "float4"), v("texcoord1", "float3")]).is_ok());
    // MSC's own fragments take a narrower or wider vector (`allow_mismatched_component_counts`);
    // a source fragment does not.
    let why = f.links_with(&[v("texcoord1", "float4")]).unwrap_err();
    assert!(why.0.contains("float3 in the fragment, float4 in the producer"), "{why}");
    assert!(f.links_with(&[v("texcoord0", "float3")]).unwrap_err().0.contains("not written"));
}

#[test]
fn producer_varyings_read_the_output_signature_as_msc_names_it() {
    let outputs = [
        position(),
        element("TEXCOORD", 0, 0, 9, 2, 2),
        element("COLOR", 1, 0, 5, 1, 1),
        SigElement { col: 1, cols: 3, ..element("NORMAL", 0, 0, 9, 2, 3) },
    ];
    let osg1 = container::signature(&outputs, false);
    let dxil = container::build(&[(b"OSG1", &osg1[..])]);
    let v = producer_varyings(&dxil).unwrap();
    let want = [("color1", "uint"), ("normal0", "float3"), ("texcoord0", "float2")]
        .map(|(name, ty)| Varying { name: name.into(), ty: ty.into() });
    assert_eq!(v, want);
    // No output signature: nothing written.
    assert_eq!(producer_varyings(&container::build(&[])).unwrap(), []);
}

#[test]
fn pixel_modules_are_offered_only_while_capturing_fragments() {
    let mut b = B::new();
    b.m.terminate(0, Term::Ret);
    let _ = (b.i8, b.props);
    offer_fragment(b"outside", &b.m, &[], &[], PixelStage::default());
    let ((), offered) = capture_fragments(|| offer_fragment(b"inside", &b.m, &[], &[], PixelStage::default()));
    assert_eq!(offered.len(), 1);
    assert_eq!(offered[0].0, b"inside");
    assert!(offered[0].1.is_ok());
    // Compute captures do not see pixel modules.
    let ((), kernels) = super::capture(|| offer_fragment(b"pixel", &b.m, &[], &[], PixelStage::default()));
    assert!(kernels.is_empty());
    let found = fragment_for(b"second", || {
        offer_fragment(b"first", &b.m, &[], &[], PixelStage::default());
        offer_fragment(b"second", &b.m, &[], &[], PixelStage::default());
    });
    assert!(found.is_ok());
    let missing = fragment_for(b"other", || offer_fragment(b"first", &b.m, &[], &[], PixelStage::default()));
    assert!(missing.unwrap_err().0.contains("no pixel module"));
}

#[test]
fn front_face_loaded_as_the_emitters_i32_is_all_ones_or_zero() {
    // The emitter declares SV_IsFrontFace a uint and loads it as `loadInput.i32`.
    let mut b = B::new();
    let i32 = b.i32;
    let ff = b.input(i32, 0, 0);
    b.output(0, 0, ff);
    let f = b.fragment(&[element("SV_IsFrontFace", 0, 13, 5, 1, 1)], &[target(0, 5)]);
    let s = source(&f);
    assert!(s.contains("    bool vm_ff [[front_facing]],\n"), "{s}");
    assert!(s.contains(" = vm_ff ? 0xffffffffu : 0u;"), "{s}");
    assert!(s.contains("vm_out.c0[0] = v"), "{s}");
}

#[test]
fn early_depth_stencil_programs_get_early_fragment_tests() {
    let early = PixelStage { wave: Some(32), early_depth: true, ..PixelStage::default() };
    let mut b = B::new();
    let f32 = b.f32;
    let x = b.input(f32, 0, 0);
    b.output(0, 0, x);
    b.m.terminate(0, Term::Ret);
    let f = print(&b.m, &[position()], &[target(0, 9)], early).unwrap_or_else(|e| panic!("{e}"));
    let s = source(&f);
    assert!(s.contains("[[early_fragment_tests]] fragment VmOut vm_main(\n"), "{s}");
    // Without the flag, no attribute.
    let late = print(&b.m, &[position()], &[target(0, 9)], PixelStage::default()).unwrap();
    assert!(!source(&late).contains("early_fragment_tests"));
    // Metal refuses early tests on a function that writes depth: MSC keeps it.
    let mut b = B::new();
    let f32 = b.f32;
    let z = b.input(f32, 0, 2);
    b.output(0, 0, z);
    b.m.terminate(0, Term::Ret);
    let why = print(&b.m, &[position()], &[element("SV_Depth", 0, 17, 9, 0, 1)], early).unwrap_err();
    assert!(why.0.contains("early depth"), "{why}");
}

/// W12-29: a console wave64 pixel program prints when none of its ops depends on the wave's
/// width. A quad swap and an implicit-LOD sample (derivatives of the lane's quad) read the
/// same four lanes in a wave of 32 or 64: the source is the one a wave32 program gets.
#[test]
fn console_wave64_pixel_programs_without_wave_ops_print() {
    let wave64 = PixelStage { guest_wave64: true, ..PixelStage::default() };
    let mut b = B::new();
    let (res_ret, f32, fu, iu) = (b.res_ret, b.f32, b.m.undef(b.f32), b.m.undef(b.i32));
    let u = b.input(f32, 0, 0);
    let across = b.m.i8(0);
    let x = b.op("quadOp.f32", f32, 123, &[u, across]);
    let lane = b.m.i32(2);
    let y = b.op("quadReadLaneAt.f32", f32, 122, &[u, lane]);
    let image = b.heap(5, false, 2, 0x409);
    let smp = b.heap(3, true, 14, 0);
    let r = b.op("sample.f32", res_ret, 60, &[image, smp, x, y, fu, fu, iu, iu, iu, fu]);
    let r0 = b.m.extract(0, r, 0);
    b.output(0, 0, r0);
    b.m.terminate(0, Term::Ret);
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1)];
    let outputs = [target(0, 9)];
    let f = print(&b.m, &inputs, &outputs, wave64).unwrap_or_else(|e| panic!("{e}"));
    let wave32 = print(&b.m, &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(f, wave32, "printed as the same program in wave32");
    let s = source(&f);
    assert!(s.contains("quad_shuffle_xor("), "{s}");
    assert!(s.contains("quad_shuffle("), "{s}");
    assert!(s.contains("vm_t.sample(vm_s, float2("), "{s}");
    let ((), offered) = capture_fragments(|| offer_fragment(b"w64", &b.m, &inputs, &outputs, wave64));
    assert_eq!(offered[0].1, Ok(f));
}

/// W12-29: a console wave64 pixel program with any op whose result depends on the wave's
/// width (the printer's are 32 lanes wide) is refused, naming the op; the same module as a
/// wave32 program is not refused for it.
#[test]
fn console_wave64_pixel_programs_with_wave_ops_fall_back() {
    let wave64 = PixelStage { guest_wave64: true, ..PixelStage::default() };
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1), element("SV_IsFrontFace", 0, 13, 5, 1, 1)];
    let cases: [(&str, u32); 10] = [
        ("waveIsFirstLane", 110),
        ("waveGetLaneIndex", 111),
        ("waveGetLaneCount", 112),
        ("waveAnyTrue", 113),
        ("waveActiveAllEqual.f32", 115),
        ("waveActiveBallot", 116),
        ("waveReadLaneAt.f32", 117),
        ("waveReadLaneFirst.f32", 118),
        ("waveActiveOp.f32", 119),
        ("wavePrefixBitCount", 136),
    ];
    for (name, code) in cases {
        let mut b = B::new();
        let (i1, i32, f32) = (b.i1, b.i32, b.f32);
        let u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        let (zero8, lane) = (b.m.i8(0), b.m.i32(1));
        match code {
            110 => b.op(name, i1, code, &[]),
            111 | 112 => b.op(name, i32, code, &[]),
            113 => b.op(name, i1, code, &[ff]),
            115 => b.op(name, i1, code, &[u]),
            116 => {
                let fouri32 = b.m.named_struct("dx.types.fouri32", vec![i32; 4]);
                b.op(name, fouri32, code, &[ff])
            }
            117 => b.op(name, f32, code, &[u, lane]),
            119 => b.op(name, f32, code, &[u, zero8, zero8]),
            136 => b.op(name, i32, code, &[ff]),
            _ => b.op(name, f32, code, &[u]),
        };
        b.m.terminate(0, Term::Ret);
        let why = print(&b.m, &inputs, &[], wave64).unwrap_err();
        assert!(why.0.contains("wave64"), "{name}: {why}");
        assert!(why.0.contains(&format!("dx.op.{name} (opcode {code})")), "{name}: {why}");
        let ((), offered) = capture_fragments(|| offer_fragment(b"w64", &b.m, &inputs, &[], wave64));
        assert!(offered[0].1.as_ref().is_err_and(|e| e.0.contains("wave64")), "{name}");
        if let Err(other) = print(&b.m, &inputs, &[], PixelStage::default()) {
            assert!(!other.0.contains("wave64"), "{name}: {other}");
        }
    }
    // One lane index stored as a colour: the wave32 program prints it, the wave64 one does not.
    let mut b = B::new();
    let i32 = b.i32;
    let lane = b.op("waveGetLaneIndex", i32, 111, &[]);
    b.output(0, 0, lane);
    b.m.terminate(0, Term::Ret);
    let s = source(&print(&b.m, &[], &[target(0, 5)], PixelStage::default()).unwrap_or_else(|e| panic!("{e}")));
    assert!(s.contains(" = vm_lane;"), "{s}");
    assert!(print(&b.m, &[], &[target(0, 5)], wave64).is_err());
}

/// W12-29: a wave op in a block nothing branches to is never emitted (the printer and the DXIL
/// writer lay out the reached blocks alone), so it does not refuse a console wave64 program;
/// the same block reached by a branch does.
#[test]
fn console_wave64_pixel_programs_ignore_wave_ops_in_unreached_blocks() {
    let wave64 = PixelStage { guest_wave64: true, ..PixelStage::default() };
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1)];
    let outputs = [target(0, 9)];
    let module = |reached: bool| {
        let mut b = B::new();
        let (i32, f32) = (b.i32, b.f32);
        let u = b.input(f32, 0, 0);
        b.output(0, 0, u);
        let lanes = b.m.new_block();
        b.m.terminate(0, if reached { Term::Br(lanes) } else { Term::Ret });
        let fty = b.m.func_ty(i32, vec![i32]);
        b.m.ptr(fty);
        let f = b.m.function("dx.op.waveGetLaneIndex", fty, Some(Attr::ReadNone), false);
        let code = b.m.i32(111);
        b.m.call(lanes, f, vec![code]);
        b.m.terminate(lanes, Term::Ret);
        b.m
    };
    let dead = module(false);
    let f = print(&dead, &inputs, &outputs, wave64).unwrap_or_else(|e| panic!("{e}"));
    let wave32 = print(&dead, &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(f, wave32, "printed as the same program in wave32");
    let why = print(&module(true), &inputs, &outputs, wave64).unwrap_err();
    assert!(why.0.contains("dx.op.waveGetLaneIndex (opcode 111)"), "{why}");
}

/// W12-29: a texture handle and a sampler read at a constant heap index first in the entry
/// block, before a discard, are read once at the function's entry and named by every later
/// use; a pair read first after the discard stays read at each use, after it (the discard
/// may end the lane, and the heap's length is not checked).
#[test]
fn entry_texture_and_sampler_handles_are_hoisted_until_a_discard() {
    let mut b = B::new();
    let (res_ret, i1, f32, fu, iu) = (b.res_ret, b.i1, b.f32, b.m.undef(b.f32), b.m.undef(b.i32));
    let u = b.input(f32, 0, 0);
    let ff = b.input(i1, 1, 0);
    let sample = |b: &mut B, image: u32, smp: u32| {
        let image = b.heap(image, false, 2, 0x409);
        let smp = b.heap(smp, true, 14, 0);
        let r = b.op("sample.f32", res_ret, 60, &[image, smp, u, u, fu, fu, iu, iu, iu, fu]);
        b.m.extract(0, r, 0)
    };
    let first = sample(&mut b, 5, 3);
    let void = b.void;
    b.op("discard", void, 82, &[ff]);
    let again = sample(&mut b, 5, 3);
    let late = sample(&mut b, 6, 4);
    let late_again = sample(&mut b, 6, 4);
    for (col, v) in [first, again, late, late_again].into_iter().enumerate() {
        b.output(0, col as u8, v);
    }
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1), element("SV_IsFrontFace", 0, 13, 5, 1, 1)];
    let f = b.fragment(&inputs, &[target(0, 9)]);
    let s = source(&f);
    let tex = "texture2d<float, access::sample>";
    // The entry pair: read once, at the entry, before any code.
    assert!(s.contains("\nconst sampler vm_h0 = vm_smp(smp, 0x3u);\n"), "{s}");
    assert!(s.contains(&format!("\nconst {tex} vm_h1 = vm_tex<{tex}>(res, 0x5u);\n")), "{s}");
    assert_eq!(s.matches("vm_smp(smp, 0x3u)").count(), 1, "{s}");
    assert_eq!(s.matches(&format!("vm_tex<{tex}>(res, 0x5u)")).count(), 1, "{s}");
    assert_eq!(s.matches("sampler vm_s = vm_h0;").count(), 2, "{s}");
    assert_eq!(s.matches("auto vm_t = vm_h1;").count(), 2, "{s}");
    let code = s.find("uint vm_j = 0u;").expect("the preamble");
    assert!(s.find("const sampler vm_h0").expect("the entry read") < code, "{s}");
    // The pair first read after the discard: at each use, after it.
    assert!(!s.contains("vm_h2"), "{s}");
    assert_eq!(s.matches("sampler vm_s = vm_smp(smp, 0x4u);").count(), 2, "{s}");
    assert_eq!(s.matches(&format!("auto vm_t = vm_tex<{tex}>(res, 0x6u);")).count(), 2, "{s}");
    let discard = s.find("discard_fragment();").expect("the discard");
    assert!(s.find("vm_smp(smp, 0x4u)").expect("a late read") > discard, "{s}");
}

#[test]
fn rasterizer_ordered_views_fall_back() {
    // POPS handles: a raw UAV (kind 11) with the rasterizer-ordered bit 0x2000.
    let mut b = B::new();
    let (res_ret, iu) = (b.res_ret, b.m.undef(b.i32));
    let view = b.heap(2, false, 11 | 0x1000 | 0x2000, 0);
    let zero = b.m.i32(0);
    let r = b.op("bufferLoad.f32", res_ret, 68, &[view, zero, iu]);
    let r0 = b.m.extract(0, r, 0);
    b.output(0, 0, r0);
    b.m.terminate(0, Term::Ret);
    let why = print(&b.m, &[], &[target(0, 9)], PixelStage::default()).unwrap_err();
    assert!(why.0.contains("rasterizer-ordered"), "{why}");
}

#[test]
fn barycentrics_are_the_fragments_own_centre_perspective_weights() {
    let mut b = B::new();
    let f32 = b.f32;
    let j = b.input(f32, 2, 2);
    let i = b.input(f32, 2, 1);
    let u = b.input(f32, 1, 0);
    b.output(0, 0, i);
    b.output(0, 1, j);
    b.output(0, 2, u);
    // As the emitter declares it: unpacked (no row), three floats, centre perspective.
    let bary = SigElement { row: None, ..element("SV_Barycentrics", 0, 28, 9, 2, 3) };
    let inputs = [position(), element("TEXCOORD", 0, 0, 9, 2, 2), bary];
    let f = b.fragment(&inputs, &[target(0, 9)]);
    // MSC's fragment reads `air.barycentric_coord, air.center, air.perspective` (`float3`),
    // channel for channel; nothing links it with the producer.
    assert_eq!(f.varyings(), [Varying { name: "texcoord0".into(), ty: "float2".into() }]);
    let s = source(&f);
    // A bare argument: its default sampling is centre perspective, and a sampling qualifier
    // on an argument (not a `[[stage_in]]` member) failed Metal's compile of the library.
    assert!(
        s.contains("    float4 vm_pos [[position]],\n    float3 vm_bary [[barycentric_coord]],\n"),
        "{s}"
    );
    assert!(!s.contains("barycentric_coord,"), "{s}");
    assert!(s.contains(" = vm_bary[2];"), "{s}");
    assert!(s.contains(" = vm_bary[1];"), "{s}");
    assert!(!s.contains("vm_bary[0]"), "{s}");
    assert!(s.contains("struct VmIn {\n    float2 v1 [[user(texcoord0), center_perspective]];\n};"), "{s}");
    assert!(!s.contains("user(sv_barycentrics"), "{s}");
}

#[test]
fn barycentrics_outside_the_verified_form_fall_back() {
    let refused = |inputs: &[SigElement]| {
        let mut b = B::new();
        b.m.terminate(0, Term::Ret);
        print(&b.m, inputs, &[], PixelStage::default()).unwrap_err().0
    };
    let bary = |interp: u8| element("SV_Barycentrics", 0, 28, 9, interp, 3);
    // Only centre perspective is MSC's seen form; the other DXIL modes stay on MSC.
    for mode in [3, 4, 5, 6, 7] {
        let why = refused(&[bary(mode)]);
        assert!(why.contains(&format!("SV_Barycentrics with interpolation mode {mode}")), "{why}");
    }
    let two = [bary(2), SigElement { index: 1, ..bary(2) }];
    assert!(refused(&two).contains("two SV_Barycentrics"));
    let narrow = element("SV_Barycentrics", 0, 28, 9, 2, 2);
    assert!(refused(&[narrow]).contains("other than float3"));
    let shifted = SigElement { col: 1, ..bary(2) };
    assert!(refused(&[shifted]).contains("other than float3"));
    let half = element("SV_Barycentrics", 0, 28, 8, 2, 3);
    assert!(refused(&[half]).contains("other than float3"));
    // A channel past z.
    let mut b = B::new();
    let f32 = b.f32;
    let w = b.input(f32, 0, 3);
    b.output(0, 0, w);
    b.m.terminate(0, Term::Ret);
    let why = print(&b.m, &[bary(2)], &[target(0, 9)], PixelStage::default()).unwrap_err();
    assert!(why.0.contains("column 3 of signature element 0"), "{why}");
}

#[test]
fn an_unread_clip_distance_input_is_not_declared() {
    let mut b = B::new();
    let f32 = b.f32;
    let u = b.input(f32, 2, 1);
    b.output(0, 0, u);
    // MSC's mesh declares `user(sv_clipdistance0)` and writes only `[[clip_distance]]`:
    // the fragment neither declares nor links it.
    let clip = element("SV_ClipDistance", 0, 6, 9, 2, 1);
    let wide = SigElement { usage: 0, ..element("SV_ClipDistance", 1, 6, 9, 2, 4) };
    let inputs = [clip, position(), element("TEXCOORD", 1, 0, 9, 2, 2), wide];
    let f = b.fragment(&inputs, &[target(0, 9)]);
    assert_eq!(f.varyings(), [Varying { name: "texcoord1".into(), ty: "float2".into() }]);
    let s = source(&f);
    assert!(!s.contains("sv_clipdistance") && !s.contains("clip_distance"), "{s}");
    assert!(!s.contains("vm_vary.v0") && !s.contains("vm_vary.v3"), "{s}");
    assert!(s.contains("struct VmIn {\n    float2 v2 [[user(texcoord1), center_perspective]];\n};"), "{s}");
    assert!(s.contains(" = vm_vary.v2[1];"), "{s}");
    // It links with a producer that writes the texture coordinate alone.
    assert!(f.links_with(&[Varying { name: "texcoord1".into(), ty: "float2".into() }]).is_ok());
}

#[test]
fn a_read_clip_distance_falls_back() {
    let mut b = B::new();
    let f32 = b.f32;
    let d = b.input(f32, 0, 0);
    b.output(0, 0, d);
    b.m.terminate(0, Term::Ret);
    let inputs = [element("SV_ClipDistance", 0, 6, 9, 2, 1)];
    let why = print(&b.m, &inputs, &[target(0, 9)], PixelStage::default()).unwrap_err();
    assert!(why.0.contains("a read of SV_ClipDistance"), "{why}");
}

/// W12-53: `if (c) { discard; return; }` prints with no `return` in its arm, the discarded
/// lanes running on through the rest (MTLCompilerService crashed building 468b18514f04645c
/// on every form that skipped the rest for them); a program with a wave op that reads the
/// active lanes, a buffer store or an atomic keeps the early return.
#[test]
fn an_unconditional_discard_and_return_runs_on_unless_lanes_are_read() {
    #[derive(Clone, Copy)]
    enum Extra {
        Nothing,
        WaveOp,
        Store,
    }
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1), element("SV_IsFrontFace", 0, 13, 5, 1, 1)];
    let outputs = [target(0, 9)];
    let module = |extra: Extra| {
        let mut b = B::new();
        let (i1, i8, i32, f32, void) = (b.i1, b.i8, b.i32, b.f32, b.void);
        let u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        // A raw UAV at heap entry 0, its handle made in the entry block.
        let uav = matches!(extra, Extra::Store).then(|| b.heap(0, false, 11 | 0x1000, 0));
        let (kill, live) = (b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(ff, kill, live));
        let fty = b.m.func_ty(void, vec![i32, i1]);
        b.m.ptr(fty);
        let discard = b.m.function("dx.op.discard", fty, None, false);
        let (code, yes) = (b.m.i32(82), b.m.bool(true));
        b.m.call(kill, discard, vec![code, yes]);
        b.m.terminate(kill, Term::Ret);
        let fty = b.m.func_ty(void, vec![i32, i32, i32, b.i8, f32]);
        b.m.ptr(fty);
        let store = b.m.function("dx.op.storeOutput.f32", fty, None, false);
        let args = vec![b.m.i32(5), b.m.i32(0), b.m.i32(0), b.m.i8(0), u];
        b.m.call(live, store, args);
        match extra {
            Extra::Nothing => {}
            Extra::WaveOp => {
                let fty = b.m.func_ty(i32, vec![i32]);
                b.m.ptr(fty);
                let f = b.m.function("dx.op.waveGetLaneIndex", fty, Some(Attr::ReadNone), false);
                let code = b.m.i32(111);
                b.m.call(live, f, vec![code]);
            }
            Extra::Store => {
                let handle = b.handle;
                let fty = b.m.func_ty(void, vec![i32, handle, i32, i32, i32, i32, i32, i32, i8, i32]);
                b.m.ptr(fty);
                let f = b.m.function("dx.op.rawBufferStore.i32", fty, None, false);
                let (zero, undef) = (b.m.i32(0), b.m.undef(i32));
                let bits = b.m.cast(live, Cast::Bitcast, u, i32);
                let args = vec![b.m.i32(140), uav.expect("the UAV"), zero, undef, bits, undef, undef, undef, b.m.i8(1), b.m.i32(4)];
                b.m.call(live, f, args);
            }
        }
        b.m.terminate(live, Term::Ret);
        b.m
    };
    let printed = |extra: Extra| {
        let f = print(&module(extra), &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"));
        source(&f)
    };
    let s = printed(Extra::Nothing);
    assert!(s.contains("if (true) { discard_fragment(); }\n}\n"), "{s}");
    assert_eq!(s.matches("return vm_out;").count(), 1, "{s}");
    let kill = s.find("discard_fragment();").expect("the discard");
    assert!(s.find("vm_out.c0[0] = ").expect("the output") > kill, "{s}");
    for extra in [Extra::WaveOp, Extra::Store] {
        let s = printed(extra);
        assert!(s.contains("if (true) { discard_fragment(); }\nreturn vm_out;\n}\n"), "{s}");
        assert_eq!(s.matches("return vm_out;").count(), 2, "{s}");
    }
}

/// Phase 1.5 (`warm-w12-1-ss-dmslv4-phase15.log`): three pixel programs with varyings and a
/// buffer atomic failed in Metal with "type 'VmIn' does not provide a call operator". The
/// `[[stage_in]]` parameter was named `vm_in`, the prelude's dword bounds test, so the
/// atomic's `vm_in(vm_b.size, vm_o)` called the struct. The parameter is `vm_vary`.
#[test]
fn a_stage_in_parameter_never_shadows_the_bounds_helper() {
    let mut b = B::new();
    let (i32, f32) = (b.i32, b.f32);
    let u = b.input(f32, 0, 0);
    // InterlockedAdd on a raw UAV (kind 11) at heap entry 0, at the texcoord's bits.
    let uav = b.heap(0, false, 11 | 0x1000, 0);
    let at = b.m.cast(0, Cast::Bitcast, u, i32);
    let (add, undef) = (b.m.i32(0), b.m.undef(i32));
    let old = b.op("atomicBinOp.i32", i32, 78, &[uav, add, at, undef, undef, at]);
    b.output(0, 0, old);
    let f = b.fragment(&[element("TEXCOORD", 0, 0, 9, 2, 1)], &[target(0, 5)]);
    let s = source(&f);
    assert!(s.contains("    VmIn vm_vary [[stage_in]],\n"), "{s}");
    assert!(s.contains(" = vm_vary.v0;"), "{s}");
    assert!(s.contains(" = vm_in(vm_b.size, vm_o) ? atomic_fetch_add_explicit("), "{s}");
    // `vm_in` is only ever called: no parameter, local or member takes the helper's name.
    for (at, _) in s.match_indices("vm_in") {
        let next = s[at + "vm_in".len()..].chars().next();
        assert_eq!(next, Some('('), "`vm_in` not followed by a call at {at}:\n{s}");
    }
    assert!(!s.contains("VmIn vm_in "), "{s}");
}

/// W12-161: a pixel program addresses its buffer views as [`super::with_fragment_addr`] asks:
/// `ulong` offsets by default (the source as before the switch), the compute printer's `uint`
/// offsets and prelude under [`super::Addr::U32`].
#[test]
fn fragment_buffer_offsets_follow_the_fragment_addressing() {
    use super::{Addr, with_fragment_addr};
    let build = || {
        let mut b = B::new();
        let (res_ret, undef, align) = (b.res_ret, b.m.undef(b.i32), b.m.i32(4));
        let (f32, i32) = (b.f32, b.i32);
        let x = b.input(f32, 0, 0);
        let at = b.m.cast(0, Cast::FpToUi, x, i32);
        let raw = b.heap(1, false, 11, 0);
        let mask = b.m.i8(0b0001);
        let r = b.op("rawBufferLoad.f32", res_ret, 139, &[raw, at, undef, mask, align]);
        let r0 = b.m.extract(0, r, 0);
        let structured = b.heap(2, false, 12, 16);
        let eight = b.m.i32(8);
        let s = b.op("rawBufferLoad.f32", res_ret, 139, &[structured, at, eight, mask, align]);
        let s0 = b.m.extract(0, s, 0);
        b.output(0, 0, r0);
        b.output(0, 1, s0);
        b
    };
    let wide = build().fragment(&[position()], &[target(0, 9)]);
    assert_eq!(wide.addr(), Addr::Wide);
    let narrow = with_fragment_addr(Addr::U32, || build().fragment(&[position()], &[target(0, 9)]));
    assert_eq!(narrow.addr(), Addr::U32);
    // The switch is scoped: the thread prints with `ulong` offsets again after it.
    assert_eq!(build().fragment(&[position()], &[target(0, 9)]).addr(), Addr::Wide);
    let (w, n) = (source(&wide), source(&narrow));
    assert!(w.contains("static inline uint vm_ld(VBuf b, ulong off)"), "{w}");
    assert!(w.contains(") * 16ul + ulong(0x8u)"), "{w}");
    assert!(!w.contains("vm_off_mad"), "{w}");
    assert!(n.contains("static inline uint vm_ld(VBuf b, uint off)"), "{n}");
    assert!(n.contains("static inline uint vm_off_mad(uint i, uint stride, uint e)"), "{n}");
    assert!(n.contains(", 16u, 0x8u)"), "{n}");
    // Neither offset of the body is widened; only the prelude's descriptor reads are.
    let body = |s: &str| s[s.find("fragment VmOut").expect("the entry")..].to_string();
    assert!(!body(&n).contains("ulong"), "{n}");
    assert!(body(&w).contains("ulong("), "{w}");
    // Everything but the prelude and offsets is the same program.
    assert_eq!(wide.roots(), narrow.roots());
    assert_eq!(wide.varyings(), narrow.varyings());
}

/// W12-175, `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1`: the arm of W12-53's
/// `if (c) { discard; return; }` keeps its `return` unless code the surviving lanes run next,
/// in this block or a later one, reads another lane: an implicit-level sample or a quad read
/// does, an explicit-level sample does not. Off, the source is W12-53's.
#[test]
fn a_discard_keeps_its_return_under_the_switch_unless_a_later_lane_reads_its_quad() {
    #[derive(Clone, Copy, PartialEq)]
    enum Later {
        Nothing,
        Sample,
        SampleLevel,
        QuadRead,
    }
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1), element("SV_IsFrontFace", 0, 13, 5, 1, 1)];
    let outputs = [target(0, 9)];
    let module = |later: Later| {
        let mut b = B::new();
        let (i1, i32, f32, void, res_ret) = (b.i1, b.i32, b.f32, b.void, b.res_ret);
        let u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        let image = b.heap(5, false, 2, 0x409);
        let smp = b.heap(3, true, 14, 0);
        let (kill, live, rest) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(ff, kill, live));
        let fty = b.m.func_ty(void, vec![i32, i1]);
        b.m.ptr(fty);
        let discard = b.m.function("dx.op.discard", fty, None, false);
        let (code, yes) = (b.m.i32(82), b.m.bool(true));
        b.m.call(kill, discard, vec![code, yes]);
        b.m.terminate(kill, Term::Ret);
        b.m.terminate(live, Term::Br(rest));
        // What the surviving lanes run last, a block past the branch.
        let (fu, iu) = (b.m.undef(f32), b.m.undef(i32));
        let value = match later {
            Later::Nothing => u,
            Later::Sample | Later::SampleLevel => {
                let (opcode, name) =
                    if later == Later::Sample { (60, "dx.op.sample.f32") } else { (62, "dx.op.sampleLevel.f32") };
                let mut args = vec![b.m.i32(opcode), image, smp, u, u, fu, fu, iu, iu, iu];
                args.push(if later == Later::Sample { fu } else { b.m.f32(0) });
                let params = args.iter().map(|&a| b.m.type_of(a)).collect();
                let fty = b.m.func_ty(res_ret, params);
                b.m.ptr(fty);
                let f = b.m.function(name, fty, Some(Attr::ReadOnly), false);
                let r = b.m.call(rest, f, args);
                b.m.extract(rest, r, 0)
            }
            Later::QuadRead => {
                let fty = b.m.func_ty(f32, vec![i32, f32, i32]);
                b.m.ptr(fty);
                let f = b.m.function("dx.op.quadReadLaneAt.f32", fty, None, false);
                let args = vec![b.m.i32(122), u, b.m.i32(1)];
                b.m.call(rest, f, args)
            }
        };
        let fty = b.m.func_ty(void, vec![i32, i32, i32, b.i8, f32]);
        b.m.ptr(fty);
        let store = b.m.function("dx.op.storeOutput.f32", fty, None, false);
        let args = vec![b.m.i32(5), b.m.i32(0), b.m.i32(0), b.m.i8(0), value];
        b.m.call(rest, store, args);
        b.m.terminate(rest, Term::Ret);
        b.m
    };
    let printed = |later: Later, on: bool| {
        with_discard_return(on, || {
            take_discard_arms();
            let f = print(&module(later), &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"));
            (source(&f), take_discard_arms())
        })
    };
    for later in [Later::Nothing, Later::Sample, Later::SampleLevel, Later::QuadRead] {
        // Off: W12-53's form, the discarded lanes running on; nothing counted.
        let (off, arms) = printed(later, false);
        assert!(off.contains("if (true) { discard_fragment(); }\n}\n"), "{off}");
        assert_eq!(off.matches("return vm_out;").count(), 1, "{off}");
        assert_eq!(arms, DiscardArms::default());
        let (on, arms) = printed(later, true);
        let returns = matches!(later, Later::Nothing | Later::SampleLevel);
        if returns {
            assert!(on.contains("if (true) { discard_fragment(); }\nreturn vm_out;\n}\n"), "{on}");
            assert_eq!(on.matches("return vm_out;").count(), 2, "{on}");
            assert_eq!(arms, DiscardArms { returned: 1, ..DiscardArms::default() });
        } else {
            assert_eq!(on, off, "a later quad read keeps the lanes running on");
            let quad = u64::from(later == Later::QuadRead);
            assert_eq!(arms, DiscardArms { derivative: 1 - quad, quad, ..DiscardArms::default() });
        }
    }
}

/// What a discard-return fixture runs in `block` on `u`: `u` itself, an implicit-level
/// sample (a derivative of the quad) or a quad read.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Reads {
    LaneLocal,
    Sample,
    QuadRead,
}

fn reading(b: &mut B, block: usize, reads: Reads, u: V) -> V {
    let (i32, f32, res_ret) = (b.i32, b.f32, b.res_ret);
    match reads {
        Reads::LaneLocal => u,
        Reads::Sample => {
            let image = b.heap(5, false, 2, 0x409);
            let smp = b.heap(3, true, 14, 0);
            let (fu, iu) = (b.m.undef(f32), b.m.undef(i32));
            let args = vec![b.m.i32(60), image, smp, u, u, fu, fu, iu, iu, iu, fu];
            let params = args.iter().map(|&a| b.m.type_of(a)).collect();
            let fty = b.m.func_ty(res_ret, params);
            b.m.ptr(fty);
            let f = b.m.function("dx.op.sample.f32", fty, Some(Attr::ReadOnly), false);
            let r = b.m.call(block, f, args);
            b.m.extract(block, r, 0)
        }
        Reads::QuadRead => {
            let fty = b.m.func_ty(f32, vec![i32, f32, i32]);
            b.m.ptr(fty);
            let f = b.m.function("dx.op.quadReadLaneAt.f32", fty, None, false);
            let args = vec![b.m.i32(122), u, b.m.i32(1)];
            b.m.call(block, f, args)
        }
    }
}

/// `dx.op.discard(true)` then `ret` in `kill`.
fn discards(b: &mut B, kill: usize) {
    let (i1, i32, void) = (b.i1, b.i32, b.void);
    let fty = b.m.func_ty(void, vec![i32, i1]);
    b.m.ptr(fty);
    let discard = b.m.function("dx.op.discard", fty, None, false);
    let (code, yes) = (b.m.i32(82), b.m.bool(true));
    b.m.call(kill, discard, vec![code, yes]);
    b.m.terminate(kill, Term::Ret);
}

fn stores_target(b: &mut B, block: usize, value: V) {
    let (i32, f32, void, i8) = (b.i32, b.f32, b.void, b.i8);
    let fty = b.m.func_ty(void, vec![i32, i32, i32, i8, f32]);
    b.m.ptr(fty);
    let store = b.m.function("dx.op.storeOutput.f32", fty, None, false);
    let args = vec![b.m.i32(5), b.m.i32(0), b.m.i32(0), b.m.i8(0), value];
    b.m.call(block, store, args);
}

/// The discard arms `module` prints under the switch, with whether its source returns early
/// (one `return vm_out;` more than off) and is otherwise the off source.
fn discard_return_arms(module: &Module) -> (bool, DiscardArms) {
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1), element("SV_IsFrontFace", 0, 13, 5, 1, 1)];
    let outputs = [target(0, 9)];
    let printed = |on: bool| {
        with_discard_return(on, || {
            take_discard_arms();
            let f = print(module, &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"));
            (source(&f), take_discard_arms())
        })
    };
    let (off, off_arms) = printed(false);
    assert_eq!(off_arms, DiscardArms::default());
    let (on, arms) = printed(true);
    let returns = on.matches("return vm_out;").count() == off.matches("return vm_out;").count() + 1;
    if !returns {
        assert_eq!(on, off, "refused: the off source");
    }
    (returns, arms)
}

/// W12-175 and loops. A discard before a loop: the surviving lanes run the loop, so a
/// neighbour read in its body (run again over the back edge) needs the discarded lanes and
/// the arm runs on; a lane-local loop returns. A discard inside a loop is no demoted arm at
/// all: its block exits the loop and prints after it (`cfg.rs`, "A return block that does
/// anything first"), already returning, so the switch neither changes it nor counts it even
/// when the loop header reads the quad on the next trip.
#[test]
fn a_discard_and_a_loop_that_reads_the_quad() {
    let before = |reads: Reads| {
        let mut b = B::new();
        let (i1, i32, f32) = (b.i1, b.i32, b.f32);
        let u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        let (kill, h, rest) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(ff, kill, h));
        discards(&mut b, kill);
        let i = b.m.phi(h, i32);
        let value = reading(&mut b, h, reads, u);
        let (one, four, zero) = (b.m.i32(1), b.m.i32(4), b.m.i32(0));
        let next = b.m.bin(h, Bin::Add, i, one);
        let more = b.m.cmp(h, crate::emit::bitcode::pred::IULT, next, four);
        b.m.terminate(h, Term::CondBr(more, h, rest));
        b.m.set_phi(i, vec![(zero, 0), (next, h)]);
        stores_target(&mut b, rest, value);
        b.m.terminate(rest, Term::Ret);
        b.m
    };
    let (returns, arms) = discard_return_arms(&before(Reads::LaneLocal));
    assert!(returns, "a lane-local loop returns at its discard");
    assert_eq!(arms, DiscardArms { returned: 1, ..DiscardArms::default() });
    let (returns, arms) = discard_return_arms(&before(Reads::Sample));
    assert!(!returns, "the loop samples at the implicit level");
    assert_eq!(arms, DiscardArms { derivative: 1, ..DiscardArms::default() });
    let (returns, arms) = discard_return_arms(&before(Reads::QuadRead));
    assert!(!returns, "the loop reads the quad");
    assert_eq!(arms, DiscardArms { quad: 1, ..DiscardArms::default() });

    let inside = |reads: Reads| {
        let mut b = B::new();
        let (i1, i32, f32) = (b.i1, b.i32, b.f32);
        let u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        let (h, kill, latch, rest) = (b.m.new_block(), b.m.new_block(), b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::Br(h));
        // The header reads, then branches to the discard; the latch goes back to it.
        let i = b.m.phi(h, i32);
        let value = reading(&mut b, h, reads, u);
        b.m.terminate(h, Term::CondBr(ff, kill, latch));
        discards(&mut b, kill);
        let (one, four, zero) = (b.m.i32(1), b.m.i32(4), b.m.i32(0));
        let next = b.m.bin(latch, Bin::Add, i, one);
        let more = b.m.cmp(latch, crate::emit::bitcode::pred::IULT, next, four);
        b.m.terminate(latch, Term::CondBr(more, h, rest));
        b.m.set_phi(i, vec![(zero, 0), (next, latch)]);
        stores_target(&mut b, rest, value);
        b.m.terminate(rest, Term::Ret);
        b.m
    };
    for reads in [Reads::LaneLocal, Reads::Sample, Reads::QuadRead] {
        let (returns, arms) = discard_return_arms(&inside(reads));
        assert!(!returns, "{reads:?}: the switch leaves a discard inside a loop as it is");
        assert_eq!(arms, DiscardArms::default(), "{reads:?}");
    }
}

/// W12-175: the surviving arm branches again. A neighbour read in either sub-arm needs the
/// discarded lanes, the untaken one included (another lane of the quad may take it): no early
/// `return`. Sub-arms that only read their own lane keep it.
#[test]
fn a_nested_branch_after_a_discard_returns_only_when_each_sub_arm_is_lane_local() {
    let module = |then: Reads, otherwise: Reads| {
        let mut b = B::new();
        let (i1, f32) = (b.i1, b.f32);
        let u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        let (kill, live, yes, no, rest) =
            (b.m.new_block(), b.m.new_block(), b.m.new_block(), b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(ff, kill, live));
        discards(&mut b, kill);
        let half = b.m.f32(0.5f32.to_bits());
        let high = b.m.cmp(live, crate::emit::bitcode::pred::OGT, u, half);
        b.m.terminate(live, Term::CondBr(high, yes, no));
        for (block, reads) in [(yes, then), (no, otherwise)] {
            let value = reading(&mut b, block, reads, u);
            stores_target(&mut b, block, value);
            b.m.terminate(block, Term::Br(rest));
        }
        b.m.terminate(rest, Term::Ret);
        b.m
    };
    let (returns, arms) = discard_return_arms(&module(Reads::LaneLocal, Reads::LaneLocal));
    assert!(returns, "lane-local sub-arms return at the discard");
    assert_eq!(arms, DiscardArms { returned: 1, ..DiscardArms::default() });
    for (then, otherwise) in [(Reads::QuadRead, Reads::LaneLocal), (Reads::LaneLocal, Reads::QuadRead)] {
        let (returns, arms) = discard_return_arms(&module(then, otherwise));
        assert!(!returns, "{then:?} / {otherwise:?}: a sub-arm reads the quad");
        assert_eq!(arms, DiscardArms { quad: 1, ..DiscardArms::default() });
    }
    let (returns, arms) = discard_return_arms(&module(Reads::Sample, Reads::LaneLocal));
    assert!(!returns, "a sub-arm samples at the implicit level");
    assert_eq!(arms, DiscardArms { derivative: 1, ..DiscardArms::default() });
}

/// W12-255 P1-2: a demoting discard arm that loads a texture must not record its `vm_td<n>`
/// cache entries under the ancestor block; surviving lanes outside the `if (guard)` must
/// allocate fresh `vm_td<k>` rather than reading uninitialized variables from the discard arm.
#[test]
fn tex_read_opt_demote_discard_arm_never_leaks_vm_td_to_surviving_lanes() {
    let inputs = [
        element("TEXCOORD", 0, 0, 9, 2, 1),
        element("SV_IsFrontFace", 0, 13, 5, 1, 1),
        element("TEXCOORD", 1, 0, 5, 1, 1),
    ];
    let outputs = [target(0, 9)];
    let build_module = |dynamic: bool| {
        let mut b = B::new();
        let (i1, i32, f32, res_ret) = (b.i1, b.i32, b.f32, b.res_ret);
        let _u = b.input(f32, 0, 0);
        let ff = b.input(i1, 1, 0);
        let image = if dynamic {
            let idx = b.input(i32, 2, 0);
            let (s, n) = (b.m.bool(false), b.m.bool(false));
            let handle = b.handle;
            let h = b.op("createHandleFromHeap", handle, 218, &[idx, s, n]);
            let p = [b.m.i32(2), b.m.i32(0x409)];
            let p = b.m.aggregate(b.props, &p);
            b.op("annotateHandle", handle, 216, &[h, p])
        } else {
            b.heap(5, false, 2, 0x409)
        };
        let (kill, rest) = (b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(ff, kill, rest));
        let load = |b: &mut B, block: usize| {
            let (zero, three, iu) = (b.m.i32(0), b.m.i32(3), b.m.undef(i32));
            let args = vec![b.m.i32(66), image, zero, three, three, iu, zero, zero, zero];
            let params = args.iter().map(|&a| b.m.type_of(a)).collect();
            let fty = b.m.func_ty(res_ret, params);
            b.m.ptr(fty);
            let f = b.m.function("dx.op.textureLoad.f32", fty, Some(Attr::ReadOnly), false);
            let r = b.m.call(block, f, args);
            b.m.extract(block, r, 0)
        };
        let v1 = load(&mut b, kill);
        stores_target(&mut b, kill, v1);
        discards(&mut b, kill);
        let v2 = load(&mut b, rest);
        stores_target(&mut b, rest, v2);
        b.m.terminate(rest, Term::Ret);
        b.m
    };

    for dynamic in [false, true] {
        let m = build_module(dynamic);
        for lean in [false, true] {
            for mode in [super::TexReadOpt::Hoist, super::TexReadOpt::Hw] {
                let f = super::with_fragment_lean(lean, || {
                    super::with_fragment_tex_read(mode, || {
                        print(&m, &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"))
                    })
                });
                let s = source(&f);
                let body = &s[s.find("fragment VmOut vm_main").unwrap()..];
                let discard_at = body.find("discard_fragment()").expect("demoted discard arm");
                let after_discard = &body[discard_at..];
                let arm_end = after_discard.find("\n}").expect("end of demote if-arm");
                let before_arm_end = &body[..discard_at + arm_end];
                let surviving = &after_discard[arm_end + 2..];

                // Collect every vm_td<n> assigned inside the demoted discard arm.
                let mut arm_assigned: Vec<String> = Vec::new();
                for line in before_arm_end.lines() {
                    let trimmed = line.trim();
                    let rest = trimmed.strip_prefix("const uint ").unwrap_or(trimmed);
                    if let Some(rest) = rest.strip_prefix("vm_td")
                        && let Some((digits, _)) = rest.split_once(" = ")
                        && !digits.is_empty()
                        && digits.chars().all(|c| c.is_ascii_digit())
                    {
                        arm_assigned.push(format!("vm_td{digits}"));
                    }
                }
                assert!(
                    !arm_assigned.is_empty(),
                    "dynamic={dynamic} lean={lean} mode={mode:?}: expected vm_td assignment in discard arm:\n{body}"
                );
                for var in &arm_assigned {
                    assert!(
                        !surviving.contains(var.as_str()),
                        "dynamic={dynamic} lean={lean} mode={mode:?}: surviving lanes read uninitialized {var} from discard arm:\n{body}"
                    );
                }
                assert!(
                    surviving.contains("vm_td"),
                    "dynamic={dynamic} lean={lean} mode={mode:?}: surviving lanes should allocate fresh vm_td:\n{body}"
                );
            }
        }
    }
}

/// W12-255 P1-2: in a loop whose header loads a phi-indexed texture and whose latch reloads it,
/// `vm_td<n>` is assigned inside the loop header and reused by the dominated latch without
/// hoisting outside the loop.
#[test]
fn tex_read_opt_loop_with_phi_index_caches_inside_loop_header() {
    let inputs = [
        element("TEXCOORD", 0, 0, 9, 2, 1),
        element("SV_IsFrontFace", 0, 13, 5, 1, 1),
        element("TEXCOORD", 1, 0, 5, 1, 1),
    ];
    let outputs = [target(0, 9)];
    let mut b = B::new();
    let (i1, i32, f32, res_ret) = (b.i1, b.i32, b.f32, b.res_ret);
    let _u = b.input(f32, 0, 0);
    let _ff = b.input(i1, 1, 0);
    let base = b.input(i32, 2, 0);
    let (h, latch, rest) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
    b.m.terminate(0, Term::Br(h));
    let i = b.m.phi(h, i32);
    let idx = b.m.bin(h, Bin::Add, base, i);
    let image = {
        let (s, n) = (b.m.bool(false), b.m.bool(false));
        let handle = b.handle;
        let args = vec![b.m.i32(218), idx, s, n];
        let params = args.iter().map(|&a| b.m.type_of(a)).collect();
        let fty = b.m.func_ty(handle, params);
        b.m.ptr(fty);
        let f = b.m.function("dx.op.createHandleFromHeap", fty, Some(Attr::ReadNone), false);
        let hnd = b.m.call(h, f, args);
        let p = [b.m.i32(2), b.m.i32(0x409)];
        let p = b.m.aggregate(b.props, &p);
        let args = vec![b.m.i32(216), hnd, p];
        let params = args.iter().map(|&a| b.m.type_of(a)).collect();
        let fty = b.m.func_ty(handle, params);
        b.m.ptr(fty);
        let f = b.m.function("dx.op.annotateHandle", fty, Some(Attr::ReadNone), false);
        b.m.call(h, f, args)
    };
    let load = |b: &mut B, block: usize, field: u32| {
        let (zero, three, iu) = (b.m.i32(0), b.m.i32(3), b.m.undef(i32));
        let args = vec![b.m.i32(66), image, zero, three, three, iu, zero, zero, zero];
        let params = args.iter().map(|&a| b.m.type_of(a)).collect();
        let fty = b.m.func_ty(res_ret, params);
        b.m.ptr(fty);
        let f = b.m.function("dx.op.textureLoad.f32", fty, Some(Attr::ReadOnly), false);
        let r = b.m.call(block, f, args);
        b.m.extract(block, r, field)
    };
    let v1 = load(&mut b, h, 0);
    let (one, four, zero) = (b.m.i32(1), b.m.i32(4), b.m.i32(0));
    let next = b.m.bin(h, Bin::Add, i, one);
    let more = b.m.cmp(h, crate::emit::bitcode::pred::IULT, next, four);
    b.m.terminate(h, Term::CondBr(more, latch, rest));
    let v2 = load(&mut b, latch, 3);
    stores_target(&mut b, latch, v2);
    b.m.terminate(latch, Term::Br(h));
    b.m.set_phi(i, vec![(zero, 0), (next, latch)]);
    stores_target(&mut b, rest, v1);
    b.m.terminate(rest, Term::Ret);
    let m = b.m;

    for lean in [false, true] {
        for mode in [super::TexReadOpt::Hoist, super::TexReadOpt::Hw] {
            let f = super::with_fragment_lean(lean, || {
                super::with_fragment_tex_read(mode, || {
                    print(&m, &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"))
                })
            });
            let s = source(&f);
            let body = &s[s.find("fragment VmOut vm_main").unwrap()..];
            let loop_at = body.find("while (true)").expect("loop in body");
            let pre_loop = &body[..loop_at];
            let in_loop = &body[loop_at..];
            assert!(
                !pre_loop.contains("vm_td0 = "),
                "lean={lean} mode={mode:?}: loop-variant vm_td0 must not be assigned before loop:\n{body}"
            );
            assert!(
                in_loop.contains("vm_td0 = "),
                "lean={lean} mode={mode:?}: vm_td0 must be assigned inside loop header:\n{body}"
            );
            if mode == super::TexReadOpt::Hw {
                // Header reads .x (mask 3u), latch reads .w (mask 1u), both sharing vm_td0.
                assert_eq!(in_loop.matches("vm_tex_meta(").count(), 1, "lean={lean}:\n{body}");
                assert!(in_loop.contains("(vm_td0 & 3u) != 0u"), "lean={lean}:\n{body}");
                assert!(in_loop.contains("(vm_td0 & 1u) != 0u"), "lean={lean}:\n{body}");
            }
        }
    }
}

/// W12-212: first-lane reads of uniform values under `with_fragment_wave_first`.
mod wave_first_tests {
    // W12-212: console wave64 pixel programs whose first-lane reads read uniform values print
    // under `with_fragment_wave_first`, and only those ([`super::wave_first`]).

    use super::super::PixelStage;
    use super::super::fragment::print;
    use super::super::{MathMode, with_fragment_wave_first};
    use crate::emit::bitcode::{Attr, Bin, Module, Term, Ty, V, pred};
    use crate::emit::container::SigElement;

    const WAVE64: PixelStage = PixelStage { wave: None, guest_wave64: true, early_depth: false };

    struct B {
        m: Module,
        void: Ty,
        i32: Ty,
        f32: Ty,
        handle: Ty,
        props: Ty,
        cbuf_ret: Ty,
        res_ret: Ty,
    }

    impl B {
        fn new() -> Self {
            let mut m = Module::default();
            let void = m.void();
            let i32 = m.int(32);
            let f32 = m.float();
            let i8 = m.int(8);
            let i8p = m.ptr(i8);
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
            let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
            let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32, i32, i32, i32, i32]);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            assert_eq!(m.new_block(), 0);
            B { m, void, i32, f32, handle, props, cbuf_ret, res_ret }
        }

        fn op(&mut self, block: usize, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
            self.call(block, name, Some(Attr::ReadNone), ret, opcode, args)
        }

        fn call(&mut self, block: usize, name: &str, attr: Option<Attr>, ret: Ty, opcode: u32, args: &[V]) -> V {
            let mut params = vec![self.i32];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self.m.function(&format!("dx.op.{name}"), fty, attr, false);
            let mut all = vec![self.m.i32(opcode)];
            all.extend(args);
            self.m.call(block, f, all)
        }

        /// A heap view at constant index `index` with properties `p0`, `p1`.
        fn heap(&mut self, index: u32, p0: u32, p1: u32) -> V {
            let index = self.m.i32(index);
            let (s, n) = (self.m.bool(false), self.m.bool(false));
            let handle = self.handle;
            let h = self.op(0, "createHandleFromHeap", handle, 218, &[index, s, n]);
            let p = [self.m.i32(p0), self.m.i32(p1)];
            let p = self.m.aggregate(self.props, &p);
            self.op(0, "annotateHandle", handle, 216, &[h, p])
        }

        /// Word `k` of row 0 of a heap constant buffer: the same in every lane.
        fn constant(&mut self, k: u32) -> V {
            let cbv = self.heap(7, 13, 256);
            let row = self.m.i32(0);
            let cbuf_ret = self.cbuf_ret;
            let r = self.op(0, "cbufferLoadLegacy.i32", cbuf_ret, 59, &[cbv, row]);
            self.m.extract(0, r, k)
        }

        /// The pixel's own `TEXCOORD0.x` as an integer: different in every lane.
        fn varying(&mut self, block: usize) -> V {
            let i32 = self.i32;
            let args = [self.m.i32(0), self.m.i32(0), self.m.i8(0), self.m.undef(i32)];
            self.op(block, "loadInput.i32", i32, 4, &args)
        }

        /// `waveReadLaneFirst` of `x` and the translator's helper-lane select around it.
        fn first(&mut self, block: usize, x: V) -> V {
            let i32 = self.i32;
            let r = self.op(block, "waveReadLaneFirst.i32", i32, 118, &[x]);
            let i1 = self.m.int(1);
            let helper = self.op(block, "isHelperLane.i1", i1, 221, &[]);
            self.m.select(block, helper, x, r)
        }

        fn output(&mut self, block: usize, value: V) {
            let void = self.void;
            let args = [self.m.i32(0), self.m.i32(0), self.m.i8(0), value];
            // A write: the clean-up passes keep it and what it stores.
            self.call(block, "storeOutput.i32", None, void, 5, &args);
        }

        /// Whether the module prints as a console wave64 program without and with the switch.
        fn prints(&self) -> (bool, bool) {
            let inputs = [sig("TEXCOORD", 0, 4, 1, 1, 0)];
            let outputs = [sig("SV_Target", 16, 4, 0, 4, 0)];
            let off = print(&self.m, &inputs, &outputs, WAVE64);
            let on = with_fragment_wave_first(true, || print(&self.m, &inputs, &outputs, WAVE64));
            if let Err(why) = &off {
                assert!(why.0.contains("waveReadLaneFirst"), "{why}");
            }
            if let (Ok(on), Ok(wave32)) = (&on, print(&self.m, &inputs, &outputs, PixelStage::default())) {
                assert_eq!(on, &wave32, "printed as the wave32 program");
                let src = on.source(&[], MathMode::Safe);
                assert!(src.as_ref().is_ok_and(|s| s.contains("simd_broadcast_first(")), "{src:?}");
            }
            (off.is_ok(), on.is_ok())
        }
    }

    fn sig(name: &str, kind: u8, comp: u8, interp: u8, cols: u8, index: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp,
            row: Some(index),
            col: 0,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn a_first_lane_read_of_constant_buffer_math_prints_under_the_switch_only() {
        let mut b = B::new();
        let (k0, k1) = (b.constant(0), b.constant(1));
        let x = b.m.bin(0, Bin::Mul, k0, k1);
        let r = b.first(0, x);
        // A first-lane read of a uniform read is uniform too.
        let r2 = b.first(0, r);
        b.output(0, r2);
        b.m.terminate(0, Term::Ret);
        assert_eq!(b.prints(), (false, true));
    }

    #[test]
    fn a_first_lane_read_of_a_varying_value_stays_refused() {
        let mut b = B::new();
        let k = b.constant(0);
        let v = b.varying(0);
        let x = b.m.bin(0, Bin::Add, k, v);
        let r = b.first(0, x);
        b.output(0, r);
        b.m.terminate(0, Term::Ret);
        assert_eq!(b.prints(), (false, false));
    }

    /// A phi of two uniform values is uniform after a uniform branch, not after a branch on the
    /// pixel's own value (lanes reach it by both edges).
    #[test]
    fn phis_after_divergent_branches_are_divergent() {
        for divergent in [false, true] {
            let mut b = B::new();
            let (k0, k1) = (b.constant(0), b.constant(1));
            let test = if divergent { b.varying(0) } else { k1 };
            let zero = b.m.i32(0);
            let c = b.m.cmp(0, pred::NE, test, zero);
            let (t, join) = (b.m.new_block(), b.m.new_block());
            b.m.terminate(0, Term::CondBr(c, t, join));
            b.m.terminate(t, Term::Br(join));
            let p = b.m.phi(join, b.i32);
            b.m.set_phi(p, vec![(k0, 0), (k1, t)]);
            let r = b.first(join, p);
            b.output(join, r);
            b.m.terminate(join, Term::Ret);
            assert_eq!(b.prints(), (false, !divergent), "divergent {divergent}");
        }
    }

    /// A loop counter up to a constant-buffer bound: uniform in the loop, and after it while
    /// every lane leaves at the same iteration. With an exit on the pixel's own value, lanes leave
    /// at other iterations: the counter is still uniform among the lanes in an iteration, but not
    /// once read past the loop.
    #[test]
    fn loop_counters_are_uniform_inside_and_after_a_uniform_exit_only() {
        for (divergent_exit, read_after) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut b = B::new();
            let bound = b.constant(0);
            let v = b.varying(0);
            let (h, exit) = (b.m.new_block(), b.m.new_block());
            b.m.terminate(0, Term::Br(h));
            let i = b.m.phi(h, b.i32);
            let one = b.m.i32(1);
            let next = b.m.bin(h, Bin::Add, i, one);
            let limit = if divergent_exit { v } else { bound };
            let done = b.m.cmp(h, pred::IUGE, next, limit);
            let at = if read_after { exit } else { h };
            let r = b.first(at, i);
            b.m.terminate(h, Term::CondBr(done, exit, h));
            let zero = b.m.i32(0);
            b.m.set_phi(i, vec![(zero, 0), (next, h)]);
            if read_after {
                b.output(exit, r);
            } else {
                let keep = b.m.phi(exit, b.i32);
                b.m.set_phi(keep, vec![(r, h)]);
                b.output(exit, keep);
            }
            b.m.terminate(exit, Term::Ret);
            let uniform = !(divergent_exit && read_after);
            assert_eq!(b.prints(), (false, uniform), "divergent exit {divergent_exit}, read after {read_after}");
        }
    }

    /// The review's counterexample: a loop whose bound is the pixel's own value (1 in lanes
    /// 0..31, 2 in lanes 32..63) leaves its counter at 0 in the first half and at 1 in the
    /// second. The counter is uniform among the lanes of each iteration, but a phi past the exit
    /// (in the exit block, or, `nested`, in the outer loop's block after an inner loop) holds
    /// each lane's last one: a first-lane read of it gives lane 32 a 0 in a wave of 64 and a 1 in
    /// a wave of 32, so it is refused, before and after the module's clean-up passes. With a
    /// constant-buffer bound every lane leaves together and the read prints.
    #[test]
    fn exit_phis_of_loops_lanes_leave_apart_are_divergent() {
        for nested in [false, true] {
            for divergent in [false, true] {
                for optimised in [false, true] {
                    let b = exit_phi_read(nested, divergent, optimised);
                    let case = format!("nested {nested}, divergent bound {divergent}, optimised {optimised}");
                    assert_eq!(b.prints(), (false, !divergent), "{case}");
                }
            }
        }
    }

    /// `for (i = 0; i + 1 < bound; i++) {}` then `first(phi(i))` past it; `nested`: inside an
    /// outer loop of a constant-buffer trip count, the phi in the outer loop's block after it.
    fn exit_phi_read(nested: bool, divergent: bool, optimised: bool) -> B {
        let mut b = B::new();
        let bound = if divergent { b.varying(0) } else { b.constant(0) };
        let trips = b.constant(1);
        let (zero, one) = (b.m.i32(0), b.m.i32(1));
        let outer = nested.then(|| b.m.new_block());
        let (h, after) = (b.m.new_block(), b.m.new_block());
        let exit = if nested { b.m.new_block() } else { after };
        b.m.terminate(0, Term::Br(outer.unwrap_or(h)));
        let j = outer.map(|o| {
            b.m.terminate(o, Term::Br(h));
            b.m.phi(o, b.i32)
        });
        let i = b.m.phi(h, b.i32);
        let next = b.m.bin(h, Bin::Add, i, one);
        let done = b.m.cmp(h, pred::IUGE, next, bound);
        b.m.terminate(h, Term::CondBr(done, after, h));
        b.m.set_phi(i, vec![(zero, outer.unwrap_or(0)), (next, h)]);
        let last = b.m.phi(after, b.i32);
        b.m.set_phi(last, vec![(i, h)]);
        let r = b.first(after, last);
        b.output(after, r);
        if let (Some(o), Some(j)) = (outer, j) {
            let jn = b.m.bin(after, Bin::Add, j, one);
            let left = b.m.cmp(after, pred::IUGE, jn, trips);
            b.m.terminate(after, Term::CondBr(left, exit, o));
            b.m.set_phi(j, vec![(zero, 0), (jn, after)]);
        }
        b.m.terminate(exit, Term::Ret);
        if optimised {
            b.m.optimise(crate::emit::bitcode::opt::ALL);
        }
        b
    }

    /// A read-only view's load at a uniform address is uniform in a program that writes no
    /// memory; a UAV's, or any view's in a program that stores, is not.
    #[test]
    fn view_loads_are_uniform_only_from_read_only_views_without_stores() {
        for (uav, stores) in [(false, false), (true, false), (false, true)] {
            let mut b = B::new();
            let k = b.constant(0);
            let view = b.heap(5, if uav { 11 | 0x1000 } else { 11 }, 0);
            let (res_ret, i32) = (b.res_ret, b.i32);
            let (undef, mask, align) = (b.m.undef(i32), b.m.i8(1), b.m.i32(4));
            let r = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[view, k, undef, mask, align]);
            let x = b.m.extract(0, r, 0);
            let f = b.first(0, x);
            if stores {
                let out = b.heap(6, 11 | 0x1000, 0);
                let void = b.void;
                let w = b.m.i8(1);
                b.op(0, "rawBufferStore.i32", void, 140, &[out, k, undef, x, undef, undef, undef, w, align]);
            }
            b.output(0, f);
            b.m.terminate(0, Term::Ret);
            let _ = b.f32;
            assert_eq!(b.prints().1, !uav && !stores, "uav {uav}, stores {stores}");
        }
    }
}

/// W12-250: `with_fragment_bounds_v2(true)` enables dominator-scoped descriptor caching in
/// fragments (`vm_d0 = vm_heap_buf(...)`) and never attributes a descriptor read inside a
/// demoted discard arm to the parent block.
#[test]
fn bounds_v2_fragments_cache_descriptors_safely() {
    use super::{Addr, with_fragment_addr, with_fragment_bounds_v2};
    let build = || {
        let mut b = B::new();
        let (res_ret, undef, align) = (b.res_ret, b.m.undef(b.i32), b.m.i32(4));
        let (f32, i32) = (b.f32, b.i32);
        let x = b.input(f32, 0, 0);
        let idx = b.m.cast(0, Cast::FpToUi, x, i32);
        let (s, n) = (b.m.bool(false), b.m.bool(false));
        let handle = b.handle;
        let h0 = b.op("createHandleFromHeap", handle, 218, &[idx, s, n]);
        let p = [b.m.i32(11), b.m.i32(0)];
        let props = b.m.aggregate(b.props, &p);
        let ah = b.op("annotateHandle", handle, 216, &[h0, props]);
        let zero = b.m.i32(0);
        let four = b.m.i32(4);
        let m1 = b.m.i8(1);
        let r0 = b.op("rawBufferLoad.f32", res_ret, 139, &[ah, zero, undef, m1, align]);
        let r1 = b.op("rawBufferLoad.f32", res_ret, 139, &[ah, four, undef, m1, align]);
        let a = b.m.extract(0, r0, 0);
        let c = b.m.extract(0, r1, 0);
        b.output(0, 0, a);
        b.output(0, 1, c);
        b
    };
    let off = with_fragment_addr(Addr::U32, || build().fragment(&[position()], &[target(0, 9)]));
    let on = with_fragment_addr(Addr::U32, || {
        with_fragment_bounds_v2(true, || build().fragment(&[position()], &[target(0, 9)]))
    });
    let (s_off, s_on) = (source(&off), source(&on));
    let body = |s: &str| s[s.find("fragment VmOut").expect("entry")..].to_string();
    assert_eq!(body(&s_off).matches("vm_heap_buf(").count(), 2, "off fetches twice:\n{s_off}");
    assert_eq!(body(&s_on).matches("vm_heap_buf(").count(), 1, "on caches descriptor:\n{s_on}");
    assert!(body(&s_on).contains("vm_d0 = vm_heap_buf("), "{s_on}");
}

/// P1-1 regression (W12-250b): when a fragment guard's false arm is a demoted discard
/// (`discard(true); ret`), `ops.rs` omits `return` so discarded lanes fall through into `true_bb`
/// with the guard condition false. `bounds_v2` must NOT record a dominated guard fact on `true_bb`,
/// and the load in `true_bb` must remain checked (`vm_ld4_v2`, never unchecked `packed_uint4*`).
#[test]
fn bounds_v2_demoted_discard_false_arm_keeps_checked_load() {
    use super::{Addr, with_fragment_addr, with_fragment_bounds_v2};
    use crate::emit::bitcode::pred;
    let inputs = [element("TEXCOORD", 0, 0, 9, 2, 1)];
    let outputs = [target(0, 9)];
    let module = || {
        let mut b = B::new();
        let (res_ret, i32, f32, i1, i8, void) = (b.res_ret, b.i32, b.f32, b.i1, b.i8, b.void);
        let undef = b.m.undef(i32);
        let align = b.m.i32(4);
        let dims = b.m.named_struct("dx.types.Dimensions", vec![i32, i32, i32, i32]);
        let x = b.input(f32, 0, 0);
        let off = b.m.cast(0, Cast::FpToUi, x, i32);
        let h = b.heap(3, false, 11, 0);
        let d = b.op("getDimensions", dims, 72, &[h, undef]);
        let size = b.m.extract(0, d, 0);
        let c16 = b.m.i32(16);
        let room = b.m.cmp(0, pred::IUGE, size, c16);
        let last = b.m.bin(0, Bin::Sub, size, c16);
        let inside = b.m.cmp(0, pred::IULE, off, last);
        let held = b.m.bin(0, Bin::And, room, inside);
        let (live, kill, tail) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(held, live, kill));
        // kill: discard(true); ret
        let fty = b.m.func_ty(void, vec![i32, i1]);
        b.m.ptr(fty);
        let discard = b.m.function("dx.op.discard", fty, None, false);
        let (code, yes) = (b.m.i32(82), b.m.bool(true));
        b.m.call(kill, discard, vec![code, yes]);
        b.m.terminate(kill, Term::Ret);
        // live: guarded 16-byte load; br tail
        let handle = b.handle;
        let fty = b.m.func_ty(res_ret, vec![i32, handle, i32, i32, i8, i32]);
        b.m.ptr(fty);
        let load = b.m.function("dx.op.rawBufferLoad.f32", fty, Some(Attr::ReadNone), false);
        let args = vec![b.m.i32(139), h, off, undef, b.m.i8(0xf), align];
        let r = b.m.call(live, load, args);
        let v = b.m.extract(live, r, 0);
        b.m.terminate(live, Term::Br(tail));
        // tail: output; ret
        let fty = b.m.func_ty(void, vec![i32, i32, i32, i8, f32]);
        b.m.ptr(fty);
        let store = b.m.function("dx.op.storeOutput.f32", fty, None, false);
        let args = vec![b.m.i32(5), b.m.i32(0), b.m.i32(0), b.m.i8(0), v];
        b.m.call(tail, store, args);
        b.m.terminate(tail, Term::Ret);
        b.m
    };
    for addr in [Addr::U32, Addr::Wide] {
        let f = with_fragment_addr(addr, || {
            with_fragment_bounds_v2(true, || {
                print(&module(), &inputs, &outputs, PixelStage::default()).unwrap_or_else(|e| panic!("{e}"))
            })
        });
        let s = source(&f);
        let body = &s[s.find("fragment VmOut").expect("entry")..];
        assert!(
            body.contains("vm_ld4_v2(vm_b, vm_o)"),
            "{addr:?}: demoted discard false arm must keep checked vm_ld4_v2:\n{body}"
        );
        assert!(
            !body.contains("*(device const packed_uint4*)"),
            "{addr:?}: demoted discard false arm must NEVER emit unchecked packed_uint4*:\n{body}"
        );
    }
}

#[test]
fn ps_opt_3c_conservative_depth_and_coverage_outputs() {
    use super::with_fragment_ps_opt_v1;
    let pos_mode5 = element("SV_Position", 0, 3, 9, 5, 4);
    let depth_le = element("SV_DepthLessEqual", 0, 18, 9, 0, 1);
    let depth_ge = element("SV_DepthGreaterEqual", 0, 19, 9, 0, 1);
    let coverage = element("SV_Coverage", 0, 14, 5, 0, 1);

    let refused_off = |ins: &[SigElement], outs: &[SigElement]| {
        let mut b = B::new();
        b.m.terminate(0, Term::Ret);
        print(&b.m, ins, outs, PixelStage::default()).unwrap_err().to_string()
    };

    // Off (default): still refused (byte-identical to baseline).
    assert!(refused_off(&[pos_mode5.clone()], &[depth_le.clone()]).contains("interpolation mode 5"));
    assert!(refused_off(&[], &[depth_le.clone()]).contains("kind 18"));
    assert!(refused_off(&[], &[depth_ge.clone()]).contains("kind 19"));
    assert!(refused_off(&[], &[coverage.clone()]).contains("kind 14"));

    // On (VICTORY_SHADER_PS_OPT_V1=1): SV_DepthLessEqual -> [[depth(less)]] + vm_out.depth = vm_pos.z
    // + fmin(..., vm_pos.z) clamp (Metal 3.2 §5.7.1.2).
    let mut b = B::new();
    let f32t = b.f32;
    let z = b.input(f32t, 0, 2);
    b.output(0, 0, z);
    b.m.terminate(0, Term::Ret);
    let f_le = with_fragment_ps_opt_v1(true, || {
        print(&b.m, &[pos_mode5.clone()], &[depth_le.clone()], PixelStage::default()).expect("depth_le")
    });
    let s_le = source(&f_le);
    assert!(s_le.contains("float4 vm_pos [[position]],"), "{s_le}");
    assert!(s_le.contains("float depth [[depth(less)]];"), "{s_le}");
    assert!(s_le.contains("vm_out.depth = vm_pos.z;"), "{s_le}");
    assert!(s_le.contains("vm_out.depth = fmin(as_type<float>(") && s_le.contains(", vm_pos.z);"), "{s_le}");

    // SV_DepthGreaterEqual WITH SV_Position -> [[depth(greater)]] + fmax(..., vm_pos.z) clamp.
    let f_ge = with_fragment_ps_opt_v1(true, || {
        print(&b.m, &[pos_mode5.clone()], &[depth_ge.clone()], PixelStage::default()).expect("depth_ge")
    });
    let s_ge = source(&f_ge);
    assert!(s_ge.contains("float4 vm_pos [[position]],"), "{s_ge}");
    assert!(s_ge.contains("float depth [[depth(greater)]];"), "{s_ge}");
    assert!(s_ge.contains("vm_out.depth = vm_pos.z;"), "{s_ge}");
    assert!(s_ge.contains("vm_out.depth = fmax(as_type<float>(") && s_ge.contains(", vm_pos.z);"), "{s_ge}");

    // Conservative depth WITHOUT SV_Position input MUST still inject `float4 vm_pos [[position]]`,
    // initialize `vm_out.depth = vm_pos.z;`, and clamp writes with `fmin`/`fmax`!
    let mut b_nopos = B::new();
    let c_half = b_nopos.m.f32(0.5f32.to_bits());
    b_nopos.output(0, 0, c_half);
    b_nopos.m.terminate(0, Term::Ret);
    let f_le_nopos = with_fragment_ps_opt_v1(true, || {
        print(&b_nopos.m, &[], &[depth_le.clone()], PixelStage::default()).expect("depth_le_nopos")
    });
    let s_le_nopos = source(&f_le_nopos);
    assert!(s_le_nopos.contains("float4 vm_pos [[position]],"), "{s_le_nopos}");
    assert!(s_le_nopos.contains("float depth [[depth(less)]];"), "{s_le_nopos}");
    assert!(s_le_nopos.contains("vm_out.depth = vm_pos.z;"), "{s_le_nopos}");
    assert!(s_le_nopos.contains("vm_out.depth = fmin(as_type<float>(") && s_le_nopos.contains(", vm_pos.z);"), "{s_le_nopos}");

    let f_ge_nopos = with_fragment_ps_opt_v1(true, || {
        print(&b_nopos.m, &[], &[depth_ge.clone()], PixelStage::default()).expect("depth_ge_nopos")
    });
    let s_ge_nopos = source(&f_ge_nopos);
    assert!(s_ge_nopos.contains("float4 vm_pos [[position]],"), "{s_ge_nopos}");
    assert!(s_ge_nopos.contains("float depth [[depth(greater)]];"), "{s_ge_nopos}");
    assert!(s_ge_nopos.contains("vm_out.depth = vm_pos.z;"), "{s_ge_nopos}");
    assert!(s_ge_nopos.contains("vm_out.depth = fmax(as_type<float>(") && s_ge_nopos.contains(", vm_pos.z);"), "{s_ge_nopos}");

    // Early fragment tests with conservative depth MUST still be refused!
    let early = PixelStage { early_depth: true, ..PixelStage::default() };
    let why_le = with_fragment_ps_opt_v1(true, || {
        print(&b.m, &[pos_mode5.clone()], &[depth_le.clone()], early).unwrap_err()
    });
    assert!(why_le.to_string().contains("early depth"), "{why_le}");

    // SV_Coverage -> [[sample_mask]] initialized to 0xffffffffu (never kills pixel on unwritten path!).
    let mut bc = B::new();
    let mask = bc.m.i32(0x5);
    bc.output(0, 0, mask);
    bc.m.terminate(0, Term::Ret);
    let f_cov = with_fragment_ps_opt_v1(true, || {
        print(&bc.m, &[], &[coverage.clone()], PixelStage::default()).expect("coverage")
    });
    let s_cov = source(&f_cov);
    assert!(s_cov.contains("uint sample_mask [[sample_mask]];"), "{s_cov}");
    assert!(s_cov.contains("vm_out.sample_mask = 0xffffffffu;"), "{s_cov}");
    assert!(s_cov.contains("vm_out.sample_mask = 0x5u;"), "{s_cov}");

    // Early fragment tests with SV_Coverage MUST also be refused!
    let why_cov = with_fragment_ps_opt_v1(true, || {
        print(&bc.m, &[], &[coverage], early).unwrap_err()
    });
    assert!(why_cov.to_string().contains("early depth"), "{why_cov}");
}
