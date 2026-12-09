//! The printer on modules built by hand: one per construct of the printed subset, the
//! structurizer on loops with multi-level exits, and the fallbacks.

use super::{
    Addr, Binding, Kernel, LIVE_SOURCE_BYTES, Location, MAX_OFFLINE_SOURCE_BYTES, MathMode,
    Options, Root, TexReadOpt, capture, offer, print, with_options,
};
use crate::emit::bitcode::{Attr, Bin, Cast, Module, Rmw, Term, Ty, V, pred};

#[path = "golden_tests.rs"]
mod golden;

/// A module under construction with the DXIL types and `dx.op` calls the lowering uses.
struct B {
    m: Module,
    void: Ty,
    i1: Ty,
    i8: Ty,
    i32: Ty,
    f32: Ty,
    handle: Ty,
    props: Ty,
    bind: Ty,
    res_ret: Ty,
    cbuf_ret: Ty,
    dims: Ty,
    four: Ty,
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
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let dims = m.named_struct("dx.types.Dimensions", vec![i32, i32, i32, i32]);
        let four = m.named_struct("dx.types.fouri32", vec![i32, i32, i32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        assert_eq!(m.new_block(), 0);
        B {
            m,
            void,
            i1,
            i8,
            i32,
            f32,
            handle,
            props,
            bind,
            res_ret,
            cbuf_ret,
            dims,
            four,
        }
    }

    fn op(&mut self, block: usize, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
        let mut params = vec![self.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(Attr::ReadNone), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    fn annotate(&mut self, block: usize, h: V, p0: u32, p1: u32) -> V {
        let p = [self.m.i32(p0), self.m.i32(p1)];
        let p = self.m.aggregate(self.props, &p);
        let handle = self.handle;
        self.op(block, "annotateHandle", handle, 216, &[h, p])
    }

    /// `b<slot>`/`t<slot>`/`u<slot>` (class 2/0/1) in `space`.
    fn binding(&mut self, block: usize, space: u32, slot: u32, class: u8, p0: u32, p1: u32) -> V {
        let bind = [
            self.m.i32(slot),
            self.m.i32(slot),
            self.m.i32(space),
            self.m.i8(class),
        ];
        let bind = self.m.aggregate(self.bind, &bind);
        let (i, f) = (self.m.i32(slot), self.m.bool(false));
        let handle = self.handle;
        let h = self.op(block, "createHandleFromBinding", handle, 217, &[bind, i, f]);
        self.annotate(block, h, p0, p1)
    }

    fn heap(&mut self, block: usize, index: V, p0: u32, p1: u32) -> V {
        let (s, n) = (self.m.bool(false), self.m.bool(false));
        let handle = self.handle;
        let h = self.op(block, "createHandleFromHeap", handle, 218, &[index, s, n]);
        self.annotate(block, h, p0, p1)
    }

    /// `SamplerDescriptorHeap[index]` (a comparison sampler when `cmp`).
    fn heap_sampler(&mut self, block: usize, index: V, cmp: bool) -> V {
        let (s, n) = (self.m.bool(true), self.m.bool(false));
        let handle = self.handle;
        let h = self.op(block, "createHandleFromHeap", handle, 218, &[index, s, n]);
        self.annotate(block, h, 14 | if cmp { 0x8000 } else { 0 }, 0)
    }

    /// Static sampler `s<n>, space0`.
    fn static_sampler(&mut self, block: usize, n: u32) -> V {
        self.binding(block, crate::emit::SAMPLER_SPACE, n, 3, 14, 0)
    }

    /// Stores the first field of `r` (a float) to `u2` at the thread's dword.
    fn keep(&mut self, block: usize, r: V) {
        let x = self.m.extract(block, r, 0);
        let i32 = self.i32;
        let bits = self.m.cast(block, crate::emit::bitcode::Cast::Bitcast, x, i32);
        let tid = self.thread_x(block);
        let uav = self.binding(block, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        self.store(block, uav, tid, bits);
    }

    fn thread_x(&mut self, block: usize) -> V {
        let (i32, zero) = (self.i32, self.m.i32(0));
        self.op(block, "threadId.i32", i32, 93, &[zero])
    }

    /// `rawBufferStore.i32` of `value` at byte `at` of `h`.
    fn store(&mut self, block: usize, h: V, at: V, value: V) {
        let (void, undef_i, mask, align) = (
            self.void,
            self.m.undef(self.i32),
            self.m.i8(1),
            self.m.i32(4),
        );
        self.op(
            block,
            "rawBufferStore.i32",
            void,
            140,
            &[
                h, at, undef_i, value, undef_i, undef_i, undef_i, mask, align,
            ],
        );
    }

    fn print(&self) -> Kernel {
        print(&self.m, [32, 1, 1], Some(32)).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// A top-level layout holding every root the kernel reads: user data at 0, then 8 bytes
/// per root (SRVs and UAVs as one-entry tables, CBVs as root descriptors).
fn layout(k: &Kernel) -> Vec<Location> {
    let mut at = 64;
    k.roots()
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
                Root::Srv(n) => Binding::TableSrv(n),
                Root::Uav(n) => Binding::TableUav(n),
                Root::StaticSamplers => Binding::StaticSamplers,
            };
            at += 8;
            Location {
                binding,
                offset: at - 8,
            }
        })
        .collect()
}

fn source(k: &Kernel) -> String {
    let s = k.source(&layout(k), MathMode::Safe).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        s.matches('{').count(),
        s.matches('}').count(),
        "balanced braces:\n{s}"
    );
    assert!(s.contains("kernel void vm_main("));
    s
}

#[test]
fn user_data_alu_and_a_table_uav_store() {
    let mut b = B::new();
    let ud = b.binding(0, 0, 0, 2, 13, 16);
    let cbuf_ret = b.cbuf_ret;
    let row = b.m.i32(0);
    let r = b.op(0, "cbufferLoadLegacy.i32", cbuf_ret, 59, &[ud, row]);
    let (x, y) = (b.m.extract(0, r, 0), b.m.extract(0, r, 1));
    let tid = b.thread_x(0);
    let sum = b.m.bin(0, Bin::Add, x, tid);
    let f32 = b.f32;
    let xf = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, y, f32);
    let two = b.m.f32(2.0f32.to_bits());
    let prod = b.m.bin(0, Bin::Mul, xf, two);
    let i32 = b.i32;
    let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, prod, i32);
    let big = b.m.cmp(0, pred::IUGT, sum, bits);
    let pick = b.m.select(0, big, sum, bits);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 3, 1, 11 | 0x1000, 0);
    let four = b.m.i32(4);
    let at = b.m.bin(0, Bin::Mul, tid, four);
    b.store(0, uav, at, pick);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    assert_eq!(k.roots(), [Root::UserData, Root::Uav(3)]);
    let s = source(&k);
    assert!(s.contains("#define VM_UD_OFF 0u"), "{s}");
    assert!(s.contains("#define VM_UAV_3 vm_table_buf(top, 64u)"), "{s}");
    assert!(
        s.contains("uint4 vm_v = uint4(*(constant packed_uint4*)(top + VM_UD_OFF + vm_o));"),
        "{s}"
    );
    assert!(s.contains("vm_tid.x"), "{s}");
    assert!(s.contains("as_type<float>(0x40000000u)"), "{s}");
    assert!(s.contains("VBuf vm_b = VM_UAV_3;"), "{s}");
    assert!(s.contains("vm_st(vm_b, vm_o + 0ul, "), "{s}");
    assert!(
        s.contains("[[max_total_threads_per_threadgroup(32)]]"),
        "{s}"
    );
    assert!(s.contains("#pragma METAL fp math_mode(safe)"));
}

#[test]
fn heap_constant_buffers_read_the_constant_address_space() {
    let mut b = B::new();
    let index = b.m.i32(7);
    let cbv = b.heap(0, index, 13, 256);
    let cbuf_ret = b.cbuf_ret;
    let row = b.m.i32(2);
    let r = b.op(0, "cbufferLoadLegacy.i32", cbuf_ret, 59, &[cbv, row]);
    let w = b.m.extract(0, r, 3);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 1, 1, 11 | 0x1000, 0);
    let zero = b.m.i32(0);
    b.store(0, uav, zero, w);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    // A heap view at a constant index is read once, at the kernel's entry.
    assert!(s.contains("\nconst VCBuf vm_h0 = vm_heap_cbuf(res, 0x7u);\n"), "{s}");
    assert!(s.contains("VCBuf vm_b = vm_h0;"), "{s}");
    assert_eq!(s.matches("vm_heap_cbuf(res, 0x7u)").count(), 1, "{s}");
    assert!(s.contains("uint4 vm_v = vm_cld4(vm_b, ulong(vm_o));"), "{s}");
    assert!(s.contains("struct VEntryC { constant uchar* va;"));
}

#[test]
fn constant_buffer_loads_vectorize_all_sources() {
    for src in [Root::UserData, Root::Cbv(3)] {
        let mut b = B::new();
        let (cbv, load) = match src {
            Root::UserData => (
                b.binding(0, 0, 0, 2, 13, 16),
                "uint4 vm_v = uint4(*(constant packed_uint4*)(top + VM_UD_OFF + vm_o));",
            ),
            Root::Cbv(slot) => (
                b.binding(0, crate::emit::ROOT_CBV_SPACE, u32::from(slot), 2, 13, 256),
                "uint4 vm_v = vm_cld4(vm_b, ulong(vm_o));",
            ),
            _ => unreachable!(),
        };
        let row = b.m.i32(0);
        let r = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[cbv, row]);
        let heap_index = b.m.i32(7);
        let heap = b.heap(0, heap_index, 13, 256);
        let heap_r = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[heap, row]);
        let x = b.m.extract(0, r, 0);
        let y = b.m.extract(0, heap_r, 3);
        let sum = b.m.bin(0, Bin::Add, x, y);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 1, 1, 11 | 0x1000, 0);
        b.store(0, uav, row, sum);
        b.m.terminate(0, Term::Ret);
        let k = b.print();
        assert_eq!(k.roots(), [src, Root::Uav(1)]);
        let s = source(&k);
        let body = kernel_body(&s);
        assert!(body.contains(load), "{body}");
        if src == Root::Cbv(3) {
            assert!(body.contains("VCBuf vm_b = VM_CBV_3;"), "{body}");
            assert_eq!(body.matches(load).count(), 2, "{body}");
        }
        assert!(body.contains("const VCBuf vm_h0 = vm_heap_cbuf(res, 0x7u);"), "{body}");
        assert!(body.contains("VCBuf vm_b = vm_h0;"), "{body}");
        assert!(body.contains("uint4 vm_v = vm_cld4(vm_b, ulong(vm_o));"), "{body}");
        assert!(!body.contains("vm_cld(vm_b,"), "{body}");
        for r in [r, heap_r] {
            let V::Inst(i) = r else { unreachable!() };
            for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                assert!(body.contains(&format!("v{i}_{k} = vm_v.{comp};")), "{body}");
            }
        }
    }
}

#[test]
fn raw_loads_and_structured_stores_keep_d3d_bounds() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let srv = b.heap(0, tid, 11, 0);
    let (res_ret, undef, mask, align) = (b.res_ret, b.m.undef(b.i32), b.m.i8(0b0011), b.m.i32(4));
    let r = b.op(
        0,
        "rawBufferLoad.f32",
        res_ret,
        139,
        &[srv, tid, undef, mask, align],
    );
    let y = b.m.extract(0, r, 1);
    let i32 = b.i32;
    let y = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, y, i32);
    let one = b.m.i32(1);
    let uav = b.heap(0, one, 12 | 0x1000, 16);
    let (void, eight, smask) = (b.void, b.m.i32(8), b.m.i8(1));
    b.op(
        0,
        "rawBufferStore.i32",
        void,
        140,
        &[uav, tid, eight, y, undef, undef, undef, smask, align],
    );
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    assert!(k.roots().is_empty());
    let s = source(&k);
    // Offsets are `ulong`: `0xfffffffc + 4` reads past the view (0), not its first dword.
    assert!(s.contains("ulong vm_o = ulong("), "{s}");
    assert!(s.contains("uint2 vm_v = vm_ld2(vm_b, vm_o);"), "{s}");
    assert!(s.contains("as_type<float>(vm_v.y)"), "{s}");
    // Lanes outside the mask read nothing.
    assert!(s.contains("as_type<float>(0u)"), "{s}");
    assert!(s.contains(") * 16ul + ulong(0x8u);"), "{s}");
    assert!(s.contains("static inline uint vm_ld(VBuf b, ulong off)"));
    assert!(!s.contains("uint vm_o = "), "{s}");
}

/// W10-B1: a one-dword raw load of which only field 0 is read (the view words of `t255`) is
/// one line; one whose other fields are read keeps the block that assigns them.
#[test]
fn one_dword_raw_loads_read_for_field_zero_are_one_line() {
    let mut b = B::new();
    let space = crate::emit::ROOT_CBV_SPACE;
    let strides = u32::from(crate::emit::SLOT_STRIDES);
    let words = b.binding(0, space, strides, 0, 11, 0);
    let (res_ret, undef, mask, align) = (b.res_ret, b.m.undef(b.i32), b.m.i8(1), b.m.i32(4));
    let at = b.m.i32(64);
    let word = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[words, at, undef, mask, align]);
    b.keep(0, word);
    let other = b.m.i32(128);
    let both = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[words, other, undef, mask, align]);
    let status = b.m.extract(0, both, 4);
    let tid = b.thread_x(0);
    let uav = b.binding(0, space, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, status);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    assert!(k.roots().contains(&Root::Srv(crate::emit::SLOT_STRIDES)), "{:?}", k.roots());
    let s = source(&k);
    let one = format!("_0 = as_type<float>(vm_ld(VM_SRV_{strides}, ulong(0x40u)));");
    assert!(s.contains(&one), "{s}");
    let block = format!("VBuf vm_b = VM_SRV_{strides};");
    assert_eq!(s.matches(&block).count(), 1, "only the load with field 4 read: {s}");
    assert!(s.contains("vm_ld(vm_b, vm_o + 0ul)"), "{s}");
    assert!(s.contains("_4 = 0u;"), "{s}");
}

#[test]
fn raw_load_masks_vectorize_contiguous_lanes() {
    let scalar0 = "vm_ld(vm_b, vm_o + 0ul)";
    let scalar1 = "vm_ld(vm_b, vm_o + 4ul)";
    let scalar2 = "vm_ld(vm_b, vm_o + 8ul)";
    let cases = [
        (
            0xf,
            "uint4 vm_v = vm_ld4(vm_b, vm_o);",
            ["vm_v.x", "vm_v.y", "vm_v.z", "vm_v.w"],
        ),
        (
            0x3,
            "uint2 vm_v = vm_ld2(vm_b, vm_o);",
            ["vm_v.x", "vm_v.y", "0u", "0u"],
        ),
        (
            0x7,
            "uint2 vm_v = vm_ld2(vm_b, vm_o);",
            ["vm_v.x", "vm_v.y", scalar2, "0u"],
        ),
        (
            0xc,
            "uint2 vm_v = vm_ld2(vm_b, vm_o + 8ul);",
            ["0u", "0u", "vm_v.x", "vm_v.y"],
        ),
        (
            0x6,
            "uint2 vm_v = vm_ld2(vm_b, vm_o + 4ul);",
            ["0u", "vm_v.x", "vm_v.y", "0u"],
        ),
        (0x2, "", ["0u", scalar1, "0u", "0u"]),
        (0x5, "", [scalar0, "0u", scalar2, "0u"]),
    ];
    for (mask, vector, lanes) in cases {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let srv = b.heap(0, tid, 11, 0);
        let (undef, mask_arg, align) = (b.m.undef(b.i32), b.m.i8(mask), b.m.i32(4));
        let r = b.op(
            0,
            "rawBufferLoad.f32",
            b.res_ret,
            139,
            &[srv, tid, undef, mask_arg, align],
        );
        b.keep(0, r);
        b.m.terminate(0, Term::Ret);
        let s = source(&b.print());
        let body = kernel_body(&s);
        if vector.is_empty() {
            assert!(!body.contains("vm_ld2(") && !body.contains("vm_ld4("), "{body}");
        } else {
            assert_eq!(body.matches(vector).count(), 1, "{body}");
        }
        assert_eq!(
            body.matches("vm_ld(vm_b,").count(),
            lanes.iter().filter(|l| l.starts_with("vm_ld(")).count(),
            "{body}"
        );
        let V::Inst(i) = r else { unreachable!() };
        for (k, bits) in lanes.iter().enumerate() {
            assert!(body.contains(&format!("v{i}_{k} = as_type<float>({bits});")), "{body}");
        }
        assert!(body.contains(&format!("v{i}_4 = 0u;")), "{body}");
    }
}

#[test]
fn raw_and_structured_store_masks_vectorize_contiguous_lanes() {
    let cases: &[(u8, &[&str])] = &[
        (0xf, &["vm_st4(vm_b, vm_o, uint4(0x1u, 0x2u, 0x3u, 0x4u));"]),
        (0x3, &["vm_st2(vm_b, vm_o, uint2(0x1u, 0x2u));"]),
        (
            0x7,
            &[
                "vm_st2(vm_b, vm_o, uint2(0x1u, 0x2u));",
                "vm_st(vm_b, vm_o + 8ul, 0x3u);",
            ],
        ),
        (0xc, &["vm_st2(vm_b, vm_o + 8ul, uint2(0x3u, 0x4u));"]),
        (0x6, &["vm_st2(vm_b, vm_o + 4ul, uint2(0x2u, 0x3u));"]),
        (0x1, &["vm_st(vm_b, vm_o + 0ul, 0x1u);"]),
        (
            0x5,
            &["vm_st(vm_b, vm_o + 0ul, 0x1u);", "vm_st(vm_b, vm_o + 8ul, 0x3u);"],
        ),
    ];
    for (code, name, kind) in [(140, "rawBufferStore.i32", 11), (69, "bufferStore.i32", 12)] {
        for &(mask, expected) in cases {
            let mut b = B::new();
            let tid = b.thread_x(0);
            let uav = b.heap(0, tid, kind | 0x1000, if kind == 12 { 16 } else { 0 });
            let zero = b.m.i32(0);
            let [x, y, z, w] = [1, 2, 3, 4].map(|v| b.m.i32(v));
            let mask = b.m.i8(mask);
            let align = b.m.i32(4);
            let mut args = vec![uav, tid, zero, x, y, z, w, mask];
            if code == 140 {
                args.push(align);
            }
            b.op(0, name, b.void, code, &args);
            b.m.terminate(0, Term::Ret);
            let s = source(&b.print());
            let body = kernel_body(&s);
            let stores: Vec<_> = body
                .lines()
                .map(str::trim_start)
                .filter(|l| l.starts_with("vm_st"))
                .collect();
            assert_eq!(stores.as_slice(), expected, "{body}");
        }
    }
}

#[test]
fn structured_loads_vectorize_all_four_lanes() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let srv = b.heap(0, tid, 12, 16);
    let zero = b.m.i32(0);
    let r = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[srv, tid, zero]);
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let V::Inst(i) = r else { unreachable!() };
    assert!(body.contains("uint4 vm_v = vm_ld4(vm_b, vm_o);"), "{body}");
    assert!(!body.contains("vm_ld(vm_b,"), "{body}");
    for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
        assert!(body.contains(&format!("v{i}_{k} = as_type<float>(vm_v.{comp});")), "{body}");
    }
    assert!(body.contains(&format!("v{i}_4 = 0u;")), "{body}");
}

#[test]
fn packed_buffer_helpers_preserve_dword_bounds() {
    let prelude = super::abi::PRELUDE;
    for want in [
        "static inline bool vm_fits(ulong size, ulong off, ulong n) { return size >= n && off <= size - n; }",
        "static inline bool vm_in(ulong size, ulong off) { return vm_fits(size, off, 4ul); }",
        // The whole vector: one test, one access.
        "if (vm_fits(b.size, off, 16ul)) return uint4(*(constant packed_uint4*)(b.p + off));\n    return vm_cld4_tail(b, off);",
        "if (vm_fits(b.size, off, 16ul)) return uint4(*(device const packed_uint4*)(b.p + off));\n    return vm_ld4_tail(b, off);",
        "if (vm_fits(b.size, off, 8ul)) return uint2(*(device const packed_uint2*)(b.p + off));\n    return uint2(vm_ld(b, off), 0u);",
        "if (vm_fits(b.size, off, 16ul)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }\n    vm_st4_tail(b, off, v);",
        "if (vm_fits(b.size, off, 8ul)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }\n    vm_st(b, off, v.x);",
        // The tails: each whole dword inside, a lane offset only once `rem` covers it.
        "return uint4(rem >= 4ul ? *(constant uint*)(b.p + off) : 0u,",
        "rem >= 8ul ? *(constant uint*)(b.p + off + 4ul) : 0u,",
        "rem >= 12ul ? *(constant uint*)(b.p + off + 8ul) : 0u,",
        "return uint4(rem >= 4ul ? *(device const uint*)(b.p + off) : 0u,",
        "rem >= 8ul ? *(device const uint*)(b.p + off + 4ul) : 0u,",
        "rem >= 12ul ? *(device const uint*)(b.p + off + 8ul) : 0u,",
        "if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;",
        "if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;",
        "if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;",
    ] {
        assert!(prelude.contains(want), "{want}");
    }
    assert_eq!(
        prelude.matches("if (off >= b.size) return uint4(0u);\n    ulong rem = b.size - off;").count(),
        2
    );
    assert_eq!(
        prelude.matches("if (off >= b.size) return;\n    ulong rem = b.size - off;").count(),
        1
    );
    // No nested size branches remain on the fast paths.
    assert!(!prelude.contains("if (rem >= 16ul) {"), "{prelude}");
    assert!(!prelude.contains("if (rem >= 8ul) {"), "{prelude}");
}

/// A model of the old per-dword helpers next to the lean ones, on every corner: an empty
/// view, a view smaller than the vector, offsets at and past its end, a partial tail, the
/// largest `uint` offset, and an unbounded root view (size ~0) with offsets near 2^64.
#[test]
fn lean_buffer_bounds_match_the_per_dword_helpers() {
    // The old helpers (before the `vm_fits` fast path), dword by dword.
    fn old_in(size: u64, off: u64) -> bool {
        off <= size && size - off >= 4
    }
    fn old_lanes(size: u64, off: u64, n: u64) -> Vec<bool> {
        if off >= size {
            return vec![false; n as usize];
        }
        let rem = size - off;
        if rem >= 4 * n {
            return vec![true; n as usize];
        }
        (0..n)
            .map(|k| rem >= 4 * (k + 1) && old_in(size, off + 4 * k))
            .collect()
    }
    // The lean ones: `vm_fits` for the whole vector, else the tail (`vm_ld2`'s tail is
    // `vm_ld(off)` alone).
    fn fits(size: u64, off: u64, n: u64) -> bool {
        size >= n && off <= size - n
    }
    fn lean_lanes(size: u64, off: u64, n: u64) -> Vec<bool> {
        if fits(size, off, 4 * n) {
            return vec![true; n as usize];
        }
        if n == 2 {
            return vec![fits(size, off, 4), false];
        }
        if off >= size {
            return vec![false; n as usize];
        }
        let rem = size - off;
        (0..n).map(|k| k < 3 && rem >= 4 * (k + 1)).collect()
    }
    let sizes = [0, 1, 3, 4, 7, 8, 11, 12, 15, 16, 17, 31, 32, 33, 4096, u64::from(u32::MAX), u64::MAX];
    let mut offs = vec![0, 1, 3, 4, 5, 8, 12, 15, 16, 17, 28, 4080, 4092, 4096];
    offs.extend([u64::from(u32::MAX) - 16, u64::from(u32::MAX) - 3, u64::from(u32::MAX)]);
    offs.extend((1..=20).map(|d| u64::MAX - d));
    offs.push(u64::MAX);
    for &size in &sizes {
        for &off in &offs {
            assert_eq!(fits(size, off, 4), old_in(size, off), "vm_in {size} {off}");
            for n in [2, 4] {
                assert_eq!(
                    lean_lanes(size, off, n),
                    old_lanes(size, off, n),
                    "{n} dwords, size {size}, offset {off}"
                );
            }
        }
    }
    // `vm_fits` never forms `off + n`: true exactly when [off, off + n) is inside.
    for &size in &sizes {
        for &off in &offs {
            for n in [4, 8, 16] {
                let inside = off.checked_add(n).is_some_and(|end| end <= size);
                assert_eq!(fits(size, off, n), inside, "{size} {off} {n}");
            }
        }
    }
}

#[test]
fn group_shared_memory_barriers_and_atomics() {
    let mut b = B::new();
    let i32 = b.i32;
    let arr = b.m.array(64, i32);
    let lds = b.m.global("lds", arr, 3);
    let tid = b.thread_x(0);
    let slot = b.m.element(0, lds, tid);
    b.m.store(0, slot, tid);
    let (void, mode) = (b.void, b.m.i32(9));
    b.op(0, "barrier", void, 80, &[mode]);
    let one = b.m.i32(1);
    let other = b.m.bin(0, Bin::Xor, tid, one);
    let there = b.m.element(0, lds, other);
    let v = b.m.load(0, there);
    let first = b.m.i32(0);
    let head = b.m.element(0, lds, first);
    let old = b.m.atomic(0, Rmw::Add, head, v);
    let swapped = b.m.cmpxchg(0, head, old, tid);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, swapped);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    assert!(s.contains("threadgroup uint vm_g0[64]; // lds"), "{s}");
    assert!(s.lines().any(|l| l.starts_with("threadgroup uint vm_g0[64]; // lds")), "{s}");
    assert!(
        s.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"),
        "{s}"
    );
    assert!(
        s.contains("atomic_fetch_add_explicit((threadgroup atomic_uint*)&vm_g0[0x0u]"),
        "{s}"
    );
    assert!(
        s.contains("vm_cas_tg((threadgroup atomic_uint*)&vm_g0[0x0u]"),
        "{s}"
    );
}

#[test]
fn wave_ops_map_to_simd_groups() {
    let mut b = B::new();
    let (i32, i1, four) = (b.i32, b.i1, b.four);
    let tid = b.thread_x(0);
    let first = b.op(0, "waveReadLaneFirst.i32", i32, 118, &[tid]);
    let lane = b.op(0, "waveGetLaneIndex", i32, 111, &[]);
    let three = b.m.i32(3);
    let odd = b.m.cmp(0, pred::IUGT, lane, three);
    let any = b.op(0, "waveAnyTrue", i1, 113, &[odd]);
    let mask = b.op(0, "waveActiveBallot", four, 116, &[odd]);
    let lo = b.m.extract(0, mask, 0);
    let (sum, signed) = (b.m.i8(0), b.m.i8(1));
    let total = b.op(0, "waveActiveOp.i32", i32, 119, &[lo, sum, signed]);
    let pick = b.m.select(0, any, total, first);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, pick);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    for want in [
        "simd_broadcast_first(",
        "vm_lane",
        "simd_any(",
        "simd_vote::vote_t(simd_ballot(",
        "simd_sum(",
    ] {
        assert!(s.contains(want), "{want}:\n{s}");
    }
    assert!(
        s.lines().any(|l| l.starts_with("{ ulong vm_m = ulong(simd_vote::vote_t(simd_ballot(")),
        "{s}"
    );
    assert!(
        s.lines().any(|l| l.starts_with("v") && l.contains("_0 = uint(vm_m); v")),
        "{s}"
    );
}

/// A loop whose body branches twice: once to the latch, once out of the loop past its own
/// exit test (a jump across two constructs).
#[test]
fn loops_with_phis_and_multi_level_exits() {
    let mut b = B::new();
    let i32 = b.i32;
    let (h, body, t, latch, exit) = (
        b.m.new_block(),
        b.m.new_block(),
        b.m.new_block(),
        b.m.new_block(),
        b.m.new_block(),
    );
    let tid = b.thread_x(0);
    b.m.terminate(0, Term::Br(h));
    let i = b.m.phi(h, i32);
    let acc = b.m.phi(h, i32);
    let ten = b.m.i32(10);
    let more = b.m.cmp(h, pred::IULT, i, ten);
    b.m.terminate(h, Term::CondBr(more, body, exit));
    let one = b.m.i32(1);
    let low = b.m.bin(body, Bin::And, i, one);
    let zero = b.m.i32(0);
    let odd = b.m.cmp(body, pred::NE, low, zero);
    b.m.terminate(body, Term::CondBr(odd, t, latch));
    let big = b.m.cmp(t, pred::IUGT, acc, tid);
    b.m.terminate(t, Term::CondBr(big, exit, latch));
    let next = b.m.bin(latch, Bin::Add, i, one);
    let acc2 = b.m.bin(latch, Bin::Add, acc, i);
    b.m.terminate(latch, Term::Br(h));
    b.m.set_phi(i, vec![(zero, 0), (next, latch)]);
    // Swapped on the back edge: a parallel copy.
    b.m.set_phi(acc, vec![(zero, 0), (acc2, latch)]);
    let out = b.m.phi(exit, i32);
    b.m.set_phi(out, vec![(acc, h), (i, t)]);
    let uav = b.binding(exit, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(exit, uav, tid, out);
    b.m.terminate(exit, Term::Ret);
    let s = source(&b.print());
    assert!(s.contains("while (true) {"), "{s}");
    assert!(s.contains("continue;"), "{s}");
    assert!(s.contains("} while (false);"), "{s}");
    // t → exit leaves the latch's block and the exit's block in one jump.
    assert!(s.contains(&format!("vm_j = {}u; break;", exit + 1)), "{s}");
    assert!(
        s.contains(&format!(
            "if (vm_j == {}u) {{ vm_j = 0u; }} break;",
            exit + 1
        )),
        "{s}"
    );
    // The back edge's copies read no phi they overwrite: no temporaries.
    assert!(!s.contains("vm_p0"), "{s}");
    let V::Inst(out) = out else {
        unreachable!("a phi is an instruction")
    };
    assert!(s.contains(&format!("v{out} = ")), "{s}");
}

#[test]
fn typed_buffers_and_2d_textures() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let typed = b.heap(0, tid, 10, 9);
    let (res_ret, undef) = (b.res_ret, b.m.undef(b.i32));
    let r = b.op(0, "bufferLoad.f32", res_ret, 68, &[typed, tid, undef]);
    let x = b.m.extract(0, r, 0);
    let i32 = b.i32;
    let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, x, i32);
    let seven = b.m.i32(7);
    let image = b.heap(0, seven, 2 | 0x1000, 5);
    let (void, zero, mask) = (b.void, b.m.i32(0), b.m.i8(0xf));
    b.op(
        0,
        "textureStore.i32",
        void,
        67,
        &[image, tid, zero, undef, bits, bits, bits, bits, mask],
    );
    let dims = b.dims;
    let srv = b.heap(0, seven, 2, 9);
    let d = b.op(0, "getDimensions", dims, 72, &[srv, zero]);
    let w = b.m.extract(0, d, 0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, w);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    // The typed view's index is computed: its entry, first element and width are read once.
    let e = entry_of(&s, "res", tid);
    let tex = format!("vm_tex<texture_buffer<float, access::read>>({e}, 0u)");
    let skip = cached_name(&s, &format!("vm_skip({e}, 0u)"));
    let width = cached_name(&s, &format!("{tex}.get_width() - {skip}"));
    assert!(s.contains(&format!("auto vm_t = {tex};")), "{s}");
    assert!(s.contains(&format!("uint vm_s = {skip};")), "{s}");
    assert!(
        s.contains(&format!("vm_c < {width} ? vm_t.read(vm_c + vm_s)")),
        "{s}"
    );
    assert!(
        s.contains("vm_tex<texture2d<uint, access::read_write>>(res, 0x7u)"),
        "{s}"
    );
    assert!(s.contains("vm_t.write(vec<uint, 4>("), "{s}");
    let image = hoisted(&s, "vm_tex<texture2d<float, access::read>>(res, 0x7u)");
    assert!(s.contains(&format!("{image}.get_width(0x0u)")), "{s}");
}

/// AGX's GlobalISel cannot legalize an `inttoptr` to a device (addrspace 1) pointer, and its
/// load/store vectorizer makes one when it joins a pointer load with an equal-sized integer
/// load beside it: a texture handle (+8) with a 64-bit metadata read (+16) crashed
/// MTLCompilerService on 787 of 868 programs. Every pointer the source reads (buffer
/// addresses, texture and sampler handles, root descriptors) is a pointer-typed field, no
/// integer becomes a pointer, and no descriptor read is 64 bits wide beside a handle.
#[test]
fn descriptor_reads_never_turn_integers_into_pointers() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let typed = b.heap(0, tid, 10, 9);
    let (res_ret, undef) = (b.res_ret, b.m.undef(b.i32));
    let r = b.op(0, "bufferLoad.f32", res_ret, 68, &[typed, tid, undef]);
    let x = b.m.extract(0, r, 0);
    let i32 = b.i32;
    let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, x, i32);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, bits);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let e = entry_of(&s, "res", tid);
    assert!(
        s.contains(&format!("vm_tex<texture_buffer<float, access::read>>({e}, 0u)")),
        "{s}"
    );
    assert!(s.contains(&format!(" = vm_skip({e}, 0u);")), "{s}");

    // The entry: pointers where MSC's IRDescriptorTableEntry has them, metadata as words,
    // and nothing typed as an integer at +8 (the texture handle).
    assert!(
        s.contains("struct VEntry { device uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };"),
        "{s}"
    );
    assert!(
        s.contains(
            "struct VEntryC { constant uchar* va; uchar _pad[8]; uint meta_lo; uint meta_hi; };"
        ),
        "{s}"
    );
    assert!(!s.contains("ulong view"), "{s}");
    assert!(s.contains("static_assert(sizeof(VEntry) == 24"), "{s}");
    assert!(s.contains("struct VPtr { device uchar* p; };"), "{s}");
    assert!(s.contains("struct VCPtr { constant uchar* p; };"), "{s}");
    assert!(s.contains("struct VTab { constant uchar* e; };"), "{s}");
    assert!(s.contains("struct VTabC { constant uchar* e; };"), "{s}");
    assert!(
        s.contains("static inline uint vm_skip(constant uchar* res, uint i) {\n    return ((constant VEntry*)(res + ulong(i) * 24ul))->meta_hi & 0xffu;"),
        "{s}"
    );

    // The heaps are byte pointers: an entry is found by its byte offset, never by indexing
    // a `constant VEntry*`, so no handle read is a bitcast of an integer slot.
    assert!(s.contains("    constant uchar* res [[buffer(0)]],\n"), "{s}");
    assert!(s.contains("    constant uchar* smp [[buffer(1)]],\n"), "{s}");
    assert!(s.contains("    constant uchar* top [[buffer(2)]],\n"), "{s}");
    assert!(
        s.contains("template <typename T> static inline T vm_tex(constant uchar* res, uint i) {\n    return ((constant VTexRef<T>*)(res + ulong(i) * 24ul + 8ul))->t;"),
        "{s}"
    );
    assert!(
        s.contains("static inline sampler vm_smp(constant uchar* e, uint i) {\n    return ((constant VSmpRef*)(e + ulong(i) * 24ul))->s;"),
        "{s}"
    );
    assert!(
        s.contains("static inline VBuf vm_heap_buf(constant uchar* res, uint i) {\n    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);"),
        "{s}"
    );
    assert!(
        s.contains("static inline VCBuf vm_heap_cbuf(constant uchar* res, uint i) {\n    constant VEntryC* e = (constant VEntryC*)(res + ulong(i) * 24ul);"),
        "{s}"
    );
    assert!(s.contains("static inline constant uchar* vm_smp_table(constant uchar* top, uint off) {"), "{s}");
    for stale in [
        "constant VEntry* res",
        "constant VEntry* smp",
        "constant VEntry* e,",
        "constant VEntry* vm_smp_table",
        "res[i]",
        "e[i]",
        "res + i)",
        "e + i)",
    ] {
        assert!(!s.contains(stale), "{stale}:\n{s}");
    }
    assert!(
        !s.contains(".meta)") && !s.contains(".meta >>") && !s.contains("->meta)"),
        "{s}"
    );

    // Nothing converts an integer to a pointer.
    for banned in [
        "reinterpret_cast",
        "(device uchar*)(ulong",
        "(constant uchar*)(ulong",
        "(device uint*)(ulong",
        "as_type<device",
        "as_type<constant",
        "uintptr_t",
    ] {
        assert!(!s.contains(banned), "{banned}:\n{s}");
    }
    for line in s.lines() {
        let t = line.trim_start();
        if t.starts_with("//") {
            continue;
        }
        for space in ["device", "constant"] {
            let cast = format!("({space} ");
            let mut rest = t;
            while let Some(at) = rest.find(&cast) {
                rest = &rest[at + cast.len()..];
                let Some(close) = rest.find(")(") else {
                    continue;
                };
                let operand = &rest[close + 2..];
                assert!(
                    !operand.starts_with("ulong")
                        && !operand.starts_with("uint")
                        && !operand.starts_with("long"),
                    "integer to {space} pointer: {line}"
                );
            }
        }
    }
}

/// A `read_write` texture reads level 0 only: a UAV load of another level is refused.
#[test]
fn uav_texture_loads_at_a_mip_level_fall_back() {
    let load = |mip: u32| {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let seven = b.m.i32(7);
        let image = b.heap(0, seven, 2 | 0x1000, 5);
        let (res_ret, undef, zero, level) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0), b.m.i32(mip));
        let r = b.op(
            0,
            "textureLoad.f32",
            res_ret,
            66,
            &[image, level, tid, tid, undef, zero, zero, zero],
        );
        let x = b.m.extract(0, r, 0);
        let i32 = b.i32;
        let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, x, i32);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, bits);
        b.m.terminate(0, Term::Ret);
        print(&b.m, [32, 1, 1], None)
    };
    let s = source(&load(0).unwrap_or_else(|e| panic!("{e}")));
    assert!(s.contains("vm_t.read(vm_c)"), "{s}");
    let e = load(1).unwrap_err();
    assert!(e.0.contains("UAV at a mip level"), "{e}");
}

/// A UAV load that leaves `.w` unread and every store go straight to `read` / `write`, as MSC
/// emits them: no width or height queries (hardware reads 0 and drops writes out of bounds, a
/// null view is a real zeroed texture, and a UAV has no component mapping). An SRV load keeps
/// every bound even when it reads `.x` alone at level 0: its `Shader4ComponentMapping` can
/// route Metal's out-of-bounds alpha of 1 into `.x`, where D3D reads 0.
#[test]
fn uav_texel_loads_and_stores_are_direct() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
    for flags in [2, 2 | 0x1000] {
        let image = b.heap(0, seven, flags, 0x409);
        let r = b.op(
            0,
            "textureLoad.f32",
            res_ret,
            66,
            &[image, zero, tid, tid, iu, zero, zero, zero],
        );
        b.keep(0, r);
    }
    let (void, mask) = (b.void, b.m.i8(0xf));
    let rw = b.heap(0, seven, 2 | 0x1000, 0x405);
    b.op(
        0,
        "textureStore.i32",
        void,
        67,
        &[rw, tid, tid, iu, tid, tid, tid, tid, mask],
    );
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    for want in [
        "vec<float, 4> vm_r = vm_l < vm_t.get_num_mip_levels() && vm_c.x < vm_t.get_width(vm_l) \
         && vm_c.y < vm_t.get_height(vm_l) ? vm_t.read(vm_c, vm_l) : vec<float, 4>(0);",
        "vec<float, 4> vm_r = vm_t.read(vm_c);",
    ] {
        assert!(s.contains(want), "{want}:\n{s}");
    }
    let store = s.lines().find(|l| l.contains("vm_t.write(")).expect("a store");
    assert!(store.trim_start().starts_with("vm_t.write(vec<uint, 4>("), "{s}");
    for gone in ["get_width()", "get_height()", "if (vm_c"] {
        assert!(!s.contains(gone), "{gone}:\n{s}");
    }
}

/// Lean (`Options::lean`, W12-227): an SRV texel load keeps D3D's out-of-bounds zeros in every
/// component it reads, as the plain form does. Metal reads an out-of-bounds texel of a format
/// without alpha (`R32Float`, the null view's 1x1 texture) as (0, 0, 0, 1), and the view's
/// `Shader4ComponentMapping` (`metal_texture::view_swizzle`, set per view at run time) can route
/// that 1 into `.x`, `.y` or `.z`: so a load reading only `.x` keeps the level and size bounds
/// and selects `vec(0)` outside them. Every texel load line is the plain one; the lean prelude's
/// constant reads take the zero row.
#[test]
fn lean_srv_texel_loads_keep_d3d_out_of_bounds_zeros() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    // (SRV `.x` only, SRV `.w`, UAV `.w`)
    for (flags, component) in [(2, 0), (2, 3), (2 | 0x1000, 3)] {
        let image = b.heap(0, seven, flags, 0x409);
        let r = b.op(0, "textureLoad.f32", res_ret, 66, &[image, zero, tid, tid, iu, zero, zero, zero]);
        let c = b.m.extract(0, r, component);
        let i32 = b.i32;
        let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, c, i32);
        b.store(0, uav, tid, bits);
    }
    b.m.terminate(0, Term::Ret);
    let loads = |s: &str| -> Vec<String> { s.lines().filter(|l| l.contains("vm_r =")).map(str::trim).map(str::to_owned).collect() };
    const SRV: &str = "vec<float, 4> vm_r = vm_l < vm_t.get_num_mip_levels() && vm_c.x < vm_t.get_width(vm_l) \
                       && vm_c.y < vm_t.get_height(vm_l) ? vm_t.read(vm_c, vm_l) : vec<float, 4>(0);";
    const UAV: &str = "vec<float, 4> vm_r = vm_c.x < vm_t.get_width() && vm_c.y < vm_t.get_height() \
                       ? vm_t.read(vm_c) : vec<float, 4>(0);";
    let plain = source(&b.print());
    assert_eq!(loads(&plain), [SRV, SRV, UAV], "{plain}");
    for addr in [Addr::Wide, Addr::U32] {
        let lean = source(&print_with(&b, Options { addr, lean: true, ..Options::DEFAULT }));
        // Both SRV loads, the one reading `.x` only too: an out-of-bounds texel is `vec(0)`
        // before any component of it is read.
        assert_eq!(loads(&lean), [SRV, SRV, UAV], "{lean}");
        assert!(!lean.contains("vm_t.read(vm_c, vm_l);"), "no unguarded SRV read: {lean}");
        assert!(lean.contains("constant uint4 vm_zero_u4 = uint4(0u);"), "{lean}");
        assert!(lean.contains("static inline constant uchar* vm_cat(VCBuf b,"), "{lean}");
    }
    assert!(!plain.contains("vm_zero_u4"), "{plain}");
}

/// A load whose `.w` is read, SRV or UAV, keeps every software bound: Metal reads an
/// out-of-bounds texel of a format without alpha (`R32Float`, the null view's 1x1 texture) as
/// (0, 0, 0, 1), and D3D reads `.w` as 0.
#[test]
fn texel_loads_reading_alpha_keep_bounds() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    for flags in [2, 2 | 0x1000] {
        let image = b.heap(0, seven, flags, 0x409);
        let r = b.op(
            0,
            "textureLoad.f32",
            res_ret,
            66,
            &[image, zero, tid, tid, iu, zero, zero, zero],
        );
        let w = b.m.extract(0, r, 3);
        let i32 = b.i32;
        let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, w, i32);
        b.store(0, uav, tid, bits);
    }
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    for want in [
        "vec<float, 4> vm_r = vm_l < vm_t.get_num_mip_levels() && vm_c.x < vm_t.get_width(vm_l) \
         && vm_c.y < vm_t.get_height(vm_l) ? vm_t.read(vm_c, vm_l) : vec<float, 4>(0);",
        "vec<float, 4> vm_r = vm_c.x < vm_t.get_width() && vm_c.y < vm_t.get_height() \
         ? vm_t.read(vm_c) : vec<float, 4>(0);",
    ] {
        assert!(s.contains(want), "{want}:\n{s}");
    }
}

/// The deepest `{ }` nesting of the kernel function.
fn brace_depth(s: &str) -> usize {
    let (mut depth, mut max) = (0usize, 0usize);
    for ch in kernel_body(s).chars() {
        match ch {
            '{' => {
                depth += 1;
                max = max.max(depth);
            }
            '}' => depth -= 1,
            _ => {}
        }
    }
    max
}

/// How many statements assign `v` (its own instruction once; a phi once per incoming edge).
fn assigns(s: &str, v: V) -> usize {
    let V::Inst(i) = v else {
        unreachable!("an instruction")
    };
    let head = format!("v{i} = ");
    s.lines()
        .map(|l| {
            // A value declared where it is computed: `const <type> v<i> = ...;`.
            let l = l.trim_start();
            l.strip_prefix("const ")
                .and_then(|r| r.split_once(' '))
                .map_or(l, |(_, r)| r)
        })
        .filter(|l| l.starts_with(&head))
        .count()
}

/// What [`diamond_chain`] built: the values each block computes and the phis.
struct Chain {
    b: B,
    /// One value per arm of every diamond (each block's own instruction).
    arms: Vec<V>,
    /// The phi of every diamond's merge (two edges in).
    merges: Vec<V>,
    /// The counter phi of every loop (the entry edge and the back edge).
    loops: Vec<V>,
    /// The shared tail's phi (one edge per stage) when the stages exit early.
    tail: Option<V>,
}

/// `stages` diamonds in a row (`2^stages` paths), each arm computing a value that the
/// merge's phi takes. With `early_exit` every stage first may leave for one shared tail
/// (a phi of `stages` edges); with `loops` every merge runs a counted loop before the next
/// stage, which starts at the loop's exit.
fn diamond_chain(stages: usize, early_exit: bool, loops: bool) -> Chain {
    let mut b = B::new();
    let i32 = b.i32;
    let tid = b.thread_x(0);
    let (zero, one, four) = (b.m.i32(0), b.m.i32(1), b.m.i32(4));
    let tail = early_exit.then(|| b.m.new_block());
    let mut into_tail = Vec::new();
    let (mut arms, mut merges, mut loop_phis) = (Vec::new(), Vec::new(), Vec::new());
    let (mut at, mut acc) = (0, tid);
    for stage in 0..stages {
        let k = b.m.i32(stage as u32 + 3);
        if let Some(tail) = tail {
            let head = b.m.new_block();
            let leave = b.m.cmp(at, pred::EQ, acc, k);
            b.m.terminate(at, Term::CondBr(leave, tail, head));
            into_tail.push((acc, at));
            at = head;
        }
        let (t, f, m) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        let low = b.m.bin(at, Bin::And, acc, k);
        let c = b.m.cmp(at, pred::NE, low, zero);
        b.m.terminate(at, Term::CondBr(c, t, f));
        let vt = b.m.bin(t, Bin::Add, acc, k);
        b.m.terminate(t, Term::Br(m));
        let vf = b.m.bin(f, Bin::Xor, acc, k);
        b.m.terminate(f, Term::Br(m));
        let phi = b.m.phi(m, i32);
        b.m.set_phi(phi, vec![(vt, t), (vf, f)]);
        arms.extend([vt, vf]);
        merges.push(phi);
        (at, acc) = (m, phi);
        if loops {
            let (h, next) = (b.m.new_block(), b.m.new_block());
            b.m.terminate(at, Term::Br(h));
            let i = b.m.phi(h, i32);
            let stepped = b.m.bin(h, Bin::Add, i, one);
            let again = b.m.cmp(h, pred::IULT, stepped, four);
            b.m.terminate(h, Term::CondBr(again, h, next));
            b.m.set_phi(i, vec![(acc, at), (stepped, h)]);
            loop_phis.push(i);
            (at, acc) = (next, stepped);
        }
    }
    let uav = b.binding(at, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(at, uav, tid, acc);
    b.m.terminate(at, Term::Ret);
    let tail = tail.map(|tail| {
        let out = b.m.phi(tail, i32);
        b.m.set_phi(out, into_tail);
        let uav = b.binding(tail, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(tail, uav, tid, out);
        b.m.terminate(tail, Term::Ret);
        out
    });
    Chain {
        b,
        arms,
        merges,
        loops: loop_phis,
        tail,
    }
}

/// Prints `diamond_chain(stages, ..)` and checks it is exact: every block once, every phi
/// assigned once per edge in. Gives the source.
fn exact_chain(stages: usize, early_exit: bool, loops: bool) -> String {
    let chain = diamond_chain(stages, early_exit, loops);
    let s = source(&chain.b.print());
    for &v in &chain.arms {
        assert_eq!(assigns(&s, v), 1, "every block is printed once:\n{s}");
    }
    for &v in chain.merges.iter().chain(&chain.loops) {
        assert_eq!(assigns(&s, v), 2, "a phi per edge in:\n{s}");
    }
    if let Some(tail) = chain.tail {
        assert_eq!(assigns(&s, tail), stages, "a phi per edge in:\n{s}");
    }
    s
}

/// Twenty diamonds in a row are 2^20 paths but 20 constructs: the source grows linearly
/// and the nesting stays flat.
#[test]
fn diamond_chains_print_linearly() {
    let (ten, twenty) = (exact_chain(10, false, false), exact_chain(20, false, false));
    assert!(twenty.len() < 2 * ten.len(), "{} vs {}", twenty.len(), ten.len());
    assert!(brace_depth(&twenty) <= 4, "{twenty}");
    assert_eq!(brace_depth(&twenty), brace_depth(&ten), "{twenty}");
}

/// Early exits to one shared tail jump out (`if (c) { ...; break; }`) instead of opening an
/// `else` per stage; loops in a row each close before the next begins.
#[test]
fn early_exits_and_loops_in_a_row_stay_flat() {
    for (early_exit, loops) in [(true, false), (false, true), (true, true)] {
        let ten = exact_chain(10, early_exit, loops);
        let twenty = exact_chain(20, early_exit, loops);
        assert!(
            twenty.len() < 2 * ten.len(),
            "{early_exit} {loops}: {} vs {}",
            twenty.len(),
            ten.len()
        );
        let depth = brace_depth(&twenty);
        assert!(depth <= 8, "{early_exit} {loops}: depth {depth}\n{twenty}");
        if loops {
            assert_eq!(twenty.matches("while (true) {").count(), 20, "{twenty}");
            assert!(twenty.contains("continue;"), "{twenty}");
        }
    }
}

/// A loop that exits to code after it: the exit is printed after the loop (a plain `break`
/// reaches it), not inside the loop's body.
#[test]
fn loop_exits_print_after_the_loop() {
    let chain = diamond_chain(1, false, true);
    let s = source(&chain.b.print());
    let body = kernel_body(&s);
    let open = body.find("while (true) {").expect("a loop");
    let store = body.find("vm_st(vm_b, ").expect("the store");
    let (_, after) = body.split_at(open);
    // The loop and the block around it close before the store.
    let closed = after.find("} while (false);").expect("the exit's block") + open;
    assert!(open < closed && closed < store, "{s}");
    // `uint vm_j = 0u;` is the declaration; a multi-level jump sets a label (`vm_j = <n>u;`).
    let jumps = body
        .lines()
        .map(str::trim_start)
        .filter(|l| l.starts_with("vm_j = ") || l.contains("vm_j != 0u"))
        .count();
    assert_eq!(jumps, 0, "no multi-level jump:\n{s}");
    assert_eq!(brace_depth(&s), 4, "{s}");
}

/// A straight chain far longer than the nesting bound prints: a block after its one
/// predecessor is a tail, not a nested call.
#[test]
fn long_straight_chains_print() {
    let mut b = B::new();
    let mut at = 0;
    for _ in 0..4 * super::ops::MAX_PRINT_DEPTH {
        let next = b.m.new_block();
        b.m.terminate(at, Term::Br(next));
        at = next;
    }
    b.m.terminate(at, Term::Ret);
    let s = source(&b.print());
    assert!(brace_depth(&s) <= 2, "{s}");
}

/// Early returns in a row (`if (c) { return; }`) need no `else`: 200 of them print at one
/// level.
#[test]
fn early_returns_in_a_row_stay_flat() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let mut at = 0;
    for k in 0..200 {
        let (done, next) = (b.m.new_block(), b.m.new_block());
        let k = b.m.i32(k);
        let c = b.m.cmp(at, pred::EQ, tid, k);
        b.m.terminate(at, Term::CondBr(c, done, next));
        b.m.terminate(done, Term::Ret);
        at = next;
    }
    let uav = b.binding(at, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(at, uav, tid, tid);
    b.m.terminate(at, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    assert!(brace_depth(&s) <= 3, "{s}");
    assert_eq!(body.matches("return;").count(), 201, "{s}");
    assert!(!body.contains("else"), "{s}");
}

/// Bare returns (nothing before `Ret`) from inside a loop stay where their branch is: they
/// open no `do { } while (false)` around the loop, so 256 of them in one loop print at a
/// fixed depth.
#[test]
fn returns_inside_a_loop_stay_inside_it() {
    let mut b = B::new();
    let i32 = b.i32;
    let tid = b.thread_x(0);
    let (one, four) = (b.m.i32(1), b.m.i32(4));
    let (h, after) = (b.m.new_block(), b.m.new_block());
    b.m.terminate(0, Term::Br(h));
    let i = b.m.phi(h, i32);
    let mut at = h;
    for k in 0..256 {
        let (done, next) = (b.m.new_block(), b.m.new_block());
        let k = b.m.i32(k + 1000);
        let c = b.m.cmp(at, pred::EQ, i, k);
        b.m.terminate(at, Term::CondBr(c, done, next));
        b.m.terminate(done, Term::Ret);
        at = next;
    }
    let stepped = b.m.bin(at, Bin::Add, i, one);
    let again = b.m.cmp(at, pred::IULT, stepped, four);
    b.m.terminate(at, Term::CondBr(again, h, after));
    b.m.set_phi(i, vec![(tid, 0), (stepped, at)]);
    let uav = b.binding(after, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(after, uav, tid, stepped);
    b.m.terminate(after, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    // One `do` for the exit to `after` (it stores), none per bare return.
    assert_eq!(body.matches("do {").count(), 1, "only the exit to `after`:\n{s}");
    assert_eq!(body.matches("return;").count(), 257, "{s}");
    assert!(brace_depth(&s) <= 6, "{s}");
}

/// A return block that runs code first (here a wave op and a store) is a loop exit: it is
/// printed after the loop, where the lanes that left on different iterations have
/// reconverged, not inside it. A bare return in the same loop stays inside.
#[test]
fn returns_with_code_print_after_the_loop() {
    let mut b = B::new();
    let i32 = b.i32;
    let tid = b.thread_x(0);
    let one = b.m.i32(1);
    let (h, body, latch, bare, done) = (
        b.m.new_block(),
        b.m.new_block(),
        b.m.new_block(),
        b.m.new_block(),
        b.m.new_block(),
    );
    b.m.terminate(0, Term::Br(h));
    let i = b.m.phi(h, i32);
    let k = b.m.i32(1000);
    let c = b.m.cmp(h, pred::EQ, i, k);
    b.m.terminate(h, Term::CondBr(c, bare, body));
    b.m.terminate(bare, Term::Ret);
    let k = b.m.i32(2000);
    let c = b.m.cmp(body, pred::EQ, i, k);
    b.m.terminate(body, Term::CondBr(c, done, latch));
    let stepped = b.m.bin(latch, Bin::Add, i, one);
    b.m.terminate(latch, Term::Br(h));
    b.m.set_phi(i, vec![(tid, 0), (stepped, latch)]);
    let (sum, signed) = (b.m.i8(0), b.m.i8(1));
    let total = b.op(done, "waveActiveOp.i32", i32, 119, &[i, sum, signed]);
    let uav = b.binding(done, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(done, uav, tid, total);
    b.m.terminate(done, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let open = body.find("while (true) {").expect("a loop");
    let closed = body.find("} while (false);").expect("the exit's block");
    let wave = body.find("simd_sum(").expect("the wave op");
    let store = body.find("vm_st(vm_b, ").expect("the store");
    assert!(open < closed && closed < wave && wave < store, "{s}");
    // The bare return is printed inside the loop; the exit's after it.
    let first = body.find("return;").expect("the bare return");
    assert!(open < first && first < closed, "{s}");
    assert_eq!(body.matches("return;").count(), 2, "{s}");
    assert_eq!(body.matches("do {").count(), 1, "{s}");
}

/// `depth` `if`s inside each other, both arms of each going on to a merge after it: real
/// nesting, one level per `if`.
fn nested_ifs(depth: usize) -> B {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let mut at = 0;
    let mut joins = Vec::new();
    for k in 0..depth {
        let (deeper, other, join) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        let k = b.m.i32(k as u32);
        let c = b.m.cmp(at, pred::NE, tid, k);
        b.m.terminate(at, Term::CondBr(c, deeper, other));
        b.m.terminate(other, Term::Br(join));
        joins.push(join);
        at = deeper;
    }
    // Each join closes its own `if`: the innermost first, then outward.
    for &join in joins.iter().rev() {
        b.m.terminate(at, Term::Br(join));
        at = join;
    }
    b.m.terminate(at, Term::Ret);
    b
}

/// Real nesting past the bound is not printed structured, not a stack overflow or a source
/// Metal's bracket depth rejects (the bound counts nesting, not the (absent) leading spaces):
/// the kernel prints as a state machine, a block per `case`, whose nesting is constant.
#[test]
fn deep_nesting_prints_as_a_state_machine() {
    let depth = super::ops::MAX_PRINT_DEPTH + 8;
    let b = nested_ifs(depth);
    let s = source(&print(&b.m, [32, 1, 1], None).unwrap_or_else(|e| panic!("{e}")));
    let body = kernel_body(&s);
    assert!(body.contains("uint vm_bb = 0u;\nwhile (true) {\nif (vm_bb == simd_min(vm_bb)) {\nswitch (vm_bb) {\n"), "{body}");
    // Every reached block has its case: the entry, and per `if` its two arms and its join.
    let blocks = 1 + 3 * depth;
    assert_eq!(body.matches("\ncase ").count(), blocks, "no loops: no back states");
    assert!(body.contains("\ncase 0u: {\n"), "the entry is state 0");
    assert!(body.contains("default: return;"), "{body}");
    assert!(brace_depth(&s) < 8, "constant nesting: {}", brace_depth(&s));
    // Each block's branch: both arms set the next state, then leave the switch.
    assert!(body.contains("\n} else {\nvm_bb = "), "{body}");
    assert_eq!(body.matches("return;").count(), 2, "the exit block and the default: {body}");
}

/// A deep kernel with a group barrier is refused, not printed as a state machine: each SIMD
/// group picks its own state, so two of one threadgroup could reach the barrier on different
/// passes. A fence alone (no group sync bit) waits for no lane and still prints as one.
#[test]
fn deep_nesting_with_a_group_barrier_is_refused() {
    let depth = super::ops::MAX_PRINT_DEPTH + 8;
    let deep_with = |mode: u32| {
        let mut b = nested_ifs(depth);
        let (void, mode) = (b.void, b.m.i32(mode));
        b.op(0, "barrier", void, 80, &[mode]);
        print(&b.m, [64, 1, 1], None)
    };
    for mode in [1, 3, 9, 11] {
        let e = deep_with(mode).map(|_| ()).expect_err("a group barrier in a state machine");
        assert_eq!(e.0, super::ops::GROUP_SYNC_MACHINE, "{mode}");
    }
    for mode in [2, 4, 8, 10] {
        let s = source(&deep_with(mode).unwrap_or_else(|e| panic!("{mode}: {e}")));
        let body = kernel_body(&s);
        assert!(body.contains("switch (vm_bb) {"), "{mode}: {body}");
        assert!(!body.contains("threadgroup_barrier("), "{mode}: {body}");
    }
}

/// A deep kernel whose state machine would exceed [`super::ops::MAX_MACHINE_STATES`] is refused
/// so the runtime falls back to DXIL+MSC instead of feeding a giant switch table to Metal's clang.
#[test]
fn deep_nesting_with_too_many_states_is_refused() {
    let depth = super::ops::MAX_MACHINE_STATES / 3 + 1;
    let b = nested_ifs(depth);
    let e = print(&b.m, [32, 1, 1], None)
        .map(|_| ())
        .expect_err("a state machine past MAX_MACHINE_STATES");
    assert_eq!(e.0, super::ops::MACHINE_TOO_MANY_STATES);
}

/// Printed declarations and code carry no leading indentation at any depth (it was about
/// half of the largest sources); only the fixed signature and preamble lines are indented.
#[test]
fn printed_lines_have_no_leading_indent() {
    let depth = 48;
    let s = source(&nested_ifs(depth).print());
    let body = kernel_body(&s);
    let open = body.find(")\n{\n").expect("the kernel's opening brace") + 4;
    let preamble = "    uint vm_j = 0u;\n    (void)vm_j;\n";
    let at = body.find(preamble).expect("the preamble");
    let (decls, code) = (&body[open..at], &body[at + preamble.len()..]);
    // The thread ID is read in every block: declared at the top. Each compare is read only by
    // its own block's branch: a `const` where it is computed.
    assert!(decls.contains("\nuint v") || decls.starts_with("uint v"), "{s}");
    assert!(!decls.contains("bool v"), "{s}");
    assert!(code.contains("\nconst bool v") || code.starts_with("const bool v"), "{s}");
    assert!(code.contains("\nif (") || code.starts_with("if ("), "{s}");
    for l in decls.lines().chain(code.lines()) {
        assert!(!l.starts_with([' ', '\t']), "indented line {l:?}:\n{s}");
    }
    assert!(brace_depth(&s) > depth, "the nesting is real:\n{s}");
}

/// Lean (W12-227 review): the size limit is the whole source's, prelude included. A kernel whose
/// scoped body with the lean prelude passes the limit but whose top declarations with it fit is
/// printed with its declarations at the top, not refused; one whose scoped source fits with room
/// for the most the prelude and defines take is printed scoped.
#[test]
fn lean_falls_back_to_top_declarations_when_only_they_fit_the_whole_source() {
    crate::agx_exchange_slim::with(crate::agx_exchange_slim::Mode::Off, || {
        // `nested_ifs` with a value per `if` computed before it and stored after it: read outside
        // its own block, so declared at the top as printed, and in its `if`'s enclosing arm lean.
        let mut b = B::new();
        let tid = b.thread_x(0);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        let mut at = 0;
        let mut joins = Vec::new();
        for k in 0..48u32 {
            let (deeper, other, join) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
            let k = b.m.i32(k);
            let x = b.m.bin(at, Bin::Add, tid, k);
            let c = b.m.cmp(at, pred::NE, tid, k);
            b.m.terminate(at, Term::CondBr(c, deeper, other));
            b.m.terminate(other, Term::Br(join));
            joins.push((join, x));
            at = deeper;
        }
        for &(join, x) in joins.iter().rev() {
            b.m.terminate(at, Term::Br(join));
            b.store(join, uav, tid, x);
            at = join;
        }
        b.m.terminate(at, Term::Ret);
        for addr in [Addr::Wide, Addr::U32] {
            let with_limit = |source_limit: usize| {
                let options = Options { addr, source_limit, lean: true, ..Options::DEFAULT };
                with_options(options, || print(&b.m, [32, 1, 1], Some(32)))
                    .and_then(|k| k.source(&layout(&k), MathMode::Safe))
            };
            let scoped = with_limit(MAX_OFFLINE_SOURCE_BYTES).unwrap_or_else(|e| panic!("{e}"));
            let plain = source(&print_with(&b, Options { addr, source_limit: MAX_OFFLINE_SOURCE_BYTES, ..Options::DEFAULT }));
            // The top-declaration layout with the lean prelude: the plain source, prelude swapped.
            let top = plain.replacen(super::abi::prelude(addr), &super::abi::lean_prelude(addr), 1);
            assert_ne!(top, plain);
            assert!(scoped.contains("{\nuint v5{};\ndo {\nv5 = v0 + 0x1u;"), "{scoped}");
            assert!(!top.contains("{};"), "{top}");
            assert!(scoped.len() > top.len(), "{} {}", scoped.len(), top.len());
            // Between the two sizes (the review's 75,268 <= 75,350 < 75,469 case): the top layout.
            for limit in [top.len(), (top.len() + scoped.len()) / 2, scoped.len() - 1] {
                assert_eq!(with_limit(limit).unwrap_or_else(|e| panic!("{limit}: {e}")), top, "{addr:?} {limit}");
            }
            let e = with_limit(top.len() - 1).unwrap_err();
            assert!(e.0.contains("source size limit"), "{e}");
            // With room for the bound before the scoped body: scoped.
            let roots = print_with(&b, Options { addr, lean: true, ..Options::DEFAULT }).roots().len();
            let room = scoped.len() + super::abi::lean_head_bound(addr, roots, false, false, false, TexReadOpt::Off, false, super::AgxVecBallotOpt::Off);
            assert_eq!(with_limit(room).unwrap_or_else(|e| panic!("{e}")), scoped, "{addr:?}");
        }
    });
}

/// Lean (W12-227c review): the other way round. A kernel whose scoped body is the shorter (each
/// heap descriptor read in one `if` arm is declared where it is computed, not one top line a
/// pointer: `constant uchar* vm_dN;`) is printed scoped at every limit its whole scoped source
/// fits, also below the worst-case head bound (the review's `1674f1c286402b92`: scoped 11,708
/// bytes, top 11,733, refused at 11,708 when the bound alone decided), and refused below that.
#[test]
fn lean_keeps_the_shorter_scoped_body_below_the_head_bound() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let (void, zero, undef, mask) = (b.void, b.m.i32(0), b.m.undef(b.i32), b.m.i8(0xf));
    let mut at = 0;
    for k in 0..48u32 {
        let (then, join) = (b.m.new_block(), b.m.new_block());
        let k = b.m.i32(k);
        let c = b.m.cmp(at, pred::NE, tid, k);
        b.m.terminate(at, Term::CondBr(c, then, join));
        let image = b.heap(then, tid, 2 | 0x1000, 5);
        b.op(then, "textureStore.i32", void, 67, &[image, tid, zero, undef, k, k, k, k, mask]);
        b.m.terminate(then, Term::Br(join));
        at = join;
    }
    // Two roots whose defines are shorter than the bound's longest: the bound is strictly more
    // than the head these get, as for the review's kernel (user data, `Srv(255)`).
    let uav = b.binding(at, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let ud = b.binding(at, 0, 0, 2, 13, 16);
    let row = b.m.i32(0);
    let r = b.op(at, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[ud, row]);
    let x = b.m.extract(at, r, 0);
    b.store(at, uav, tid, x);
    b.m.terminate(at, Term::Ret);
    for addr in [Addr::Wide, Addr::U32] {
        let with_limit = |source_limit: usize| {
            let options = Options { addr, source_limit, lean: true, ..Options::DEFAULT };
            with_options(options, || print(&b.m, [32, 1, 1], Some(32)))
                .and_then(|k| k.source(&layout(&k), MathMode::Safe))
        };
        let scoped = with_limit(MAX_OFFLINE_SOURCE_BYTES).unwrap_or_else(|e| panic!("{e}"));
        let plain = source(&print_with(&b, Options { addr, source_limit: MAX_OFFLINE_SOURCE_BYTES, ..Options::DEFAULT }));
        let top = plain.replacen(super::abi::prelude(addr), &super::abi::lean_prelude(addr), 1);
        assert!(scoped.contains("\nconstant uchar* vm_d0 = res + "), "{scoped}");
        assert!(top.contains("\nconstant uchar* vm_d0;\n"), "{top}");
        assert!(scoped.len() < top.len(), "{} {}", scoped.len(), top.len());
        let roots = print_with(&b, Options { addr, lean: true, ..Options::DEFAULT }).roots().len();
        assert_eq!(roots, 2);
        // The review's window: the scoped source fits, its body with the bound before it does
        // not (the head is the include, the safe pragmas, the lean prelude and two defines).
        let defines_end = scoped.rfind("#define VM_").map(|i| i + scoped[i..].find('\n').unwrap() + 1).unwrap();
        assert!(defines_end < super::abi::lean_head_bound(addr, roots, false, false, false, TexReadOpt::Off, false, super::AgxVecBallotOpt::Off), "{defines_end}");
        for limit in [scoped.len(), scoped.len() + 1, top.len() - 1, top.len()] {
            assert_eq!(with_limit(limit).unwrap_or_else(|e| panic!("{limit}: {e}")), scoped, "{addr:?} {limit}");
        }
        let e = with_limit(scoped.len() - 1).unwrap_err();
        assert!(e.0.contains("source size limit"), "{e}");
    }
}

/// [`super::abi::lean_head_bound`] holds everything `source_with` puts before a lean body: the
/// include, either mode's pragmas, the lean prelude and the longest define of every root form
/// (register 255, offset `u32::MAX`, a table or root descriptor).
#[test]
fn the_lean_head_bound_holds_the_longest_defines() {
    let roots = [Root::UserData, Root::Cbv(255), Root::Srv(255), Root::Uav(255), Root::StaticSamplers];
    let at = |binding| Location { binding, offset: u32::MAX };
    let layouts = [
        vec![at(Binding::UserData), at(Binding::RootCbv(255)), at(Binding::TableSrv(255)), at(Binding::TableUav(255)), at(Binding::StaticSamplers)],
        vec![at(Binding::UserData), at(Binding::RootCbv(255)), at(Binding::RootSrv(255)), at(Binding::RootUav(255)), at(Binding::StaticSamplers)],
    ];
    for addr in [Addr::Wide, Addr::U32] {
        for math in [MathMode::Safe, MathMode::Fast] {
            for (layout, fast_bounds, agx_uniform) in layouts
                .iter()
                .flat_map(|l| [(l, false, false), (l, true, false), (l, false, true), (l, true, true)])
            {
                for bounds_v2 in [false, true] {
                    for bounds_v3 in [false, true] {
                        for tex_read in [TexReadOpt::Off, TexReadOpt::Hoist, TexReadOpt::Hw] {
                            for agx_vec_ballot in [super::AgxVecBallotOpt::Off, super::AgxVecBallotOpt::All] {
                                let options = Options { addr, lean: true, fast_bounds, bounds_v2, bounds_v3, tex_read, agx_uniform, agx_vec_ballot, ..Options::DEFAULT };
                                let s = super::abi::source_with(&roots, "", layout, math, options).unwrap();
                                let bound = super::abi::lean_head_bound(addr, roots.len(), fast_bounds, bounds_v2, bounds_v3, tex_read, agx_uniform, agx_vec_ballot);
                                assert!(s.len() <= bound, "{addr:?} {math:?} fb={fast_bounds} bv2={bounds_v2} bv3={bounds_v3} {tex_read:?} agx={agx_uniform} vb={agx_vec_ballot:?}: {}", s.len());
                                for line in s.lines().filter(|l| l.starts_with("#define VM_")) {
                                    assert!(line.len() < super::abi::MAX_DEFINE, "{line}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The source size limit refuses an addition that would pass it, before anything is added.
#[test]
fn source_size_limit_refuses_past_the_cap() {
    use super::LIVE_SOURCE_BYTES as MAX_SOURCE_BYTES;
    use super::ops::check_size;
    assert!(check_size(0, 16, 16).is_ok());
    assert!(check_size(10, 6, 16).is_ok());
    let e = check_size(10, 7, 16).unwrap_err();
    assert!(e.0.contains("direct MSL: source size limit"), "{e}");
    assert!(check_size(usize::MAX, 1, usize::MAX).is_err(), "no overflow");
    assert!(check_size(MAX_SOURCE_BYTES - 1, 1, MAX_SOURCE_BYTES).is_ok());
    assert!(check_size(MAX_SOURCE_BYTES, 1, MAX_SOURCE_BYTES).is_err());
}

/// Atomics print on `uint`: a 64-bit compare-exchange is refused, not truncated.
#[test]
fn wide_atomics_fall_back() {
    let mut b = B::new();
    let i64 = b.m.int(64);
    let arr = b.m.array(4, i64);
    let lds = b.m.global("lds", arr, 3);
    let first = b.m.i32(0);
    let head = b.m.element(0, lds, first);
    let (e, n) = (b.m.int_const(i64, 0), b.m.int_const(i64, 1));
    b.m.cmpxchg(0, head, e, n);
    b.m.terminate(0, Term::Ret);
    let e = print(&b.m, [32, 1, 1], None).unwrap_err();
    assert!(e.0.contains("not 32-bit"), "{e}");
}

#[test]
fn what_is_not_printed_falls_back() {
    // Sampling.
    let mut b = B::new();
    let (res_ret, f32) = (b.res_ret, b.f32);
    let seven = b.m.i32(7);
    let image = b.heap(0, seven, 2, 9);
    let zero = b.m.f32(0);
    b.op(
        0,
        "sampleLevel.f32",
        res_ret,
        62,
        &[image, image, zero, zero, zero, zero, zero, zero, zero, zero],
    );
    let _ = f32;
    b.m.terminate(0, Term::Ret);
    let e = print(&b.m, [32, 1, 1], None).unwrap_err();
    assert!(e.0.contains("used as a sampler"), "{e}");

    // A wave size the host does not have.
    let mut b = B::new();
    b.m.terminate(0, Term::Ret);
    assert!(
        print(&b.m, [64, 1, 1], Some(64))
            .unwrap_err()
            .0
            .contains("wave size 64")
    );

    // An irreducible loop: two entries.
    let mut b = B::new();
    let (x, y) = (b.m.new_block(), b.m.new_block());
    let tid = b.thread_x(0);
    let zero = b.m.i32(0);
    let c = b.m.cmp(0, pred::EQ, tid, zero);
    b.m.terminate(0, Term::CondBr(c, x, y));
    b.m.terminate(x, Term::CondBr(c, y, x));
    b.m.terminate(y, Term::Br(x));
    assert!(
        print(&b.m, [32, 1, 1], None)
            .unwrap_err()
            .0
            .contains("irreducible")
    );

    // A layout without the root the kernel reads.
    let mut b = B::new();
    let tid = b.thread_x(0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 3, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, tid);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    assert!(k.source(&[], MathMode::Safe).unwrap_err().0.contains("Uav(3)"));
}

#[test]
fn modules_are_offered_only_while_capturing() {
    let mut b = B::new();
    b.m.terminate(0, Term::Ret);
    offer(b"outside", &b.m, [32, 1, 1], None);
    let ((), offered) = capture(|| offer(b"inside", &b.m, [32, 1, 1], None));
    assert_eq!(offered.len(), 1);
    assert_eq!(offered[0].0, b"inside");
    assert!(offered[0].1.is_ok());
    // Nested captures keep their own lists.
    let ((), outer) = capture(|| {
        let ((), inner) = capture(|| offer(b"in", &b.m, [32, 1, 1], None));
        assert_eq!(inner.len(), 1);
        offer(b"out", &b.m, [32, 1, 1], None);
    });
    assert_eq!(outer.len(), 1);
    assert_eq!(outer[0].0, b"out");
}

#[test]
fn unused_types_are_harmless() {
    let mut b = B::new();
    let _ = (b.i8, b.f32);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    assert!(s.contains("return;"));
}

/// Float coordinates `x, y, z` (`f32` constants from bit patterns 1.0, 0.5, 2.0).
fn coords(b: &mut B) -> [V; 3] {
    [
        b.m.f32(1.0f32.to_bits()),
        b.m.f32(0.5f32.to_bits()),
        b.m.f32(2.0f32.to_bits()),
    ]
}

#[test]
fn sample_level_2d_reads_the_sampler_heap_and_adds_its_bias() {
    let mut b = B::new();
    let (res_ret, fu, iu) = (b.res_ret, b.m.undef(b.f32), b.m.undef(b.i32));
    let tid = b.thread_x(0);
    let image = b.heap(0, tid, 2, 0x409);
    let three = b.m.i32(3);
    let smp = b.heap_sampler(0, three, false);
    let [x, y, _] = coords(&mut b);
    let lod = b.m.f32(1.5f32.to_bits());
    let r = b.op(
        0,
        "sampleLevel.f32",
        res_ret,
        62,
        &[image, smp, x, y, fu, fu, iu, iu, iu, lod],
    );
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    assert_eq!(k.roots(), [Root::Uav(2)]);
    let s = source(&k);
    let e = entry_of(&s, "res", tid);
    assert!(s.contains(&format!("auto vm_t = vm_tex<texture2d<float, access::sample>>({e}, 0u);")), "{s}");
    let smp = hoisted(&s, "vm_smp(smp, 0x3u)");
    assert!(s.contains(&format!("\nconst sampler {smp} = vm_smp(smp, 0x3u);\n")), "{s}");
    assert!(s.contains(&format!("sampler vm_s = {smp};")), "{s}");
    assert!(
        s.contains("vm_t.sample(vm_s, float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u)), level(fmax(as_type<float>(0x3fc00000u) + vm_smp_bias(smp, 0x3u), vm_ml)));"),
        "{s}"
    );
    // The level never goes finer than the descriptor's minimum LOD.
    assert!(s.contains(&format!("float vm_ml = vm_min_lod({e}, 0u);")), "{s}");
    assert!(
        s.contains("static inline float vm_min_lod(constant uchar* res, uint i) {\n    return as_type<float>(((constant VEntry*)(res + ulong(i) * 24ul))->meta_lo);"),
        "{s}"
    );
    assert!(s.contains("struct VSmpRef { sampler s; };"), "{s}");
    assert!(
        s.contains("return as_type<float>(((constant VEntry*)(e + ulong(i) * 24ul))->meta_lo);"),
        "{s}"
    );
}

#[test]
fn sample_level_2d_array_rounds_the_slice_and_3d_takes_offsets() {
    let mut b = B::new();
    let (res_ret, fu, iu) = (b.res_ret, b.m.undef(b.f32), b.m.undef(b.i32));
    let seven = b.m.i32(7);
    let array = b.heap(0, seven, 7, 0x409);
    let zero = b.m.i32(0);
    let smp = b.heap_sampler(0, zero, false);
    let [x, y, z] = coords(&mut b);
    let lod = b.m.f32(0);
    let r = b.op(
        0,
        "sampleLevel.f32",
        res_ret,
        62,
        &[array, smp, x, y, z, fu, iu, iu, iu, lod],
    );
    b.keep(0, r);
    let eight = b.m.i32(8);
    let volume = b.heap(0, eight, 4, 0x409);
    let (one, minus_two) = (b.m.i32(1), b.m.i32(-2i32 as u32));
    let r = b.op(
        0,
        "sampleLevel.f32",
        res_ret,
        62,
        &[volume, smp, x, y, z, fu, one, minus_two, zero, lod],
    );
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    assert!(s.contains("vm_tex<texture2d_array<float, access::sample>>(res, 0x7u)"), "{s}");
    assert!(
        s.contains("uint vm_a = vm_layer(as_type<float>(0x40000000u), vm_t.get_array_size());"),
        "{s}"
    );
    assert!(
        s.contains("vm_t.sample(vm_s, float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u)), vm_a, level("),
        "{s}"
    );
    assert!(s.contains("vm_tex<texture3d<float, access::sample>>(res, 0x8u)"), "{s}");
    assert!(
        s.contains("as_type<float>(0x40000000u)), level(fmax(as_type<float>(0x00000000u) + vm_smp_bias(smp, 0x0u), vm_ml)), int3(1, -2, 0));"),
        "{s}"
    );
    assert!(s.contains("static inline uint vm_layer(float c, uint n)"), "{s}");
    assert!(s.contains("float vm_ml = vm_min_lod(res, 0x7u);"), "{s}");
    assert!(s.contains("float vm_ml = vm_min_lod(res, 0x8u);"), "{s}");
}

#[test]
fn sample_grad_takes_static_samplers_and_no_bias() {
    let mut b = B::new();
    let (res_ret, fu, iu) = (b.res_ret, b.m.undef(b.f32), b.m.undef(b.i32));
    let seven = b.m.i32(7);
    let image = b.heap(0, seven, 2, 0x409);
    let smp = b.static_sampler(0, 2);
    let [x, y, z] = coords(&mut b);
    let clamp = b.m.f32(0.25f32.to_bits());
    let r = b.op(
        0,
        "sampleGrad.f32",
        res_ret,
        63,
        &[
            image, smp, x, y, fu, fu, iu, iu, iu, z, y, fu, y, z, fu, clamp,
        ],
    );
    b.keep(0, r);
    // Without a clamp: the descriptor's minimum alone.
    let cube = b.heap(0, seven, 5, 0x409);
    let r = b.op(
        0,
        "sampleGrad.f32",
        res_ret,
        63,
        &[cube, smp, x, y, z, fu, iu, iu, iu, x, y, z, z, y, x, fu],
    );
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    assert_eq!(k.roots(), [Root::Uav(2), Root::StaticSamplers]);
    let s = source(&k);
    assert!(s.contains("#define VM_STATIC_SMP vm_smp_table(top, 72u)"), "{s}");
    let smp = hoisted(&s, "vm_smp(VM_STATIC_SMP, 2u)");
    assert!(s.contains(&format!("sampler vm_s = {smp};")), "{s}");
    assert!(
        s.contains("gradient2d(float2(as_type<float>(0x40000000u), as_type<float>(0x3f000000u)), float2(as_type<float>(0x3f000000u), as_type<float>(0x40000000u))), min_lod_clamp(fmax(as_type<float>(0x3e800000u), vm_ml)));"),
        "{s}"
    );
    assert!(s.contains("vm_tex<texturecube<float, access::sample>>(res, 0x7u)"), "{s}");
    assert!(s.contains("gradientcube(float3("), "{s}");
    assert!(s.contains(", min_lod_clamp(vm_ml));"), "{s}");
    assert_eq!(s.matches("min_lod_clamp(").count(), 2, "{s}");
    assert_eq!(s.matches("float vm_ml = vm_min_lod(res, 0x7u);").count(), 2, "{s}");
    // MSC leaves the bias out of SampleGrad.
    assert!(!s.contains("vm_smp_bias(VM_STATIC_SMP"), "{s}");
}

#[test]
fn gathers_and_comparisons() {
    let mut b = B::new();
    let (res_ret, fu, iu) = (b.res_ret, b.m.undef(b.f32), b.m.undef(b.i32));
    let seven = b.m.i32(7);
    let image = b.heap(0, seven, 2, 0x409);
    let five = b.m.i32(5);
    let smp = b.heap_sampler(0, five, false);
    let cmp = b.heap_sampler(0, five, true);
    let [x, y, z] = coords(&mut b);
    let (zero, one) = (b.m.i32(0), b.m.i32(1));
    // Green, no offset: the channel needs an explicit zero offset before it.
    let r = b.op(
        0,
        "textureGather.f32",
        res_ret,
        73,
        &[image, smp, x, y, fu, fu, zero, zero, one],
    );
    b.keep(0, r);
    // Integer texels gathered from a uint texture.
    let res_i = b.m.named_struct("dx.types.ResRet.i32", vec![b.i32; 5]);
    let uints = b.heap(0, seven, 7, 0x405);
    let r = b.op(
        0,
        "textureGather.i32",
        res_i,
        73,
        &[uints, smp, x, y, z, fu, one, iu, zero],
    );
    let w = b.m.extract(0, r, 3);
    let tid = b.thread_x(0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, w);
    let depth = b.heap(0, seven, 2, 0x409);
    let r = b.op(
        0,
        "sampleCmpLevelZero.f32",
        res_ret,
        65,
        &[depth, cmp, x, y, fu, fu, iu, iu, iu, z],
    );
    b.keep(0, r);
    let r = b.op(
        0,
        "textureGatherCmp.f32",
        res_ret,
        74,
        &[depth, cmp, x, y, fu, fu, iu, iu, zero, z],
    );
    b.keep(0, r);
    let cube = b.heap(0, seven, 5, 0x409);
    let alpha = b.m.i32(3);
    let r = b.op(
        0,
        "textureGather.f32",
        res_ret,
        73,
        &[cube, smp, x, y, z, fu, iu, iu, alpha],
    );
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    assert!(
        s.contains("vm_t.gather(vm_s, float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u)), int2(0), component::y);"),
        "{s}"
    );
    assert!(s.contains("vm_tex<texture2d_array<uint, access::sample>>(res, 0x7u)"), "{s}");
    assert!(s.contains("vm_a, int2(1, 0));"), "{s}");
    assert!(s.contains("vec<uint, 4> vm_r = vm_t.gather("), "{s}");
    assert!(s.contains("vm_tex<depth2d<float, access::sample>>(res, 0x7u)"), "{s}");
    assert!(
        s.contains("float4 vm_r = float4(vm_t.sample_compare(vm_s, float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u)), as_type<float>(0x40000000u), level(vm_ml)));"),
        "{s}"
    );
    assert!(
        s.contains("vm_t.gather_compare(vm_s, float2(as_type<float>(0x3f800000u), as_type<float>(0x3f000000u)), as_type<float>(0x40000000u));"),
        "{s}"
    );
    assert!(s.contains("vm_tex<texturecube<float, access::sample>>(res, 0x7u)"), "{s}");
    assert!(
        s.contains("as_type<float>(0x40000000u)), component::w);"),
        "{s}"
    );
    // One minimum LOD for the comparison; the three gathers read level 0 and take none.
    assert_eq!(s.matches("float vm_ml = vm_min_lod(res, ").count(), 1, "{s}");
    // Comparisons take no bias either.
    assert_eq!(s.matches("vm_smp_bias(smp").count(), 0, "{s}");
}

#[test]
fn dimensions_loads_and_stores_of_arrays_volumes_and_cubes() {
    let mut b = B::new();
    let dims = b.dims;
    let (res_ret, iu) = (b.res_ret, b.m.undef(b.i32));
    let seven = b.m.i32(7);
    let two = b.m.i32(2);
    let tid = b.thread_x(0);
    let mut kept = Vec::new();
    for (kind, uav) in [(7, false), (4, false), (5, false), (7, true), (4, true), (2, true)] {
        let h = b.heap(0, seven, kind | if uav { 0x1000 } else { 0 }, 0x409);
        let d = b.op(0, "getDimensions", dims, 72, &[h, if uav { iu } else { two }]);
        kept.push(b.m.extract(0, d, 2));
        kept.push(b.m.extract(0, d, 3));
    }
    let array = b.heap(0, seven, 7, 0x409);
    let r = b.op(
        0,
        "textureLoad.f32",
        res_ret,
        66,
        &[array, two, tid, tid, two, iu, iu, iu],
    );
    b.keep(0, r);
    let volume = b.heap(0, seven, 4 | 0x1000, 0x405);
    let res_i = b.m.named_struct("dx.types.ResRet.i32", vec![b.i32; 5]);
    let r = b.op(
        0,
        "textureLoad.i32",
        res_i,
        66,
        &[volume, iu, tid, tid, two, iu, iu, iu],
    );
    let v = b.m.extract(0, r, 0);
    let (void, mask) = (b.void, b.m.i8(0xf));
    let rw_array = b.heap(0, seven, 7 | 0x1000, 0x405);
    b.op(
        0,
        "textureStore.i32",
        void,
        67,
        &[rw_array, tid, tid, two, v, v, v, v, mask],
    );
    b.op(
        0,
        "textureStore.i32",
        void,
        67,
        &[volume, tid, tid, two, v, v, v, v, mask],
    );
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    for x in kept {
        b.store(0, uav, tid, x);
    }
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    // Every view is at heap index 7: each is read once, at the entry, and named by its uses.
    let view = |form: &str| hoisted(&s, &format!("vm_tex<{form}>(res, 0x7u)"));
    for want in [
        format!("{}.get_array_size()", view("texture2d_array<float, access::read>")),
        format!("{}.get_depth(0x2u)", view("texture3d<float, access::read>")),
        format!("{}.get_width(0x2u)", view("texturecube<float, access::read>")),
        format!("{}.get_width()", view("texture2d_array<float, access::read_write>")),
        format!("{}.get_depth()", view("texture3d<float, access::read_write>")),
        format!("{}.get_height()", view("texture2d<float, access::read_write>")),
        "vm_a < vm_t.get_array_size() ? vm_t.read(vm_c, vm_a, vm_l)".to_string(),
        format!("auto vm_t = {};", view("texture3d<uint, access::read_write>")),
        "uint3 vm_c = uint3(".to_string(),
        "vec<uint, 4> vm_r = vm_t.read(vm_c);".to_string(),
        "vm_t.write(vec<uint, 4>(".to_string(),
        "), vm_c, vm_a);".to_string(),
    ] {
        assert!(s.contains(&want), "{want}:\n{s}");
    }
    // A UAV has one level.
    assert!(s.contains(" = 1u;"), "{s}");
    // The UAV load (`.x` only) and the stores carry no software coordinate or slice bounds;
    // the SRV array load keeps its slice bound.
    assert!(!s.contains("vm_c.z < "), "{s}");
    assert_eq!(s.matches("vm_a < ").count(), 1, "{s}");
}

/// Why the printer refuses a module `build` writes: it gets view index 7, a heap sampler,
/// [`coords`] and an undefined float and integer.
fn refused(build: &dyn Fn(&mut B, V, V, [V; 3], V, V)) -> String {
    let mut b = B::new();
    let (fu, iu) = (b.m.undef(b.f32), b.m.undef(b.i32));
    let seven = b.m.i32(7);
    let smp = b.heap_sampler(0, seven, false);
    let c = coords(&mut b);
    build(&mut b, seven, smp, c, fu, iu);
    b.m.terminate(0, Term::Ret);
    print(&b.m, [32, 1, 1], None).unwrap_err().0
}

#[test]
fn samples_outside_the_subset_fall_back() {
    // A computed texel offset.
    let e = refused(&|b, seven, smp, [x, y, _], fu, _| {
        let image = b.heap(0, seven, 2, 0x409);
        let tid = b.thread_x(0);
        let res_ret = b.res_ret;
        let r = b.op(0, "sampleLevel.f32", res_ret, 62, &[image, smp, x, y, fu, fu, tid, tid, tid, x]);
        b.keep(0, r);
    });
    assert!(e.contains("computed texel offset"), "{e}");
    // An offset past D3D's immediate range.
    let e = refused(&|b, seven, smp, [x, y, _], fu, iu| {
        let image = b.heap(0, seven, 2, 0x409);
        let nine = b.m.i32(9);
        let res_ret = b.res_ret;
        let r = b.op(0, "sampleLevel.f32", res_ret, 62, &[image, smp, x, y, fu, fu, nine, nine, iu, x]);
        b.keep(0, r);
    });
    assert!(e.contains("texel offset 9"), "{e}");
    // Sampling an integer texture.
    let e = refused(&|b, seven, smp, [x, y, _], fu, iu| {
        let image = b.heap(0, seven, 2, 0x405);
        let res_ret = b.res_ret;
        let r = b.op(0, "sampleLevel.f32", res_ret, 62, &[image, smp, x, y, fu, fu, iu, iu, iu, x]);
        b.keep(0, r);
    });
    assert!(e.contains("uint texture"), "{e}");
    // An MSAA texture and a cube array.
    for kind in [3, 9] {
        let e = refused(&|b, seven, smp, [x, y, z], _, iu| {
            let image = b.heap(0, seven, kind, 0x409);
            let res_ret = b.res_ret;
            let r = b.op(0, "sampleLevel.f32", res_ret, 62, &[image, smp, x, y, z, x, iu, iu, iu, x]);
            b.keep(0, r);
        });
        assert!(e.contains(&format!("resource kind {kind}")), "{e}");
    }
    // A 3D gather (no such thing in D3D).
    let e = refused(&|b, seven, smp, [x, y, z], fu, iu| {
        let image = b.heap(0, seven, 4, 0x409);
        let (res_ret, zero) = (b.res_ret, b.m.i32(0));
        let r = b.op(0, "textureGather.f32", res_ret, 73, &[image, smp, x, y, z, fu, iu, iu, zero]);
        b.keep(0, r);
    });
    assert!(e.contains("resource kind 4"), "{e}");
    // A level query (pixel shaders only in the lowering).
    let e = refused(&|b, seven, smp, [x, y, _], fu, _| {
        let image = b.heap(0, seven, 2, 0x409);
        let (f32, t) = (b.f32, b.m.bool(true));
        let lod = b.op(0, "calculateLOD.f32", f32, 81, &[image, smp, x, y, fu, t]);
        let i32 = b.i32;
        let bits = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, lod, i32);
        let tid = b.thread_x(0);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, bits);
    });
    assert!(e.contains("opcode 81"), "{e}");
}

/// The variable the kernel reads `expr` into once ([`super::ops`] `P::cached`): the left side
/// of the one `vm_d<n> = <expr>;` line.
fn cached_name(s: &str, expr: &str) -> String {
    let tail = format!(" = {expr};");
    let lines: Vec<&str> = s.lines().filter(|l| l.starts_with("vm_d") && l.ends_with(&tail)).collect();
    assert_eq!(lines.len(), 1, "one read of {expr}:\n{s}");
    lines[0][..lines[0].len() - tail.len()].to_string()
}

/// The variable holding the address of heap `table`'s entry at computed `index`.
fn entry_of(s: &str, table: &str, index: V) -> String {
    let V::Inst(i) = index else {
        unreachable!("a computed index")
    };
    cached_name(s, &format!("{table} + ulong(v{i}) * 24ul"))
}

/// Whether `name` is declared at the top of the function as a `ty` (`ty v1, v2, ...;`).
fn declared_at_top(body: &str, ty: &str, name: &str) -> bool {
    body.lines().any(|l| {
        l.strip_prefix(ty)
            .and_then(|r| r.strip_prefix(' '))
            .and_then(|r| r.strip_suffix(';'))
            .is_some_and(|names| names.split(", ").any(|n| n == name))
    })
}

/// The kernel function and everything after it (the prelude's helpers left out).
fn kernel_body(s: &str) -> &str {
    &s[s.find("kernel void vm_main(").expect("a kernel")..]
}

/// The name a constant-index heap read `expr` is hoisted as: `const <type> <name> = <expr>;`,
/// read once at the function's entry.
pub(super) fn hoisted(s: &str, expr: &str) -> String {
    let tail = format!(" = {expr};\n");
    let at = s.find(&tail).unwrap_or_else(|| panic!("{expr} is not read:\n{s}"));
    let line = &s[s[..at].rfind('\n').map_or(0, |n| n + 1)..at];
    assert!(line.starts_with("const "), "{expr} is not hoisted ({line}):\n{s}");
    line.rsplit(' ').next().expect("a name").to_string()
}

#[test]
fn sources_ask_for_safe_math_unless_fast_is_given() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, tid);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    let safe = k.source(&layout(&k), MathMode::Safe).unwrap();
    let fast = k.source(&layout(&k), MathMode::Fast).unwrap();
    assert_eq!(MathMode::default(), MathMode::Safe);
    assert!(safe.starts_with(
        "#include <metal_stdlib>\n#if __METAL_VERSION__ < 320\n#error \"math_mode(safe) needs MSL 3.2\"\n#endif\n#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\nusing namespace metal;\n"
    ), "{safe}");
    assert!(fast.starts_with(
        "#include <metal_stdlib>\n#pragma METAL fp math_mode(fast)\n#pragma METAL fp contract(on)\nusing namespace metal;\n"
    ), "{fast}");
    assert!(!fast.contains("math_mode(safe)") && !fast.contains("contract(off)"));
    assert!(!safe.contains("math_mode(fast)") && !safe.contains("contract(on)"));
    // Before MSL 3.2 the `math_mode` pragma is ignored (fast math): a safe source refuses
    // to compile there, ahead of the pragma; a fast one has nothing to refuse.
    let guard = safe.find(crate::msl::SAFE_NEEDS_MSL_3_2).expect("the 3.2 guard");
    assert!(guard < safe.find("#pragma METAL fp math_mode(safe)").unwrap());
    assert_eq!(safe.matches("__METAL_VERSION__").count(), 1, "{safe}");
    assert!(!fast.contains(crate::msl::SAFE_NEEDS_MSL_3_2));
    assert!(MathMode::Safe.pragmas().starts_with(crate::msl::SAFE_NEEDS_MSL_3_2));
    // Only the pragmas differ.
    assert_eq!(
        safe.replace(MathMode::Safe.pragmas(), ""),
        fast.replace(MathMode::Fast.pragmas(), "")
    );
}

#[test]
fn half_arithmetic_stays_half() {
    let mut b = B::new();
    let ud = b.binding(0, 0, 0, 2, 13, 16);
    let cbuf_ret = b.cbuf_ret;
    let row = b.m.i32(0);
    let r = b.op(0, "cbufferLoadLegacy.i32", cbuf_ret, 59, &[ud, row]);
    let i16 = b.m.int(16);
    let f16 = b.m.half();
    let [x, y, z] = [0, 1, 2].map(|k| {
        let dword = b.m.extract(0, r, k);
        let bits = b.m.cast(0, Cast::Trunc, dword, i16);
        b.m.cast(0, Cast::Bitcast, bits, f16)
    });
    let sum = b.m.bin(0, Bin::Add, x, y);
    let prod = b.m.bin(0, Bin::Mul, sum, z);
    let fused = b.op(0, "tertiary.f16", f16, 46, &[prod, y, z]);
    let abs = b.op(0, "unary.f16", f16, 6, &[fused]);
    let most = b.op(0, "binary.f16", f16, 35, &[abs, x]);
    let clamped = b.op(0, "unary.f16", f16, 7, &[most]);
    let bits = b.m.cast(0, Cast::Bitcast, clamped, i16);
    let i32 = b.i32;
    let word = b.m.cast(0, Cast::ZExt, bits, i32);
    let tid = b.thread_x(0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, word);
    b.m.terminate(0, Term::Ret);
    let k = b.print();
    for math in [MathMode::Safe, MathMode::Fast] {
        let s = k.source(&layout(&k), math).unwrap();
        let body = kernel_body(&s);
        assert!(
            body.contains("\nhalf v") || body.contains("\nconst half v"),
            "half variables:\n{body}"
        );
        assert!(body.contains("as_type<half>("), "{body}");
        for call in ["fma(", "fabs(", "fmax(", "saturate("] {
            assert!(body.contains(call), "{call}:\n{body}");
        }
        assert!(body.contains(" + ") && body.contains(" * "), "{body}");
        assert!(!body.contains("fast::"), "half math takes the half overloads:\n{body}");
        assert!(!body.contains("float"), "nothing widens to float:\n{body}");
    }
}

/// A barrier without the group sync bit keeps its fences alone: `vm_fence_*` helpers in the
/// prelude wrap `atomic_thread_fence` (or the builtin under it before MSL 3.2), never a
/// `threadgroup_barrier` a lane may not reach, and never a `#if` inside `vm_main`.
#[test]
fn fences_without_a_group_sync() {
    let fence = |mode: u32| {
        let mut b = B::new();
        let (void, mode) = (b.void, b.m.i32(mode));
        b.op(0, "barrier", void, 80, &[mode]);
        b.m.terminate(0, Term::Ret);
        source(&b.print())
    };
    let uav = "mem_flags::mem_device | mem_flags::mem_texture";
    for (mode, helper, flags, scope, raw) in [
        (
            2,
            "vm_fence_dev_uav",
            uav.to_string(),
            "thread_scope_device",
            "__METAL_MEMORY_SCOPE_DEVICE__",
        ),
        (
            4,
            "vm_fence_tg_uav",
            uav.to_string(),
            "thread_scope_threadgroup",
            "__METAL_MEMORY_SCOPE_THREADGROUP__",
        ),
        (
            8,
            "vm_fence_tg_lds",
            "mem_flags::mem_threadgroup".to_string(),
            "thread_scope_threadgroup",
            "__METAL_MEMORY_SCOPE_THREADGROUP__",
        ),
        (
            10,
            "vm_fence_dev_all",
            format!("{uav} | mem_flags::mem_threadgroup"),
            "thread_scope_device",
            "__METAL_MEMORY_SCOPE_DEVICE__",
        ),
        (
            12,
            "vm_fence_tg_all",
            format!("{uav} | mem_flags::mem_threadgroup"),
            "thread_scope_threadgroup",
            "__METAL_MEMORY_SCOPE_THREADGROUP__",
        ),
    ] {
        let s = fence(mode);
        let body = kernel_body(&s);
        let prelude = &s[..s.find("kernel void vm_main").unwrap()];
        assert!(!s.contains("threadgroup_barrier("), "{mode}:\n{s}");
        assert!(body.contains(&format!("{helper}();")), "{mode}:\n{body}");
        assert!(
            !body.lines().any(|l| l.trim_start().starts_with('#')),
            "kernel body must not contain preprocessor lines ({mode}):\n{body}"
        );
        assert!(
            prelude.contains("#if defined(__HAVE_ATOMIC_FENCE__)\n"),
            "{mode}:\n{prelude}"
        );
        assert!(
            prelude.contains(&format!(
                "static inline void {helper}() {{ atomic_thread_fence({flags}, memory_order_seq_cst, {scope}); }}"
            )),
            "{mode}:\n{prelude}"
        );
        assert!(
            prelude.contains(&format!(
                "static inline void {helper}() {{ __metal_atomic_fence(int({flags}), __METAL_MEMORY_ORDER_SEQ_CST__, {raw}); }}"
            )),
            "{mode}:\n{prelude}"
        );
        // One `#endif` of the fence prelude's own, past the safe source's MSL 3.2 guard.
        let rest = s.replacen(crate::msl::SAFE_NEEDS_MSL_3_2, "", 1);
        assert_eq!(rest.matches("#endif").count(), 1, "{mode}:\n{s}");
        for l in s.lines().filter(|l| l.contains("__HAVE_ATOMIC_FENCE__")) {
            assert!(l.trim_start().starts_with("#if"), "{l}");
        }
    }
    // No fence bit: nothing to print inside vm_main.
    let s = fence(0);
    let body = kernel_body(&s);
    assert!(!body.contains("vm_fence_"), "{body}");
    assert!(!s.contains("threadgroup_barrier("), "{s}");
}

/// `Texture1D` is the height-one 2D texture the host makes of it: sampled at the centre of
/// its one row with a zero `v` gradient and offset.
#[test]
fn texture_1d_samples_its_one_row() {
    let mut b = B::new();
    let (res_ret, fu, iu) = (b.res_ret, b.m.undef(b.f32), b.m.undef(b.i32));
    let seven = b.m.i32(7);
    let line = b.heap(0, seven, 1, 0x409);
    let smp = b.heap_sampler(0, seven, false);
    let [x, y, z] = coords(&mut b);
    let lod = b.m.f32(1.5f32.to_bits());
    let three = b.m.i32(3);
    // SampleLevel at offset 3.
    let r = b.op(
        0,
        "sampleLevel.f32",
        res_ret,
        62,
        &[line, smp, x, fu, fu, fu, three, iu, iu, lod],
    );
    b.keep(0, r);
    // SampleLevel without an offset.
    let r = b.op(
        0,
        "sampleLevel.f32",
        res_ret,
        62,
        &[line, smp, x, fu, fu, fu, iu, iu, iu, lod],
    );
    b.keep(0, r);
    // SampleGrad: one-component gradients.
    let r = b.op(
        0,
        "sampleGrad.f32",
        res_ret,
        63,
        &[
            line, smp, x, fu, fu, fu, iu, iu, iu, y, fu, fu, z, fu, fu, fu,
        ],
    );
    b.keep(0, r);
    // SampleCmpLevelZero.
    let cmp = b.heap_sampler(0, seven, true);
    let r = b.op(
        0,
        "sampleCmpLevelZero.f32",
        res_ret,
        65,
        &[line, cmp, x, fu, fu, fu, iu, iu, iu, z],
    );
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let u = "as_type<float>(0x3f800000u)";
    for want in [
        format!("auto vm_t = {};", hoisted(&s, "vm_tex<texture2d<float, access::sample>>(res, 0x7u)")),
        format!(
            "vm_t.sample(vm_s, float2({u}, 0.5f), level(fmax(as_type<float>(0x3fc00000u) + vm_smp_bias(smp, 0x7u), vm_ml)), int2(3, 0));"
        ),
        format!(
            "vm_t.sample(vm_s, float2({u}, 0.5f), level(fmax(as_type<float>(0x3fc00000u) + vm_smp_bias(smp, 0x7u), vm_ml)));"
        ),
        format!(
            "vm_t.sample(vm_s, float2({u}, 0.5f), gradient2d(float2(as_type<float>(0x3f000000u), 0.0f), float2(as_type<float>(0x40000000u), 0.0f)), min_lod_clamp(vm_ml));"
        ),
        "vm_tex<depth2d<float, access::sample>>(res, 0x7u)".to_string(),
        format!(
            "float4 vm_r = float4(vm_t.sample_compare(vm_s, float2({u}, 0.5f), as_type<float>(0x40000000u), level(vm_ml)));"
        ),
    ] {
        assert!(s.contains(&want), "{want}:\n{s}");
    }
    // No `float1` (MSL has none) and no slice.
    assert!(!s.contains("float1("), "{s}");
    assert!(!s.contains("int1("), "{s}");
    assert!(!s.contains("= vm_layer("), "{s}");
}

/// `RWTexture1D` stores and `Texture1D` loads and dimensions: row 0 of a `texture2d`, bounded
/// by its width alone; the dimensions are the width and the levels.
#[test]
fn texture_1d_loads_stores_and_dimensions() {
    let mut b = B::new();
    let (res_ret, iu, dims) = (b.res_ret, b.m.undef(b.i32), b.dims);
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let two = b.m.i32(2);
    let (void, mask) = (b.void, b.m.i8(0xf));
    let rw = b.heap(0, seven, 1 | 0x1000, 0x405);
    b.op(
        0,
        "textureStore.i32",
        void,
        67,
        &[rw, tid, iu, iu, tid, tid, tid, tid, mask],
    );
    let line = b.heap(0, tid, 1, 0x409);
    let r = b.op(
        0,
        "textureLoad.f32",
        res_ret,
        66,
        &[line, two, tid, iu, iu, iu, iu, iu],
    );
    b.keep(0, r);
    let d = b.op(0, "getDimensions", dims, 72, &[line, two]);
    let (w, h, levels) = (
        b.m.extract(0, d, 0),
        b.m.extract(0, d, 1),
        b.m.extract(0, d, 3),
    );
    let rd = b.op(0, "getDimensions", dims, 72, &[rw, iu]);
    let rw_w = b.m.extract(0, rd, 0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    for x in [w, h, levels, rw_w] {
        b.store(0, uav, tid, x);
    }
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let t = format!(
        "vm_tex<texture2d<float, access::read>>({}, 0u)",
        entry_of(&s, "res", tid)
    );
    for want in [
        format!("auto vm_t = {};", hoisted(&s, "vm_tex<texture2d<uint, access::read_write>>(res, 0x7u)")),
        format!("uint2 vm_c = uint2(v{}, 0u);", tid_inst(tid)),
        "vm_t.write(vec<uint, 4>(".to_string(),
        "vm_l < vm_t.get_num_mip_levels() && vm_c.x < vm_t.get_width(vm_l) ? vm_t.read(vm_c, vm_l)"
            .to_string(),
        format!("= {t}.get_width(0x2u);"),
        format!("= {t}.get_num_mip_levels();"),
        format!("{}.get_width();", hoisted(&s, "vm_tex<texture2d<uint, access::read_write>>(res, 0x7u)")),
    ] {
        assert!(s.contains(&want), "{want}:\n{s}");
    }
    // One row: no height bound and no height dimension; the store is direct, as MSC has it.
    assert!(!s.contains("get_height("), "{s}");
    assert!(!s.contains("if (vm_c"), "{s}");
}

fn tid_inst(tid: V) -> u32 {
    let V::Inst(i) = tid else {
        unreachable!("threadId is an instruction")
    };
    i
}

/// Typed UAV atomics on textures: Metal's texture atomics, bounds-checked (out of bounds
/// gives 0), a compare-exchange retried only on a spurious failure, and a min/max whose
/// signedness differs from the view's type as a compare-exchange loop.
#[test]
fn texture_atomics() {
    let mut b = B::new();
    let (i32, iu) = (b.i32, b.m.undef(b.i32));
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let two = b.m.i32(2);
    let mut kept = Vec::new();
    // InterlockedAdd on RWTexture2D<uint>.
    let image = b.heap(0, seven, 2 | 0x1000, 0x405);
    let add = b.m.i32(0);
    kept.push(b.op(
        0,
        "atomicBinOp.i32",
        i32,
        78,
        &[image, add, tid, tid, iu, two],
    ));
    // InterlockedMax (unsigned) on RWTexture3D<uint>: native.
    let volume = b.heap(0, seven, 4 | 0x1000, 0x405);
    let umax = b.m.i32(7);
    kept.push(b.op(
        0,
        "atomicBinOp.i32",
        i32,
        78,
        &[volume, umax, tid, tid, two, tid],
    ));
    // InterlockedMin (signed) on RWTexture3D<uint>: a compare-exchange loop.
    let imin = b.m.i32(4);
    kept.push(b.op(
        0,
        "atomicBinOp.i32",
        i32,
        78,
        &[volume, imin, tid, tid, two, tid],
    ));
    // InterlockedMin (signed) on RWTexture2D<int>: native on `int`.
    let ints = b.heap(0, seven, 2 | 0x1000, 0x404);
    kept.push(b.op(
        0,
        "atomicBinOp.i32",
        i32,
        78,
        &[ints, imin, tid, tid, iu, tid],
    ));
    // InterlockedCompareExchange on RWTexture2D<int>.
    kept.push(b.op(
        0,
        "atomicCompareExchange.i32",
        i32,
        79,
        &[ints, tid, tid, iu, two, tid],
    ));
    // InterlockedExchange on RWTexture2DArray<uint> and InterlockedOr on RWTexture1D<uint>.
    let array = b.heap(0, seven, 7 | 0x1000, 0x405);
    let xchg = b.m.i32(8);
    kept.push(b.op(
        0,
        "atomicBinOp.i32",
        i32,
        78,
        &[array, xchg, tid, tid, two, tid],
    ));
    let line = b.heap(0, seven, 1 | 0x1000, 0x405);
    let or = b.m.i32(2);
    kept.push(b.op(0, "atomicBinOp.i32", i32, 78, &[line, or, tid, iu, iu, tid]));
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    for x in kept {
        b.store(0, uav, tid, x);
    }
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let t = tid_inst(tid);
    for want in [
        format!("auto vm_t = {};", hoisted(&s, "vm_tex<texture2d<uint, access::read_write>>(res, 0x7u)")),
        "if (vm_c.x < vm_t.get_width() && vm_c.y < vm_t.get_height()) {".to_string(),
        "vec<uint, 4> vm_x = vm_t.atomic_fetch_add(vm_c, vec<uint, 4>(0x2u));".to_string(),
        format!("auto vm_t = {};", hoisted(&s, "vm_tex<texture3d<uint, access::read_write>>(res, 0x7u)")),
        format!("vec<uint, 4> vm_x = vm_t.atomic_fetch_max(vm_c, vec<uint, 4>(v{t}));"),
        "vec<uint, 4> vm_x = vm_t.atomic_load(vm_c);".to_string(),
        format!(
            "while (!vm_t.atomic_compare_exchange_weak(vm_c, &vm_x, vec<uint, 4>(as_type<uint>(min(as_type<int>(vm_x.x), as_type<int>(v{t})))))) {{}}"
        ),
        format!("auto vm_t = {};", hoisted(&s, "vm_tex<texture2d<int, access::read_write>>(res, 0x7u)")),
        format!("vec<int, 4> vm_x = vm_t.atomic_fetch_min(vm_c, vec<int, 4>(as_type<int>(v{t})));"),
        "vec<int, 4> vm_x = vec<int, 4>(as_type<int>(0x2u));".to_string(),
        format!(
            "while (!vm_t.atomic_compare_exchange_weak(vm_c, &vm_x, vec<int, 4>(as_type<int>(v{t}))) && vm_x.x == as_type<int>(0x2u)) {{ vm_x = vec<int, 4>(as_type<int>(0x2u)); }}"
        ),
        " = as_type<uint>(vm_x.x);".to_string(),
        "vm_a < vm_t.get_array_size()) {".to_string(),
        format!("vec<uint, 4> vm_x = vm_t.atomic_exchange(vm_c, vm_a, vec<uint, 4>(v{t}));"),
        format!("uint2 vm_c = uint2(v{t}, 0u);"),
        format!("vec<uint, 4> vm_x = vm_t.atomic_fetch_or(vm_c, vec<uint, 4>(v{t}));"),
    ] {
        assert!(s.contains(&want), "{want}:\n{s}");
    }
    // Every atomic is bounded: its result is 0 unless the texel is in the view.
    assert!(s.matches(" = 0u;\n").count() >= 7, "{s}");
    assert_eq!(s.matches("vm_x = vm_t.atomic_").count(), 6, "{s}");
}

#[test]
fn texture_atomics_outside_the_subset_fall_back() {
    // A float view has no atomics.
    let e = refused(&|b, seven, _, _, _, iu| {
        let image = b.heap(0, seven, 2 | 0x1000, 0x409);
        let (i32, add, tid) = (b.i32, b.m.i32(0), b.thread_x(0));
        let r = b.op(
            0,
            "atomicBinOp.i32",
            i32,
            78,
            &[image, add, tid, tid, iu, tid],
        );
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, r);
    });
    assert!(e.contains("an atomic on a float texture"), "{e}");
    // An SRV is read-only.
    let e = refused(&|b, seven, _, _, _, iu| {
        let image = b.heap(0, seven, 2, 0x405);
        let (i32, add, tid) = (b.i32, b.m.i32(0), b.thread_x(0));
        let r = b.op(
            0,
            "atomicBinOp.i32",
            i32,
            78,
            &[image, add, tid, tid, iu, tid],
        );
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, r);
    });
    assert!(e.contains("that is no UAV"), "{e}");
    // A cube has no texture atomics.
    let e = refused(&|b, seven, _, _, _, iu| {
        let image = b.heap(0, seven, 5 | 0x1000, 0x405);
        let (i32, add, tid) = (b.i32, b.m.i32(0), b.thread_x(0));
        let r = b.op(
            0,
            "atomicBinOp.i32",
            i32,
            78,
            &[image, add, tid, tid, iu, tid],
        );
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, r);
    });
    assert!(e.contains("an atomic on resource kind 5"), "{e}");
}

/// `InterlockedMax`/`InterlockedMin` of a `uint64_t` texel whose old value nobody reads
/// (the lowering's 64-bit `image_atomic_umax`/`umin` without GLC): MSL 3.1's `ulong`
/// texture atomics, bounds-checked, on the `R32G32_UINT` view (component type 7).
#[test]
fn texture_atomics_64bit_unsigned_min_max() {
    let mut b = B::new();
    let (i32, iu) = (b.i32, b.m.undef(b.i32));
    let i64 = b.m.int(64);
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let packed = b.m.int_const(i64, 0x3f80_0000_0000_002a);
    let image = b.heap(0, seven, 2 | 0x1000, 0x107);
    let (umax, umin) = (b.m.i32(7), b.m.i32(6));
    b.op(0, "atomicBinOp.i64", i64, 78, &[image, umax, tid, tid, iu, packed]);
    let line = b.heap(0, seven, 1 | 0x1000, 0x107);
    b.op(0, "atomicBinOp.i64", i64, 78, &[line, umin, tid, iu, iu, packed]);
    // A 32-bit atomic beside them still prints on `uint`.
    let narrow = b.heap(0, seven, 2 | 0x1000, 0x405);
    let one = b.m.i32(1);
    let r = b.op(0, "atomicBinOp.i32", i32, 78, &[narrow, umax, tid, tid, iu, one]);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, r);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let t = tid_inst(tid);
    for want in [
        format!("auto vm_t = {};", hoisted(&s, "vm_tex<texture2d<ulong, access::read_write>>(res, 0x7u)")),
        format!("uint2 vm_c = uint2(v{t}, v{t});"),
        "if (vm_c.x < vm_t.get_width() && vm_c.y < vm_t.get_height()) { vm_t.atomic_max(vm_c, ulong4(0x3f8000000000002aul)); }".to_string(),
        format!("uint2 vm_c = uint2(v{t}, 0u);"),
        "if (vm_c.x < vm_t.get_width()) { vm_t.atomic_min(vm_c, ulong4(0x3f8000000000002aul)); }".to_string(),
        "vec<uint, 4> vm_x = vm_t.atomic_fetch_max(vm_c, vec<uint, 4>(0x1u));".to_string(),
    ] {
        assert!(s.contains(&want), "{want}:\n{s}");
    }
    assert_eq!(s.matches("ulong4(").count(), 2, "{s}");
}

/// Metal has no other 64-bit texture atomic, and none that returns the old value: those
/// keep MSC, each with its own reason.
#[test]
fn texture_atomics_64bit_outside_the_subset_fall_back() {
    let wide = |b: &mut B, kind: u32, props: u32, op: u32, read: bool| {
        let (iu, i64) = (b.m.undef(b.i32), b.m.int(64));
        let (seven, tid) = (b.m.i32(7), b.thread_x(0));
        let image = b.heap(0, seven, kind | 0x1000, props);
        let (op, x) = (b.m.i32(op), b.m.int_const(i64, 5));
        let r = b.op(0, "atomicBinOp.i64", i64, 78, &[image, op, tid, tid, iu, x]);
        if read {
            let i32 = b.i32;
            let lo = b.m.cast(0, crate::emit::bitcode::Cast::Trunc, r, i32);
            let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
            b.store(0, uav, tid, lo);
        }
    };
    let cases: [(u32, u32, u32, bool, &str); 6] = [
        (2, 0x107, 7, true, "a 64-bit atomic whose old value is read"),
        (2, 0x107, 0, false, "64-bit atomic op 0"),
        (2, 0x107, 5, false, "64-bit atomic op 5"),
        (4, 0x107, 7, false, "a 64-bit atomic on resource kind 4"),
        (7, 0x107, 7, false, "a 64-bit atomic on resource kind 7"),
        (2, 0x405, 7, false, "a 64-bit atomic on texture component type 5"),
    ];
    for (kind, props, op, read, why) in cases {
        let e = refused(&|b, _, _, _, _, _| wide(b, kind, props, op, read));
        assert!(e.contains(why), "{why}: {e}");
    }
    // A 64-bit compare-exchange.
    let e = refused(&|b, seven, _, _, _, iu| {
        let i64 = b.m.int(64);
        let tid = b.thread_x(0);
        let image = b.heap(0, seven, 2 | 0x1000, 0x107);
        let (c, n) = (b.m.int_const(i64, 0), b.m.int_const(i64, 1));
        b.op(0, "atomicCompareExchange.i64", i64, 79, &[image, tid, tid, iu, c, n]);
    });
    assert!(e.contains("a 64-bit compare-exchange"), "{e}");
    // On a raw buffer a 64-bit operand is still refused, not truncated.
    let e = refused(&|b, seven, _, _, _, iu| {
        let i64 = b.m.int(64);
        let tid = b.thread_x(0);
        let raw = b.heap(0, seven, 11 | 0x1000, 0);
        let (add, x) = (b.m.i32(0), b.m.int_const(i64, 5));
        b.op(0, "atomicBinOp.i64", i64, 78, &[raw, add, tid, iu, iu, x]);
    });
    assert!(e.contains("an atomic on a value that is not 32-bit"), "{e}");
}

/// W11-3: a heap view at a constant index is read once, at the entry, however often it is
/// used; one at a computed index is read where it is used.
#[test]
fn constant_heap_views_are_read_once_at_entry() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let (undef, mask, align) = (b.m.undef(b.i32), b.m.i8(0xf), b.m.i32(4));
    for _ in 0..3 {
        let srv = b.heap(0, seven, 11, 0);
        let r = b.op(0, "rawBufferLoad.f32", b.res_ret, 139, &[srv, tid, undef, mask, align]);
        b.keep(0, r);
    }
    let by_tid = b.heap(0, tid, 11, 0);
    let r = b.op(0, "rawBufferLoad.f32", b.res_ret, 139, &[by_tid, tid, undef, mask, align]);
    b.keep(0, r);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    assert_eq!(body.matches("vm_heap_buf(res, 0x7u)").count(), 1, "{body}");
    assert!(body.contains("\nconst VBuf vm_h0 = vm_heap_buf(res, 0x7u);\n"), "{body}");
    assert_eq!(body.matches("VBuf vm_b = vm_h0;").count(), 3, "{body}");
    assert!(!body.contains("vm_h1"), "{body}");
    let V::Inst(t) = tid else { unreachable!() };
    let view = cached_name(body, &format!("vm_heap_buf(res, v{t})"));
    assert!(body.contains(&format!("VBuf vm_b = {view};")), "{body}");
    // The entry read comes before any code.
    let at = body.find("const VBuf vm_h0").expect("the entry read");
    assert!(at < body.find("uint vm_j = 0u;").expect("the preamble"), "{body}");
}

/// W11-3: a constant heap index read first under a branch stays read there, once per use:
/// the heap's length is not checked, so reading it at the entry could fault on an index the
/// branch guarded. One first read in the entry block is read there once, and a later read
/// under the branch names it.
#[test]
fn guarded_constant_heap_views_are_not_hoisted() {
    let mut b = B::new();
    let (then, merge) = (b.m.new_block(), b.m.new_block());
    let tid = b.thread_x(0);
    let (seven, nine, five) = (b.m.i32(7), b.m.i32(9), b.m.i32(5));
    let (undef, mask, align) = (b.m.undef(b.i32), b.m.i8(0xf), b.m.i32(4));
    let entry = b.heap(0, seven, 11, 0);
    let r = b.op(0, "rawBufferLoad.f32", b.res_ret, 139, &[entry, tid, undef, mask, align]);
    b.keep(0, r);
    let ten = b.m.i32(10);
    let c = b.m.cmp(0, pred::IULT, tid, ten);
    b.m.terminate(0, Term::CondBr(c, then, merge));
    for index in [nine, nine, seven] {
        let srv = b.heap(then, index, 11, 0);
        let r = b.op(then, "rawBufferLoad.f32", b.res_ret, 139, &[srv, tid, undef, mask, align]);
        b.keep(then, r);
    }
    let cbv = b.heap(then, five, 13, 256);
    let row = b.m.i32(0);
    let r = b.op(then, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[cbv, row]);
    let w = b.m.extract(then, r, 0);
    let uav = b.binding(then, crate::emit::ROOT_CBV_SPACE, 1, 1, 11 | 0x1000, 0);
    b.store(then, uav, tid, w);
    b.m.terminate(then, Term::Br(merge));
    b.m.terminate(merge, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    // The entry block's view: read once, at the entry, and named again under the branch.
    assert!(body.contains("\nconst VBuf vm_h0 = vm_heap_buf(res, 0x7u);\n"), "{body}");
    assert_eq!(body.matches("vm_heap_buf(res, 0x7u)").count(), 1, "{body}");
    assert_eq!(body.matches("VBuf vm_b = vm_h0;").count(), 2, "{body}");
    // The guarded views: read at each use, under the branch, never at the entry.
    assert!(!body.contains("vm_h1"), "{body}");
    let V::Inst(c) = c else { unreachable!() };
    let guard = body.rfind(&format!("v{c})")).expect("the branch");
    assert_eq!(body.matches("VBuf vm_b = vm_heap_buf(res, 0x9u);").count(), 2, "{body}");
    assert_eq!(body.matches("VCBuf vm_b = vm_heap_cbuf(res, 0x5u);").count(), 1, "{body}");
    for view in ["vm_heap_buf(res, 0x9u)", "vm_heap_cbuf(res, 0x5u)"] {
        let first = body.find(view).expect("a guarded view");
        assert!(first > guard, "{view} read before the branch: {body}");
    }
}

/// W11-3: a value read only after it in its own block is a `const` declared where it is
/// computed; one read in another block, or through a handle, stays declared at the top.
#[test]
fn block_local_values_are_declared_where_computed() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let one = b.m.i32(1);
    let local = b.m.bin(0, Bin::Add, tid, one);
    let shared = b.m.bin(0, Bin::Mul, local, local);
    let next = b.m.new_block();
    b.m.terminate(0, Term::Br(next));
    let uav = b.binding(next, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(next, uav, tid, shared);
    b.m.terminate(next, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let [V::Inst(t), V::Inst(l), V::Inst(x)] = [tid, local, shared] else {
        unreachable!("instructions")
    };
    assert!(body.contains(&format!("\nconst uint v{l} = ")), "{body}");
    assert!(!body.contains(&format!("uint v{l};")), "{body}");
    for top in [t, x] {
        assert!(declared_at_top(body, "uint", &format!("v{top}")), "{body}");
        assert!(body.contains(&format!("\nv{top} = ")), "{body}");
        assert!(!body.contains(&format!("const uint v{top} ")), "{body}");
    }
    assert_eq!(assigns(&s, local), 1, "{s}");
}

/// `v<i>`, the name instruction `v` prints as.
fn var(v: V) -> String {
    let V::Inst(i) = v else {
        unreachable!("an instruction")
    };
    format!("v{i}")
}

/// A select picks without a branch: `select(false arm, true arm, condition)`, whose arms are
/// of the select's own type (constants included), so one `metal::select` overload matches.
#[test]
fn selects_print_branchless_false_arm_first() {
    let mut b = B::new();
    let (i32, f32) = (b.i32, b.f32);
    let (i16, i64, f16) = (b.m.int(16), b.m.int(64), b.m.half());
    let tid = b.thread_x(0);
    let one = b.m.i32(1);
    let next = b.m.bin(0, Bin::Add, tid, one);
    let three = b.m.i32(3);
    let c = b.m.cmp(0, pred::IUGT, tid, three);
    // uint, a constant false arm.
    let five = b.m.i32(5);
    let u = b.m.select(0, c, next, five);
    // float, a constant false arm.
    let xf = b.m.cast(0, Cast::Bitcast, next, f32);
    let two = b.m.f32(2.0f32.to_bits());
    let f = b.m.select(0, c, xf, two);
    let fbits = b.m.cast(0, Cast::Bitcast, f, i32);
    // ulong, a constant true arm.
    let wide = b.m.cast(0, Cast::ZExt, next, i64);
    let seven = b.m.int_const(i64, 7);
    let l = b.m.select(0, c, seven, wide);
    let lbits = b.m.cast(0, Cast::Trunc, l, i32);
    // half, two computed arms.
    let h = [tid, next].map(|v| {
        let bits = b.m.cast(0, Cast::Trunc, v, i16);
        b.m.cast(0, Cast::Bitcast, bits, f16)
    });
    let hs = b.m.select(0, c, h[0], h[1]);
    let hbits = b.m.cast(0, Cast::Bitcast, hs, i16);
    let hword = b.m.cast(0, Cast::ZExt, hbits, i32);
    let mut sum = u;
    for v in [fbits, lbits, hword] {
        sum = b.m.bin(0, Bin::Add, sum, v);
    }
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, sum);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let cs = var(c);
    for want in [
        format!("select(0x5u, {}, {cs});", var(next)),
        format!("select(as_type<float>(0x40000000u), {}, {cs});", var(xf)),
        format!("select({}, 0x7ul, {cs});", var(wide)),
        format!("select({}, {}, {cs});", var(h[1]), var(h[0])),
    ] {
        assert!(body.contains(&want), "{want}:\n{body}");
    }
    assert!(!body.contains(&format!("= {cs} ?")), "no select branches:\n{body}");
}

/// A bool select and bool `and`/`or` print bitwise: both sides are values, and `&&`, `||`
/// or `?:` would each be a branch.
#[test]
fn bool_selects_and_logic_print_bitwise() {
    let mut b = B::new();
    let i32 = b.i32;
    let tid = b.thread_x(0);
    let (three, nine, four) = (b.m.i32(3), b.m.i32(9), b.m.i32(4));
    let gt = b.m.cmp(0, pred::IUGT, tid, three);
    let lt = b.m.cmp(0, pred::IULT, tid, nine);
    let ne = b.m.cmp(0, pred::NE, tid, four);
    let pick = b.m.select(0, gt, lt, ne);
    let both = b.m.bin(0, Bin::And, lt, ne);
    let either = b.m.bin(0, Bin::Or, both, pick);
    let word = b.m.cast(0, Cast::ZExt, either, i32);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, word);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let (g, l, n) = (var(gt), var(lt), var(ne));
    let (both, pick) = (var(both), var(pick));
    for want in [
        format!("= ({g} & {l}) | (!{g} & {n});"),
        format!("= {l} & {n};"),
        format!("= {both} | {pick};"),
    ] {
        assert!(body.contains(&want), "{want}:\n{body}");
    }
    for not in [
        format!("= {g} ?"),
        format!("= {l} && "),
        format!("= {both} || "),
        format!("select({n}, {l}, {g})"),
    ] {
        assert!(!body.contains(&not), "{not}:\n{body}");
    }
}

/// Only computed values lose their branches: a bounds-checked read keeps its `?:`, so a read
/// past the view never runs.
#[test]
fn bounds_checked_reads_keep_their_branch_beside_selects() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let typed = b.heap(0, tid, 10, 9);
    let (res_ret, undef) = (b.res_ret, b.m.undef(b.i32));
    let r = b.op(0, "bufferLoad.f32", res_ret, 68, &[typed, tid, undef]);
    let x = b.m.extract(0, r, 0);
    let i32 = b.i32;
    let bits = b.m.cast(0, Cast::Bitcast, x, i32);
    let three = b.m.i32(3);
    let c = b.m.cmp(0, pred::IUGT, tid, three);
    let pick = b.m.select(0, c, bits, tid);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, pick);
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    for want in [
        " ? vm_t.read(vm_c + vm_s) : ".to_string(),
        "return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;".to_string(),
        format!("select({}, {}, {});", var(tid), var(bits), var(c)),
    ] {
        assert!(s.contains(&want), "{want}:\n{s}");
    }
}

// ---- W12-30: direct MSL v4 ----

/// The kernel printed with `options`.
fn print_with(b: &B, options: Options) -> Kernel {
    with_options(options, || print(&b.m, [32, 1, 1], Some(32))).unwrap_or_else(|e| panic!("{e}"))
}

const U32: Options = Options { addr: Addr::U32, source_limit: LIVE_SOURCE_BYTES, ..Options::DEFAULT };

/// The U32 helpers, modelled operation for operation, against exact (`u64`) offsets on every
/// corner: an offset that does not fit 32 bits is past every 32-bit view, so turning it into
/// `0xffffffff` (which no bounds test passes, and which stays so when added to) gives each
/// bounds test, each later dword and each tail exactly the `ulong` answer. A root view is
/// `full`: all 2^32 bytes, its last dword 0xfffffffc; a heap view of 0xffffffff bytes is not.
#[test]
fn u32_offsets_never_wrap_back_into_a_view() {
    const OOB: u32 = u32::MAX;
    fn off_add(a: u32, b: u32) -> u32 {
        let s = a.wrapping_add(b);
        if s < a { OOB } else { s }
    }
    fn off_mad(i: u32, stride: u32, e: u32) -> u32 {
        // `mulhi(i, stride)`: the high word of the 64-bit product.
        if (u64::from(i) * u64::from(stride)) >> 32 != 0 {
            OOB
        } else {
            off_add(i.wrapping_mul(stride), e)
        }
    }
    fn fits32(size: u32, off: u32, n: u32) -> bool {
        size >= n && off <= size - n
    }
    fn fits64(size: u64, off: u64, n: u64) -> bool {
        size >= n && off <= size - n
    }
    // `vm_bfits`: a full view in 32 bits, no `off + n`.
    fn bfits(full: bool, size: u32, off: u32, n: u32) -> bool {
        if full { off <= u32::MAX - (n - 1) } else { fits32(size, off, n) }
    }
    // The model is the prelude's text.
    let prelude = super::abi::PRELUDE_U32;
    for want in [
        "static inline uint vm_off_add(uint a, uint b) { uint s = a + b; return s < a ? 0xffffffffu : s; }",
        "static inline uint vm_off_mad(uint i, uint stride, uint e) { return mulhi(i, stride) != 0u ? 0xffffffffu : vm_off_add(i * stride, e); }",
        "static inline bool vm_fits(uint size, uint off, uint n) { return size >= n && off <= size - n; }",
        "static inline bool vm_in(uint size, uint off) { return vm_fits(size, off, 4u); }",
        "static inline bool vm_bfits(bool full, uint size, uint off, uint n) { return full ? off <= 0xffffffffu - (n - 1u) : vm_fits(size, off, n); }",
        "static inline bool vm_bin(bool full, uint size, uint off) { return vm_bfits(full, size, off, 4u); }",
        "struct VBuf { device uchar* p; uint size; bool full; };",
        "struct VCBuf { constant uchar* p; uint size; bool full; };",
        "return VBuf{e->va, e->meta_lo, false};",
        "return VCBuf{e->va, e->meta_lo, false};",
        "return VBuf{((constant VPtr*)(top + off))->p, 0xffffffffu, true};",
        "return VCBuf{((constant VCPtr*)(top + off))->p, 0xffffffffu, true};",
        "vm_bfits(b.full, b.size, off, 8u) ? *(device const uint*)(b.p + off + 4u) : 0u,",
        "if (vm_bfits(b.full, b.size, off, 12u)) *(device uint*)(b.p + off + 8u) = v.z;",
    ] {
        assert!(prelude.contains(want), "{want}");
    }
    // Every bounds test in the U32 helpers is a view's: none drops `full`.
    for bare in ["vm_in(b.size", "vm_fits(b.size", "rem >=", "off >= b.size"] {
        assert!(!prelude.contains(bare), "{bare}");
    }
    for wide in ["ulong off", "ulong size", "ulong rem", "~0ul", "ulong(e->meta_lo)"] {
        assert!(!prelude.contains(wide), "{wide}");
    }
    // The rest of the prelude is the wide one's.
    let (wide, narrow) = (super::abi::PRELUDE, prelude);
    let at = |p: &str, s: &str| p.find(s).expect(s);
    let (buffers, cas) = ("// A buffer view: its base", "static inline uint vm_cas(");
    assert_eq!(wide[..at(wide, buffers)], narrow[..at(narrow, buffers)]);
    assert_eq!(wide[at(wide, cas)..], narrow[at(narrow, cas)..]);

    let sizes = [0, 1, 3, 4, 15, 16, 17, 4096, 0x7fff_ffff, u32::MAX - 16, u32::MAX - 4, u32::MAX - 1, u32::MAX];
    let indices = [0, 1, 2, 0xff, 0x0fff_ffff, 0x1000_0000, 0x1000_0001, 0x7fff_ffff, 0x8000_0000, u32::MAX - 1, u32::MAX];
    let strides = [0, 1, 4, 12, 16, 24, 256, 0x1_0000, u32::MAX];
    let elements = [0, 4, 8, 12, 0xfff0, u32::MAX - 3, u32::MAX];
    // Heap views of each size, then the full root view.
    let views = sizes.map(|size| (false, size, u64::from(size))).into_iter().chain([(true, u32::MAX, 1u64 << 32)]);
    for (full, size, wide_size) in views {
        for i in indices {
            for stride in strides {
                for e in elements {
                    let exact = u64::from(i) * u64::from(stride) + u64::from(e);
                    let off = off_mad(i, stride, e);
                    let case = format!("size {wide_size:#x}, {i:#x} * {stride:#x} + {e:#x}");
                    for n in [4, 8, 12, 16] {
                        assert_eq!(bfits(full, size, off, n), fits64(wide_size, exact, u64::from(n)), "{case}, {n}");
                        for k in [4, 8, 12] {
                            let (narrow, exact) = (off_add(off, k), exact + u64::from(k));
                            assert_eq!(bfits(full, size, narrow, n), fits64(wide_size, exact, u64::from(n)), "{case} + {k}, {n}");
                        }
                    }
                }
            }
        }
    }
    // The corners by name.
    assert_eq!(off_mad(0xffff_ffff, 16, 0), OOB, "0xffffffff * 16 does not fit");
    assert!(!bfits(true, u32::MAX, off_mad(0xffff_ffff, 16, 0), 4), "past even a root view");
    assert_eq!(off_add(0xffff_fffc, 8), OOB, "off + len wraps to OOB, not to 4");
    assert!(!fits32(16, off_add(0xffff_fffc, 8), 4));
    for off in [0, 4, OOB] {
        assert!(!fits32(0, off, 4), "a null view (size 0) reads nothing at {off:#x}");
    }
    assert_eq!(off_mad(0x1000_0000, 16, 4), OOB, "a byte offset onto 2^32 is OOB");
    assert_eq!(off_mad(0x0fff_ffff, 16, 0xf), 0xffff_ffff, "a real 0xffffffff: still OOB");
    assert!(!bfits(true, u32::MAX, 0xffff_ffff, 4));
    assert_eq!(off_add(OOB, 0), OOB);
    // A 4 GiB root's last dword is 0xfffffffc..=0xffffffff; a 0xffffffff-byte heap view ends a
    // byte short of it.
    assert!(bfits(true, u32::MAX, 0xffff_fffc, 4), "the root's last dword");
    assert!(!bfits(true, u32::MAX, 0xffff_fffd, 4));
    assert!(bfits(true, u32::MAX, 0xffff_fff0, 16) && !bfits(true, u32::MAX, 0xffff_fff4, 16));
    assert!(!bfits(false, u32::MAX, 0xffff_fffc, 4), "a UINT_MAX-byte heap view");
    assert!(bfits(false, u32::MAX, 0xffff_fffb, 4));
}

/// Under [`Addr::U32`] no offset is `ulong`: raw indices are offsets, structured ones
/// `vm_off_mad`, later dwords `vm_off_add`, constant-buffer rows `vm_off_mad` too, and the
/// source takes the U32 prelude. The default prints as before.
#[test]
fn u32_addressing_prints_no_wide_offsets() {
    crate::agx_exchange_slim::with(crate::agx_exchange_slim::Mode::Off, || {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let srv = b.heap(0, tid, 12, 16);
        let (undef, align) = (b.m.undef(b.i32), b.m.i32(4));
        let eight = b.m.i32(8);
        let mask = b.m.i8(0b0101);
        let r = b.op(0, "rawBufferLoad.f32", b.res_ret, 139, &[srv, tid, eight, mask, align]);
        b.keep(0, r);
        let raw = b.heap(0, tid, 11 | 0x1000, 0);
        let [x, y, z, w] = [1, 2, 3, 4].map(|v| b.m.i32(v));
        let smask = b.m.i8(0b1100);
        b.op(0, "rawBufferStore.i32", b.void, 140, &[raw, tid, undef, x, y, z, w, smask, align]);
        let seven = b.m.i32(7);
        let cbv = b.heap(0, seven, 13, 256);
        let row = b.m.i32(2);
        let c = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[cbv, row]);
        let cx = b.m.extract(0, c, 0);
        let dims = b.dims;
        let zero = b.m.i32(0);
        let d = b.op(0, "getDimensions", dims, 72, &[srv, zero]);
        let dw = b.m.extract(0, d, 0);
        let sum = b.m.bin(0, Bin::Add, cx, dw);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, sum);
        b.m.terminate(0, Term::Ret);

        let k = print_with(&b, U32);
        assert_eq!(k.options().addr, Addr::U32);
        let s = source(&k);
        let body = kernel_body(&s);
        let t = tid_inst(tid);
        for want in [
            format!("uint vm_o = vm_off_mad(v{t}, 16u, 0x8u);"),
            "vm_ld(vm_b, vm_o)".to_string(),
            "vm_ld(vm_b, vm_off_add(vm_o, 8u))".to_string(),
            format!("uint vm_o = v{t};"),
            "vm_st2(vm_b, vm_off_add(vm_o, 8u), uint2(0x3u, 0x4u));".to_string(),
            "uint vm_o = vm_off_mad(0x2u, 16u, 0u);".to_string(),
            "uint4 vm_v = vm_cld4(vm_b, vm_o);".to_string(),
            ".size / 16u)".to_string(),
            "vm_st(vm_b, vm_o, ".to_string(),
        ] {
            assert!(body.contains(&want), "{want}:\n{body}");
        }
        assert!(!body.contains("ulong"), "{body}");
        assert!(s.contains(super::abi::PRELUDE_U32), "the U32 prelude");

        let wide = source(&print_with(&b, Options::DEFAULT));
        let body = kernel_body(&wide);
        assert!(body.contains(&format!("ulong vm_o = ulong(v{t}) * 16ul + ulong(0x8u);")), "{body}");
        assert!(body.contains("vm_ld(vm_b, vm_o + 8ul)"), "{body}");
        assert!(wide.contains(super::abi::PRELUDE), "the wide prelude");
        assert!(!wide.contains("vm_off_add"), "{wide}");

        // W12-284 (`agx_uniform`): eliminates `vm_row_zero` / `vm_zero_u4` pointer ternary selects
        // in `fast_bounds` + `lean` and folds constant CBV row offsets.
        for addr in [Addr::Wide, Addr::U32] {
            let fb_lean_off = source(&print_with(&b, Options { addr, lean: true, fast_bounds: true, agx_uniform: false, ..Options::DEFAULT }));
            assert!(fb_lean_off.contains("vm_row_zero") && fb_lean_off.contains("vm_zero_u4"));
            let fb_lean_on = source(&print_with(&b, Options { addr, lean: true, fast_bounds: true, agx_uniform: true, ..Options::DEFAULT }));
            assert!(!fb_lean_on.contains("vm_row_zero"), "agx_uniform removes vm_row_zero pointer select");
            assert!(!fb_lean_on.contains("vm_zero_u4"), "agx_uniform removes vm_zero_u4 pointer select");
            assert!(!fb_lean_on.contains("? b.p + off :"), "agx_uniform eliminates ternary b.p + off select");
            assert!(!fb_lean_on.contains("? q + 4"), "agx_uniform eliminates ternary q + 4 select");
            let want_row = if addr == Addr::U32 { "vm_crow(vm_b, 32u)" } else { "vm_crow(vm_b, 32ul)" };
            assert!(fb_lean_on.contains(want_row), "constant CBV row folded: {want_row}");
        }
    });
}

/// W12-284: constant CBV row folding corners (`r = 0`, `(1<<28)-1`, `1<<28`, `0xffffffff`)
/// match wrapping `uint(r * 16)` in `Addr::Wide` and saturating `vm_off_mad(r, 16, 0)` in `Addr::U32`.
#[test]
fn agx_uniform_const_row_fold_corners() {
    let corners: [(u32, &str, &str); 4] = [
        (0, "0ul", "0u"),
        ((1u32 << 28) - 1, "4294967280ul", "4294967280u"),
        (1u32 << 28, "0ul", "0xffffffffu"),
        (u32::MAX, "4294967280ul", "0xffffffffu"),
    ];
    for (r, want_wide, want_u32) in corners {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let seven = b.m.i32(7);
        let cbv = b.heap(0, seven, 13, 256);
        let row = b.m.i32(r);
        let c = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[cbv, row]);
        let cx = b.m.extract(0, c, 0);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, cx);
        b.m.terminate(0, Term::Ret);

        let wide = source(&print_with(&b, Options { addr: Addr::Wide, fast_bounds: true, agx_uniform: true, ..Options::DEFAULT }));
        let u32_src = source(&print_with(&b, Options { addr: Addr::U32, fast_bounds: true, agx_uniform: true, ..Options::DEFAULT }));
        assert!(wide.contains(&format!("vm_crow(vm_b, {want_wide})")), "Wide r={r:#x}:\n{wide}");
        assert!(u32_src.contains(&format!("vm_crow(vm_b, {want_u32})")), "U32 r={r:#x}:\n{u32_src}");
    }
}

/// A kernel's source limit is its [`Options`]: refused past a small one, and the offline one
/// is [`MAX_OFFLINE_SOURCE_BYTES`].
#[test]
fn options_carry_the_source_limit() {
    let b = nested_ifs(4);
    let small = Options { source_limit: 1024, ..Options::DEFAULT };
    // (refused printing the body, or else assembling the whole source)
    let e = with_options(small, || print(&b.m, [32, 1, 1], Some(32)))
        .and_then(|k| k.source(&layout(&k), MathMode::Safe))
        .unwrap_err();
    assert!(e.0.contains("source size limit"), "{e}");
    let k = print_with(&b, Options { source_limit: MAX_OFFLINE_SOURCE_BYTES, ..Options::DEFAULT });
    assert_eq!(k.options().source_limit, 32 << 20);
    source(&k);
    assert_eq!(print(&b.m, [32, 1, 1], None).unwrap().options(), Options::DEFAULT, "outside `with_options`");
    assert_eq!(
        Options::default(),
        Options {
            addr: Addr::Wide,
            source_limit: 8 << 20,
            rays: false,
            narrow64: false,
            lean: false,
            fast_bounds: false,
            bounds_v2: false,
            bounds_v3: false,
            tex_read: TexReadOpt::Off,
            bool_fold: false,
            typed_buf_cse: false,
            agx_uniform: false,
            agx_fp16_sat: crate::emit::AgxFp16SatOpt::Off,
            agx_vec_ballot: super::AgxVecBallotOpt::Off,
        }
    );
}

/// A heap entry at a computed index is read once in a block and named again in every block
/// that block dominates; blocks it does not dominate (the arms of a branch, their join) read
/// it themselves, where the module reads it: never before the branch.
#[test]
fn computed_heap_reads_are_named_again_where_dominated() {
    let mut b = B::new();
    let (then, other, join) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
    let tid = b.thread_x(0);
    let (undef, mask, align) = (b.m.undef(b.i32), b.m.i8(0xf), b.m.i32(4));
    let load = |b: &mut B, block: usize, index: V| {
        let srv = b.heap(block, index, 11, 0);
        let r = b.op(block, "rawBufferLoad.f32", b.res_ret, 139, &[srv, tid, undef, mask, align]);
        b.keep(block, r);
    };
    load(&mut b, 0, tid);
    let one = b.m.i32(1);
    let x = b.m.bin(0, Bin::Add, tid, one);
    let ten = b.m.i32(10);
    let c = b.m.cmp(0, pred::IULT, tid, ten);
    b.m.terminate(0, Term::CondBr(c, then, other));
    for arm in [then, other] {
        load(&mut b, arm, tid);
        load(&mut b, arm, x);
        load(&mut b, arm, x);
        b.m.terminate(arm, Term::Br(join));
    }
    load(&mut b, join, x);
    b.m.terminate(join, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let (V::Inst(t), V::Inst(x), V::Inst(c)) = (tid, x, c) else {
        unreachable!("instructions")
    };
    // view[tid]: read in the entry, named in both arms.
    let by_tid = cached_name(body, &format!("vm_heap_buf(res, v{t})"));
    assert_eq!(body.matches(&format!("VBuf vm_b = {by_tid};")).count(), 3, "{body}");
    assert!(declared_at_top(body, "VBuf", &by_tid), "{body}");
    // view[x]: once per arm (named again for the arm's second read) and once in the join.
    let reads = format!(" = vm_heap_buf(res, v{x});");
    assert_eq!(body.matches(&reads).count(), 3, "{body}");
    let guard = body.find(&format!("if (v{c})")).expect("the branch");
    assert!(body.find(&reads).unwrap() > guard, "read before the branch: {body}");
    let names: Vec<&str> = body
        .lines()
        .filter(|l| l.ends_with(&reads))
        .map(|l| &l[..l.len() - reads.len()])
        .collect();
    assert_eq!(body.matches(&format!("VBuf vm_b = {};", names[0])).count(), 2, "{body}");
    assert_eq!(body.matches(&format!("VBuf vm_b = {};", names[1])).count(), 2, "{body}");
    assert_eq!(body.matches(&format!("VBuf vm_b = {};", names[2])).count(), 1, "{body}");
    assert_eq!(body.matches("vm_heap_buf(res, ").count(), 4, "{body}");
}

/// Typed buffers, textures and samplers at a computed index share one entry address and one
/// width read per dominating block.
#[test]
fn computed_typed_texture_and_sampler_entries_are_read_once() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let undef = b.m.undef(b.i32);
    let typed = b.heap(0, tid, 10, 9);
    let dims = b.dims;
    for _ in 0..2 {
        let r = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[typed, tid, undef]);
        b.keep(0, r);
    }
    let zero = b.m.i32(0);
    let d = b.op(0, "getDimensions", dims, 72, &[typed, zero]);
    let w = b.m.extract(0, d, 0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, w);
    let image = b.heap(0, tid, 2, 0x409);
    let smp = b.heap_sampler(0, tid, false);
    let (fu, iu) = (b.m.undef(b.f32), b.m.undef(b.i32));
    let [x, y, _] = coords(&mut b);
    let lod = b.m.f32(0);
    for _ in 0..2 {
        let r = b.op(0, "sampleLevel.f32", b.res_ret, 62, &[image, smp, x, y, fu, fu, iu, iu, iu, lod]);
        b.keep(0, r);
    }
    b.m.terminate(0, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    let (e, sm) = (entry_of(body, "res", tid), entry_of(body, "smp", tid));
    let tex = format!("vm_tex<texture_buffer<float, access::read>>({e}, 0u)");
    let skip = cached_name(body, &format!("vm_skip({e}, 0u)"));
    let width = cached_name(body, &format!("{tex}.get_width() - {skip}"));
    assert_eq!(body.matches(&format!("vm_c < {width} ?")).count(), 2, "{body}");
    assert!(body.contains(&format!("_0 = {width};")), "the dimension names it: {body}");
    assert_eq!(body.matches(".get_width()").count(), 1, "{body}");
    assert_eq!(body.matches(&format!("sampler vm_s = vm_smp({sm}, 0u);")).count(), 2, "{body}");
    assert_eq!(body.matches(&format!("vm_smp_bias({sm}, 0u)")).count(), 2, "{body}");
    assert_eq!(body.matches(&format!("float vm_ml = vm_min_lod({e}, 0u);")).count(), 2, "{body}");
    assert_eq!(body.matches(" * 24ul;").count(), 2, "one address per heap: {body}");
    assert!(declared_at_top(body, "constant uchar*", &e), "{body}");
}

/// Top-of-function variables of one type share a declaration line, at most 16 a line.
#[test]
fn top_declarations_share_a_line_per_type() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let mut values = Vec::new();
    let mut acc = tid;
    for k in 0..40 {
        let k = b.m.i32(k);
        acc = b.m.bin(0, Bin::Add, acc, k);
        values.push(acc);
    }
    let next = b.m.new_block();
    b.m.terminate(0, Term::Br(next));
    let mut sum = tid;
    for &v in &values {
        sum = b.m.bin(next, Bin::Xor, sum, v);
    }
    let uav = b.binding(next, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(next, uav, tid, sum);
    b.m.terminate(next, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    for v in values.iter().chain([&tid]) {
        let V::Inst(i) = *v else { unreachable!() };
        assert!(declared_at_top(body, "uint", &format!("v{i}")), "v{i}: {body}");
    }
    let lines: Vec<&str> = body.lines().filter(|l| l.starts_with("uint v")).collect();
    assert_eq!(lines.len(), 3, "41 names, 16 a line: {body}");
    assert!(lines.iter().all(|l| l.matches(", ").count() < 16), "{body}");
}

/// A parallel copy, as statements in a row, against its meaning (every source read before
/// any target is written), for every copy of up to four variables from four variables or a
/// literal: no temporary unless a cycle needs one.
#[test]
fn parallel_copies_need_a_temporary_only_for_a_cycle() {
    use super::ops::sequential_copies;
    let copy = |t: &str, s: &str| (t.to_string(), "uint", s.to_string());
    let lines = |v: &[&str]| v.iter().map(|l| l.to_string()).collect::<Vec<_>>();
    assert_eq!(
        sequential_copies(vec![copy("v1", "v5"), copy("v2", "0x3u")]),
        (lines(&["v1 = v5;", "v2 = 0x3u;"]), false)
    );
    // A chain: `v2 = v1` reads `v1` before `v1 = v3` overwrites it.
    assert_eq!(
        sequential_copies(vec![copy("v1", "v3"), copy("v2", "v1")]),
        (lines(&["v2 = v1;", "v1 = v3;"]), false)
    );
    // A swap: one temporary.
    assert_eq!(
        sequential_copies(vec![copy("v1", "v2"), copy("v2", "v1")]),
        (lines(&["uint vm_p0 = v1;", "v1 = v2;", "v2 = vm_p0;"]), true)
    );
    assert_eq!(sequential_copies(vec![copy("v1", "v1")]), (Vec::new(), false), "onto itself");

    // Every map of v0..v3 to {v0..v3, a literal} (5^4), as an interpreter runs the lines.
    let names = ["v0", "v1", "v2", "v3"];
    for code in 0..5u32.pow(4) {
        let sources: Vec<&str> = (0..4)
            .map(|k| match code / 5u32.pow(k) % 5 {
                4 => "0x63u",
                n => names[n as usize],
            })
            .collect();
        let copies = (0..4).map(|k| copy(names[k], sources[k])).collect::<Vec<_>>();
        let (run, scoped) = sequential_copies(copies);
        let mut env: std::collections::HashMap<String, u32> =
            names.iter().enumerate().map(|(k, n)| (n.to_string(), 10 + k as u32)).collect();
        let read = |env: &std::collections::HashMap<String, u32>, s: &str| -> u32 {
            if s == "0x63u" { 99 } else { env[s] }
        };
        let want: Vec<u32> = sources.iter().map(|s| read(&env, s)).collect();
        for l in &run {
            let l = l.strip_prefix("uint ").unwrap_or(l);
            let (t, s) = l.strip_suffix(';').unwrap().split_once(" = ").unwrap();
            let v = read(&env, s);
            env.insert(t.to_string(), v);
        }
        let got: Vec<u32> = names.iter().map(|n| env[*n]).collect();
        assert_eq!(got, want, "{sources:?}: {run:?}");
        // A temporary only when some copies form a cycle of two or more.
        let cyclic = (0..4).any(|start| {
            let mut at = start;
            for _ in 0..4 {
                match names.iter().position(|n| *n == sources[at]) {
                    Some(next) if next != at => at = next,
                    _ => return false,
                }
                if at == start {
                    return true;
                }
            }
            false
        });
        assert_eq!(scoped, cyclic, "{sources:?}: {run:?}");
    }
}

/// A swap on a loop's back edge keeps one temporary; the copies of the entry edge none.
#[test]
fn a_back_edge_swap_keeps_one_temporary() {
    let mut b = B::new();
    let i32 = b.i32;
    let (h, exit) = (b.m.new_block(), b.m.new_block());
    let tid = b.thread_x(0);
    b.m.terminate(0, Term::Br(h));
    let (x, y, n) = (b.m.phi(h, i32), b.m.phi(h, i32), b.m.phi(h, i32));
    let one = b.m.i32(1);
    let next = b.m.bin(h, Bin::Add, n, one);
    let more = b.m.cmp(h, pred::IULT, next, tid);
    b.m.terminate(h, Term::CondBr(more, h, exit));
    let (two, three, zero) = (b.m.i32(2), b.m.i32(3), b.m.i32(0));
    b.m.set_phi(x, vec![(two, 0), (y, h)]);
    b.m.set_phi(y, vec![(three, 0), (x, h)]);
    b.m.set_phi(n, vec![(zero, 0), (next, h)]);
    let sum = b.m.bin(exit, Bin::Add, x, y);
    let uav = b.binding(exit, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(exit, uav, tid, sum);
    b.m.terminate(exit, Term::Ret);
    let s = source(&b.print());
    let [V::Inst(x), V::Inst(y), V::Inst(n)] = [x, y, n] else { unreachable!() };
    assert_eq!(s.matches("vm_p0").count(), 2, "one temporary, read once: {s}");
    assert!(!s.contains("vm_p1"), "{s}");
    assert!(s.contains(&format!("uint vm_p0 = v{x};\nv{x} = v{y};\nv{y} = vm_p0;")), "{s}");
    assert!(s.contains(&format!("v{x} = 0x2u;\nv{y} = 0x3u;\nv{n} = 0x0u;")), "{s}");
}

/// A loop in a kernel past the nesting bound: its back edge goes to a state after the loop's
/// last block (so an iteration starts with every lane), which goes on to the header; the
/// exit comes after both.
#[test]
fn deep_loops_print_back_states() {
    let depth = super::ops::MAX_PRINT_DEPTH + 8;
    let mut b = B::new();
    let i32 = b.i32;
    let tid = b.thread_x(0);
    let h = b.m.new_block();
    b.m.terminate(0, Term::Br(h));
    let i = b.m.phi(h, i32);
    let mut at = h;
    let mut joins = Vec::new();
    for k in 0..depth {
        let (deeper, other, join) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        let k = b.m.i32(k as u32);
        let c = b.m.cmp(at, pred::NE, i, k);
        b.m.terminate(at, Term::CondBr(c, deeper, other));
        b.m.terminate(other, Term::Br(join));
        joins.push(join);
        at = deeper;
    }
    for &join in joins.iter().rev() {
        b.m.terminate(at, Term::Br(join));
        at = join;
    }
    let one = b.m.i32(1);
    let next = b.m.bin(at, Bin::Add, i, one);
    let more = b.m.cmp(at, pred::IULT, next, tid);
    let exit = b.m.new_block();
    b.m.terminate(at, Term::CondBr(more, h, exit));
    let zero = b.m.i32(0);
    b.m.set_phi(i, vec![(zero, 0), (next, at)]);
    let uav = b.binding(exit, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(exit, uav, tid, next);
    b.m.terminate(exit, Term::Ret);
    let s = source(&b.print());
    let body = kernel_body(&s);
    // The entry is state 0, the header 1, the loop's blocks up to 1 + 3 * depth, its back
    // state next, then the exit.
    let back = 2 + 3 * depth;
    assert!(body.contains(&format!("\ncase {back}u: vm_bb = 1u; break;\n")), "{body}");
    assert_eq!(body.matches("vm_bb = 1u;").count(), 2, "the entry edge and the back state");
    let V::Inst(iv) = i else { unreachable!() };
    let V::Inst(nv) = next else { unreachable!() };
    assert!(body.contains(&format!("v{iv} = v{nv};\nvm_bb = {back}u;\n}} else {{\nvm_bb = {}u;\n}}", back + 1)), "{body}");
    assert!(body.contains(&format!("\ncase {}u: {{\n", back + 1)), "the exit: {body}");
    assert!(body.contains("simd_min(vm_bb)"), "{body}");
    assert!(brace_depth(&s) < 8, "{}", brace_depth(&s));
}

// ---- W12-201: 64-bit integers by their halves (`Options::narrow64`) ----

/// The guest's `v_lshrrev_b64` of a pair, its magic-number `mulhi` and a ballot, as the
/// lowering writes them; `keep` reads one `i64` (a zext) as a whole value.
fn halves_module(keep: bool) -> B {
    let mut b = B::new();
    let (i32, four) = (b.i32, b.four);
    let i64 = b.m.int(64);
    let tid = b.thread_x(0);
    let one = b.m.i32(1);
    let next = b.m.bin(0, Bin::Add, tid, one);
    // (zext(next) << 32 | zext(tid)) >> (8 & 63), read as trunc and trunc(>> 32).
    let lo = b.m.cast(0, Cast::ZExt, tid, i64);
    let hi = b.m.cast(0, Cast::ZExt, next, i64);
    let k32 = b.m.int_const(i64, 32);
    let hi = b.m.bin(0, Bin::Shl, hi, k32);
    let pair = b.m.bin(0, Bin::Or, lo, hi);
    let (eight, mask) = (b.m.i32(8), b.m.i32(63));
    let amount = b.m.bin(0, Bin::And, eight, mask);
    let amount = b.m.cast(0, Cast::ZExt, amount, i64);
    let shifted = b.m.bin(0, Bin::LShr, pair, amount);
    let low = b.m.cast(0, Cast::Trunc, shifted, i32);
    let up = b.m.bin(0, Bin::LShr, shifted, k32);
    let high = b.m.cast(0, Cast::Trunc, up, i32);
    // uint(ulong(tid) * 0x38e38e39 >> 33): tid / 9.
    let magic = b.m.int_const(i64, 0x38e3_8e39);
    let product = b.m.bin(0, Bin::Mul, lo, magic);
    let k33 = b.m.int_const(i64, 33);
    let quotient = b.m.bin(0, Bin::LShr, product, k33);
    let quotient = b.m.cast(0, Cast::Trunc, quotient, i32);
    let three = b.m.i32(3);
    let odd = b.m.cmp(0, pred::IUGT, tid, three);
    let mask = b.op(0, "waveActiveBallot", four, 116, &[odd]);
    let (mlo, mhi) = (b.m.extract(0, mask, 0), b.m.extract(0, mask, 1));
    let mut sum = low;
    for v in [high, quotient, mlo, mhi] {
        sum = b.m.bin(0, Bin::Add, sum, v);
    }
    if keep {
        let c = b.m.cmp(0, pred::IUGT, tid, three);
        let seven = b.m.int_const(i64, 7);
        let l = b.m.select(0, c, seven, lo);
        let l = b.m.cast(0, Cast::Trunc, l, i32);
        sum = b.m.bin(0, Bin::Add, sum, l);
    }
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, sum);
    b.m.terminate(0, Term::Ret);
    b
}

const NARROW: Options = Options { narrow64: true, ..U32 };

#[test]
fn narrow64_prints_halves_and_no_ulong() {
    let b = halves_module(false);
    let s = source(&print_with(&b, NARROW));
    let body = kernel_body(&s);
    let words = |w: &str| body.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').filter(|t| *t == w).count();
    assert_eq!(words("ulong") + words("long"), 0, "{body}");
    for want in ["mulhi(", "= uint(simd_vote::vote_t(simd_ballot(", "_1 = 0u;"] {
        assert!(body.contains(want), "{want}:\n{body}");
    }
    // Off, the same module keeps its `ulong`s and its 64-bit ballot.
    let wide = source(&print_with(&b, U32));
    assert!(kernel_body(&wide).contains("const ulong"), "{wide}");
    assert!(kernel_body(&wide).contains("{ ulong vm_m = ulong(simd_vote::vote_t(simd_ballot("), "{wide}");
}

/// An `i64` read as a whole value (here by a select) is still printed; the rest go.
#[test]
fn narrow64_keeps_an_i64_read_whole() {
    let s = source(&print_with(&halves_module(true), NARROW));
    let body = kernel_body(&s);
    let wide: Vec<_> = body.lines().filter(|l| l.contains("ulong")).collect();
    assert_eq!(wide.len(), 2, "the zext and the select only:\n{body}");
    assert!(wide[0].starts_with("const ulong") && wide[0].ends_with(" = ulong(v0);"), "{body}");
    assert!(wide[1].contains("select("), "{body}");
}

/// The printed halves are the 64-bit forms' (`thread_x` is `v0`, `tid + 1` is `v1`), and they
/// evaluate to the 64-bit results over a sample of the `u32` range.
#[test]
fn narrow64_halves_match_the_64_bit_forms() {
    let s = source(&print_with(&halves_module(false), NARROW));
    let body = kernel_body(&s);
    for want in [" = ((v0 >> 8u) | (v1 << 24u));", " = (v1 >> 8u);", " = (mulhi(v0, 0x38e38e39u) >> 1u);"] {
        assert!(body.contains(want), "{want}:\n{body}");
    }
    for tid in [0u32, 1, 8, 9, 10, 0xff, 1 << 20, u32::MAX - 1, u32::MAX] {
        let next = tid.wrapping_add(1);
        let pair = u64::from(tid) | (u64::from(next) << 32);
        assert_eq!((tid >> 8) | (next << 24), (pair >> 8) as u32);
        assert_eq!(next >> 8, ((pair >> 8) >> 32) as u32);
        let mulhi = ((u64::from(tid) * 0x38e3_8e39) >> 32) as u32;
        assert_eq!(mulhi >> 1, ((u64::from(tid) * 0x38e3_8e39) >> 33) as u32);
    }
}

/// A 1,031-instruction `x = x << 32 | zext(tid)` chain: read whole at its end (a select), every
/// link is printed; read only by a `trunc`, none is, and the `trunc` prints as its low half.
#[test]
fn narrow64_chain_is_kept_whole_or_not_at_all() {
    for whole in [true, false] {
        let mut b = B::new();
        let i32 = b.i32;
        let i64 = b.m.int(64);
        let tid = b.thread_x(0);
        let k32 = b.m.int_const(i64, 32);
        let leaf = b.m.cast(0, Cast::ZExt, tid, i64);
        let mut x = leaf;
        for _ in 0..515 {
            let shl = b.m.bin(0, Bin::Shl, x, k32);
            x = b.m.bin(0, Bin::Or, shl, leaf);
        }
        let x = if whole {
            let three = b.m.i32(3);
            let c = b.m.cmp(0, pred::IUGT, tid, three);
            let seven = b.m.int_const(i64, 7);
            b.m.select(0, c, seven, x)
        } else {
            x
        };
        let low = b.m.cast(0, Cast::Trunc, x, i32);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, low);
        b.m.terminate(0, Term::Ret);
        let s = source(&print_with(&b, NARROW));
        let body = kernel_body(&s);
        let wide = body.lines().filter(|l| l.contains("ulong")).count();
        if whole {
            assert_eq!(wide, 1 + 2 * 515 + 1, "the zext, every link and the select:\n{body}");
        } else {
            assert_eq!(wide, 0, "{body}");
            assert!(body.contains(" = v0;"), "the trunc prints as the low half:\n{body}");
        }
    }
}

// ---- W12-242: fast-bounds constant buffer rows ----

/// The kernel of `constant_buffer_loads_vectorize_all_sources` with a root CBV and a heap CBV
/// read at row 0 and row 5.
fn rows_kernel() -> B {
    let mut b = B::new();
    let cbv = b.binding(0, crate::emit::ROOT_CBV_SPACE, 3, 2, 13, 256);
    let row = b.m.i32(0);
    let r = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[cbv, row]);
    let heap_index = b.m.i32(7);
    let heap = b.heap(0, heap_index, 13, 256);
    let five = b.m.i32(5);
    let heap_r = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[heap, five]);
    let x = b.m.extract(0, r, 0);
    let y = b.m.extract(0, heap_r, 3);
    let sum = b.m.bin(0, Bin::Add, x, y);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 1, 1, 11 | 0x1000, 0);
    b.store(0, uav, row, sum);
    b.m.terminate(0, Term::Ret);
    b
}

/// `fast_bounds` (W12-242) changes exactly two things in a kernel's source, in every addressing
/// and layout: each row read calls `vm_crow` in place of `vm_cld4` (a call as long), and the row
/// helper of `addr` follows the buffer helpers. Off, the source is the one printed without the
/// field.
#[test]
fn fast_bounds_rows_change_only_the_row_reads_and_add_the_helper() {
    let b = rows_kernel();
    for addr in [Addr::Wide, Addr::U32] {
        for lean in [false, true] {
            let off = Options { addr, lean, ..Options::DEFAULT };
            let plain = source(&print_with(&b, off));
            let fast = source(&print_with(&b, Options { fast_bounds: true, ..off }));
            assert!(!plain.contains("vm_crow") && !plain.contains("vm_row_zero"), "{plain}");
            let call = if addr == Addr::U32 { "(vm_b, vm_o);" } else { "(vm_b, ulong(vm_o));" };
            assert_eq!(plain.matches(&format!("uint4 vm_v = vm_cld4{call}")).count(), 2, "{plain}");
            assert_eq!(fast.matches(&format!("uint4 vm_v = vm_crow{call}")).count(), 2, "{fast}");
            let rows = super::fast_bounds::rows(addr);
            assert_eq!(fast.matches(rows).count(), 1, "{addr:?} {lean}");
            // Taking the helper out and the reads back gives the plain source, byte for byte.
            let back = fast.replacen(rows, "", 1).replace("uint4 vm_v = vm_crow(", "uint4 vm_v = vm_cld4(");
            assert_eq!(back, plain, "{addr:?} {lean}");
            // The helper sits after the buffer helpers (lean: before the prelude's tail; plain:
            // after the whole prelude), before the defines.
            let at = fast.find(rows).unwrap();
            assert!(fast[..at].contains("static inline void vm_st2("), "{addr:?} {lean}");
            assert_eq!(fast[at..].contains("static inline uint vm_cas("), lean, "{addr:?} {lean}");
            assert!(fast[at..].contains("#define VM_CBV_3 "), "{addr:?} {lean}");
        }
    }
    let user_data = {
        let mut b = B::new();
        let ud = b.binding(0, 0, 0, 2, 13, 16);
        let row = b.m.i32(0);
        let r = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[ud, row]);
        let x = b.m.extract(0, r, 0);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 1, 1, 11 | 0x1000, 0);
        b.store(0, uav, row, x);
        b.m.terminate(0, Term::Ret);
        b
    };
    let fast = source(&print_with(&user_data, Options { fast_bounds: true, ..Options::DEFAULT }));
    assert!(fast.contains("uint4 vm_v = uint4(*(constant packed_uint4*)(top + VM_UD_OFF + vm_o));"), "{fast}");
    assert!(!kernel_body(&fast).contains("vm_crow"), "user data reads keep their form");
}

/// The row helpers, modelled operation for operation, read what `vm_cld4` (plain and lean, the
/// same reads) reads for every view whose size leaves no whole dword past its whole rows
/// (`size & 12 == 0`, every D3D12 constant buffer view) and every offset the printer forms: a
/// row at `r * 16` (wrapping in 32 bits with wide offsets; 0xffffffff past 2^28 rows with 32-bit
/// ones), a root view unbounded. `scripts/formal/dmsl_fast_bounds/check.py` proves the same
/// for all sizes and offsets.
#[test]
fn fast_bounds_rows_read_what_vm_cld4_reads() {
    // Each dword of the row: inside (`Some(k)`, dword k) or 0 (`None`).
    fn cld4_wide(size: u64, off: u64) -> [Option<u64>; 4] {
        let fits = |n: u64| size >= n && off <= size - n;
        if fits(16) {
            return [0, 1, 2, 3].map(Some);
        }
        if off >= size {
            return [None; 4];
        }
        let rem = size - off;
        [rem >= 4, rem >= 8, rem >= 12, false].map(|inside| inside.then_some(()))
            .into_iter().enumerate().map(|(k, d)| d.map(|()| k as u64)).collect::<Vec<_>>().try_into().unwrap()
    }
    fn crow_wide(size: u64, off: u64) -> [Option<u64>; 4] {
        if off < (size & !15) { [0, 1, 2, 3].map(Some) } else { [None; 4] }
    }
    fn bfits(full: bool, size: u32, off: u32, n: u32) -> bool {
        if full { off <= u32::MAX - (n - 1) } else { size >= n && off <= size - n }
    }
    fn cld4_u32(full: bool, size: u32, off: u32) -> [Option<u64>; 4] {
        if bfits(full, size, off, 16) {
            return [0, 1, 2, 3].map(Some);
        }
        [4, 8, 12].map(|n| bfits(full, size, off, n)).into_iter().chain([false]).enumerate()
            .map(|(k, inside)| inside.then_some(k as u64)).collect::<Vec<_>>().try_into().unwrap()
    }
    fn crow_u32(full: bool, size: u32, off: u32) -> [Option<u64>; 4] {
        let lim = if full { 0xffff_fff1 } else { size & !15 };
        if off < lim { [0, 1, 2, 3].map(Some) } else { [None; 4] }
    }
    let rows = (0u64..64).chain([(1 << 24) - 1, 1 << 24, (1 << 28) - 2, (1 << 28) - 1, 1 << 28, (1 << 28) + 1, u32::MAX as u64]);
    let mut sizes: Vec<u32> = (0..2048).filter(|s| s & 12 == 0).collect();
    sizes.extend([0xffff_ff00, 0xffff_fff0, 0xffff_fff1, 0xffff_fff3, 0x1000_0000, 0x1000_0003]);
    for row in rows {
        let wide_off = (row as u32).wrapping_mul(16) as u64;
        let u32_off = if row >> 28 != 0 { u32::MAX } else { row as u32 * 16 };
        assert_eq!(crow_wide(!0, wide_off), cld4_wide(!0, wide_off), "root {row}");
        assert_eq!(crow_u32(true, u32::MAX, u32_off), cld4_u32(true, u32::MAX, u32_off), "root {row}");
        for &size in &sizes {
            assert_eq!(crow_wide(size as u64, wide_off), cld4_wide(size as u64, wide_off), "{size} {row}");
            assert_eq!(crow_u32(false, size, u32_off), cld4_u32(false, size, u32_off), "{size} {row}");
        }
    }
    // A ragged view (no D3D12 size) reads its last part row as 0, where `vm_cld4` keeps its dwords.
    assert!(super::fast_bounds_ragged(20) && !super::fast_bounds_ragged(256) && !super::fast_bounds_ragged(19));
    assert_ne!(crow_u32(false, 20, 16), cld4_u32(false, 20, 16));
}

/// The lever's reading: `1` or `on`, trimmed (the GPU backend's and the launcher's).
#[test]
fn the_fast_bounds_lever_takes_one_and_on() {
    for on in ["1", " 1", "on", " on\n"] {
        assert!(super::fast_bounds_lever_on(Some(on)), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("ON"), Some("01"), Some("2")] {
        assert!(!super::fast_bounds_lever_on(off), "{off:?}");
    }
}

/// W12-250: `bounds_v2` lever parsing, Rank #1 dominated guard + const-offset diamond collapse,
/// Rank #2 root zero-check elision & single-`rem` vector helpers, and Rank #3 coalescing.
#[test]
fn bounds_v2_lever_and_ranks_1_2_3() {
    for on in ["1", " 1", "on", " on\n"] {
        assert!(super::bounds_v2_lever_on(Some(on)), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("ON"), Some("01"), Some("2")] {
        assert!(!super::bounds_v2_lever_on(off), "{off:?}");
    }

    // Build a compute module exercising:
    // 1) Root SRV with provably non-wrapping offset (x << 2) -> vm_ld_nw
    // 2) Root SRV with potentially wrapping offset (x + 1) -> stays vm_ld
    // 3) Constant-offset 16-byte VRL diamond -> collapsed to single vm_ld4_v2 (no getDimensions)
    // 4) Dynamic-offset 16-byte VRL diamond -> fast arm prints unchecked packed_uint4
    // 5) Two consecutive heap raw loads sharing (buf, base) -> coalesced behind one vm_bg0 guard
    let mut b = B::new();
    let (i32t, f32t, void, res_ret, dims_ty) = (b.i32, b.f32, b.void, b.res_ret, b.dims);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);

    let zero_c = b.m.i32(0);
    let tid = b.op(0, "threadId.i32", i32t, 93, &[zero_c]);
    let two = b.m.i32(2);
    let one = b.m.i32(1);
    let shl2 = b.m.bin(0, Bin::Shl, tid, two);
    let add1 = b.m.bin(0, Bin::Add, tid, one);

    // Root SRV 0: provably aligned (shl2) and potentially wrapping (add1).
    let root_srv = b.binding(0, crate::emit::ROOT_CBV_SPACE, 0, 0, 11, 0);
    let m1 = b.m.i8(1);
    let r_nw = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[root_srv, shl2, undef, m1, align]);
    let v_nw = b.m.extract(0, r_nw, 0);
    let r_wrap = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[root_srv, add1, undef, m1, align]);
    let v_wrap = b.m.extract(0, r_wrap, 0);

    // Heap SRV 1: two consecutive loads at base + 0 and base + 16 (Rank #3 coalescing).
    let idx1 = b.m.i32(1);
    let heap_srv = b.heap(0, idx1, 11, 0);
    let mf = b.m.i8(0xf);
    let off16 = b.m.i32(16);
    let base16 = b.m.bin(0, Bin::Add, shl2, off16);
    let c0 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, shl2, undef, mf, align]);
    let c0_0 = b.m.extract(0, c0, 0);
    let c1 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, base16, undef, mf, align]);
    let c1_0 = b.m.extract(0, c1, 0);

    // Rank #1b: constant-offset 16-byte VRL diamond at offset 32.
    let c32 = b.m.i32(32);
    let c16 = b.m.i32(16);
    let d_dims = b.op(0, "getDimensions", dims_ty, 72, &[heap_srv, undef]);
    let d_sz = b.m.extract(0, d_dims, 0);
    let d_room = b.m.cmp(0, pred::IUGE, d_sz, c16);
    let d_last = b.m.bin(0, Bin::Sub, d_sz, c16);
    let d_in = b.m.cmp(0, pred::IULE, c32, d_last);
    let d_held = b.m.bin(0, Bin::And, d_room, d_in);
    let fast_bb = b.m.new_block();
    let slow_bb = b.m.new_block();
    let join_bb = b.m.new_block();
    b.m.terminate(0, Term::CondBr(d_held, fast_bb, slow_bb));

    let fl = b.op(fast_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, c32, undef, mf, align]);
    let fl0 = b.m.extract(fast_bb, fl, 0);
    let fl1 = b.m.extract(fast_bb, fl, 1);
    b.m.terminate(fast_bb, Term::Br(join_bb));

    let mut sl_vals = Vec::new();
    for k in 0..4u32 {
        let ok = b.m.i32(32 + 4 * k);
        let sl = b.op(slow_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, ok, undef, m1, align]);
        sl_vals.push(b.m.extract(slow_bb, sl, 0));
    }
    b.m.terminate(slow_bb, Term::Br(join_bb));

    let phi0 = b.m.phi(join_bb, f32t);
    b.m.set_phi(phi0, vec![(fl0, fast_bb), (sl_vals[0], slow_bb)]);
    let phi1 = b.m.phi(join_bb, f32t);
    b.m.set_phi(phi1, vec![(fl1, fast_bb), (sl_vals[1], slow_bb)]);

    // Rank #1a: dynamic-offset 16-byte VRL diamond in join_bb.
    let d2_dims = b.op(join_bb, "getDimensions", dims_ty, 72, &[heap_srv, undef]);
    let d2_sz = b.m.extract(join_bb, d2_dims, 0);
    let d2_room = b.m.cmp(join_bb, pred::IUGE, d2_sz, c16);
    let d2_last = b.m.bin(join_bb, Bin::Sub, d2_sz, c16);
    let d2_in = b.m.cmp(join_bb, pred::IULE, shl2, d2_last);
    let d2_held = b.m.bin(join_bb, Bin::And, d2_room, d2_in);
    let dfast = b.m.new_block();
    let dslow = b.m.new_block();
    let djoin = b.m.new_block();
    b.m.terminate(join_bb, Term::CondBr(d2_held, dfast, dslow));

    let dfl = b.op(dfast, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, shl2, undef, mf, align]);
    let dfl0 = b.m.extract(dfast, dfl, 0);
    b.m.terminate(dfast, Term::Br(djoin));

    let dsl = b.op(dslow, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, shl2, undef, m1, align]);
    let dsl0 = b.m.extract(dslow, dsl, 0);
    b.m.terminate(dslow, Term::Br(djoin));

    let dphi = b.m.phi(djoin, f32t);
    b.m.set_phi(dphi, vec![(dfl0, dfast), (dsl0, dslow)]);

    // Store combined values to heap UAV 2 so nothing is dead.
    let idx2 = b.m.i32(2);
    let uav = b.heap(djoin, idx2, 11 | 0x1000, 0);
    let f_sum = b.m.bin(djoin, Bin::Add, phi0, phi1);
    let f_sum = b.m.bin(djoin, Bin::Add, f_sum, dphi);
    let f_sum = b.m.bin(djoin, Bin::Add, f_sum, c0_0);
    let f_sum = b.m.bin(djoin, Bin::Add, f_sum, c1_0);
    let i_sum = b.m.cast(djoin, Cast::Bitcast, f_sum, i32t);
    let i_sum = b.m.bin(djoin, Bin::Add, i_sum, v_nw);
    let i_sum = b.m.bin(djoin, Bin::Add, i_sum, v_wrap);
    let zero = b.m.i32(0);
    b.op(djoin, "rawBufferStore.i32", void, 140, &[uav, zero, undef, i_sum, undef, undef, undef, m1, align]);
    b.m.terminate(djoin, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        let off = Options { addr, lean: true, fast_bounds: true, bounds_v2: false, ..Options::DEFAULT };
        let on = Options { bounds_v2: true, ..off };
        let s_off = source(&print_with(&b, off));
        let s_on = source(&print_with(&b, on));
        assert!(!s_off.contains("vm_ld4_v2"), "off must not emit bounds_v2 helpers");
        assert!(s_on.contains("vm_ld4_v2("), "{addr:?}: collapsed const diamond uses vm_ld4_v2:\n{s_on}");
        assert!(s_on.contains("vm_ld_nw(VM_SRV_0,"), "{addr:?}: aligned root SRV uses vm_ld_nw:\n{s_on}");
        if addr == Addr::U32 {
            // Potentially wrapping `tid + 1` must NOT use `vm_ld_nw` in U32 mode.
            assert!(s_on.contains("vm_ld(VM_SRV_0,"), "U32 wrapping root SRV must keep vm_ld:\n{s_on}");
        }
        assert!(s_on.contains("*(device const packed_uint4*)(vm_b.p + vm_o)"), "{addr:?}: guarded fast arm & coalesced run use unchecked packed_uint4:\n{s_on}");
        assert!(s_on.contains("vm_bg0"), "{addr:?}: coalesced run emits vm_bg0 guard:\n{s_on}");
        if addr == Addr::U32 {
            assert!(
                s_on.contains("vm_bg0 = vm_co < vm_cb.size && vm_cb.size - vm_co >= 32u;"),
                "U32 coalescing guard must use subtraction form (no wrapping add):\n{s_on}"
            );
        }
    }
}

/// P1-2 regression (W12-250b): coalescing guard `vm_bg<n>` must never collide with `threadgroup`
/// or `constant` globals `vm_g<g>`, in both standard and lean layouts.
#[test]
fn bounds_v2_coalesce_guard_no_global_name_collision() {
    for addr in [Addr::U32, Addr::Wide] {
        for lean in [false, true] {
            let mut b = B::new();
            let (i32t, res_ret) = (b.i32, b.res_ret);
            let arr = b.m.array(64, i32t);
            let lds = b.m.global("lds", arr, 3);
            let cvals = [b.m.i32(1), b.m.i32(2), b.m.i32(3), b.m.i32(4)];
            let carr = b.m.array(4, i32t);
            let cinit = b.m.aggregate(carr, &cvals);
            let lut = b.m.constant_global("lut", cinit);
            let tid = b.thread_x(0);
            let slot = b.m.element(0, lds, tid);
            b.m.store(0, slot, tid);
            let cslot = b.m.element(0, lut, tid);
            let cval = b.m.load(0, cslot);
            let undef = b.m.undef(i32t);
            let align = b.m.i32(4);
            let two = b.m.i32(2);
            let shl2 = b.m.bin(0, Bin::Shl, tid, two);
            let idx1 = b.m.i32(1);
            let heap_srv = b.heap(0, idx1, 11, 0);
            let mf = b.m.i8(0xf);
            let off16 = b.m.i32(16);
            let base16 = b.m.bin(0, Bin::Add, shl2, off16);
            let c0 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, shl2, undef, mf, align]);
            let c1 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, base16, undef, mf, align]);
            b.keep(0, c0);
            b.keep(0, c1);
            let back = b.m.load(0, slot);
            let sum = b.m.bin(0, Bin::Add, back, cval);
            let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
            b.store(0, uav, tid, sum);
            b.m.terminate(0, Term::Ret);

            let on = Options { addr, lean, bounds_v2: true, ..Options::DEFAULT };
            let s = source(&print_with(&b, on));
            assert!(s.contains("threadgroup uint vm_g0[64];"), "{addr:?} lean={lean}:\n{s}");
            assert!(s.contains("constant uint vm_g1[4] ="), "{addr:?} lean={lean}:\n{s}");
            assert!(!s.contains("bool vm_g0"), "{addr:?} lean={lean}: guard must not collide with vm_g0:\n{s}");
            let decl = if lean { "bool vm_bg0{};" } else { "bool vm_bg0;" };
            assert!(s.contains(decl), "{addr:?} lean={lean}: guard must declare `{decl}`:\n{s}");
            assert!(s.contains("if (vm_bg0) {"), "{addr:?} lean={lean}: coalesced run must branch on vm_bg0:\n{s}");
        }
    }
}

/// P2 mutant-kill regression (W12-250b): kills mutants C (`offset_in_guard` dropping width) and
/// E (`GuardFact` recorded on `false_bb` instead of `true_bb`).
#[test]
fn bounds_v2_guard_width_and_arm_polarity() {
    use crate::emit::bitcode::pred;
    let mut b = B::new();
    let (i32t, res_ret) = (b.i32, b.res_ret);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let dims = b.m.named_struct("dx.types.Dimensions", vec![i32t, i32t, i32t, i32t]);
    let tid = b.thread_x(0);
    let c16 = b.m.i32(16);
    let idx = b.m.i32(1);
    let h = b.heap(0, idx, 11, 0);
    let d = b.op(0, "getDimensions", dims, 72, &[h, undef]);
    let size = b.m.extract(0, d, 0);
    let room = b.m.cmp(0, pred::IUGE, size, c16);
    let last = b.m.bin(0, Bin::Sub, size, c16);
    let inside = b.m.cmp(0, pred::IULE, tid, last);
    let held = b.m.bin(0, Bin::And, room, inside);
    let (true_bb, false_bb, join_bb) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
    b.m.terminate(0, Term::CondBr(held, true_bb, false_bb));

    let mf = b.m.i8(0xf);
    // In true_bb:
    //   1) load at `tid` (delta=0, width=16 <= span=16): MUST be unchecked packed_uint4*.
    //   2) load at `tid + 16` (delta=16, width=16 -> rel+width=32 > span=16): MUST stay checked vm_ld4_v2!
    let tid16 = b.m.bin(true_bb, Bin::Add, tid, c16);
    let t_in = b.op(true_bb, "rawBufferLoad.f32", res_ret, 139, &[h, tid, undef, mf, align]);
    let t_oob = b.op(true_bb, "rawBufferLoad.f32", res_ret, 139, &[h, tid16, undef, mf, align]);
    b.keep(true_bb, t_in);
    b.keep(true_bb, t_oob);
    b.m.terminate(true_bb, Term::Br(join_bb));

    // In false_bb: load at `tid` (guard is FALSE here!): MUST stay checked vm_ld4_v2!
    let f_load = b.op(false_bb, "rawBufferLoad.f32", res_ret, 139, &[h, tid, undef, mf, align]);
    b.keep(false_bb, f_load);
    b.m.terminate(false_bb, Term::Br(join_bb));
    b.m.terminate(join_bb, Term::Ret);

    let on = Options { addr: Addr::U32, lean: false, fast_bounds: true, bounds_v2: true, ..Options::DEFAULT };
    let s = source(&print_with(&b, on));
    let body = &s[s.find("kernel void").expect("entry")..];
    let else_pos = body.find("} else {").expect("if/else arms");
    let true_arm = &body[..else_pos];
    let false_arm = &body[else_pos..];

    // True arm: exactly 1 unchecked load (`tid`) and 1 checked load (`tid + 16`).
    assert_eq!(
        true_arm.matches("*(device const packed_uint4*)").count(),
        1,
        "true_bb must emit exactly 1 unchecked load (tid) and keep tid+16 checked:\n{true_arm}"
    );
    assert_eq!(
        true_arm.matches("vm_ld4_v2(").count(),
        1,
        "true_bb must keep tid+16 checked via vm_ld4_v2:\n{true_arm}"
    );
    // False arm: 0 unchecked loads, 1 checked load.
    assert_eq!(
        false_arm.matches("*(device const packed_uint4*)").count(),
        0,
        "false_bb must NEVER emit unchecked loads:\n{false_arm}"
    );
    assert_eq!(
        false_arm.matches("vm_ld4_v2(").count(),
        1,
        "false_bb must keep checked vm_ld4_v2:\n{false_arm}"
    );
}

/// P1-1 regression (W12-304): when a coalesced run's `r.base` is `BaseKey::Inst(bi)` defined in a
/// dominating block and only referenced in that dominating block by derived offset adds, `bi` must
/// be added to `non_local_insts` so `v<bi>` is hoisted out of block scope and stays in scope where
/// `vm_bg<n>` reads it.
#[test]
fn bounds_v2_coalesce_cross_block_base_is_hoisted_out_of_block_scope() {
    use crate::emit::bitcode::pred;
    for addr in [Addr::U32, Addr::Wide] {
        for lean in [false, true] {
            let mut b = B::new();
            let (i32t, res_ret) = (b.i32, b.res_ret);
            let undef = b.m.undef(i32t);
            let align = b.m.i32(4);
            let zero = b.m.i32(0);
            let one = b.m.i32(1);
            let two = b.m.i32(2);
            let off4 = b.m.i32(4);
            let off20 = b.m.i32(20);
            let mf = b.m.i8(0xf);
            let tid = b.thread_x(0);
            let heap_srv = b.heap(0, one, 11, 0);
            let c0 = b.m.cmp(0, pred::NE, tid, zero);

            let (dom_bb, use_bb, exit_bb) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
            b.m.terminate(0, Term::CondBr(c0, dom_bb, exit_bb));

            // `dom_bb` is a loop body (`dom_bb -> dom_bb` backedge) whose lexical `{ ... }` closes
            // before `use_bb` in both plain and lean layouts. `base` is defined in `dom_bb` and
            // only used in `dom_bb` (by `o0` and `o1`).
            let base = b.m.bin(dom_bb, Bin::Shl, tid, two);
            let V::Inst(base_id) = base else { unreachable!() };
            let o0 = b.m.bin(dom_bb, Bin::Add, base, off4);
            let o1 = b.m.bin(dom_bb, Bin::Add, base, off20);
            let c1 = b.m.cmp(dom_bb, pred::NE, tid, one);
            b.m.terminate(dom_bb, Term::CondBr(c1, dom_bb, use_bb));

            // `use_bb` (outside `dom_bb`'s loop scope, dominated by `dom_bb`) reads only `o0` and
            // `o1`; `bounds_v2` coalesces them around `base`.
            let l0 = b.op(use_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, o0, undef, mf, align]);
            let l1 = b.op(use_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, o1, undef, mf, align]);
            b.keep(use_bb, l0);
            b.keep(use_bb, l1);
            b.m.terminate(use_bb, Term::Br(exit_bb));
            b.m.terminate(exit_bb, Term::Ret);

            let on = Options { addr, lean, bounds_v2: true, ..Options::DEFAULT };
            let s = source(&print_with(&b, on));
            let base_name = format!("v{base_id}");
            assert!(
                s.contains("vm_bg0 = "),
                "{addr:?} lean={lean}: expected coalesced guard vm_bg0:\n{s}"
            );
            assert!(
                s.contains(&format!("uint vm_co = {base_name};"))
                    || s.contains(&format!("ulong vm_co = ulong({base_name});")),
                "{addr:?} lean={lean}: vm_bg0 must read {base_name}:\n{s}"
            );
            assert!(
                !s.contains(&format!("const uint {base_name} =")),
                "{addr:?} lean={lean}: {base_name} must be hoisted out of loop scope, not block-local:\n{s}"
            );
            // Verify `v<base_id>` is declared before the loop block opens.
            let body = &s[s.find("kernel void").expect("entry")..];
            let loop_open = body.find("for (;;)").or_else(|| body.find("while (")).expect("loop");
            let before_loop = &body[..loop_open];
            assert!(
                before_loop.contains(&format!("{base_name},"))
                    || before_loop.contains(&format!("{base_name};"))
                    || before_loop.contains(&format!("{base_name}{{}}")),
                "{addr:?} lean={lean}: {base_name} must be declared before loop scope:\n{before_loop}"
            );
        }
    }
}

/// W12-255: `VICTORY_SHADER_DMSL_TEX_READ_OPT` lever parsing.
#[test]
fn tex_read_opt_lever_parses_modes() {
    for hw in ["1", " 1 ", "hw", "HW", "on", " on\n"] {
        assert_eq!(super::tex_read_opt_mode(Some(hw)), TexReadOpt::Hw, "{hw:?}");
    }
    for hoist in ["hoist", " HOIST\n"] {
        assert_eq!(super::tex_read_opt_mode(Some(hoist)), TexReadOpt::Hoist, "{hoist:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("true")] {
        assert_eq!(super::tex_read_opt_mode(off), TexReadOpt::Off, "{off:?}");
    }
}

/// W12-255: SRV `texture.read` optimization Tiers 1+2 (`Hoist`) and Tiers 1+2+3 (`Hw`):
/// - `Off` is unchanged (no `vm_tex_meta`, no `vm_td`).
/// - `Hoist` drops `get_num_mip_levels()` on `lod == 0`, uses zero-arg `get_width/height`,
///   and CSEs repeated reads into `vm_td<n>`.
/// - `Hw` adds `vm_tex_meta` helper, checks bit 1 (`2u`) when `.w` is unread and bit 0 (`1u`)
///   when `.w` is read, keeps `texture2d_array` on Tiers 1+2, and keeps dynamic `lod` guarded.
#[test]
fn tex_read_opt_tiers_emit_expected_guards() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let seven = b.m.i32(7);
    let eight = b.m.i32(8);
    let nine = b.m.i32(9);
    let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
    let tex2d = b.heap(0, seven, 2, 0x409);
    let tex2d_arr = b.heap(0, eight, 7, 0x409);
    let tex2d_dyn = b.heap(0, nine, 2, 0x409);
    // Two lod==0 reads of the same 2D SRV: first reads only .x (.w unread), second reads .w.
    let r_rgb = b.op(0, "textureLoad.f32", res_ret, 66, &[tex2d, zero, tid, tid, iu, zero, zero, zero]);
    b.keep(0, r_rgb);
    let r_rgba = b.op(0, "textureLoad.f32", res_ret, 66, &[tex2d, zero, tid, tid, iu, zero, zero, zero]);
    let alpha = b.m.extract(0, r_rgba, 3);
    let alpha_u = b.m.cast(0, Cast::Bitcast, alpha, b.i32);
    let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, out, tid, alpha_u);
    // Array SRV at lod==0 (stays conservatively on Tiers 1+2 even in Hw mode).
    let r_arr = b.op(0, "textureLoad.f32", res_ret, 66, &[tex2d_arr, zero, tid, tid, zero, zero, zero, zero]);
    b.keep(0, r_arr);
    // Dynamic lod SRV (stays fully guarded with get_num_mip_levels in all modes).
    let r_dyn = b.op(0, "textureLoad.f32", res_ret, 66, &[tex2d_dyn, tid, tid, tid, iu, zero, zero, zero]);
    b.keep(0, r_dyn);
    b.m.terminate(0, Term::Ret);

    let off = source(&print_with(&b, Options::DEFAULT));
    assert!(!off.contains("vm_tex_meta"));
    assert!(!off.contains("vm_td"));
    assert_eq!(off.matches("get_num_mip_levels()").count(), 4, "{off}");

    let hoist = source(&print_with(&b, Options { tex_read: TexReadOpt::Hoist, ..Options::DEFAULT }));
    assert!(!hoist.contains("vm_tex_meta"), "{hoist}");
    // Only the dynamic-lod read keeps get_num_mip_levels().
    assert_eq!(hoist.matches("get_num_mip_levels()").count(), 1, "{hoist}");
    // Repeated lod==0 2D SRV reads share cached vm_td0 / vm_td1 with branchless `&`.
    assert_eq!(hoist.matches("vm_h0.get_width()").count(), 1, "{hoist}");
    assert_eq!(hoist.matches("vm_h0.get_height()").count(), 1, "{hoist}");
    assert!(hoist.contains("vm_td0 = vm_h0.get_width();"), "{hoist}");
    assert!(hoist.contains("vm_td1 = vm_h0.get_height();"), "{hoist}");
    assert!(hoist.contains("(vm_c.x < vm_td0) & (vm_c.y < vm_td1) ? vm_t.read(vm_c, 0u)"), "{hoist}");

    let hw = source(&print_with(&b, Options { tex_read: TexReadOpt::Hw, ..Options::DEFAULT }));
    assert!(hw.contains("static inline uint vm_tex_meta("), "{hw}");
    // Only the dynamic-lod read keeps get_num_mip_levels().
    assert_eq!(hw.matches("get_num_mip_levels()").count(), 1, "{hw}");
    // .w-unread checks bit 0 | bit 1 (3u); .w-read checks bit 0 (1u); both reuse cached vm_td0
    // and short-circuit `||` past lazy `vm_t.get_width()` / `vm_t.get_height()` on OOB_SAFE.
    assert_eq!(hw.matches("vm_tex_meta(res, 0x7u)").count(), 1, "{hw}");
    assert!(hw.contains("vm_td0 = vm_tex_meta(res, 0x7u);"), "{hw}");
    assert!(!hw.contains("vm_h0.get_width()"), "Hw must not hoist width ahead of OOB_SAFE:\n{hw}");
    assert!(!hw.contains("vm_h0.get_height()"), "Hw must not hoist height ahead of OOB_SAFE:\n{hw}");
    assert!(
        hw.contains("(vm_td0 & 3u) != 0u || ((vm_c.x < vm_t.get_width()) & (vm_c.y < vm_t.get_height())) ? vm_t.read(vm_c, 0u)"),
        "{hw}"
    );
    assert!(
        hw.contains("(vm_td0 & 1u) != 0u || ((vm_c.x < vm_t.get_width()) & (vm_c.y < vm_t.get_height())) ? vm_t.read(vm_c, 0u)"),
        "{hw}"
    );
    // texture2d_array stays conservatively on Tier 1+2 (no vm_tex_meta on index 8).
    assert!(!hw.contains("vm_tex_meta(res, 0x8u)"), "{hw}");
    assert!(hw.contains("get_array_size()"), "{hw}");
}

/// W12-255 P1-2: in a diamond `if (cond) { load tex } else { ... } merge: load tex`,
/// the `then` arm does not dominate `merge`, so `merge` must NOT reuse `vm_td<n>` assigned in `then`.
#[test]
fn tex_read_opt_cfg_dominance_diamond_does_not_reuse_sibling_arm() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let zero = b.m.i32(0);
    let one = b.m.i32(1);
    let seven = b.m.i32(7);
    let (res_ret, iu) = (b.res_ret, b.m.undef(b.i32));
    let tex2d = b.heap(0, seven, 2, 0x409);
    let cond = b.m.cmp(0, pred::EQ, tid, zero);
    let (then_b, else_b, merge_b) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
    b.m.terminate(0, Term::CondBr(cond, then_b, else_b));

    let r_then = b.op(then_b, "textureLoad.f32", res_ret, 66, &[tex2d, zero, tid, tid, iu, zero, zero, zero]);
    b.keep(then_b, r_then);
    b.m.terminate(then_b, Term::Br(merge_b));

    let _dummy = b.m.bin(else_b, Bin::Add, tid, one);
    b.m.terminate(else_b, Term::Br(merge_b));

    let r_merge = b.op(merge_b, "textureLoad.f32", res_ret, 66, &[tex2d, zero, tid, tid, iu, zero, zero, zero]);
    b.keep(merge_b, r_merge);
    b.m.terminate(merge_b, Term::Ret);

    for lean in [false, true] {
        for mode in [TexReadOpt::Hoist, TexReadOpt::Hw] {
            let s = source(&print_with(&b, Options { lean, tex_read: mode, ..Options::DEFAULT }));
            let body = &s[s.find("kernel void vm_main").unwrap()..];
            // The `then` arm assigns vm_td0 (and vm_td1 in Hoist); merge must assign fresh vm_td vars.
            if mode == TexReadOpt::Hoist {
                assert_eq!(body.matches(".get_width()").count(), 2, "lean={lean}:\n{body}");
                assert_eq!(body.matches(".get_height()").count(), 2, "lean={lean}:\n{body}");
                assert!(body.contains("vm_td2 = "), "lean={lean}: merge must not reuse then's vm_td0:\n{body}");
                assert!(body.contains("vm_td3 = "), "lean={lean}: merge must not reuse then's vm_td1:\n{body}");
            } else {
                assert_eq!(body.matches("vm_tex_meta(res, 0x7u)").count(), 2, "lean={lean}:\n{body}");
                assert!(body.contains("vm_td0 = "), "lean={lean}:\n{body}");
                assert!(body.contains("vm_td1 = "), "lean={lean}: merge must not reuse then's vm_td0:\n{body}");
            }
        }
    }
}

/// W12-294: `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` parsing and mode predicates.
#[test]
fn agx_vec_ballot_lever_parsing_and_modes() {
    use super::AgxVecBallotOpt;
    for off in [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("2"), Some("true")] {
        assert_eq!(AgxVecBallotOpt::parse(off), AgxVecBallotOpt::Off, "{off:?}");
        assert_eq!(super::agx_vec_ballot_key_for(off), None, "{off:?}");
    }
    for all in ["1", " 1 ", "on", "ON", "all", " All\n"] {
        let mode = AgxVecBallotOpt::parse(Some(all));
        assert_eq!(mode, AgxVecBallotOpt::All, "{all:?}");
        assert!(mode.is_on() && mode.vec_on() && mode.ballot_on() && mode.atomic_on());
        assert_eq!(mode.key(), Some("all"));
    }
    let vec = AgxVecBallotOpt::parse(Some(" vec "));
    assert_eq!(vec, AgxVecBallotOpt::Vec);
    assert!(vec.is_on() && vec.vec_on() && !vec.ballot_on() && !vec.atomic_on());
    assert_eq!(vec.key(), Some("vec"));

    let ballot = AgxVecBallotOpt::parse(Some("BALLOT"));
    assert_eq!(ballot, AgxVecBallotOpt::Ballot);
    assert!(ballot.is_on() && !ballot.vec_on() && ballot.ballot_on() && !ballot.atomic_on());
    assert_eq!(ballot.key(), Some("ballot"));

    let atomic = AgxVecBallotOpt::parse(Some("atomic"));
    assert_eq!(atomic, AgxVecBallotOpt::Atomic);
    assert!(atomic.is_on() && !atomic.vec_on() && !atomic.ballot_on() && atomic.atomic_on());
    assert_eq!(atomic.key(), Some("atomic"));
}

/// W12-294 Part A (`vec`): `xyz` (`0x7`) and `yzw` (`0xe`) raw buffer loads and stores emit
/// `vm_ld3` / `vm_st3` under `Vec` and `All`, and stay byte-for-byte unchanged under `Off`,
/// `Ballot`, and `Atomic`.
#[test]
fn agx_vec_ballot_part_a_vm_ld3_and_st3() {
    use super::AgxVecBallotOpt;
    let mut b = B::new();
    let tid = b.thread_x(0);
    let srv = b.heap(0, tid, 11, 0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let (res_ret, undef, align) = (b.res_ret, b.m.undef(b.i32), b.m.i32(4));
    let m7 = b.m.i8(0x7);
    let me = b.m.i8(0xe);
    let r7 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[srv, tid, undef, m7, align]);
    let re = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[srv, tid, undef, me, align]);
    let (x0, y0, z0) = (b.m.extract(0, r7, 0), b.m.extract(0, r7, 1), b.m.extract(0, r7, 2));
    let (y1, z1, w1) = (b.m.extract(0, re, 1), b.m.extract(0, re, 2), b.m.extract(0, re, 3));
    let void = b.m.void();
    let zero_f = b.m.f32(0);
    b.op(0, "rawBufferStore.f32", void, 140, &[uav, tid, undef, x0, y0, z0, zero_f, m7, align]);
    b.op(0, "rawBufferStore.f32", void, 140, &[uav, tid, undef, zero_f, y1, z1, w1, me, align]);
    b.m.terminate(0, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        for lean in [false, true] {
            let base = Options { addr, lean, ..Options::DEFAULT };
            let off_src = source(&print_with(&b, base));
            assert!(!off_src.contains("vm_ld3(") && !off_src.contains("vm_st3("));
            assert_eq!(source(&print_with(&b, Options { agx_vec_ballot: AgxVecBallotOpt::Ballot, ..base })), off_src);
            for mode in [AgxVecBallotOpt::Vec, AgxVecBallotOpt::All] {
                let s = source(&print_with(&b, Options { agx_vec_ballot: mode, ..base }));
                assert!(s.contains("static inline uint3 vm_ld3("), "{addr:?} {lean} {mode:?}");
                assert!(s.contains("static inline void vm_st3("), "{addr:?} {lean} {mode:?}");
                assert!(s.contains("uint3 vm_v = vm_ld3(vm_b, vm_o);"), "{addr:?} {lean} {mode:?}:\n{s}");
                let yzw_at = match addr {
                    Addr::Wide => "vm_o + 4ul",
                    Addr::U32 => "vm_off_add(vm_o, 4u)",
                };
                assert!(s.contains(&format!("uint3 vm_v = vm_ld3(vm_b, {yzw_at});")), "{addr:?} {lean} {mode:?}:\n{s}");
                assert!(s.contains("vm_st3(vm_b, vm_o, uint3("), "{addr:?} {lean} {mode:?}:\n{s}");
                assert!(s.contains(&format!("vm_st3(vm_b, {yzw_at}, uint3(")), "{addr:?} {lean} {mode:?}:\n{s}");
            }
        }
    }
}

/// Regression: `bounds_v2: true` + `agx_vec_ballot: Vec | All` must emit definitions for
/// `vm_ld3_v2`, `vm_ld3_nw`, `vm_st3_v2`, `vm_st3_nw` matching every emitted call for `xyz`
/// (`0x7`) and `yzw` (`0xe`) loads/stores on both root (non-wrapping) and heap-indexed buffers,
/// while leaving `bounds_v2: false` and `agx_vec_ballot: Off` untouched.
#[test]
fn bounds_v2_agx_vec_ballot_vm_ld3_st3_v2_and_nw() {
    use super::AgxVecBallotOpt;
    let mut b = B::new();
    let tid = b.thread_x(0);
    let mask_ff = b.m.i32(0xff);
    let safe_off = b.m.bin(0, Bin::And, tid, mask_ff);
    let heap_srv = b.heap(0, tid, 11, 0);
    let heap_uav = b.heap(0, tid, 11 | 0x1000, 0);
    let root_srv = b.binding(0, crate::emit::ROOT_CBV_SPACE, 0, 0, 11, 0);
    let root_uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let (res_ret, undef, align, void, zero_f) = (b.res_ret, b.m.undef(b.i32), b.m.i32(4), b.m.void(), b.m.f32(0));
    let m7 = b.m.i8(0x7);
    let me = b.m.i8(0xe);

    // Heap SRV loads (0x7, 0xe) -> vm_ld3_v2; Root SRV loads with bounded offset -> vm_ld3_nw.
    let h7 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, tid, undef, m7, align]);
    let he = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, tid, undef, me, align]);
    let r7 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[root_srv, safe_off, undef, m7, align]);
    let re = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[root_srv, safe_off, undef, me, align]);

    let (hx, hy, hz) = (b.m.extract(0, h7, 0), b.m.extract(0, h7, 1), b.m.extract(0, h7, 2));
    let (hey, hez, hew) = (b.m.extract(0, he, 1), b.m.extract(0, he, 2), b.m.extract(0, he, 3));
    let (rx, ry, rz) = (b.m.extract(0, r7, 0), b.m.extract(0, r7, 1), b.m.extract(0, r7, 2));
    let (rey, rez, rew) = (b.m.extract(0, re, 1), b.m.extract(0, re, 2), b.m.extract(0, re, 3));

    // Heap UAV stores (0x7, 0xe) -> vm_st3_v2; Root UAV stores with bounded offset -> vm_st3_nw.
    b.op(0, "rawBufferStore.f32", void, 140, &[heap_uav, tid, undef, rx, ry, rz, zero_f, m7, align]);
    b.op(0, "rawBufferStore.f32", void, 140, &[heap_uav, tid, undef, zero_f, rey, rez, rew, me, align]);
    b.op(0, "rawBufferStore.f32", void, 140, &[root_uav, safe_off, undef, hx, hy, hz, zero_f, m7, align]);
    b.op(0, "rawBufferStore.f32", void, 140, &[root_uav, safe_off, undef, zero_f, hey, hez, hew, me, align]);
    b.m.terminate(0, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        for lean in [false, true] {
            // bounds_v2=false + agx_vec_ballot=All must NOT emit *_v2 or *_nw 3-dword helpers.
            let bv2_off = source(&print_with(&b, Options {
                addr,
                lean,
                bounds_v2: false,
                agx_vec_ballot: AgxVecBallotOpt::All,
                ..Options::DEFAULT
            }));
            for sym in ["vm_ld3_v2", "vm_ld3_nw", "vm_st3_v2", "vm_st3_nw"] {
                assert!(!bv2_off.contains(sym), "{addr:?} {lean}: unexpected {sym} with bounds_v2=false");
            }

            // bounds_v2=true + agx_vec_ballot=Off must NOT emit any 3-dword helpers.
            let vec_off = source(&print_with(&b, Options {
                addr,
                lean,
                bounds_v2: true,
                agx_vec_ballot: AgxVecBallotOpt::Off,
                ..Options::DEFAULT
            }));
            for sym in ["vm_ld3", "vm_st3"] {
                assert!(!vec_off.contains(sym), "{addr:?} {lean}: unexpected {sym} with agx_vec_ballot=Off");
            }

            // bounds_v2=true + agx_vec_ballot=Vec|All must define and call all four helpers.
            for mode in [AgxVecBallotOpt::Vec, AgxVecBallotOpt::All] {
                let s = source(&print_with(&b, Options {
                    addr,
                    lean,
                    bounds_v2: true,
                    agx_vec_ballot: mode,
                    ..Options::DEFAULT
                }));
                let (preamble, body) = s.split_once("kernel void ").expect("kernel entry");
                for (ret, name) in [
                    ("uint3", "vm_ld3_v2"),
                    ("uint3", "vm_ld3_nw"),
                    ("void", "vm_st3_v2"),
                    ("void", "vm_st3_nw"),
                ] {
                    let def = format!("static inline {ret} {name}(");
                    let call = format!("{name}(");
                    assert!(preamble.contains(&def), "{addr:?} {lean} {mode:?}: missing {def}");
                    assert!(
                        body.matches(&call).count() >= 2,
                        "{addr:?} {lean} {mode:?}: expected >=2 body calls to {call} (0x7 + 0xe):\n{body}"
                    );
                }
            }
        }
    }
}

/// W12-255 P2-1: 1D texture (x only), 3D texture (x, y, AND z bounds!), and hitting the
/// `MAX_TEX_DIM_CACHE_VARS = 32` cap falls back cleanly to inline dimension queries.
#[test]
fn tex_read_opt_1d_3d_and_cache_cap() {
    // Part A: 1D (kind 1) and 3D (kind 4) bounds checks in Hoist and Hw modes.
    {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
        let idx1d = b.m.i32(3);
        let idx3d = b.m.i32(4);
        let tex1d = b.heap(0, idx1d, 1, 0x409);
        let tex3d = b.heap(0, idx3d, 4, 0x409);
        let r1 = b.op(0, "textureLoad.f32", res_ret, 66, &[tex1d, zero, tid, iu, iu, zero, zero, zero]);
        b.keep(0, r1);
        let r3 = b.op(0, "textureLoad.f32", res_ret, 66, &[tex3d, zero, tid, tid, tid, zero, zero, zero]);
        b.keep(0, r3);
        b.m.terminate(0, Term::Ret);

        let hoist = source(&print_with(&b, Options { tex_read: TexReadOpt::Hoist, ..Options::DEFAULT }));
        assert_eq!(hoist.matches("get_num_mip_levels()").count(), 0, "{hoist}");
        // 1D: only x bound (vm_td0 = vm_h0.get_width()), no height/depth on vm_h0.
        assert!(hoist.contains("vm_td0 = vm_h0.get_width();"), "{hoist}");
        assert!(!hoist.contains("vm_h0.get_height()"), "{hoist}");
        assert!(!hoist.contains("vm_h0.get_depth()"), "{hoist}");
        assert!(hoist.contains("vm_c.x < vm_td0 ? vm_t.read(vm_c, 0u)"), "{hoist}");
        // 3D: x, y, AND z bounds (vm_td1 = width, vm_td2 = height, vm_td3 = depth).
        assert!(hoist.contains("vm_td1 = vm_h1.get_width();"), "{hoist}");
        assert!(hoist.contains("vm_td2 = vm_h1.get_height();"), "{hoist}");
        assert!(hoist.contains("vm_td3 = vm_h1.get_depth();"), "{hoist}");
        assert!(
            hoist.contains("(vm_c.x < vm_td1) & (vm_c.y < vm_td2) & (vm_c.z < vm_td3) ? vm_t.read(vm_c, 0u)"),
            "{hoist}"
        );

        let hw = source(&print_with(&b, Options { tex_read: TexReadOpt::Hw, ..Options::DEFAULT }));
        assert_eq!(hw.matches("get_num_mip_levels()").count(), 0, "{hw}");
        assert!(hw.contains("(vm_td0 & 3u) != 0u || (vm_c.x < vm_t.get_width()) ? vm_t.read(vm_c, 0u)"), "{hw}");
        assert!(
            hw.contains("(vm_td1 & 3u) != 0u || ((vm_c.x < vm_t.get_width()) & (vm_c.y < vm_t.get_height()) & (vm_c.z < vm_t.get_depth())) ? vm_t.read(vm_c, 0u)"),
            "{hw}"
        );
    }

    // Part B: 20 distinct 2D SRVs at lod==0 in Hoist mode (40 dim queries > MAX_TEX_DIM_CACHE_VARS=32).
    {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
        for k in 0..20u32 {
            let idx = b.m.i32(10 + k);
            let tex = b.heap(0, idx, 2, 0x409);
            let r = b.op(0, "textureLoad.f32", res_ret, 66, &[tex, zero, tid, tid, iu, zero, zero, zero]);
            b.keep(0, r);
        }
        b.m.terminate(0, Term::Ret);

        let hoist = source(&print_with(&b, Options { tex_read: TexReadOpt::Hoist, ..Options::DEFAULT }));
        assert!(hoist.contains("uint vm_td31;"), "must fill cache up to 32 vars (vm_td0..vm_td31):\n{hoist}");
        assert!(!hoist.contains("vm_td32"), "must NOT exceed MAX_TEX_DIM_CACHE_VARS=32:\n{hoist}");
        // Textures beyond the cap fall back to inline zero-arg dimension queries with branchless `&`.
        assert!(
            hoist.contains("(vm_c.x < vm_t.get_width()) & (vm_c.y < vm_t.get_height()) ? vm_t.read(vm_c, 0u)"),
            "textures beyond 32-var cap must fall back to inline bounds:\n{hoist}"
        );
    }
}

/// W12-255 / W12-308: UAV texture loads (`h.uav == true`) never use SRV Tier 3 `vm_tex_meta`
/// bypass, keep direct reads when `.w` is unread, and hoist dimensions with branchless `&` when
/// `.w` is read under `TexReadOpt::Hoist` / `TexReadOpt::Hw` (while `TexReadOpt::Off` is unchanged).
#[test]
fn tex_read_opt_skips_uav_texture_loads() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let (res_ret, iu, zero) = (b.res_ret, b.m.undef(b.i32), b.m.i32(0));
    let idx_no_alpha = b.m.i32(5);
    let idx_with_alpha = b.m.i32(6);
    let uav_no_alpha = b.heap(0, idx_no_alpha, 2 | 0x1000, 0x409);
    let uav_with_alpha = b.heap(0, idx_with_alpha, 2 | 0x1000, 0x409);
    let r0 = b.op(0, "textureLoad.f32", res_ret, 66, &[uav_no_alpha, zero, tid, tid, iu, zero, zero, zero]);
    b.keep(0, r0);
    let r1 = b.op(0, "textureLoad.f32", res_ret, 66, &[uav_with_alpha, zero, tid, tid, iu, zero, zero, zero]);
    let w = b.m.extract(0, r1, 3);
    let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let wi = b.m.cast(0, crate::emit::bitcode::Cast::Bitcast, w, b.i32);
    b.store(0, out, tid, wi);
    b.m.terminate(0, Term::Ret);

    fn body(s: &str) -> &str {
        s.split("kernel void vm_main").nth(1).expect("vm_main")
    }
    let off = source(&print_with(&b, Options { tex_read: TexReadOpt::Off, ..Options::DEFAULT }));
    for mode in [TexReadOpt::Hoist, TexReadOpt::Hw] {
        let s = source(&print_with(&b, Options { tex_read: mode, ..Options::DEFAULT }));
        assert!(!body(&s).contains("vm_tex_meta"), "UAV load must not read SRV tex meta in {mode:?}:\n{s}");
        assert!(body(&s).contains("vec<float, 4> vm_r = vm_t.read(vm_c);"), "{mode:?}:\n{s}");
        assert!(body(&s).contains("vm_td0 = vm_h1.get_width();"), "UAV .w read must hoist width in {mode:?}:\n{s}");
        assert!(body(&s).contains("vm_td1 = vm_h1.get_height();"), "UAV .w read must hoist height in {mode:?}:\n{s}");
        assert!(
            body(&s).contains("vec<float, 4> vm_r = (vm_c.x < vm_td0) & (vm_c.y < vm_td1) ? vm_t.read(vm_c) : vec<float, 4>(0);"),
            "UAV .w read must use branchless hoisted guard in {mode:?}:\n{s}"
        );
    }
    assert!(off.contains("vec<float, 4> vm_r = vm_t.read(vm_c);"), "{off}");
    assert!(
        off.contains("vec<float, 4> vm_r = vm_c.x < vm_t.get_width() && vm_c.y < vm_t.get_height() ? vm_t.read(vm_c) : vec<float, 4>(0);"),
        "{off}"
    );
}

/// W12-265 (`Options::bool_fold`): folds tautological/redundant bool ops (`true & x`, `x & x`,
/// `false | x`, `!(!x)`, `x & !x`, `x | !x`) and single-use same-block `const bool` temps while
/// keeping `bool_fold: false` byte-exact and preserving `Phi` variable-name safety.
#[test]
fn bool_fold_eliminates_dead_bools_and_tautologies() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let zero = b.m.i32(0);
    let one = b.m.i32(1);
    let two = b.m.i32(2);
    let t = b.m.bool(true);
    let f = b.m.bool(false);
    let c1 = b.m.cmp(0, crate::emit::bitcode::pred::NE, tid, zero);
    let c2 = b.m.cmp(0, crate::emit::bitcode::pred::IULT, tid, two);
    // Tautologies: true & c1 -> c1, false | c2 -> c2, !(!c1) -> c1, c1 & c1 -> c1
    let and_t = b.m.bin(0, Bin::And, t, c1);
    let or_f = b.m.bin(0, Bin::Or, f, c2);
    let not1 = b.m.bin(0, Bin::Xor, and_t, t);
    let not2 = b.m.bin(0, Bin::Xor, not1, t);
    let idem = b.m.bin(0, Bin::And, not2, c1);
    let comb = b.m.bin(0, Bin::And, idem, or_f);
    let sel = b.m.select(0, comb, one, zero);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, sel);
    b.m.terminate(0, Term::Ret);

    let plain = source(&print_with(&b, Options::DEFAULT));
    let folded = source(&print_with(&b, Options { bool_fold: true, ..Options::DEFAULT }));
    let plain_bools = kernel_body(&plain).matches("const bool ").count();
    let folded_bools = kernel_body(&folded).matches("const bool ").count();
    assert!(plain_bools >= 6, "plain should emit bool chain: {plain_bools}\n{plain}");
    assert_eq!(folded_bools, 0, "folded should eliminate all single-use & tautological bools:\n{folded}");
    assert!(kernel_body(&folded).contains("select("), "{folded}");
}

/// W12-265b (P2-1): `narrow64` + `bool_fold` must never leave an undeclared `v<c>` baked into
/// `trunc_lo` (both Phase 1 algebraic fold and Phase 2 single-use inline).
#[test]
fn w265_probe_narrow64_then_bool_fold() {
    for phase1 in [false, true] {
        let mut b = B::new();
        let i32 = b.i32;
        let i64 = b.m.int(64);
        let tid = b.thread_x(0);
        let three = b.m.i32(3);
        let one = b.m.i32(1);
        let zero = b.m.i32(0);
        let c0 = b.m.cmp(0, pred::IUGT, tid, three);
        let c = if phase1 {
            let t = b.m.bool(true);
            b.m.bin(0, Bin::And, c0, t)
        } else {
            c0
        };
        let z = b.m.cast(0, Cast::ZExt, c, i64);
        let low = b.m.cast(0, Cast::Trunc, z, i32);
        let sel = b.m.select(0, c, one, zero);
        let sum = b.m.bin(0, Bin::Add, low, sel);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, sum);
        if phase1 {
            let s2 = b.m.select(0, c0, zero, one);
            b.store(0, uav, tid, s2);
        }
        b.m.terminate(0, Term::Ret);
        let folded = source(&print_with(&b, Options { narrow64: true, bool_fold: true, ..U32 }));
        let V::Inst(ci) = c else { unreachable!() };
        let name = format!("v{ci}");
        let body = kernel_body(&folded);
        let reads = body.matches(&format!("({name})")).count();
        let declared = body.contains(&format!("bool {name} "))
            || body.contains(&format!("bool {name};"))
            || body.contains(&format!(" {name},"));
        assert!(
            reads == 0 || declared,
            "phase1={phase1}: `{name}` is read but never declared:\n{body}"
        );
    }
}

/// W12-265b (P2-3): inlined `i1` bitwise (`&`, `|`) and `i1` `Select` expressions passed to
/// `select(...)` or `simd_ballot(...)` MUST have exact MSL type `bool(...)`, never bare `(a & b)`
/// or `(a | b)` (which promote to `int` in C++14/MSL and fail `xcrun metal` compilation).
#[test]
fn bool_fold_inlined_bitwise_and_select_have_exact_msl_bool_type() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let zero = b.m.i32(0);
    let one = b.m.i32(1);
    let two = b.m.i32(2);
    let three = b.m.i32(3);
    let c1 = b.m.cmp(0, pred::NE, tid, zero);
    let c2 = b.m.cmp(0, pred::IULT, tid, two);
    let c3 = b.m.cmp(0, pred::IUGT, tid, three);
    let or_v = b.m.bin(0, Bin::Or, c1, c2);
    let and_v = b.m.bin(0, Bin::And, c2, c3);
    let sel_bool = b.m.select(0, c1, c2, c3);
    let sel_or = b.m.select(0, or_v, one, zero);
    let sel_and = b.m.select(0, and_v, two, one);
    let sel_sb = b.m.select(0, sel_bool, three, zero);
    let or_for_ballot = b.m.bin(0, Bin::Or, c1, c3);
    let bal = b.op(0, "waveActiveBallot", b.four, 116, &[or_for_ballot]);
    let bal_x = b.m.extract(0, bal, 0);
    let sum1 = b.m.bin(0, Bin::Add, sel_or, sel_and);
    let sum2 = b.m.bin(0, Bin::Add, sum1, sel_sb);
    let sum3 = b.m.bin(0, Bin::Add, sum2, bal_x);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, sum3);
    b.m.terminate(0, Term::Ret);

    let folded = source(&print_with(&b, Options { bool_fold: true, ..Options::DEFAULT }));
    let body = kernel_body(&folded);
    assert!(
        body.contains("select(0x0u, 0x1u, bool("),
        "select with inlined `|` must wrap condition in `bool(...)`:\n{body}"
    );
    assert!(
        body.contains("select(0x1u, 0x2u, bool("),
        "select with inlined `&` must wrap condition in `bool(...)`:\n{body}"
    );
    assert!(
        body.contains("select(0x0u, 0x3u, bool("),
        "select with inlined `i1` select must wrap condition in `bool(...)`:\n{body}"
    );
    assert!(
        body.contains("simd_ballot(bool("),
        "simd_ballot with inlined `|` must wrap arg in `bool(...)`:\n{body}"
    );
}


/// W12-265b (P2-2): kills surviving bool_fold mutants:
/// - `select(c, false, true)` -> `!c` (not `c`)
/// - `icmp ne x, true` -> `!x` (not `x`)
/// - `x ^ true` -> `!x` (not `x`)
/// - `BoolSubst::NotVar` emits `!v<x>` (not `v<x>`)
/// - cross-block single-use bool MUST NOT be inlined across blocks
#[test]
fn bool_fold_negations_and_cross_block_guard() {
    let mut b = B::new();
    let b1 = b.m.new_block();
    let tid = b.thread_x(0);
    let zero = b.m.i32(0);
    let one = b.m.i32(1);
    let two = b.m.i32(2);
    let t = b.m.bool(true);
    let f = b.m.bool(false);
    // Multi-use runtime bool `x` so it stays printed as `v<x>` and its negations emit `!v<x>`.
    let x = b.m.cmp(0, pred::IUGT, tid, zero);
    let neg_sel = b.m.select(0, x, f, t);
    let neg_ne = b.m.cmp(0, pred::NE, x, t);
    let neg_xor = b.m.bin(0, Bin::Xor, x, t);
    let s1 = b.m.select(0, neg_sel, one, zero);
    let s2 = b.m.select(0, neg_ne, two, zero);
    let s3 = b.m.select(0, neg_xor, one, two);
    // Cross-block single-use bool: defined in block 0, used once in block 1.
    let cross = b.m.cmp(0, pred::IULT, tid, two);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.m.terminate(0, Term::Br(b1));

    let s4 = b.m.select(b1, cross, one, zero);
    let acc1 = b.m.bin(b1, Bin::Add, s1, s2);
    let acc2 = b.m.bin(b1, Bin::Add, acc1, s3);
    let acc3 = b.m.bin(b1, Bin::Add, acc2, s4);
    b.store(b1, uav, tid, acc3);
    b.m.terminate(b1, Term::Ret);

    let folded = source(&print_with(&b, Options { bool_fold: true, ..Options::DEFAULT }));
    let body = kernel_body(&folded);
    let V::Inst(xi) = x else { unreachable!() };
    let V::Inst(ci) = cross else { unreachable!() };
    let not_x = format!("!v{xi}");
    assert_eq!(
        body.matches(&not_x).count(),
        3,
        "select(x,false,true), icmp ne(x,true), and xor(x,true) must all emit `{not_x}`:\n{body}"
    );
    assert!(
        body.contains(&format!("v{ci} = ")) || body.contains(&format!("bool v{ci}")),
        "cross-block single-use bool `v{ci}` must NOT be inlined across blocks:\n{body}"
    );
}

/// P2-4(a): Same-block typed-buffer CSE must cache per `(tex, at)` and never collide
/// across distinct heap slots, and must always subtract `skip` from `get_width()`.
#[test]
fn typed_buf_cse_same_block_distinct_slots_do_not_collide() {
    let mut b = B::new();
    let s7 = b.m.i32(7);
    let s9 = b.m.i32(9);
    let h7 = b.heap(0, s7, 10, 9);
    let h9 = b.heap(0, s9, 10, 9);
    let (c0, c1, iu) = (b.m.i32(0), b.m.i32(1), b.m.undef(b.i32));
    let r7a = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[h7, c0, iu]);
    let r7b = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[h7, c1, iu]);
    let r9a = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[h9, c0, iu]);
    let r9b = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[h9, c1, iu]);
    let x7a = b.m.extract(0, r7a, 0);
    let x7b = b.m.extract(0, r7b, 0);
    let f7 = b.m.bin(0, Bin::Add, x7a, x7b);
    let x9a = b.m.extract(0, r9a, 0);
    let x9b = b.m.extract(0, r9b, 0);
    let f9 = b.m.bin(0, Bin::Add, x9a, x9b);
    let sum = b.m.bin(0, Bin::Add, f7, f9);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let bits = b.m.cast(0, Cast::Bitcast, sum, b.i32);
    b.store(0, uav, c0, bits);
    b.m.terminate(0, Term::Ret);

    let msl = source(&print_with(&b, Options { typed_buf_cse: true, ..Options::DEFAULT }));
    let body = kernel_body(&msl);
    assert!(body.contains("const auto vm_tbt0 = vm_h0;"), "{body}");
    assert!(body.contains("const auto vm_tbt1 = vm_h1;"), "{body}");
    assert!(body.contains("vm_tex<texture_buffer<float, access::read>>(res, 0x7u);"), "{body}");
    assert!(body.contains("vm_tex<texture_buffer<float, access::read>>(res, 0x9u);"), "{body}");
    assert!(body.contains("const uint vm_tbw0 = vm_tbt0.get_width() - vm_tbs0;"), "{body}");
    assert!(body.contains("const uint vm_tbw1 = vm_tbt1.get_width() - vm_tbs1;"), "{body}");
    assert_eq!(body.matches("vm_skip(res, 0x7u)").count(), 1, "{body}");
    assert_eq!(body.matches("vm_skip(res, 0x9u)").count(), 1, "{body}");
}

/// P2-4(b): `vm_skip` hoisted at a 3-way diamond head must only be read in blocks
/// dominated by that head (never across a sibling branch), and width must subtract skip.
#[test]
fn typed_buf_cse_vm_skip_dominance_and_width_subtraction() {
    let mut b = B::new();
    let (c0, c1, iu) = (b.m.i32(0), b.m.i32(1), b.m.undef(b.i32));
    let tid = b.op(0, "threadId.i32", b.i32, 93, &[c0]);
    let branch_cond = b.m.cmp(0, pred::NE, tid, c0);
    let is_int = b.m.cmp(0, pred::NE, tid, c1);
    let c2 = b.m.i32(2);
    let is_signed = b.m.cmp(0, pred::NE, tid, c2);
    let slot = b.m.i32(7);
    let hf = b.heap(0, slot, 10, 9);
    let hu = b.heap(0, slot, 10, 5);
    let hs = b.heap(0, slot, 10, 4);
    let res_i = b.m.named_struct("dx.types.ResRet.i32", vec![b.i32, b.i32, b.i32, b.i32, b.i32]);

    let left = b.m.new_block();
    let int_bb = b.m.new_block();
    let float_bb = b.m.new_block();
    let uint_bb = b.m.new_block();
    let sint_bb = b.m.new_block();
    let ljoin = b.m.new_block();
    let right = b.m.new_block();
    let exit = b.m.new_block();
    b.m.terminate(0, Term::CondBr(branch_cond, left, right));

    // Left branch: 3-way diamond on slot 7 (hoists `vm_tbs_d0 = vm_skip(res, 7u)` at `left`).
    b.m.terminate(left, Term::CondBr(is_int, int_bb, float_bb));
    b.m.terminate(int_bb, Term::CondBr(is_signed, sint_bb, uint_bb));
    let rf = b.op(float_bb, "bufferLoad.f32", b.res_ret, 68, &[hf, c0, iu]);
    let rf0 = b.m.extract(float_bb, rf, 0);
    let xf = b.m.cast(float_bb, Cast::Bitcast, rf0, b.i32);
    b.m.terminate(float_bb, Term::Br(ljoin));
    let ru = b.op(uint_bb, "bufferLoad.i32", res_i, 68, &[hu, c0, iu]);
    let xu = b.m.extract(uint_bb, ru, 0);
    b.m.terminate(uint_bb, Term::Br(ljoin));
    let rs = b.op(sint_bb, "bufferLoad.i32", res_i, 68, &[hs, c0, iu]);
    let xs = b.m.extract(sint_bb, rs, 0);
    b.m.terminate(sint_bb, Term::Br(ljoin));
    let lp = b.m.phi(ljoin, b.i32);
    b.m.set_phi(lp, vec![(xf, float_bb), (xu, uint_bb), (xs, sint_bb)]);
    b.m.terminate(ljoin, Term::Br(exit));

    // Right sibling branch: single typed load on slot 7 (NOT dominated by `left`).
    let rr = b.op(right, "bufferLoad.f32", b.res_ret, 68, &[hf, c1, iu]);
    let rr0 = b.m.extract(right, rr, 0);
    let xr = b.m.cast(right, Cast::Bitcast, rr0, b.i32);
    b.m.terminate(right, Term::Br(exit));

    let out = b.m.phi(exit, b.i32);
    b.m.set_phi(out, vec![(lp, ljoin), (xr, right)]);
    let uav = b.binding(exit, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(exit, uav, c0, out);
    b.m.terminate(exit, Term::Ret);

    let msl = source(&print_with(&b, Options { typed_buf_cse: true, ..Options::DEFAULT }));
    let body = kernel_body(&msl);
    assert!(body.contains("vm_tbs_d0 = vm_skip(res, 0x7u);"), "{body}");
    // Left diamond hoists once + right sibling must compute its own `vm_skip(res, 0x7u)` (total 2).
    assert_eq!(body.matches("vm_skip(res, 0x7u)").count(), 2, "{body}");
    // Right sibling must NOT read `vm_tbs_d0` (non-dominated).
    let else_part = body.split("} else {").last().unwrap();
    assert!(!else_part.contains("vm_tbs_d0"), "non-dominated sibling read hoisted vm_tbs_d0:\n{else_part}");
    assert!(else_part.contains("vm_skip(res, 0x7u)"), "sibling must compute own vm_skip:\n{else_part}");
    // Every `get_width()` must subtract skip.
    assert!(body.contains(".get_width() - vm_s"), "{body}");
}

/// P2-4(c) & P3-2: Writeable (`access::read_write`) local `texture_buffer` bindings must
/// emit `auto` (non-`const`), never `const auto`.
#[test]
fn typed_buf_cse_uav_local_texture_buffer_is_non_const() {
    let mut b = B::new();
    let (c0, c1, iu) = (b.m.i32(0), b.m.i32(1), b.m.undef(b.i32));
    let f1 = b.m.f32(1.0f32.to_bits());
    let mask = b.m.i8(0xf);
    let s5 = b.m.i32(5);
    let uav_tb = b.heap(0, s5, 10 | 0x1000, 9);
    b.op(0, "bufferStore.f32", b.void, 69, &[uav_tb, c0, iu, f1, f1, f1, f1, mask]);
    b.op(0, "bufferStore.f32", b.void, 69, &[uav_tb, c1, iu, f1, f1, f1, f1, mask]);
    b.m.terminate(0, Term::Ret);

    let msl = source(&print_with(&b, Options { typed_buf_cse: true, ..Options::DEFAULT }));
    let body = kernel_body(&msl);
    assert!(body.contains("\nauto vm_tbt0 = "), "writeable texture_buffer must bind with non-const auto:\n{body}");
    assert!(
        !body.contains("const auto vm_tbt0 = "),
        "writeable texture_buffer must not be const:\n{body}"
    );
    assert_eq!(body.matches("vm_tbt0.write(").count(), 2, "{body}");
}

/// P2-4(d) & P3-1: Block-local typed-buffer CSE must cooperate with the cross-block
/// `typed_bounds` cache for computed heap slots instead of bypassing it.
#[test]
fn typed_buf_cse_cooperates_with_cross_block_typed_bounds_cache() {
    let mut b = B::new();
    let (c0, c1, c2, c3, iu) = (b.m.i32(0), b.m.i32(1), b.m.i32(2), b.m.i32(3), b.m.undef(b.i32));
    let tid = b.op(0, "threadId.i32", b.i32, 93, &[c0]);
    let slot = b.m.bin(0, Bin::Add, tid, c1);
    let h = b.heap(0, slot, 10, 9);
    let cond = b.m.cmp(0, pred::NE, tid, c0);
    // Two loads in entry (triggers `local_tbuf_cse` AND populates cross-block `typed_bounds`).
    let r0 = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[h, c0, iu]);
    let r1 = b.op(0, "bufferLoad.f32", b.res_ret, 68, &[h, c1, iu]);
    let x0 = b.m.extract(0, r0, 0);
    let x1 = b.m.extract(0, r1, 0);
    let s0 = b.m.bin(0, Bin::Add, x0, x1);

    let then_bb = b.m.new_block();
    let join_bb = b.m.new_block();
    b.m.terminate(0, Term::CondBr(cond, then_bb, join_bb));

    // Two more loads of the same computed handle in a dominated block `then_bb`.
    let r2 = b.op(then_bb, "bufferLoad.f32", b.res_ret, 68, &[h, c2, iu]);
    let r3 = b.op(then_bb, "bufferLoad.f32", b.res_ret, 68, &[h, c3, iu]);
    let x2 = b.m.extract(then_bb, r2, 0);
    let x3 = b.m.extract(then_bb, r3, 0);
    let s1 = b.m.bin(then_bb, Bin::Add, x2, x3);
    let st = b.m.bin(then_bb, Bin::Add, s0, s1);
    b.m.terminate(then_bb, Term::Br(join_bb));

    let phi = b.m.phi(join_bb, b.f32);
    b.m.set_phi(phi, vec![(s0, 0), (st, then_bb)]);
    let uav = b.binding(join_bb, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let bits = b.m.cast(join_bb, Cast::Bitcast, phi, b.i32);
    b.store(join_bb, uav, c0, bits);
    b.m.terminate(join_bb, Term::Ret);

    let msl = source(&print_with(&b, Options { typed_buf_cse: true, ..Options::DEFAULT }));
    let body = kernel_body(&msl);
    assert_eq!(body.matches("vm_skip(").count(), 1, "must reuse cross-block vm_skip:\n{body}");
    assert_eq!(body.matches(".get_width()").count(), 1, "must reuse cross-block get_width:\n{body}");
}

/// W12-294 Part B (`ballot`): 32-bit `simd_ballot` and `simd_prefix_exclusive_sum` for
/// `WavePrefixCountBits` under `Ballot` and `All`.
#[test]
fn agx_vec_ballot_part_b_ballot_and_prefix_count_bits() {
    use super::AgxVecBallotOpt;
    let mut b = B::new();
    let (i32, four) = (b.i32, b.four);
    let tid = b.thread_x(0);
    let lane = b.op(0, "waveGetLaneIndex", i32, 111, &[]);
    let three = b.m.i32(3);
    let odd = b.m.cmp(0, pred::IUGT, lane, three);
    let mask = b.op(0, "waveActiveBallot", four, 116, &[odd]);
    let lo = b.m.extract(0, mask, 0);
    let pre = b.op(0, "wavePrefixCountBits", i32, 136, &[odd]);
    let sum = b.m.bin(0, Bin::Add, lo, pre);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, sum);
    b.m.terminate(0, Term::Ret);

    let off = source(&print_with(&b, Options::DEFAULT));
    assert!(off.contains("ulong vm_m = ulong(simd_vote::vote_t(simd_ballot("));
    assert!(off.contains("popcount(uint(simd_vote::vote_t(simd_ballot("));
    assert!(!off.contains("simd_prefix_exclusive_sum(uint("));

    for mode in [AgxVecBallotOpt::Ballot, AgxVecBallotOpt::All] {
        let on = source(&print_with(&b, Options { agx_vec_ballot: mode, ..Options::DEFAULT }));
        assert!(!on.contains("vm_m >> 32"), "{mode:?}:\n{on}");
        assert!(on.contains("= uint(simd_vote::vote_t(simd_ballot("), "{mode:?}:\n{on}");
        assert!(on.contains("simd_prefix_exclusive_sum(uint("), "{mode:?}:\n{on}");
        assert!(!on.contains("popcount(uint(simd_vote::vote_t(simd_ballot("), "{mode:?}:\n{on}");
    }
}

/// W12-294 Part C (`atomic`): SIMD-coalesced uniform-address `vm_atomic_add` on root and dynamic
/// heap UAVs (compute only), leaving non-Add atomics untouched.
#[test]
fn agx_vec_ballot_part_c_atomic_add_coalescing() {
    use super::AgxVecBallotOpt;
    let mut b = B::new();
    let i32 = b.i32;
    let tid = b.thread_x(0);
    let root_uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let heap_uav = b.heap(0, tid, 11 | 0x1000, 0);
    let (add_op, min_op, undef, one, zero) = (b.m.i32(0), b.m.i32(6), b.m.undef(i32), b.m.i32(1), b.m.i32(0));
    let r0 = b.op(0, "atomicBinOp.i32", i32, 78, &[root_uav, add_op, zero, undef, undef, one]);
    let r1 = b.op(0, "atomicBinOp.i32", i32, 78, &[heap_uav, add_op, zero, undef, undef, one]);
    let r2 = b.op(0, "atomicBinOp.i32", i32, 78, &[root_uav, min_op, zero, undef, undef, one]);
    let s0 = b.m.bin(0, Bin::Add, r0, r1);
    let s1 = b.m.bin(0, Bin::Add, s0, r2);
    b.store(0, root_uav, tid, s1);
    b.m.terminate(0, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        let base = Options { addr, ..Options::DEFAULT };
        let off = source(&print_with(&b, base));
        assert!(!off.contains("vm_atomic_add("));
        for mode in [AgxVecBallotOpt::Atomic, AgxVecBallotOpt::All] {
            let on = source(&print_with(&b, Options { agx_vec_ballot: mode, ..base }));
            assert!(on.contains("static inline uint vm_atomic_add("), "{addr:?} {mode:?}");
            assert!(on.contains("vm_atomic_add(vm_b, vm_o, 0x1u, true)"), "{addr:?} {mode:?}:\n{on}");
            assert!(on.contains("vm_atomic_add(vm_b, vm_o, 0x1u, simd_all("), "{addr:?} {mode:?}:\n{on}");
            assert!(on.contains("atomic_fetch_min_explicit("), "{addr:?} {mode:?}:\n{on}");
        }
    }
}

/// W12-294 Part C (`atomic`) fragment gate: `vm_atomic_add` is NEVER emitted in fragments
/// (`self.io.is_none()` at `ops.rs:2895`) because pixel helper lanes participate in `simd_*`
/// reductions. Removing `self.io.is_none()` causes this test to fail.
#[test]
fn agx_vec_ballot_part_c_fragment_gate() {
    use super::AgxVecBallotOpt;
    let mut b = B::new();
    let i32 = b.i32;
    let root_uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let (add_op, undef, one, zero) = (b.m.i32(0), b.m.undef(i32), b.m.i32(1), b.m.i32(0));
    let r0 = b.op(0, "atomicBinOp.i32", i32, 78, &[root_uav, add_op, zero, undef, undef, one]);
    b.store(0, root_uav, zero, r0);
    b.m.terminate(0, Term::Ret);

    let io = super::fragment::Io::default();
    for addr in [Addr::Wide, Addr::U32] {
        for mode in [AgxVecBallotOpt::Atomic, AgxVecBallotOpt::All] {
            let (_roots, body) = super::ops::print_fragment(
                &b.m,
                &io,
                addr,
                false,
                false,
                false,
                false,
                TexReadOpt::Off,
                false,
                false,
                false,
                crate::emit::AgxFp16SatOpt::Off,
                mode,
            )
            .expect("print_fragment");
            assert!(
                !body.contains("vm_atomic_add("),
                "fragment must NOT emit SIMD-coalesced vm_atomic_add ({addr:?} {mode:?}):\n{body}"
            );
            assert!(
                body.contains("atomic_fetch_add_explicit("),
                "fragment must keep per-lane atomic_fetch_add_explicit ({addr:?} {mode:?}):\n{body}"
            );
        }
    }
}

/// W12-308 Fix 2: under `lean: true`, emit `fast::divide(x, y)` for `f32` `Bin::SDiv` (not `f16`)
/// and unary `(-y)` for `(-0.0f) - y` / `(-0.0h) - y`, while NEVER rewriting `(+0.0f) - y`
/// (`+0.0 - (+0.0) = +0.0` vs `-(+0.0) = -0.0`) and leaving `lean: false` byte-identical.
#[test]
fn w12_308_lean_fast_divide_and_fneg() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let x = b.m.cast(0, Cast::UiToFp, tid, b.f32);
    let one = b.m.f32(1.0f32.to_bits());
    let neg_zero_f = b.m.f32(0x8000_0000);
    let pos_zero_f = b.m.f32(0x0000_0000);
    let i16_ty = b.m.int(16);
    let half_ty = b.m.half();
    let hx = b.m.cast(0, Cast::FpTrunc, x, half_ty);
    let nz16 = b.m.int_const(i16_ty, 0x8000);
    let one16 = b.m.int_const(i16_ty, 0x3c00);
    let neg_zero_h = b.m.cast(0, Cast::Bitcast, nz16, half_ty);
    let one_h = b.m.cast(0, Cast::Bitcast, one16, half_ty);

    let fdiv = b.m.bin(0, Bin::SDiv, one, x);
    let hdiv = b.m.bin(0, Bin::SDiv, one_h, hx);
    let fneg = b.m.bin(0, Bin::Sub, neg_zero_f, fdiv);
    let hneg = b.m.bin(0, Bin::Sub, neg_zero_h, hdiv);
    let pos_sub = b.m.bin(0, Bin::Sub, pos_zero_f, fneg);
    let h_bits = b.m.cast(0, Cast::Bitcast, hneg, i16_ty);
    let h_word = b.m.cast(0, Cast::ZExt, h_bits, b.i32);
    let f_bits = b.m.cast(0, Cast::Bitcast, pos_sub, b.i32);
    let sum = b.m.bin(0, Bin::Add, f_bits, h_word);
    let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, out, tid, sum);
    b.m.terminate(0, Term::Ret);

    let off_full = source(&print_with(&b, Options { lean: false, ..Options::DEFAULT }));
    let on_full = source(&print_with(&b, Options { lean: true, ..Options::DEFAULT }));
    let off = kernel_body(&off_full);
    let on = kernel_body(&on_full);

    assert!(!off.contains("fast::divide("), "lean=false must keep bare /:\n{off}");
    assert!(off.contains("as_type<float>(0x80000000u) - "), "lean=false must keep fsub -0.0f:\n{off}");

    assert_eq!(on.matches("fast::divide(").count(), 1, "lean=true must emit fast::divide for f32 only:\n{on}");
    assert!(on.contains(" / "), "lean=true must keep bare / for half:\n{on}");
    assert!(!on.contains("as_type<float>(0x80000000u) - "), "lean=true must fold -0.0f - y to (-y):\n{on}");
    assert!(on.contains("as_type<float>(0x00000000u) - "), "lean=true must NOT fold +0.0f - y:\n{on}");
    assert!(on.matches("(-v").count() >= 2, "lean=true must emit unary (-y) for f32 & f16:\n{on}");
}

/// W12-308 Fix 3:
/// - Compute shaders with > 32 barriers still cache reused `vm_heap_buf` indices under `bounds_v2`.
/// - Dynamic-offset VRL `else` slow arms are NOT wrapped in dead `vm_bg` coalescing runs.
/// - U32 CBV row offset replaces `vm_off_mad(row, 16u, 0u)` with overflow-exact shift (and bare
///   `<< 4u` when `row` is proven `LShr(_, >= 4)`).
#[test]
fn w12_308_bounds_v2_high_barriers_vrl_slow_and_cbv_shift() {
    // Part A: > 32 barriers in compute shader must NOT disable `vm_heap_buf` caching.
    {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let c0 = b.m.i32(0);
        let c4 = b.m.i32(4);
        let c9 = b.m.i32(9);
        let one = b.m.i8(1);
        let align = b.m.i32(4);
        let iu = b.m.undef(b.i32);
        let idx = b.m.bin(0, Bin::Add, tid, c4);
        let srv = b.heap(0, idx, 11, 0);
        let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        let mut acc = c0;
        for k in 0..35u32 {
            let off = b.m.i32(k * 4);
            let r = b.op(0, "rawBufferLoad.i32", b.res_ret, 139, &[srv, off, iu, one, align]);
            let v = b.m.extract(0, r, 0);
            acc = b.m.bin(0, Bin::Add, acc, v);
            b.op(0, "barrier", b.void, 80, &[c9]);
        }
        b.store(0, out, tid, acc);
        b.m.terminate(0, Term::Ret);

        let off_full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v2: false, ..Options::DEFAULT }));
        let on_full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v2: true, ..Options::DEFAULT }));
        let off_src = kernel_body(&off_full);
        let on_src = kernel_body(&on_full);
        let h_off = off_src.matches("vm_heap_buf(").count();
        let h_on = on_src.matches("vm_heap_buf(").count();
        assert_eq!(h_off, 1, "baseline should cache vm_heap_buf once:\n{off_src}");
        assert!(h_on <= h_off, "bounds_v2=1 must not emit more vm_heap_buf ({h_on}) than bounds_v2=0 ({h_off}):\n{on_src}");
    }

    // Part B: Dynamic-offset VRL diamond `else` slow arm must NOT get dead `vm_bg` coalescing.
    {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let c0 = b.m.i32(0);
        let c3 = b.m.i32(3);
        let c4 = b.m.i32(4);
        let c8 = b.m.i32(8);
        let c12 = b.m.i32(12);
        let c16 = b.m.i32(16);
        let m1 = b.m.i8(1);
        let m15 = b.m.i8(0xf);
        let iu = b.m.undef(b.i32);
        let srv = b.heap(0, c4, 11, 0);
        let dims_ty = b.m.named_struct("dx.types.Dimensions", vec![b.i32; 4]);
        let d = b.op(0, "getDimensions", dims_ty, 72, &[srv, iu]);
        let size = b.m.extract(0, d, 0);
        let room = b.m.cmp(0, pred::IUGE, size, c16);
        let last = b.m.bin(0, Bin::Sub, size, c16);
        let inside = b.m.cmp(0, pred::IULE, tid, last);
        let lo = b.m.bin(0, Bin::And, tid, c3);
        let aligned = b.m.cmp(0, pred::EQ, lo, c0);
        let h1 = b.m.bin(0, Bin::And, room, inside);
        let held = b.m.bin(0, Bin::And, h1, aligned);
        let (fast_bb, slow_bb, join_bb) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        b.m.terminate(0, Term::CondBr(held, fast_bb, slow_bb));

        let fl = b.op(fast_bb, "rawBufferLoad.i32", b.res_ret, 139, &[srv, tid, iu, m15, c4]);
        let f0 = b.m.extract(fast_bb, fl, 0);
        let f1 = b.m.extract(fast_bb, fl, 1);
        let f2 = b.m.extract(fast_bb, fl, 2);
        let f3 = b.m.extract(fast_bb, fl, 3);
        let fs = b.m.bin(fast_bb, Bin::Add, f0, f1);
        let fs = b.m.bin(fast_bb, Bin::Add, fs, f2);
        let fs = b.m.bin(fast_bb, Bin::Add, fs, f3);
        b.m.terminate(fast_bb, Term::Br(join_bb));

        let o1 = b.m.bin(slow_bb, Bin::Add, tid, c4);
        let o2 = b.m.bin(slow_bb, Bin::Add, tid, c8);
        let o3 = b.m.bin(slow_bb, Bin::Add, tid, c12);
        let l0 = b.op(slow_bb, "rawBufferLoad.i32", b.res_ret, 139, &[srv, tid, iu, m1, c4]);
        let l1 = b.op(slow_bb, "rawBufferLoad.i32", b.res_ret, 139, &[srv, o1, iu, m1, c4]);
        let l2 = b.op(slow_bb, "rawBufferLoad.i32", b.res_ret, 139, &[srv, o2, iu, m1, c4]);
        let l3 = b.op(slow_bb, "rawBufferLoad.i32", b.res_ret, 139, &[srv, o3, iu, m1, c4]);
        let s0 = b.m.extract(slow_bb, l0, 0);
        let s1 = b.m.extract(slow_bb, l1, 0);
        let s2 = b.m.extract(slow_bb, l2, 0);
        let s3 = b.m.extract(slow_bb, l3, 0);
        let ss = b.m.bin(slow_bb, Bin::Add, s0, s1);
        let ss = b.m.bin(slow_bb, Bin::Add, ss, s2);
        let ss = b.m.bin(slow_bb, Bin::Add, ss, s3);
        b.m.terminate(slow_bb, Term::Br(join_bb));

        let phi = b.m.phi(join_bb, b.i32);
        b.m.set_phi(phi, vec![(fs, fast_bb), (ss, slow_bb)]);
        let out = b.binding(join_bb, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(join_bb, out, tid, phi);
        b.m.terminate(join_bb, Term::Ret);

        let on_full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v2: true, ..Options::DEFAULT }));
        let on_src = kernel_body(&on_full);
        assert!(!on_src.contains("vm_bg"), "VRL slow arm must NOT emit dead vm_bg coalescing:\n{on_src}");
        assert!(on_src.contains("packed_uint4"), "VRL fast arm must still emit unchecked packed_uint4:\n{on_src}");
    }

    // Part C: U32 CBV row offset replaces `vm_off_mad(row, 16u, 0u)` with shift + exact overflow saturation.
    {
        let mut b = B::new();
        let tid = b.thread_x(0);
        let c4 = b.m.i32(4);
        let row_shifted = b.m.bin(0, Bin::LShr, tid, c4);
        let cbv = b.heap(0, c4, 13, 0);
        let cb_ret = b.m.named_struct("dx.types.CBufRet.i32", vec![b.i32; 4]);
        let r_dyn = b.op(0, "cbufferLoadLegacy.i32", cb_ret, 59, &[cbv, tid]);
        let r_shr = b.op(0, "cbufferLoadLegacy.i32", cb_ret, 59, &[cbv, row_shifted]);
        let x0 = b.m.extract(0, r_dyn, 0);
        let x1 = b.m.extract(0, r_shr, 0);
        let sum = b.m.bin(0, Bin::Add, x0, x1);
        let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, out, tid, sum);
        b.m.terminate(0, Term::Ret);

        let base_full = source(&print_with(&b, Options { addr: Addr::U32, lean: false, bounds_v2: false, ..Options::DEFAULT }));
        let base_src = kernel_body(&base_full);
        assert_eq!(base_src.matches("vm_off_mad(").count(), 2, "baseline keeps vm_off_mad:\n{base_src}");

        for opt in [
            Options { addr: Addr::U32, lean: true, bounds_v2: false, ..Options::DEFAULT },
            Options { addr: Addr::U32, lean: false, bounds_v2: true, ..Options::DEFAULT },
        ] {
            let full = source(&print_with(&b, opt));
            let src = kernel_body(&full);
            assert!(!src.contains("vm_off_mad("), "must eliminate vm_off_mad:\n{src}");
            assert!(src.contains(">= 0x10000000u ? 0xffffffffu : ("), "unbounded row must saturate at 0x10000000u:\n{src}");
            assert!(src.contains(" << 4u;"), "LShr(4) row must use bare shift:\n{src}");
        }

        // Exact boundary equivalence between `vm_off_mad(row, 16, 0)` and shift saturation.
        let vm_off_mad_16 = |row: u32| -> u32 {
            let prod = u64::from(row) * 16;
            if (prod >> 32) != 0 { 0xffff_ffff } else { prod as u32 }
        };
        let shift_sat_16 = |row: u32| -> u32 {
            if row >= 0x1000_0000 { 0xffff_ffff } else { row << 4 }
        };
        for row in [0u32, 1, 7, 0x0fff_fffe, 0x0fff_ffff, 0x1000_0000, 0x1000_0001, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
            assert_eq!(shift_sat_16(row), vm_off_mad_16(row), "mismatch at row={row:#x}");
        }
    }
}

/// W12-308 / W12-320: 3D multi-tap SRV (`Hw`) caches `vm_tex_meta` once and keeps lazy
/// `get_width`/`get_height`/`get_depth` behind short-circuit `||` so OOB-safe textures run zero
/// dimension queries, while UAV (`reads_alpha`) hoists dimensions once with branchless `&`.
#[test]
fn w12_308_tex_read_hoists_3d_hw_fallback_and_uav_branchless() {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let (res_ret, zero) = (b.res_ret, b.m.i32(0));
    let one = b.m.i32(1);
    let seven = b.m.i32(7);
    let eight = b.m.i32(8);
    let srv3d = b.heap(0, seven, 4, 0x409);
    let uav3d = b.heap(0, eight, 4 | 0x1000, 0x409);
    let c1 = b.m.bin(0, Bin::Add, tid, one);
    let s0 = b.op(0, "textureLoad.f32", res_ret, 66, &[srv3d, zero, tid, tid, tid, zero, zero, zero]);
    let s1 = b.op(0, "textureLoad.f32", res_ret, 66, &[srv3d, zero, c1, tid, tid, zero, zero, zero]);
    let u0 = b.op(0, "textureLoad.f32", res_ret, 66, &[uav3d, zero, tid, tid, tid, zero, zero, zero]);
    let u1 = b.op(0, "textureLoad.f32", res_ret, 66, &[uav3d, zero, c1, tid, tid, zero, zero, zero]);
    let a0 = b.m.extract(0, s0, 3);
    let a1 = b.m.extract(0, s1, 3);
    let a2 = b.m.extract(0, u0, 3);
    let a3 = b.m.extract(0, u1, 3);
    let acc = b.m.bin(0, Bin::Add, a0, a1);
    let acc = b.m.bin(0, Bin::Add, acc, a2);
    let acc = b.m.bin(0, Bin::Add, acc, a3);
    let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    let bits = b.m.cast(0, Cast::Bitcast, acc, b.i32);
    b.store(0, out, tid, bits);
    b.m.terminate(0, Term::Ret);

    let hw_full = source(&print_with(&b, Options { tex_read: TexReadOpt::Hw, ..Options::DEFAULT }));
    let hw = kernel_body(&hw_full);
    assert_eq!(hw.matches("vm_tex_meta(res, 0x7u)").count(), 1, "SRV Hw must cache vm_tex_meta once:\n{hw}");
    assert!(!hw.contains("vm_h0.get_width()"), "SRV Hw must not unconditionally hoist width:\n{hw}");
    assert!(!hw.contains("vm_h0.get_height()"), "SRV Hw must not unconditionally hoist height:\n{hw}");
    assert!(!hw.contains("vm_h0.get_depth()"), "SRV Hw must not unconditionally hoist depth:\n{hw}");
    assert!(
        hw.contains("(vm_td0 & 1u) != 0u || ((vm_c.x < vm_t.get_width()) & (vm_c.y < vm_t.get_height()) & (vm_c.z < vm_t.get_depth())) ? vm_t.read(vm_c, 0u)"),
        "SRV Hw must guard dimension queries behind short-circuit ||:\n{hw}"
    );
    assert_eq!(hw.matches("vm_h1.get_width()").count(), 1, "UAV must hoist width once:\n{hw}");
    assert_eq!(hw.matches("vm_h1.get_height()").count(), 1, "UAV must hoist height once:\n{hw}");
    assert_eq!(hw.matches("vm_h1.get_depth()").count(), 1, "UAV must hoist depth once:\n{hw}");
    assert!(!hw.contains("vm_tex_meta(res, 0x8u)"), "UAV must never query SRV vm_tex_meta:\n{hw}");
    assert!(!hw.contains(" && "), "must use branchless & for dimension clauses:\n{hw}");
}

/// W12-320 Bug #1: a fenced compute shader emits zero `#` lines inside `vm_main` so
/// `lean::scope()` succeeds and scopes cross-block SSA variables instead of falling back to
/// flat top-level mutable declarations.
#[test]
fn w12_320_fenced_kernel_keeps_lean_scoping_and_zero_body_preprocessor() {
    let mut b = B::new();
    let bb1 = b.m.new_block();
    let bb2 = b.m.new_block();
    let tid = b.thread_x(0);
    let one = b.m.i32(1);
    let zero = b.m.i32(0);
    let sum = b.m.bin(0, Bin::Add, tid, one);
    let cond = b.m.cmp(0, pred::NE, tid, zero);
    let (void, mode) = (b.void, b.m.i32(10));
    b.op(0, "barrier", void, 80, &[mode]);
    b.m.terminate(0, Term::CondBr(cond, bb1, bb2));

    let out = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(bb1, out, tid, sum);
    b.m.terminate(bb1, Term::Br(bb2));
    b.m.terminate(bb2, Term::Ret);

    let plain = source(&print_with(&b, Options::DEFAULT));
    let lean = source(&print_with(&b, Options { lean: true, ..Options::DEFAULT }));
    let prelude = &lean[..lean.find("kernel void vm_main").unwrap()];
    let body = kernel_body(&lean);

    assert!(prelude.contains("static inline void vm_fence_dev_all()"), "{prelude}");
    assert!(body.contains("vm_fence_dev_all();"), "{body}");
    assert!(
        !body.lines().any(|l| l.trim_start().starts_with('#')),
        "fenced kernel body must contain zero `#` lines:\n{body}"
    );
    let top_decls = |s: &str| -> usize {
        kernel_body(s)
            .split("uint vm_j = 0u;")
            .next()
            .unwrap()
            .lines()
            .filter(|l| l.trim_start().starts_with("uint v") || l.trim_start().starts_with("bool v"))
            .count()
    };
    assert!(
        top_decls(&lean) < top_decls(&plain),
        "lean::scope() must reduce top-level decls on fenced kernel (lean={} plain={}):\n{lean}",
        top_decls(&lean),
        top_decls(&plain)
    );
}

/// W12-316: `bounds_v3` lever parsing, Lever 2A aligned/tail-free helpers, Lever 2B KnownBits +
/// disjoint-OR + scaled-size guard + generalized VRL collapse + structured `vm_off_mad` elision,
/// and Lever 2C `contract(on)` under `math_mode(safe)`.
#[test]
fn w12_316_bounds_v3_lever_aligned_vrl_and_contract_on() {
    for on in ["1", " 1", "on", " on\n"] {
        assert!(super::bounds_v3_lever_on(Some(on)), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("ON"), Some("01"), Some("2")] {
        assert!(!super::bounds_v3_lever_on(off), "{off:?}");
    }

    let mut b = B::new();
    let (i32t, f32t, void, res_ret, dims_ty) = (b.i32, b.f32, b.void, b.res_ret, b.dims);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let m1 = b.m.i8(1);
    let m3 = b.m.i8(0x3);
    let mf = b.m.i8(0xf);

    let tid = b.thread_x(0);
    let c0 = b.m.i32(0);
    let c1 = b.m.i32(1);
    let c2 = b.m.i32(2);
    let c3 = b.m.i32(3);
    let c4 = b.m.i32(4);
    let c9 = b.m.i32(9);
    let c16 = b.m.i32(16);
    let c0x20 = b.m.i32(0x20);
    let c0xff = b.m.i32(0xff);

    let heap_srv = b.heap(0, c1, 11, 0);
    let heap_uav = b.heap(0, c2, 11 | 0x1000, 0);
    let struct_srv = b.heap(0, c3, 12, 16);

    // 1) 16B-aligned load (`tid << 4`) -> `vm_ld4_a16`, 8B-aligned load (`tid << 3`) -> `vm_ld2_a8`.
    let off16 = b.m.bin(0, Bin::Shl, tid, c4);
    let off8 = b.m.bin(0, Bin::Shl, tid, c3);
    let l16 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, off16, undef, mf, align]);
    let l16_0 = b.m.extract(0, l16, 0);
    let l8 = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, off8, undef, m3, align]);
    let l8_0 = b.m.extract(0, l8, 0);

    // 2) Bounded structured buffer `(tid & 0xff) * 16 + 0` -> elides `vm_off_mad` in U32!
    let idx_small = b.m.bin(0, Bin::And, tid, c0xff);
    let ls = b.op(0, "bufferLoad.f32", res_ret, 68, &[struct_srv, idx_small, c0]);
    let ls_0 = b.m.extract(0, ls, 0);

    // 3) Variable-offset 16B-aligned non-wrapping VRL diamond `(tid << 9) | 0x20` -> collapsed!
    let base512 = b.m.bin(0, Bin::Shl, tid, c9);
    let at_or = b.m.bin(0, Bin::Or, base512, c0x20);
    let d_dims = b.op(0, "getDimensions", dims_ty, 72, &[heap_srv, undef]);
    let d_sz = b.m.extract(0, d_dims, 0);
    let d_room = b.m.cmp(0, pred::IUGE, d_sz, c16);
    let d_last = b.m.bin(0, Bin::Sub, d_sz, c16);
    let d_in = b.m.cmp(0, pred::IULE, at_or, d_last);
    let d_and = b.m.bin(0, Bin::And, d_room, d_in);
    let d_low = b.m.bin(0, Bin::And, at_or, c3);
    let d_al = b.m.cmp(0, pred::EQ, d_low, c0);
    let d_held = b.m.bin(0, Bin::And, d_and, d_al);
    let fast_bb = b.m.new_block();
    let slow_bb = b.m.new_block();
    let join_bb = b.m.new_block();
    b.m.terminate(0, Term::CondBr(d_held, fast_bb, slow_bb));

    let fl = b.op(fast_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, at_or, undef, mf, align]);
    let fl0 = b.m.extract(fast_bb, fl, 0);
    b.m.terminate(fast_bb, Term::Br(join_bb));

    let mut sls = Vec::new();
    for k in 0..4u32 {
        let dk = b.m.i32(4 * k);
        let ok = b.m.bin(slow_bb, Bin::Add, at_or, dk);
        let sl = b.op(slow_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, ok, undef, m1, align]);
        sls.push(b.m.extract(slow_bb, sl, 0));
    }
    b.m.terminate(slow_bb, Term::Br(join_bb));

    let phi0 = b.m.phi(join_bb, f32t);
    b.m.set_phi(phi0, vec![(fl0, fast_bb), (sls[0], slow_bb)]);

    // 4) Dominating scaled-size guard: `if (tid < (size >> 4)) { rawBufferLoad(heap_srv, tid << 4, 0xf) }`
    let s_dims = b.op(join_bb, "getDimensions", dims_ty, 72, &[heap_srv, undef]);
    let s_sz = b.m.extract(join_bb, s_dims, 0);
    let s_cnt = b.m.bin(join_bb, Bin::LShr, s_sz, c4);
    let s_ok = b.m.cmp(join_bb, pred::IULT, tid, s_cnt);
    let guarded_bb = b.m.new_block();
    let exit_bb = b.m.new_block();
    b.m.terminate(join_bb, Term::CondBr(s_ok, guarded_bb, exit_bb));

    let gl = b.op(guarded_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, off16, undef, mf, align]);
    let gl0 = b.m.extract(guarded_bb, gl, 0);
    // 5) 16B-aligned store (`tid << 4`) -> `vm_st4_a16`.
    let sum = b.m.bin(guarded_bb, Bin::Add, l16_0, l8_0);
    let sum = b.m.bin(guarded_bb, Bin::Add, sum, ls_0);
    let sum = b.m.bin(guarded_bb, Bin::Add, sum, phi0);
    let sum = b.m.bin(guarded_bb, Bin::Add, sum, gl0);
    let sum_i = b.m.cast(guarded_bb, Cast::Bitcast, sum, i32t);
    b.op(guarded_bb, "rawBufferStore.i32", void, 140, &[heap_uav, off16, undef, sum_i, sum_i, sum_i, sum_i, mf, align]);
    b.m.terminate(guarded_bb, Term::Br(exit_bb));
    b.m.terminate(exit_bb, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        let off = Options { addr, lean: true, fast_bounds: true, bounds_v2: true, bounds_v3: false, ..Options::DEFAULT };
        let on = Options { bounds_v3: true, ..off };
        let s_off = source(&print_with(&b, off));
        let s_on = source(&print_with(&b, on));

        // Lever 2C: Safe math keeps math_mode(safe) + MSL 3.2 guard, flips contract(off) -> contract(on).
        assert!(s_off.contains("#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n"));
        assert!(s_on.contains("#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(on)\n"));
        assert!(s_on.contains(super::SAFE_NEEDS_MSL_3_2));

        // Lever 2A: zero _tail, zero vm_bfits, zero vm_bin in entire BOUNDS_V3 source!
        assert!(!s_on.contains("_tail"), "{addr:?}: BOUNDS_V3 must emit zero _tail:\n{s_on}");
        assert!(!s_on.contains("vm_bfits"), "{addr:?}: BOUNDS_V3 must emit zero vm_bfits:\n{s_on}");
        assert!(!s_on.contains("vm_bin"), "{addr:?}: BOUNDS_V3 must emit zero vm_bin:\n{s_on}");
        assert!(s_on.contains("vm_ld4_a16("), "{addr:?}: 16B-aligned load must use vm_ld4_a16:\n{s_on}");
        assert!(s_on.contains("vm_ld2_a8("), "{addr:?}: 8B-aligned load must use vm_ld2_a8:\n{s_on}");
        assert!(s_on.contains("vm_st4_a16("), "{addr:?}: 16B-aligned store must use vm_st4_a16:\n{s_on}");

        // Lever 2B: collapsed variable-offset VRL diamond + unchecked scaled-size guard + elided vm_off_mad!
        let body = kernel_body(&s_on);
        assert!(body.contains("*(device const packed_uint4*)(vm_b.p + vm_o)"), "{addr:?}: scaled-size guard must make load unchecked:\n{body}");
        assert!(!body.contains("vm_off_mad("), "{addr:?}: bounded structured buffer must elide vm_off_mad:\n{body}");
        // Only the explicit scaled-size guard's `.size` remains (the VRL diamond's `getDimensions` was collapsed!).
        assert_eq!(body.matches(".size)").count(), 1, "{addr:?}: variable VRL diamond must collapse:\n{body}");
    }
}

/// W12-316 Lever 2B: Loop-invariant and affine-IV preheader range hoisting in U32 and Wide
/// (positive case: descriptor `heap_srv` is guaranteed read in dominating block 0).
#[test]
fn w12_316_bounds_v3_loop_hoisting() {
    let mut b = B::new();
    let (i32t, f32t, void, res_ret) = (b.i32, b.f32, b.void, b.res_ret);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let m1 = b.m.i8(1);
    let mf = b.m.i8(0xf);

    let tid = b.thread_x(0);
    let c0 = b.m.i32(0);
    let c1 = b.m.i32(1);
    let c2 = b.m.i32(2);
    let c4 = b.m.i32(4);
    let c6 = b.m.i32(6);
    let base = b.m.bin(0, Bin::Shl, tid, c6);
    let n_bound = b.m.i32(8);
    let heap_srv = b.heap(0, c1, 11, 0);
    let heap_uav = b.heap(0, c2, 11 | 0x1000, 0);

    // Dominating read of `heap_srv` in block 0 guarantees `res[1]` is valid on loop entry.
    let pre = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, c0, undef, m1, align]);
    let pre0 = b.m.extract(0, pre, 0);

    let header = b.m.new_block();
    let body_bb = b.m.new_block();
    let exit_bb = b.m.new_block();
    b.m.terminate(0, Term::Br(header));

    let iv = b.m.phi(header, i32t);
    let acc = b.m.phi(header, f32t);
    let cond = b.m.cmp(header, pred::IULT, iv, n_bound);
    b.m.terminate(header, Term::CondBr(cond, body_bb, exit_bb));

    // Affine load: `base + (iv << 4)` (16B-aligned) + loop-invariant load at `base`.
    let iv16 = b.m.bin(body_bb, Bin::Shl, iv, c4);
    let off = b.m.bin(body_bb, Bin::Add, base, iv16);
    let lv = b.op(body_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, off, undef, mf, align]);
    let lv0 = b.m.extract(body_bb, lv, 0);
    let linv = b.op(body_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, base, undef, m1, align]);
    let linv0 = b.m.extract(body_bb, linv, 0);
    let acc1 = b.m.bin(body_bb, Bin::Add, acc, lv0);
    let acc2 = b.m.bin(body_bb, Bin::Add, acc1, linv0);
    let iv_next = b.m.bin(body_bb, Bin::Add, iv, c1);
    b.m.terminate(body_bb, Term::Br(header));

    b.m.set_phi(iv, vec![(c0, 0), (iv_next, body_bb)]);
    b.m.set_phi(acc, vec![(pre0, 0), (acc2, body_bb)]);

    let bits = b.m.cast(exit_bb, Cast::Bitcast, acc, i32t);
    b.op(exit_bb, "rawBufferStore.i32", void, 140, &[heap_uav, c0, undef, bits, undef, undef, undef, m1, align]);
    b.m.terminate(exit_bb, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        let on = Options { addr, lean: true, bounds_v3: true, ..Options::DEFAULT };
        let full = source(&print_with(&b, on));
        let body = kernel_body(&full);
        assert!(body.contains("vm_lg0 = "), "{addr:?}: must hoist affine preheader guard vm_lg0:\n{body}");
        assert!(body.contains("vm_lg1 = "), "{addr:?}: must hoist invariant preheader guard vm_lg1:\n{body}");
        let lg0_pos = body.find("vm_lg0 = ").unwrap();
        let while_pos = body.find("while (true)").unwrap();
        assert!(lg0_pos < while_pos, "{addr:?}: vm_lg0 must be emitted in preheader BEFORE while (true):\n{body}");
        assert!(body.contains("vm_lg0 ? uint4(*(device const packed_uint4*)"), "{addr:?}: inner loop must use hoisted vm_lg0:\n{body}");
    }
}

/// W12-316 P1 #1 regression: never speculate `vm_heap_buf(res, <idx>)` in a loop preheader
/// when that descriptor is only read conditionally inside the loop body (e.g., `if (v9)`),
/// while still hoisting when the descriptor is guaranteed read in a dominating block or
/// unconditionally in the loop header before any branch/discard.
#[test]
fn w12_316_bounds_v3_no_speculative_preheader_heap_read() {
    // 1) Negative probe (Fable's exact shape): dynamic heap index `v_idx` ONLY read inside
    // `if (v_cond)` in the loop body -> MUST NOT hoist `vm_heap_buf(res, v_idx)` into preheader!
    let build_probe = |dominating_read: bool, header_read: bool| {
        let mut b = B::new();
        let (i32t, f32t, void, res_ret) = (b.i32, b.f32, b.void, b.res_ret);
        let undef = b.m.undef(i32t);
        let align = b.m.i32(4);
        let m1 = b.m.i8(1);
        let c0 = b.m.i32(0);
        let c1 = b.m.i32(1);
        let c2 = b.m.i32(2);
        let c4 = b.m.i32(4);
        let c8 = b.m.i32(8);
        let f0 = b.m.f32(0);

        let tid = b.thread_x(0);
        let heap_dyn = b.heap(0, tid, 11, 0);
        let heap_uav = b.heap(0, c2, 11 | 0x1000, 0);
        let init_acc = if dominating_read {
            let dl = b.op(0, "rawBufferLoad.f32", res_ret, 139, &[heap_dyn, c0, undef, m1, align]);
            b.m.extract(0, dl, 0)
        } else {
            f0
        };

        let header = b.m.new_block();
        let cond_bb = b.m.new_block();
        let then_bb = b.m.new_block();
        let latch_bb = b.m.new_block();
        let exit_bb = b.m.new_block();
        b.m.terminate(0, Term::Br(header));

        let iv = b.m.phi(header, i32t);
        let acc = b.m.phi(header, f32t);
        let acc_h = if header_read {
            let hl = b.op(header, "rawBufferLoad.f32", res_ret, 139, &[heap_dyn, c0, undef, m1, align]);
            let hl0 = b.m.extract(header, hl, 0);
            b.m.bin(header, Bin::Add, acc, hl0)
        } else {
            acc
        };
        let in_loop = b.m.cmp(header, pred::IULT, iv, c8);
        b.m.terminate(header, Term::CondBr(in_loop, cond_bb, exit_bb));

        // Guarded inner branch `if (tid != 0)` around the only read of `heap_dyn`!
        let v_guard = b.m.cmp(cond_bb, pred::NE, tid, c0);
        b.m.terminate(cond_bb, Term::CondBr(v_guard, then_bb, latch_bb));

        let lv = b.op(then_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_dyn, c4, undef, m1, align]);
        let lv0 = b.m.extract(then_bb, lv, 0);
        let acc_then = b.m.bin(then_bb, Bin::Add, acc_h, lv0);
        b.m.terminate(then_bb, Term::Br(latch_bb));

        let acc_latch = b.m.phi(latch_bb, f32t);
        b.m.set_phi(acc_latch, vec![(acc_then, then_bb), (acc_h, cond_bb)]);
        let iv_next = b.m.bin(latch_bb, Bin::Add, iv, c1);
        b.m.terminate(latch_bb, Term::Br(header));

        b.m.set_phi(iv, vec![(c0, 0), (iv_next, latch_bb)]);
        b.m.set_phi(acc, vec![(init_acc, 0), (acc_latch, latch_bb)]);

        let bits = b.m.cast(exit_bb, Cast::Bitcast, acc_h, i32t);
        b.op(exit_bb, "rawBufferStore.i32", void, 140, &[heap_uav, c0, undef, bits, undef, undef, undef, m1, align]);
        b.m.terminate(exit_bb, Term::Ret);
        b
    };

    for addr in [Addr::Wide, Addr::U32] {
        let opts = Options { addr, lean: true, bounds_v3: true, ..Options::DEFAULT };

        // Negative: conditional-only heap read inside loop body MUST NOT hoist!
        let neg = build_probe(false, false);
        let neg_full = source(&print_with(&neg, opts));
        let neg_body = kernel_body(&neg_full);
        assert!(!neg_body.contains("vm_lg"), "{addr:?}: speculative preheader hoist must be suppressed:\n{neg_body}");
        assert!(!neg_body.contains("vm_lb"), "{addr:?}: speculative vm_heap_buf in preheader must not exist:\n{neg_body}");
        let while_pos = neg_body.find("while (true)").unwrap();
        assert!(
            !neg_body[..while_pos].contains("vm_heap_buf(res, v"),
            "{addr:?}: dynamic vm_heap_buf must not execute before loop:\n{neg_body}"
        );

        // Positive A: read in dominating block -> hoisting fires!
        let pos_dom = build_probe(true, false);
        let dom_full = source(&print_with(&pos_dom, opts));
        let dom_body = kernel_body(&dom_full);
        assert!(dom_body.contains("vm_lg0 = "), "{addr:?}: dominating read must allow hoisting:\n{dom_body}");

        // Positive B: read unconditionally in loop header before branch -> hoisting fires!
        let pos_hdr = build_probe(false, true);
        let hdr_full = source(&print_with(&pos_hdr, opts));
        let hdr_body = kernel_body(&hdr_full);
        assert!(hdr_body.contains("vm_lg0 = "), "{addr:?}: unconditional header read must allow hoisting:\n{hdr_body}");
    }
}

/// W12-316 P2 #1: State-machine fallback (`> MAX_PRINT_DEPTH`) with a collapsed `bounds_v3`
/// VRL diamond must skip `bv3.skipped_blocks` cleanly and leave zero undeclared variables.
#[test]
fn w12_316_bounds_v3_machine_collapsed_diamond() {
    let depth = super::ops::MAX_PRINT_DEPTH + 8;
    let mut b = B::new();
    let (i32t, f32t, void, res_ret, dims_ty) = (b.i32, b.f32, b.void, b.res_ret, b.dims);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let m1 = b.m.i8(1);
    let mf = b.m.i8(0xf);
    let c0 = b.m.i32(0);
    let c1 = b.m.i32(1);
    let c2 = b.m.i32(2);
    let c3 = b.m.i32(3);
    let c4 = b.m.i32(4);
    let c16 = b.m.i32(16);

    let tid = b.thread_x(0);
    let heap_srv = b.heap(0, c1, 11, 0);
    let heap_uav = b.heap(0, c2, 11 | 0x1000, 0);
    let at_v = b.m.bin(0, Bin::Shl, tid, c4);

    // Build a collapsible VRL diamond at block 0 before the deep nesting!
    let d_dims = b.op(0, "getDimensions", dims_ty, 72, &[heap_srv, undef]);
    let d_sz = b.m.extract(0, d_dims, 0);
    let d_room = b.m.cmp(0, pred::IUGE, d_sz, c16);
    let d_last = b.m.bin(0, Bin::Sub, d_sz, c16);
    let d_in = b.m.cmp(0, pred::IULE, at_v, d_last);
    let d_and = b.m.bin(0, Bin::And, d_room, d_in);
    let d_low = b.m.bin(0, Bin::And, at_v, c3);
    let d_al = b.m.cmp(0, pred::EQ, d_low, c0);
    let d_held = b.m.bin(0, Bin::And, d_and, d_al);

    let fast_bb = b.m.new_block();
    let slow_bb = b.m.new_block();
    let join_bb = b.m.new_block();
    b.m.terminate(0, Term::CondBr(d_held, fast_bb, slow_bb));

    let fl = b.op(fast_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, at_v, undef, mf, align]);
    let fl0 = b.m.extract(fast_bb, fl, 0);
    b.m.terminate(fast_bb, Term::Br(join_bb));

    let mut sls = Vec::new();
    for k in 0..4u32 {
        let dk = b.m.i32(4 * k);
        let ok = b.m.bin(slow_bb, Bin::Add, at_v, dk);
        let sl = b.op(slow_bb, "rawBufferLoad.f32", res_ret, 139, &[heap_srv, ok, undef, m1, align]);
        sls.push(b.m.extract(slow_bb, sl, 0));
    }
    b.m.terminate(slow_bb, Term::Br(join_bb));

    let phi0 = b.m.phi(join_bb, f32t);
    b.m.set_phi(phi0, vec![(fl0, fast_bb), (sls[0], slow_bb)]);

    // Now chain `depth` nested ifs from `join_bb` to force state-machine fallback!
    let mut at = join_bb;
    let mut joins = Vec::new();
    for k in 0..depth {
        let (deeper, other, join) = (b.m.new_block(), b.m.new_block(), b.m.new_block());
        let kc = b.m.i32(k as u32);
        let c = b.m.cmp(at, pred::NE, tid, kc);
        b.m.terminate(at, Term::CondBr(c, deeper, other));
        b.m.terminate(other, Term::Br(join));
        joins.push(join);
        at = deeper;
    }
    for &j in joins.iter().rev() {
        b.m.terminate(at, Term::Br(j));
        at = j;
    }
    let bits = b.m.cast(at, Cast::Bitcast, phi0, i32t);
    b.op(at, "rawBufferStore.i32", void, 140, &[heap_uav, c0, undef, bits, undef, undef, undef, m1, align]);
    b.m.terminate(at, Term::Ret);

    let full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v3: true, ..Options::DEFAULT }));
    let body = kernel_body(&full);
    assert!(body.contains("switch (vm_bb) {"), "must fall back to state machine:\n{body}");
    // Skipped diamond arms must be empty `break;` cases, never printing dead slow/fast loads!
    assert!(body.contains("{\nbreak;\n}"), "collapsed diamond arms must be skipped in state machine:\n{body}");
    // The slow-path load instruction `sls[0]`'s parent aggregate is dead and must NOT appear anywhere!
    let V::Inst(fl_id) = fl else { unreachable!() };
    assert!(!body.contains(&format!("v{fl_id}_")), "dead fast_bb load must not be printed:\n{body}");
    assert!(!body.contains(".size)"), "collapsed diamond getDimensions must be dead:\n{body}");
}

/// W12-316 P2 #2: Opcode 51 (`Ibfe`, sign-extending) must NOT get an unsigned upper bound,
/// while opcode 52 (`Ubfe`, zero-extending) MUST get exact unsigned `[0, (1<<w)-1]` bound.
#[test]
fn w12_316_bounds_v3_ibfe_vs_ubfe() {
    let mut b = B::new();
    let (i32t, void, res_ret) = (b.i32, b.void, b.res_ret);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let m7 = b.m.i8(0x7);
    let m1 = b.m.i8(1);
    let c0 = b.m.i32(0);
    let c8 = b.m.i32(8);

    let tid = b.thread_x(0);
    let root_srv = b.binding(0, crate::emit::ROOT_CBV_SPACE, 0, 0, 11, 0);
    let heap_uav = b.heap(0, c0, 11 | 0x1000, 0);

    // Opcode 51: Ibfe(8, 0, tid) -> can sign-extend to 0xffff_ffff!
    let ibfe = b.op(0, "tertiary.i32", i32t, 51, &[c8, c0, tid]);
    let l_ibfe = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[root_srv, ibfe, undef, m7, align]);
    let li0 = b.m.extract(0, l_ibfe, 0);
    let li2 = b.m.extract(0, l_ibfe, 2);

    // Opcode 52: Ubfe(8, 0, tid) -> strictly in [0, 255]!
    let ubfe = b.op(0, "tertiary.i32", i32t, 52, &[c8, c0, tid]);
    let l_ubfe = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[root_srv, ubfe, undef, m7, align]);
    let lu0 = b.m.extract(0, l_ubfe, 0);
    let lu2 = b.m.extract(0, l_ubfe, 2);

    let s1 = b.m.bin(0, Bin::Add, li0, li2);
    let s2 = b.m.bin(0, Bin::Add, lu0, lu2);
    let tot = b.m.bin(0, Bin::Add, s1, s2);
    b.op(0, "rawBufferStore.i32", void, 140, &[heap_uav, c0, undef, tot, undef, undef, undef, m1, align]);
    b.m.terminate(0, Term::Ret);

    let full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v3: true, ..Options::DEFAULT }));
    let body = kernel_body(&full);
    // Ibfe load must stay checked (`vm_ld2_r` + `vm_ld_r(vm_b, vm_off_add(vm_o, 8u))`).
    assert!(body.contains("vm_ld2_r(vm_b, vm_o)"), "Ibfe (opcode 51) must remain checked (vm_ld2_r):\n{body}");
    assert!(body.contains("vm_ld_r(vm_b, vm_off_add(vm_o, 8u))"), "Ibfe (opcode 51) must keep saturating vm_off_add:\n{body}");
    // Ubfe load gets exact [0, 255] bound -> `vm_ld2_nw` + `vm_ld_nw(vm_b, (vm_o + 8u))`.
    assert!(body.contains("vm_ld2_nw(vm_b, vm_o)"), "Ubfe (opcode 52) must get non-wrapping vm_ld2_nw:\n{body}");
    assert!(body.contains("vm_ld_nw(vm_b, (vm_o + 8u))"), "Ubfe (opcode 52) must elide vm_off_add:\n{body}");
}

/// W12-316 P2 #3: `plus_for` on structured buffers (`kind == 12`) must check
/// `max(index) * stride + max(element) + k <= u32::MAX` so saturated `vm_off_mad` (`0xffffffff`)
/// cannot wrap `0xffffffff + 8u` back to `7u`!
#[test]
fn w12_316_bounds_v3_structured_plus_for_no_wrap() {
    let mut b = B::new();
    let void = b.void;
    let c0 = b.m.i32(0);
    let c1 = b.m.i32(1);
    let m7 = b.m.i8(0x7);
    let mask_big = b.m.i32(0x0fff_ffff); // max(v1) + 8 fits u32, BUT v1 * 32 overflows u32!
    let mask_small = b.m.i32(0x00ff_ffff); // max(v2) * 32 + 8 = 0x1fff_ffe8 <= u32::MAX!

    let tid = b.thread_x(0);
    let struct_uav = b.heap(0, c1, 12 | 0x1000, 32);

    let v1 = b.m.bin(0, Bin::And, tid, mask_big);
    b.op(0, "bufferStore.i32", void, 69, &[struct_uav, v1, c0, tid, tid, tid, tid, m7]);

    let v2 = b.m.bin(0, Bin::And, tid, mask_small);
    b.op(0, "bufferStore.i32", void, 69, &[struct_uav, v2, c0, tid, tid, tid, tid, m7]);
    b.m.terminate(0, Term::Ret);

    let full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v3: true, ..Options::DEFAULT }));
    let body = kernel_body(&full);
    // First store: `vm_off_mad(v1, 32u, 0u)` can saturate to 0xffffffff -> MUST emit `vm_off_add(vm_o, 8u)`!
    assert!(body.contains("vm_off_mad("), "first structured store must keep vm_off_mad:\n{body}");
    assert!(body.contains("vm_st_h(vm_b, vm_off_add(vm_o, 8u),"), "structured store with saturating vm_off_mad must NOT wrap + 8u:\n{body}");
    // Second store: `v2 * 32 + 8 <= u32::MAX` -> elides BOTH `vm_off_mad` and `vm_off_add`!
    assert!(body.contains("vm_st_h(vm_b, (vm_o + 8u),"), "strictly bounded structured store may elide vm_off_add:\n{body}");
}

/// W12-316 P2 #4: In U32 loop hoist, the checked `else` branch (when `vm_lg` is false) must use
/// saturating `vm_off_add(vm_o, k)` instead of raw `vm_o + k` so an offset in the top 12 bytes
/// of `2^32` cannot wrap around to `0..11`.
#[test]
fn w12_316_bounds_v3_u32_loop_hoist_checked_fallback_saturates() {
    let mut b = B::new();
    let (i32t, void, res_ret) = (b.i32, b.void, b.res_ret);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let m1 = b.m.i8(1);
    let m7 = b.m.i8(0x7); // wide 0..2 + scalar k=2 (+8)
    let mc = b.m.i8(0xc); // wide 2..4 (+8)
    let c0 = b.m.i32(0);
    let c1 = b.m.i32(1);
    let c2 = b.m.i32(2);
    let c8 = b.m.i32(8);

    let tid = b.thread_x(0); // Unbounded! Can be 0xffff_fff8u!
    let heap_srv = b.heap(0, c1, 11, 0);
    let heap_uav = b.heap(0, c2, 11 | 0x1000, 0);

    // Dominating reads of both handles so loop hoisting is non-speculative.
    let pre = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[heap_srv, c0, undef, m1, align]);
    let pre0 = b.m.extract(0, pre, 0);
    b.op(0, "rawBufferStore.i32", void, 140, &[heap_uav, c0, undef, pre0, undef, undef, undef, m1, align]);

    let header = b.m.new_block();
    let body_bb = b.m.new_block();
    let exit_bb = b.m.new_block();
    b.m.terminate(0, Term::Br(header));

    let iv = b.m.phi(header, i32t);
    let acc = b.m.phi(header, i32t);
    let cond = b.m.cmp(header, pred::IULT, iv, c8);
    b.m.terminate(header, Term::CondBr(cond, body_bb, exit_bb));

    // Loop-invariant offset `tid` (can be 0xffff_fff8) with mask 0x7 (scalar +8) and mask 0xc (wide +8).
    let l7 = b.op(body_bb, "rawBufferLoad.i32", res_ret, 139, &[heap_srv, tid, undef, m7, align]);
    let l7_2 = b.m.extract(body_bb, l7, 2);
    let lc = b.op(body_bb, "rawBufferLoad.i32", res_ret, 139, &[heap_srv, tid, undef, mc, align]);
    let lc_2 = b.m.extract(body_bb, lc, 2);
    let s = b.m.bin(body_bb, Bin::Add, l7_2, lc_2);
    let acc1 = b.m.bin(body_bb, Bin::Add, acc, s);
    b.op(body_bb, "rawBufferStore.i32", void, 140, &[heap_uav, tid, undef, acc1, acc1, acc1, acc1, m7, align]);
    b.op(body_bb, "rawBufferStore.i32", void, 140, &[heap_uav, tid, undef, acc1, acc1, acc1, acc1, mc, align]);
    let iv_next = b.m.bin(body_bb, Bin::Add, iv, c1);
    b.m.terminate(body_bb, Term::Br(header));

    b.m.set_phi(iv, vec![(c0, 0), (iv_next, body_bb)]);
    b.m.set_phi(acc, vec![(pre0, 0), (acc1, body_bb)]);
    b.m.terminate(exit_bb, Term::Ret);

    let full = source(&print_with(&b, Options { addr: Addr::U32, lean: true, bounds_v3: true, ..Options::DEFAULT }));
    let body = kernel_body(&full);
    assert!(body.contains("vm_lg0 = "), "loop hoist must fire:\n{body}");
    // Checked fallback branches MUST use `vm_off_add(vm_o, 8u)`, NEVER raw `vm_o + 8u`!
    assert!(body.contains(": vm_ld_h(vm_b, vm_off_add(vm_o, 8u))"), "scalar load fallback must saturate +8u:\n{body}");
    assert!(body.contains(": vm_ld2_h(vm_b, vm_off_add(vm_o, 8u))"), "wide load fallback must saturate +8u:\n{body}");
    assert!(body.contains("else { vm_st_h(vm_b, vm_off_add(vm_o, 8u),"), "scalar store fallback must saturate +8u:\n{body}");
    assert!(body.contains("else { vm_st2_h(vm_b, vm_off_add(vm_o, 8u),"), "wide store fallback must saturate +8u:\n{body}");
    assert!(!body.contains("vm_ld_h(vm_b, vm_o + 8u)"), "no raw vm_o + 8u in vm_ld_h:\n{body}");
    assert!(!body.contains("vm_ld2_h(vm_b, vm_o + 8u)"), "no raw vm_o + 8u in vm_ld2_h:\n{body}");
    assert!(!body.contains("vm_st_h(vm_b, vm_o + 8u"), "no raw vm_o + 8u in vm_st_h:\n{body}");
    assert!(!body.contains("vm_st2_h(vm_b, vm_o + 8u"), "no raw vm_o + 8u in vm_st2_h:\n{body}");
}

/// Wave 12.12 seam fix: `BOUNDS_V3=1` + `AGX_VEC_BALLOT_OPT=all` with 3-element raw loads/stores
/// (`n == 3`, masks `0x7` and `0xe`, heap / non-wrapping root / general root) and uniform atomic
/// add (`vm_atomic_add`) emit `vm_ld3_{h,nw,r}`, `vm_st3_{h,nw,r}`, and `vm_atomic_add` cleanly
/// for both `Addr::Wide` and `Addr::U32`, without hitting `unreachable!()` and without `vm_bfits`/`vm_bin`.
#[test]
fn w12_12_bounds_v3_with_agx_vec_ballot_n3_and_atomic() {
    let mut b = B::new();
    let (i32t, void, res_ret) = (b.i32, b.void, b.res_ret);
    let undef = b.m.undef(i32t);
    let align = b.m.i32(4);
    let m7 = b.m.i8(0x7);
    let me = b.m.i8(0xe);
    let c0 = b.m.i32(0);
    let c1 = b.m.i32(1);
    let c8 = b.m.i32(8);

    let tid = b.thread_x(0);
    let root_srv = b.binding(0, crate::emit::ROOT_CBV_SPACE, 0, 0, 11, 0);
    let root_uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 1, 1, 11 | 0x1000, 0);
    let struct_srv = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 0, 12, 16);
    let struct_uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 3, 1, 12 | 0x1000, 16);
    let heap_srv = b.heap(0, c0, 11, 0);
    let heap_uav = b.heap(0, c1, 11 | 0x1000, 0);

    // 1. Heap raw load & store with masks 0x7 and 0xe -> vm_ld3_h / vm_st3_h.
    let lh7 = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[heap_srv, tid, undef, m7, align]);
    let lh7_0 = b.m.extract(0, lh7, 0);
    let lh7_1 = b.m.extract(0, lh7, 1);
    let lh7_2 = b.m.extract(0, lh7, 2);
    let lhe = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[heap_srv, tid, undef, me, align]);
    let lhe_1 = b.m.extract(0, lhe, 1);
    let lhe_2 = b.m.extract(0, lhe, 2);
    let lhe_3 = b.m.extract(0, lhe, 3);

    // 2. Root non-wrapping (`Ubfe(8, 0, tid)` in [0, 255]) load & store -> vm_ld3_nw / vm_st3_nw.
    let ubfe = b.op(0, "tertiary.i32", i32t, 52, &[c8, c0, tid]);
    let lnw = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[root_srv, ubfe, undef, m7, align]);
    let lnw_0 = b.m.extract(0, lnw, 0);

    // 3. Structured root & general raw root (unbounded `tid`) load & store -> vm_ld3_r / vm_st3_r.
    let lr = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[struct_srv, tid, c0, m7, align]);
    let lr_0 = b.m.extract(0, lr, 0);
    let lr_root = b.op(0, "rawBufferLoad.i32", res_ret, 139, &[root_srv, tid, undef, m7, align]);
    let lr_root_0 = b.m.extract(0, lr_root, 0);

    // 4. Atomic add on heap UAV -> vm_atomic_add without vm_bin.
    let atom = b.op(0, "atomicBinOp.i32", i32t, 78, &[heap_uav, c0, c0, undef, undef, c1]);
    let sum0 = b.m.bin(0, Bin::Add, lh7_0, lnw_0);
    let sum1 = b.m.bin(0, Bin::Add, lh7_1, lr_0);
    let sum1b = b.m.bin(0, Bin::Add, sum1, lr_root_0);
    let sum2 = b.m.bin(0, Bin::Add, lh7_2, atom);

    b.op(0, "rawBufferStore.i32", void, 140, &[heap_uav, tid, undef, sum0, sum1b, sum2, undef, m7, align]);
    b.op(0, "rawBufferStore.i32", void, 140, &[heap_uav, tid, undef, undef, lhe_1, lhe_2, lhe_3, me, align]);
    b.op(0, "rawBufferStore.i32", void, 140, &[root_uav, ubfe, undef, sum0, sum1b, sum2, undef, m7, align]);
    b.op(0, "rawBufferStore.i32", void, 140, &[struct_uav, tid, c0, sum0, sum1b, sum2, undef, m7, align]);
    b.op(0, "rawBufferStore.i32", void, 140, &[root_uav, tid, undef, sum0, sum1b, sum2, undef, m7, align]);
    b.m.terminate(0, Term::Ret);

    for addr in [Addr::Wide, Addr::U32] {
        let full = source(&print_with(
            &b,
            Options {
                addr,
                lean: true,
                bounds_v3: true,
                agx_vec_ballot: super::AgxVecBallotOpt::All,
                ..Options::DEFAULT
            },
        ));
        let body = kernel_body(&full);
        for want_decl in [
            "static inline uint3 vm_ld3_h(",
            "static inline void vm_st3_h(",
            "static inline uint3 vm_ld3_nw(",
            "static inline void vm_st3_nw(",
            "static inline uint3 vm_ld3_r(",
            "static inline void vm_st3_r(",
            "static inline uint vm_atomic_add(",
        ] {
            assert!(full.contains(want_decl), "{addr:?}: missing prelude decl {want_decl}");
        }
        assert!(!full.contains("vm_bfits"), "{addr:?}: bounds_v3 must not emit vm_bfits");
        assert!(!full.contains("vm_bin"), "{addr:?}: bounds_v3 must not emit vm_bin");
        for want_call in [
            "vm_ld3_h(vm_b,",
            "vm_st3_h(vm_b,",
            "vm_ld3_nw(vm_b,",
            "vm_st3_nw(vm_b,",
            "vm_ld3_r(vm_b,",
            "vm_st3_r(vm_b,",
            "vm_atomic_add(vm_b,",
        ] {
            assert!(body.contains(want_call), "{addr:?}: missing body call {want_call}:\n{body}");
        }
    }
}
