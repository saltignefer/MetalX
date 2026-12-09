//! Golden MSL of synthetic modules ([`crate::golden_tests`]): the thread group attribute,
//! wide and 32-bit addressing, the math-mode pragmas with `fast::divide`, and barriers and
//! fences with their memory flags. Every module is built here by [`super::B`]; the printer
//! runs with the exchange lever pinned off, so the environment does not move the text.

use super::{
    Addr, B, Bin, Cast, Kernel, MathMode, Options, Term, U32, kernel_body, layout, print,
    print_with, source,
};
use crate::agx_exchange_slim::{self, Mode};
use crate::golden_tests::Golden;

/// `s` without its prelude: the lines through `using namespace metal;` (the include and the
/// math pragmas), then the kernel from its attribute on. Sections of a group whose prelude is
/// not what they pin hold this; one full section per group keeps the prelude pinned.
fn head_and_kernel(s: &str) -> String {
    let using = "using namespace metal;\n";
    let head = &s[..s.find(using).expect("the using line") + using.len()];
    let kernel = &s[s.find("[[max_total_threads_per_threadgroup").expect("the attribute")..];
    format!("{head}// (prelude, constant tables and defines left out)\n{kernel}")
}

/// A raw-buffer store of the thread's id: the smallest kernel the printer writes.
fn store_tid() -> B {
    let mut b = B::new();
    let tid = b.thread_x(0);
    let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
    b.store(0, uav, tid, tid);
    b.m.terminate(0, Term::Ret);
    b
}

/// `[[max_total_threads_per_threadgroup(N)]]` is the product of the group's sizes (a zero
/// size counts as one), on the line before the kernel.
#[test]
fn golden_threadgroup_attribute() {
    agx_exchange_slim::with(Mode::Off, || {
        let b = store_tid();
        let mut g = Golden::default();
        for threads in [[8, 4, 2], [1, 1, 1], [64, 1, 1], [16, 16, 0]] {
            let k = print(&b.m, threads, Some(32)).unwrap_or_else(|e| panic!("{e}"));
            let s = source(&k);
            g.section(&format!("threads {threads:?}"), &head_and_kernel(&s));
        }
        g.check("msl/threadgroup_attribute.metal");
    });
}

/// Raw, structured and constant-buffer reads and a masked raw store, printed with `ulong`
/// offsets ([`Addr::Wide`]) and with `uint` ones ([`Addr::U32`], `DIRECT_MSL_U32_ADDR`).
#[test]
fn golden_wide_and_u32_addressing() {
    agx_exchange_slim::with(Mode::Off, || {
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
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, cx);
        b.m.terminate(0, Term::Ret);

        let wide = source(&print_with(&b, Options::DEFAULT));
        let narrow = source(&print_with(&b, U32));
        assert!(kernel_body(&wide).contains("ulong vm_o"), "{wide}");
        assert!(!kernel_body(&narrow).contains("ulong"), "{narrow}");
        Golden::default()
            .section("Addr::Wide", &wide)
            .section("Addr::U32", &narrow)
            .check("msl/addressing.metal");
        assert_eq!(print_with(&b, U32).options().addr, Addr::U32);
    });
}

/// Float arithmetic with a divide: the safe pragmas (with the MSL 3.2 guard), the fast ones,
/// bounds-v3's `contract(on)` under safe math, and the lean form's `fast::divide`.
#[test]
fn golden_math_mode_pragmas() {
    agx_exchange_slim::with(Mode::Off, || {
        let mut b = B::new();
        let ud = b.binding(0, 0, 0, 2, 13, 16);
        let row = b.m.i32(0);
        let r = b.op(0, "cbufferLoadLegacy.i32", b.cbuf_ret, 59, &[ud, row]);
        let f32 = b.f32;
        let [x, y, z] = [0, 1, 2].map(|k| {
            let dword = b.m.extract(0, r, k);
            b.m.cast(0, Cast::Bitcast, dword, f32)
        });
        let prod = b.m.bin(0, Bin::Mul, x, y);
        let sum = b.m.bin(0, Bin::Add, prod, z);
        let quot = b.m.bin(0, Bin::SDiv, sum, y);
        let fused = b.op(0, "tertiary.f32", f32, 46, &[quot, x, z]);
        let i32 = b.i32;
        let bits = b.m.cast(0, Cast::Bitcast, fused, i32);
        let tid = b.thread_x(0);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, bits);
        b.m.terminate(0, Term::Ret);

        let with = |options: Options, math: MathMode| {
            let k: Kernel = print_with(&b, options);
            k.source(&layout(&k), math).unwrap_or_else(|e| panic!("{e}"))
        };
        let lean = Options { lean: true, ..Options::DEFAULT };
        let bounds_v3 = Options { bounds_v3: true, ..Options::DEFAULT };
        let safe = with(Options::DEFAULT, MathMode::Safe);
        assert!(!safe.contains("fast::divide"), "{safe}");
        assert!(with(lean, MathMode::Safe).contains("fast::divide("));
        Golden::default()
            .section("safe", &safe)
            .section("fast", &head_and_kernel(&with(Options::DEFAULT, MathMode::Fast)))
            .section("safe, bounds_v3 (contract on)", &head_and_kernel(&with(bounds_v3, MathMode::Safe)))
            .section("safe, lean (fast::divide)", &head_and_kernel(&with(lean, MathMode::Safe)))
            .check("msl/math_mode.metal");
    });
}

/// Every barrier form the printer takes, in one kernel: group syncs with no, group-shared,
/// UAV and both memory flags, and fences alone (no sync bit) at group and device scope.
/// Neither form is a `simdgroup_barrier`: a SIMD group runs in lockstep on Apple GPUs.
#[test]
fn golden_barriers_and_fences() {
    agx_exchange_slim::with(Mode::Off, || {
        let mut b = B::new();
        let i32 = b.i32;
        let arr = b.m.array(64, i32);
        let lds = b.m.global("lds", arr, 3);
        let tid = b.thread_x(0);
        let slot = b.m.element(0, lds, tid);
        b.m.store(0, slot, tid);
        let void = b.void;
        // sync | lds, sync, sync | group UAV, sync | device UAV | lds, then fences alone:
        // device UAV, group UAV, lds, everything at device scope.
        for mode in [9, 1, 5, 11, 2, 4, 8, 10] {
            let mode = b.m.i32(mode);
            b.op(0, "barrier", void, 80, &[mode]);
        }
        let one = b.m.i32(1);
        let other = b.m.bin(0, Bin::Xor, tid, one);
        let there = b.m.element(0, lds, other);
        let v = b.m.load(0, there);
        let uav = b.binding(0, crate::emit::ROOT_CBV_SPACE, 2, 1, 11 | 0x1000, 0);
        b.store(0, uav, tid, v);
        b.m.terminate(0, Term::Ret);
        let s = source(&b.print());
        assert_eq!(kernel_body(&s).matches("threadgroup_barrier(").count(), 4, "{s}");
        assert!(!s.contains("simdgroup_barrier"), "{s}");
        Golden::default().section("barriers", &s).check("msl/barriers.metal");
    });
}
