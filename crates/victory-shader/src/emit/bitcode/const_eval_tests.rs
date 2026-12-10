//! Evaluates on the CPU a value the lowering built from constants only: the
//! float arithmetic as IEEE 754 (subnormals kept, as a host that does not
//! flush them), so tests see what a translated operation gives without a GPU.

use crate::fxhash::FxHashMap;

use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// The bits of `v` (an `i1` as 0 or 1). Panics on anything that is not a
/// constant expression of the operations modelled here.
pub(in crate::emit) fn constant_bits(m: &Module, v: V) -> u64 {
    constant_bits_given(m, v, &|name, _| panic!("a value read by {name}"))
}

/// [`constant_bits`], with field `n` of what a call of `name` returns (a
/// load, say) given by `given(name, n)`.
pub(in crate::emit) fn constant_bits_given(m: &Module, v: V, given: &dyn Fn(&str, u32) -> u64) -> u64 {
    eval(m, v, &mut FxHashMap::default(), given)
}

/// The calls one run of `m`'s code makes from the entry, in order, as
/// (callee, call, arguments): each branch goes where its condition, taken
/// as [`constant_bits_given`] takes it, leads, up to a return. Loops are
/// not followed past one pass through the blocks.
pub(in crate::emit) fn calls_run(m: &Module, given: &dyn Fn(&str, u32) -> u64) -> Vec<(String, V, Vec<V>)> {
    let mut calls = Vec::new();
    let mut block = 0;
    for _ in 0..m.blocks.len() {
        for &i in &m.blocks[block].body {
            if let Op::Call(f, args) = &m.insts[i as usize].op {
                calls.push((m.funcs[*f as usize].name.clone(), V::Inst(i), args.clone()));
            }
        }
        block = match m.blocks[block].term {
            Some(Term::Br(next)) => next,
            Some(Term::CondBr(c, then, other)) => if constant_bits_given(m, c, given) != 0 { then } else { other },
            _ => break,
        };
    }
    calls
}

/// Evaluate a lane's expression with supplied SSA results for operations
/// that require other lanes, such as derivatives and ballots.
pub(in crate::emit) fn bits_with_results(
    m: &Module,
    v: V,
    results: &[(V, u64)],
    given: &dyn Fn(&str, u32) -> u64,
) -> u64 {
    let mut memo = results.iter().map(|&(v, bits)| {
        let V::Inst(i) = v else { panic!("expected an instruction result") };
        (i, bits)
    }).collect();
    eval(m, v, &mut memo, given)
}

/// The float compare predicates (0 to 15) of the compares `v` is computed from.
pub(in crate::emit) fn float_compares(m: &Module, v: V) -> Vec<u8> {
    let (mut seen, mut stack, mut preds) = (crate::fxhash::FxHashSet::default(), vec![v], Vec::new());
    while let Some(v) = stack.pop() {
        let V::Inst(i) = v else { continue };
        if !seen.insert(i) {
            continue;
        }
        let op = &m.insts[i as usize].op;
        if let Op::Cmp(p, ..) = op
            && *p <= pred::TRUE
        {
            preds.push(*p);
        }
        super::for_each_operand(op, |x| stack.push(x));
    }
    preds
}

fn eval(m: &Module, v: V, memo: &mut FxHashMap<u32, u64>, given: &dyn Fn(&str, u32) -> u64) -> u64 {
    let i = match v {
        V::Const(c) => {
            let (ty, k) = &m.consts[c as usize];
            return match (k, &m.types[ty.0 as usize]) {
                (Const::Int(n), TypeDef::Int(bits)) => *n as u64 & mask(*bits),
                (Const::Float(bits), _) => u64::from(*bits),
                (k, t) => panic!("an unexpected constant {k:?} of {t:?}"),
            };
        }
        V::Inst(i) => i,
        v => panic!("an unexpected value {v:?}"),
    };
    if let Some(&x) = memo.get(&i) {
        return x;
    }
    let inst = &m.insts[i as usize];
    let float = |x: u64| f32::from_bits(x as u32);
    let bits_of = |f: f32| u64::from(f.to_bits());
    let r = match &inst.op {
        Op::Bin(op, a, b) => {
            let (a, b) = (eval(m, *a, memo, given), eval(m, *b, memo, given));
            match &m.types[inst.ty.0 as usize] {
                TypeDef::Float => {
                    let (x, y) = (float(a), float(b));
                    bits_of(match op {
                        Bin::Add => x + y,
                        Bin::Sub => x - y,
                        Bin::Mul => x * y,
                        Bin::SDiv => x / y,
                        op => panic!("a float {op:?}"),
                    })
                }
                // Half sums, differences and products: exact in f32 but for one rounding,
                // so rounding that once more to nearest even gives the half's own result.
                TypeDef::Half => {
                    let (x, y) = (crate::bvh::half_to_f32(a as u16), crate::bvh::half_to_f32(b as u16));
                    u64::from(half_ieee(match op {
                        Bin::Add => x + y,
                        Bin::Sub => x - y,
                        Bin::Mul => x * y,
                        op => panic!("a half {op:?}"),
                    }))
                }
                TypeDef::Int(bits) => {
                    let r = match op {
                        Bin::Add => a.wrapping_add(b),
                        Bin::Sub => a.wrapping_sub(b),
                        Bin::Mul => a.wrapping_mul(b),
                        Bin::And => a & b,
                        Bin::Or => a | b,
                        Bin::Xor => a ^ b,
                        Bin::Shl => a << b,
                        Bin::LShr => a >> b,
                        Bin::AShr => ((((a << (64 - bits)) as i64) >> (64 - bits)) >> b) as u64,
                        op => panic!("an integer {op:?}"),
                    };
                    r & mask(*bits)
                }
                t => panic!("a binary operation of {t:?}"),
            }
        }
        Op::Cmp(p, a, b) => {
            let operands = m.type_of(*a);
            let (a, b) = (eval(m, *a, memo, given), eval(m, *b, memo, given));
            let holds = if *p <= pred::TRUE {
                let (x, y) = (float(a), float(b));
                // Bits 0-2: equal, greater, less; bit 3: or unordered.
                if x.is_nan() || y.is_nan() {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                }
            } else {
                let TypeDef::Int(bits) = m.types[operands.0 as usize] else {
                    panic!("an integer compare of a non-integer");
                };
                let signed = |x: u64| ((x << (64 - bits)) as i64) >> (64 - bits);
                match *p {
                    pred::EQ => a == b,
                    pred::NE => a != b,
                    pred::IUGT => a > b,
                    pred::IUGE => a >= b,
                    pred::IULT => a < b,
                    pred::IULE => a <= b,
                    pred::SGT => signed(a) > signed(b),
                    pred::SGE => signed(a) >= signed(b),
                    pred::SLT => signed(a) < signed(b),
                    _ => signed(a) <= signed(b),
                }
            };
            u64::from(holds)
        }
        Op::Select(c, t, f) => {
            let c = eval(m, *c, memo, given);
            eval(m, if c != 0 { *t } else { *f }, memo, given)
        }
        Op::Cast(Cast::UiToFp, x) => bits_of(eval(m, *x, memo, given) as f32),
        // `fptrunc float to half`: IEEE, to nearest even (the NaN it makes is not relied on).
        Op::Cast(Cast::FpTrunc, x) => u64::from(half_ieee(float(eval(m, *x, memo, given)))),
        Op::Cast(Cast::FpToSi | Cast::FpToUi, x) => {
            let x = f64::from(float(eval(m, *x, memo, given))).trunc();
            if matches!(inst.op, Op::Cast(Cast::FpToSi, _)) {
                assert!((f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x), "poison fptosi of {x}");
                u64::from(x as i32 as u32)
            } else {
                assert!((0.0..=f64::from(u32::MAX)).contains(&x), "poison fptoui of {x}");
                u64::from(x as u32)
            }
        }
        Op::Cast(Cast::Bitcast, x) => eval(m, *x, memo, given),
        Op::Cast(Cast::ZExt, x) => eval(m, *x, memo, given),
        Op::Cast(Cast::Trunc, x) => {
            let TypeDef::Int(bits) = m.types[inst.ty.0 as usize] else {
                panic!("a truncation to a non-integer");
            };
            eval(m, *x, memo, given) & mask(bits)
        }
        Op::Extract(V::Inst(j), n) if matches!(m.insts[*j as usize].op, Op::Call(..)) => {
            let Op::Call(f, _) = &m.insts[*j as usize].op else { unreachable!() };
            given(&m.funcs[*f as usize].name, *n)
        }
        Op::Call(f, args) => {
            let name = m.funcs[*f as usize].name.as_str();
            let opcode = eval(m, args[0], memo, given);
            if name == "dx.op.threadIdInGroup.i32" && opcode == 95 {
                return given(name, eval(m, args[1], memo, given) as u32);
            }
            // FMad.f16, modelled fused (one rounding), as the console's v_fma_f16 rounds. DXIL
            // lets a host compute it as a product and a sum each rounded to half instead
            // (0x3C01 * 0x3BFE + 0xBC00: fused 0x8010, apart 0x0000), so a value here that
            // passes through FMad.f16 is the fused host's only: v_pk_fma_f16 takes it under
            // VICTORY_FLOAT_LEAN=all alone (lower/f16_packed.rs).
            if name == "dx.op.tertiary.f16" && opcode == 46 {
                let [a, b, c] = std::array::from_fn(|n| eval(m, args[n + 1], memo, given) as u16);
                return u64::from(half_fma(a, b, c));
            }
            if name == "dx.op.unary.f16" && opcode == 6 {
                let h = eval(m, args[1], memo, given) as u16;
                return u64::from(h & 0x7FFF);
            }
            if name == "dx.op.unary.f16" && opcode == 7 {
                let h = eval(m, args[1], memo, given) as u16;
                return u64::from(if h & 0x8000 != 0 || h & 0x7FFF > 0x7C00 {
                    0
                } else {
                    h.min(0x3C00)
                });
            }
            if name == "dx.op.binary.f16" && matches!(opcode, 35 | 36) {
                let [a, b] = std::array::from_fn(|n| crate::bvh::half_to_f32(eval(m, args[n + 1], memo, given) as u16));
                return u64::from(half_ieee(if opcode == 35 { a.max(b) } else { a.min(b) }));
            }
            if name == "dx.op.legacyF32ToF16" {
                return u64::from(half_rne(float(eval(m, args[1], memo, given))));
            }
            if name == "dx.op.legacyF16ToF32" {
                let half = eval(m, args[1], memo, given) as u16;
                return bits_of(crate::bvh::half_to_f32(half));
            }
            let x: Vec<f32> = args[1..].iter().map(|&a| float(eval(m, a, memo, given))).collect();
            bits_of(match (name, opcode) {
                ("dx.op.unary.f32", 6) => x[0].abs(),
                ("dx.op.unary.f32", 7) => x[0].clamp(0.0, 1.0),
                ("dx.op.unary.f32", 21) => x[0].exp2(),
                ("dx.op.unary.f32", 23) => x[0].log2(),
                ("dx.op.unary.f32", 24) => x[0].sqrt(),
                ("dx.op.unary.f32", 27) => x[0].floor(),
                // FMad: fused here, as the hosts that fuse it.
                ("dx.op.tertiary.f32", 46) => x[0].mul_add(x[1], x[2]),
                ("dx.op.binary.f32", 35) => x[0].max(x[1]),
                ("dx.op.binary.f32", 36) => x[0].min(x[1]),
                _ => panic!("an unexpected call {name} {opcode}"),
            })
        }
        op => panic!("an unexpected operation {op:?}"),
    };
    memo.insert(i, r);
    r
}

/// `x` rounded to the nearest half, ties to even.
fn half_rne(x: f32) -> u16 {
    let lo = crate::bvh::tests::f32_to_half(x, false);
    let hi = crate::bvh::tests::f32_to_half(x, true);
    let below = x - crate::bvh::half_to_f32(lo);
    let above = crate::bvh::half_to_f32(hi) - x;
    if above < below || (above == below && lo & 1 != 0) { hi } else { lo }
}

/// [`half_rne`] as a native half operation rounds: a zero keeps `x`'s sign (also one that
/// underflows), 65520 and up (the next half past the largest) is infinity, NaN the quiet NaN.
fn half_ieee(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    if x.abs() >= 65520.0 {
        return sign | 0x7C00;
    }
    let h = half_rne(x);
    if h & 0x7FFF == 0 { sign } else { h }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

/// Exact AMD fused multiply-add reference: represent halves in units of
/// 2^-24, sum the product and accumulator in units of 2^-48, then round once
/// to nearest even. The NaN payload is not specified by this reference.
fn half_fma(a: u16, b: u16, c: u16) -> u16 {
    if [a, b, c].iter().any(|h| h & 0x7C00 == 0x7C00) {
        let f = |h| f64::from(crate::bvh::half_to_f32(h));
        let r = f(a) * f(b) + f(c);
        return if r.is_nan() { 0x7E00 } else if r > 0.0 { 0x7C00 } else { 0xFC00 };
    }
    let units = |h: u16| -> i128 {
        let (e, f) = (h >> 10 & 0x1F, i128::from(h & 0x3FF));
        let magnitude = if e == 0 { f } else { (f | 0x400) << (e - 1) };
        if h & 0x8000 != 0 { -magnitude } else { magnitude }
    };
    let sum = units(a) * units(b) + (units(c) << 24);
    if sum == 0 {
        return (a ^ b) & c & 0x8000;
    }
    let sign = if sum < 0 { 0x8000 } else { 0 };
    let mag = sum.unsigned_abs();
    let round_shift = |n: u32| {
        let (q, rest, half) = (mag >> n, mag & ((1 << n) - 1), 1 << (n - 1));
        q + u128::from(rest > half || (rest == half && q & 1 != 0))
    };
    let log2 = 127 - mag.leading_zeros();
    if log2 < 34 {
        return sign | round_shift(24) as u16;
    }
    let (mut exp, mut q) = (log2 - 33, round_shift(log2 - 10));
    if q == 2048 {
        exp += 1;
        q = 1024;
    }
    sign | if exp >= 31 { 0x7C00 } else { ((exp << 10) as u16) | (q - 1024) as u16 }
}

#[cfg(test)]
mod tests {
    use super::super::{Module, Term};
    use super::constant_bits;

    /// The colour-export guard clears every NaN and infinity (with
    /// infinities held, `VICTORY_NAN_GUARD_INF`, the default: ±65504); the
    /// store guard only the NaN the GPU makes, so an integer's bits
    /// (all-ones, other NaN patterns) and the infinities pass.
    #[test]
    fn the_store_guard_keeps_integer_bits_the_export_guard_clears() {
        const MAX: u32 = super::super::HALF_MAX_BITS;
        let mut m = Module::default();
        let b = m.new_block();
        let f32t = m.float();
        // (input, export, store, export holding infinities, store holding them)
        for (bits, export, store, export_held, store_held) in [
            (0x3F80_0000u32, 0x3F80_0000u32, 0x3F80_0000u32, 0x3F80_0000u32, 0x3F80_0000u32),
            (0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000),
            (0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000),
            (0x7F7F_FFFF, 0x7F7F_FFFF, 0x7F7F_FFFF, 0x7F7F_FFFF, 0x7F7F_FFFF),
            (0x7FC0_0000, 0, 0, 0, 0),
            (0xFFC0_0000, 0, 0, 0, 0),
            (0x7F80_0000, 0, 0x7F80_0000, MAX, 0x7F80_0000),
            (0xFF80_0000, 0, 0xFF80_0000, MAX | 0x8000_0000, 0xFF80_0000),
            // integers that are NaN patterns: kept by the store guard only
            (0xFFFF_FFFF, 0, 0xFFFF_FFFF, 0, 0xFFFF_FFFF),
            (0x7FFF_FFFF, 0, 0x7FFF_FFFF, 0, 0x7FFF_FFFF),
            (0x7F80_0001, 0, 0x7F80_0001, 0, 0x7F80_0001),
            (0xFFC0_0001, 0, 0xFFC0_0001, 0, 0xFFC0_0001),
        ] {
            let i = m.i32(bits);
            let x = m.cast(b, super::super::Cast::Bitcast, i, f32t);
            for (hold, export, store) in [(false, export, store), (true, export_held, store_held)] {
                let e = m.finite_or_zero_f32(b, x, hold);
                let s = m.made_nan_to_zero_f32(b, x);
                assert_eq!(constant_bits(&m, e) as u32, export, "export guard of {bits:#010x}, hold {hold}");
                assert_eq!(constant_bits(&m, s) as u32, store, "store guard of {bits:#010x}, hold {hold}");
            }
        }
        m.terminate(b, Term::Ret);
    }
}
