//! 64-bit integers by their 32-bit halves ([`super::super::Options::narrow64`],
//! `VICTORY_SHADER_DIRECT_MSL_CS=1` on the GPU side): AGX has no 64-bit integer ALU, so a
//! `ulong` is a pair of registers and every operation on it several instructions.
//!
//! The lowering writes the guest's 64-bit shifts (`v_lshlrev_b64`, `v_lshrrev_b64`), the
//! unsigned high multiply of its magic-number divisions and its lane masks as `i64` values
//! built from `i32` ones, and reads back only their halves (`trunc`, `trunc(x >> 32)`). An
//! `i64` value of the forms below has both halves as `uint` expressions of `i32` values:
//!
//! * a constant;
//! * `zext` of an `i1`/`i8`/`i16`/`i32` (high half `0u`);
//! * `and`, `or`, `xor` of two such (half by half);
//! * `shl` and `lshr` of one by a constant below 64 (a shift of the pair: the halves'
//!   shifts and the bits carried across);
//! * `mul` of two whose high halves are both `0u` (low half `a * b`, high `mulhi(a, b)`).
//!
//! Every operand comes from the same block (its `i32` leaves are then in scope wherever the
//! value is read in that block). A `trunc` to `i32` of such a value in its block prints as its
//! low half. A value whose only readers are those `trunc`s and other such values (none printed)
//! is not printed at all, nor declared. Each half is the exact `i32` of LLVM's `i64` result;
//! `scripts/formal/direct_msl_cs/check.py` proves the forms against the 64-bit operations.

use super::*;

/// The longest half expression kept: past it the value stays a printed `ulong`.
const MAX_HALF: usize = 240;

/// How deep [`P::const_u64`] looks through instructions for a shift amount.
const CONST_DEPTH: u32 = 6;

impl P<'_> {
    /// Fills [`P::trunc_lo`] and [`P::unprinted`] (see the module notes).
    pub(super) fn narrow_i64(&mut self) {
        let m = self.m;
        let n = self.live.len();
        let mut block = vec![usize::MAX; n];
        for b in 0..m.view_block_count() {
            for &i in m.view_body(b) {
                block[i as usize] = b;
            }
        }
        let mut halves: Vec<Option<(String, String)>> = vec![None; n];
        for b in 0..m.view_block_count() {
            for &i in m.view_body(b) {
                if self.live[i as usize] {
                    halves[i as usize] = self.halves_of(i, b, &halves, &block);
                }
            }
        }
        // The `trunc`s to `i32` that print as a low half.
        let mut trunc_of = vec![None; n];
        for b in 0..m.view_block_count() {
            for &i in m.view_body(b) {
                let (t, op) = m.view_inst(i);
                if let OpView::Cast(Cast::Trunc, V::Inst(a)) = op
                    && matches!(m.view_ty(t), TyView::Int(32))
                    && block[a as usize] == b
                    && let Some((lo, _)) = &halves[a as usize]
                {
                    trunc_of[i as usize] = Some(a);
                    self.trunc_lo.insert(i, lo.clone());
                }
            }
        }
        // Unprinted: values with halves read only by those `trunc`s and other unprinted ones.
        let mut gone: Vec<bool> = halves.iter().map(Option::is_some).collect();
        let mut roots = Vec::new();
        for b in 0..m.view_block_count() {
            for &j in m.view_phis(b).iter().chain(m.view_body(b)) {
                if self.live[j as usize] && !gone[j as usize] {
                    roots.push(j);
                }
            }
            if let Some(Term::CondBr(V::Inst(a), ..)) = m.view_term(b)
                && std::mem::take(&mut gone[a as usize])
            {
                roots.push(a);
            }
        }
        keep_read_whole(&mut gone, roots, |j, keep| {
            for_each_operand(m.view_inst(j).1, |v| {
                if let V::Inst(a) = v
                    && trunc_of[j as usize] != Some(a)
                {
                    keep(a);
                }
            });
        });
        if self.unprinted.len() < gone.len() {
            self.unprinted.resize(gone.len(), false);
        }
        for (dst, g) in self.unprinted.iter_mut().zip(gone) {
            *dst |= g;
        }
    }

    /// The halves of `i64` instruction `i` in block `b`, if it is one of the module notes'
    /// forms over values with halves in `halves`.
    fn halves_of(
        &self,
        i: u32,
        b: usize,
        halves: &[Option<(String, String)>],
        block: &[usize],
    ) -> Option<(String, String)> {
        let m = self.m;
        let (t, op) = m.view_inst(i);
        if !matches!(m.view_ty(t), TyView::Int(64)) {
            return None;
        }
        let of = |v: V| -> Option<(String, String)> {
            match v {
                V::Const(_) => {
                    let x = self.const_u64(v, 0)?;
                    Some((
                        format!("{:#x}u", x as u32),
                        format!("{:#x}u", (x >> 32) as u32),
                    ))
                }
                V::Inst(a) if block[a as usize] == b => halves[a as usize].clone(),
                _ => None,
            }
        };
        let (lo, hi) = match op {
            OpView::Cast(Cast::ZExt, x) => {
                let xs = self.val(x).ok()?;
                match m.view_ty(m.view_type_of(x)) {
                    TyView::Int(32) => (xs, zero()),
                    TyView::Int(1 | 8 | 16) => (format!("uint({xs})"), zero()),
                    _ => return None,
                }
            }
            OpView::Bin(op @ (Bin::And | Bin::Or | Bin::Xor), x, y) => {
                let ((xl, xh), (yl, yh)) = (of(x)?, of(y)?);
                (bitwise(op, &xl, &yl), bitwise(op, &xh, &yh))
            }
            OpView::Bin(op @ (Bin::Shl | Bin::LShr), x, y) => {
                let (xl, xh) = of(x)?;
                let c = self.const_u64(y, 0)?;
                if c >= 64 {
                    return None;
                }
                if op == Bin::Shl {
                    shl_pair(&xl, &xh, c as u32)
                } else {
                    let (h, l) = shl_pair_rev(&xh, &xl, c as u32);
                    (l, h)
                }
            }
            OpView::Bin(Bin::Mul, x, y) => {
                let ((xl, xh), (yl, yh)) = (of(x)?, of(y)?);
                if !(is_zero(&xh) && is_zero(&yh)) {
                    return None;
                }
                (format!("({xl} * {yl})"), format!("mulhi({xl}, {yl})"))
            }
            _ => return None,
        };
        (lo.len() <= MAX_HALF && hi.len() <= MAX_HALF).then_some((lo, hi))
    }

    /// `v` as a constant: a literal, or integer arithmetic of constants up to [`CONST_DEPTH`]
    /// instructions deep (a shift amount the lowering masks, `0x8u & 0x3fu`), cut to its width.
    pub(super) fn const_u64(&self, v: V, depth: u32) -> Option<u64> {
        let m = self.m;
        let bits = match m.view_ty(m.view_type_of(v)) {
            TyView::Int(w @ (1 | 8 | 16 | 32 | 64)) => w,
            _ => return None,
        };
        let cut = |x: u64| {
            if bits == 64 {
                x
            } else {
                x & ((1u64 << bits) - 1)
            }
        };
        match v {
            V::Const(_) => m.int_value(v).map(|x| cut(x as u64)),
            V::Inst(i) if depth < CONST_DEPTH => match m.view_inst(i).1 {
                OpView::Cast(Cast::ZExt | Cast::Trunc, x) => self.const_u64(x, depth + 1).map(cut),
                OpView::Bin(op, x, y) => {
                    let (x, y) = (self.const_u64(x, depth + 1)?, self.const_u64(y, depth + 1)?);
                    let r = match op {
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Shl if y < u64::from(bits) => x << y,
                        Bin::LShr if y < u64::from(bits) => x >> y,
                        _ => return None,
                    };
                    Some(cut(r))
                }
                _ => None,
            },
            _ => None,
        }
    }
}

/// Clears `gone` for every value an instruction kept reads whole: the `roots` (printed, or a
/// branch condition) and, transitively, each value so kept. `reads(j, keep)` calls `keep` on
/// what instruction `j` reads whole. A backward worklist: an instruction's operands are read at
/// most once (when it is kept), so the work is the program's operand count, where a forward
/// fixed point rescans the program once per link of an `i64` chain. Returns the operands read.
fn keep_read_whole(
    gone: &mut [bool],
    roots: impl IntoIterator<Item = u32>,
    mut reads: impl FnMut(u32, &mut dyn FnMut(u32)),
) -> usize {
    let mut work: Vec<u32> = roots.into_iter().collect();
    let mut visits = 0;
    while let Some(j) = work.pop() {
        reads(j, &mut |a| {
            visits += 1;
            if std::mem::take(&mut gone[a as usize]) {
                work.push(a);
            }
        });
    }
    visits
}

fn zero() -> String {
    "0u".to_owned()
}

fn is_zero(x: &str) -> bool {
    x == "0u" || x == "0x0u"
}

/// `x op y` on one half, a `0u` side folded away.
fn bitwise(op: Bin, x: &str, y: &str) -> String {
    match op {
        Bin::And if is_zero(x) || is_zero(y) => zero(),
        Bin::Or | Bin::Xor if is_zero(x) => y.to_owned(),
        Bin::Or | Bin::Xor if is_zero(y) => x.to_owned(),
        Bin::And => format!("({x} & {y})"),
        Bin::Or => format!("({x} | {y})"),
        _ => format!("({x} ^ {y})"),
    }
}

/// The halves `(lo, hi)` of `(hi:lo) << c`, `c < 64`.
fn shl_pair(lo: &str, hi: &str, c: u32) -> (String, String) {
    match c {
        0 => (lo.to_owned(), hi.to_owned()),
        1..=31 => {
            let carried = if is_zero(lo) {
                zero()
            } else {
                format!("({lo} >> {}u)", 32 - c)
            };
            let kept = if is_zero(hi) {
                zero()
            } else {
                format!("({hi} << {c}u)")
            };
            let lo = if is_zero(lo) {
                zero()
            } else {
                format!("({lo} << {c}u)")
            };
            (lo, bitwise(Bin::Or, &kept, &carried))
        }
        32 => (zero(), lo.to_owned()),
        _ => (
            zero(),
            if is_zero(lo) {
                zero()
            } else {
                format!("({lo} << {}u)", c - 32)
            },
        ),
    }
}

/// The halves `(hi, lo)` of `(hi:lo) >> c`, `c < 64` (a logical shift): [`shl_pair`] mirrored.
fn shl_pair_rev(hi: &str, lo: &str, c: u32) -> (String, String) {
    match c {
        0 => (hi.to_owned(), lo.to_owned()),
        1..=31 => {
            let carried = if is_zero(hi) {
                zero()
            } else {
                format!("({hi} << {}u)", 32 - c)
            };
            let kept = if is_zero(lo) {
                zero()
            } else {
                format!("({lo} >> {c}u)")
            };
            let hi = if is_zero(hi) {
                zero()
            } else {
                format!("({hi} >> {c}u)")
            };
            (hi, bitwise(Bin::Or, &kept, &carried))
        }
        32 => (zero(), hi.to_owned()),
        _ => (
            zero(),
            if is_zero(hi) {
                zero()
            } else {
                format!("({hi} >> {}u)", c - 32)
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The printed half forms, evaluated as MSL evaluates them, against `u64` shifts.
    fn eval(e: &str, lo: u32, hi: u32) -> u32 {
        // Only the forms `shl_pair`/`shl_pair_rev` print over the names `L` and `H`.
        let e = e.trim();
        if e == "L" {
            return lo;
        }
        if e == "H" {
            return hi;
        }
        if is_zero(e) {
            return 0;
        }
        let inner = &e[1..e.len() - 1];
        let mut depth = 0;
        for (k, ch) in inner.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                '|' if depth == 0 => {
                    return eval(&inner[..k], lo, hi) | eval(&inner[k + 1..], lo, hi);
                }
                _ => {}
            }
        }
        let (a, op, b) = if let Some(k) = inner.find(" << ") {
            (&inner[..k], "<<", &inner[k + 4..])
        } else {
            let k = inner.find(" >> ").unwrap();
            (&inner[..k], ">>", &inner[k + 4..])
        };
        let s: u32 = b.trim().trim_end_matches('u').parse().unwrap();
        let a = eval(a, lo, hi);
        if op == "<<" { a << s } else { a >> s }
    }

    #[test]
    fn pair_shifts_are_the_64_bit_shifts() {
        let samples = [
            0u64,
            1,
            0x8000_0000,
            0xffff_ffff,
            0x1_0000_0000,
            0xdead_beef_0123_4567,
            u64::MAX,
        ];
        for x in samples {
            let (lo, hi) = (x as u32, (x >> 32) as u32);
            for c in 0..64u32 {
                let (l, h) = shl_pair("L", "H", c);
                assert_eq!(eval(&l, lo, hi), (x << c) as u32, "shl lo {x:#x} {c}");
                assert_eq!(
                    eval(&h, lo, hi),
                    ((x << c) >> 32) as u32,
                    "shl hi {x:#x} {c}"
                );
                let (h, l) = shl_pair_rev("H", "L", c);
                assert_eq!(eval(&l, lo, hi), (x >> c) as u32, "lshr lo {x:#x} {c}");
                assert_eq!(
                    eval(&h, lo, hi),
                    ((x >> c) >> 32) as u32,
                    "lshr hi {x:#x} {c}"
                );
            }
        }
    }

    /// W12-201's forward fixed point, which [`keep_read_whole`] replaces: every pass reads the
    /// operands of each instruction not gone, in program order, until none is kept anew.
    fn fixed_point(gone: &mut [bool], live: &[bool], reads: &dyn Fn(u32) -> Vec<u32>) -> usize {
        let mut visits = 0;
        loop {
            let mut changed = false;
            for j in 0..gone.len() as u32 {
                if !live[j as usize] || gone[j as usize] {
                    continue;
                }
                for a in reads(j) {
                    visits += 1;
                    changed |= std::mem::take(&mut gone[a as usize]);
                }
            }
            if !changed {
                return visits;
            }
        }
    }

    fn worklist(gone: &mut [bool], live: &[bool], reads: &dyn Fn(u32) -> Vec<u32>) -> usize {
        let roots: Vec<u32> = (0..gone.len() as u32).filter(|&j| live[j as usize] && !gone[j as usize]).collect();
        keep_read_whole(gone, roots, |j, keep| reads(j).into_iter().for_each(&mut *keep))
    }

    /// A 1,031-instruction shift-and-insert chain (`x = x << 32 | zext(t)`: `t`, then `zext`,
    /// `shl` and `or` per link) read whole at its end, and the same chain read only by `trunc`s:
    /// the worklist keeps exactly the fixed point's values, reading each operand once.
    #[test]
    fn keeping_reads_a_chain_once() {
        const N: usize = 1031;
        // 0: t (i32, printed). 1: zext t. Then per link `shl prev`, `or shl zext`; the last one
        // is read by N - 1 (whole, or through a narrowed `trunc` that reads no operand whole).
        let mut ops: Vec<Vec<u32>> = vec![vec![], vec![0]];
        while ops.len() < N - 1 {
            let prev = ops.len() as u32 - 1;
            ops.push(vec![prev]);
            if ops.len() < N - 1 {
                let shl = ops.len() as u32 - 1;
                ops.push(vec![shl, 1]);
            }
        }
        for whole in [true, false] {
            let mut ops = ops.clone();
            ops.push(if whole { vec![N as u32 - 2] } else { vec![] });
            assert_eq!(ops.len(), N);
            let reads = |j: u32| ops[j as usize].clone();
            let live = vec![true; N];
            let start: Vec<bool> = (0..N).map(|j| j != 0 && j != N - 1).collect();
            let (mut slow, mut fast) = (start.clone(), start.clone());
            let slow_visits = fixed_point(&mut slow, &live, &reads);
            let fast_visits = worklist(&mut fast, &live, &reads);
            assert_eq!(fast, slow, "whole {whole}");
            let edges: usize = ops.iter().map(Vec::len).sum();
            assert!(fast_visits <= edges, "{fast_visits} > {edges}");
            if whole {
                assert!(fast.iter().all(|&g| !g), "every link is read whole");
                assert!(slow_visits > 100 * edges, "the fixed point was quadratic: {slow_visits}");
            } else {
                assert_eq!(fast.iter().filter(|&&g| g).count(), N - 2, "only the leaf and the reader print");
                assert_eq!(fast_visits, 0);
            }
        }
    }

    /// A store keeps what it reads; a value read only by unprinted ones or by a dead
    /// instruction stays unprinted, as under the fixed point.
    #[test]
    fn keeping_matches_the_fixed_point() {
        // 0 printed, 1..=4 candidates (1 read by a store 5, 2 by 3, 3 by nobody, 4 by a dead 6).
        let ops: Vec<Vec<u32>> = vec![vec![], vec![0], vec![0], vec![2], vec![0], vec![1], vec![4]];
        let live = [true, true, true, true, true, true, false];
        let start = [false, true, true, true, true, false, false];
        let reads = |j: u32| ops[j as usize].clone();
        let (mut slow, mut fast) = (start, start);
        fixed_point(&mut slow, &live, &reads);
        worklist(&mut fast, &live, &reads);
        assert_eq!(fast, slow);
        assert_eq!(fast, [false, false, true, true, true, false, false]);
    }

    #[test]
    fn a_zero_half_folds_away() {
        assert_eq!(
            shl_pair("L", "0u", 8),
            ("(L << 8u)".to_owned(), "(L >> 24u)".to_owned())
        );
        assert_eq!(
            shl_pair_rev("0u", "L", 8),
            ("0u".to_owned(), "(L >> 8u)".to_owned())
        );
        assert_eq!(bitwise(Bin::And, "L", "0x0u"), "0u");
        assert_eq!(bitwise(Bin::Or, "0u", "H"), "H");
    }
}
