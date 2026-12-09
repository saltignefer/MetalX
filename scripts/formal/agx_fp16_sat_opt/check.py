#!/usr/bin/env python3
"""Formal Z3 proofs and real-source cargo-test mutants for VICTORY_SHADER_AGX_FP16_SAT_OPT (W12-293).

Proves:
  Z1  BV16 native ushort arithmetic (+, -, &, |, ^): exact BV16 equivalence and zero signed-int32
      overflow UB, plus necessity counterexamples showing why *, imad, and masked << / >> stay
      on the safe uint form (signed int32 overflow UB for * / imad, shift >= 16 divergence for & 15).
  Z2  BV32 known_u24 & known_i24 rules: every accepted pattern proves LShR(v<<8, 8) == v (u24)
      or (v<<8)>>a 8 == v (i24), plus necessity counterexamples for boundary violations
      (lshr 7, lshr 8 for i24, ashr 7, 0x01000000, 0x00800000, -0x00800001).
  Z3  IEEE-754 binary16 & binary32 saturate folds:
      - fmin(fmax(x, +0.0), +1.0) == saturate(x) for ALL inputs including NaN, +/-inf, +/-0.0.
      - fmax(fmin(x, +1.0), +0.0) == saturate(x) for ALL non-NaN inputs.
      - Necessity counterexamples: fmax(fmin(NaN, +1.0), +0.0) = +1.0 != +0.0 = saturate(NaN),
        and fmin(fmax(-0.0, -0.0), +1.0) = -0.0 != +0.0 = saturate(-0.0).
      - Assumption (#5904): bit-exactness needs Metal's fmax(-0.0, +0.0) = +0.0, which the MSL
        spec does not promise. The model's fmax says so (checked); with an fmax free to return
        either zero the bit-exact claims fail (witness) and hold as values (+0 == -0). The
        assumption is stated at the fold (`ops.rs` `try_fold_saturate`, pinned).
  Z4  IEEE-754 binary16 FloatSrc16 modifiers: fabs(h) == bits & 0x7FFF and
      (-0.0h - h) == bits ^ 0x8000 for ALL non-NaN half-floats (including +0.0, -0.0, +/-inf).

With --mutations, runs 12 real-source cargo test mutants in tempfile.TemporaryDirectory()
using an external CARGO_TARGET_DIR (never REPO/target).

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/agx_fp16_sat_opt/check.py --mutations
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[3]


def prove_unsat(name: str, formula) -> None:
    s = z3.Solver()
    s.add(formula)
    res = s.check()
    if res != z3.unsat:
        model = s.model() if res == z3.sat else None
        raise AssertionError(f"FAIL {name}: expected unsat, got {res} (model={model})")
    print(f"  [PASS unsat] {name}")


def prove_sat(name: str, formula) -> None:
    s = z3.Solver()
    s.add(formula)
    res = s.check()
    if res != z3.sat:
        raise AssertionError(f"FAIL {name}: expected sat (necessity witness), got {res}")
    print(f"  [PASS sat]   {name}")


def check_z1_ushort_bv16() -> None:
    print("== Z1: BV16 native ushort ops (+,-, &, |, ^) & safe uint fallback for *, imad, <<, >> ==")
    a = z3.BitVec("a", 16)
    b = z3.BitVec("b", 16)
    c = z3.BitVec("c", 16)
    az = z3.ZeroExt(16, a)
    bz = z3.ZeroExt(16, b)
    cz = z3.ZeroExt(16, c)
    int_max = z3.BitVecVal(0x7FFF_FFFF, 32)

    # +, -, &, |, ^: exact BV16 + no signed int32 overflow
    prove_unsat("Z1.add_eq", z3.Extract(15, 0, az + bz) != (a + b))
    prove_unsat("Z1.add_no_i32_ovf", z3.Or(z3.UGT(az + bz, int_max), (az + bz) < 0))
    prove_unsat("Z1.sub_eq", z3.Extract(15, 0, az - bz) != (a - b))
    # Signed range of int(a) - int(b) is [-65535, 65535], strictly inside [INT_MIN, INT_MAX]
    prove_unsat("Z1.sub_no_i32_ovf", z3.Or(az - bz > z3.BitVecVal(65535, 32), az - bz < z3.BitVecVal(-65535, 32)))
    prove_unsat("Z1.and_eq", z3.Extract(15, 0, az & bz) != (a & b))
    prove_unsat("Z1.or_eq", z3.Extract(15, 0, az | bz) != (a | b))
    prove_unsat("Z1.xor_eq", z3.Extract(15, 0, az ^ bz) != (a ^ b))

    # Safe uint forms for *, imad: exact BV16 wrapping equivalence without signed int32 overflow
    prove_unsat("Z1.uint_mul_eq", z3.Extract(15, 0, az * bz) != (a * b))
    prove_unsat("Z1.uint_imad_eq", z3.Extract(15, 0, az * bz + cz) != (a * b + c))

    # Necessity: bare ushort(a * b) overflows signed int32 (65535 * 65535 > INT_MAX)
    prove_sat("Z1.bare_mul_overflows_i32", z3.UGT(az * bz, int_max))
    # Necessity: masking shift amount with & 15 diverges from uint shift when 16 <= b < 32
    sh16 = b & z3.BitVecVal(15, 16)
    prove_sat("Z1.shl_mask15_diverges_ge16", z3.And(z3.UGE(bz, 16), z3.ULT(bz, 32), z3.Extract(15, 0, az << bz) != (a << sh16)))
    prove_sat("Z1.lshr_mask15_diverges_ge16", z3.And(z3.UGE(bz, 16), z3.ULT(bz, 32), z3.Extract(15, 0, z3.LShR(az, bz)) != z3.LShR(a, sh16)))


def check_z2_known_24() -> None:
    print("== Z2: BV32 known_u24 & known_i24 exact mul24 shift-pair elision ==")
    x = z3.BitVec("x", 32)
    y = z3.BitVec("y", 32)
    k = z3.BitVec("k", 32)
    x16 = z3.BitVec("x16", 16)
    x24 = z3.BitVec("x24", 24)
    x23 = z3.BitVec("x23", 23)
    cond = z3.Bool("cond")

    def u24_roundtrip(v):
        return z3.LShR(v << 8, 8) == v

    def i24_roundtrip(v):
        return ((v << 8) >> 8) == v  # Z3 >> on BitVec is arithmetic shift right!

    # u24 rules
    prove_unsat("Z2.u24_const", z3.And(z3.ULT(k, 1 << 24), z3.Not(u24_roundtrip(k))))
    prove_unsat("Z2.u24_and", z3.And(u24_roundtrip(x), z3.Not(u24_roundtrip(x & y))))
    prove_unsat("Z2.u24_or", z3.And(u24_roundtrip(x), u24_roundtrip(y), z3.Not(u24_roundtrip(x | y))))
    prove_unsat("Z2.u24_xor", z3.And(u24_roundtrip(x), u24_roundtrip(y), z3.Not(u24_roundtrip(x ^ y))))
    prove_unsat("Z2.u24_lshr_ge8", z3.And(z3.UGE(k, 8), z3.ULT(k, 32), z3.Not(u24_roundtrip(z3.LShR(x, k)))))
    prove_unsat("Z2.u24_urem", z3.And(z3.UGT(k, 0), z3.ULE(k, 1 << 24), z3.Not(u24_roundtrip(z3.URem(x, k)))))
    prove_unsat("Z2.u24_udiv", z3.And(z3.UGE(k, 256), z3.Not(u24_roundtrip(z3.UDiv(x, k)))))
    prove_unsat("Z2.u24_zext24", z3.Not(u24_roundtrip(z3.ZeroExt(8, x24))))
    prove_unsat("Z2.u24_zext16", z3.Not(u24_roundtrip(z3.ZeroExt(16, x16))))
    prove_unsat("Z2.u24_select", z3.And(u24_roundtrip(x), u24_roundtrip(y), z3.Not(u24_roundtrip(z3.If(cond, x, y)))))
    prove_unsat("Z2.u24_d3d_gid", z3.And(z3.ULE(x, 65535), z3.Not(u24_roundtrip(x))))
    prove_unsat("Z2.u24_umin", z3.And(u24_roundtrip(x), z3.Not(u24_roundtrip(z3.If(z3.ULT(x, y), x, y)))))

    # i24 rules
    i24_min = z3.BitVecVal(-(1 << 23), 32)
    i24_max = z3.BitVecVal((1 << 23) - 1, 32)
    prove_unsat("Z2.i24_const", z3.And(k >= i24_min, k <= i24_max, z3.Not(i24_roundtrip(k))))
    prove_unsat("Z2.i24_ashr_ge8", z3.And(z3.UGE(k, 8), z3.ULT(k, 32), z3.Not(i24_roundtrip(x >> k))))
    prove_unsat("Z2.i24_lshr_ge9", z3.And(z3.UGE(k, 9), z3.ULT(k, 32), z3.Not(i24_roundtrip(z3.LShR(x, k)))))
    prove_unsat("Z2.i24_and_lt23", z3.And(z3.ULT(k, 1 << 23), z3.Not(i24_roundtrip(x & k))))
    prove_unsat("Z2.i24_sext24", z3.Not(i24_roundtrip(z3.SignExt(8, x24))))
    prove_unsat("Z2.i24_zext23", z3.Not(i24_roundtrip(z3.ZeroExt(9, x23))))
    prove_unsat("Z2.i24_sext16", z3.Not(i24_roundtrip(z3.SignExt(16, x16))))
    prove_unsat("Z2.i24_d3d_gid", z3.And(z3.ULE(x, 65535), z3.Not(i24_roundtrip(x))))

    # Necessity counterexamples
    prove_sat("Z2.u24_const_over_fails", z3.Not(u24_roundtrip(z3.BitVecVal(1 << 24, 32))))
    prove_sat("Z2.u24_lshr7_fails", z3.Not(u24_roundtrip(z3.LShR(x, 7))))
    prove_sat("Z2.i24_lshr8_fails", z3.Not(i24_roundtrip(z3.LShR(x, 8))))
    prove_sat("Z2.i24_ashr7_fails", z3.Not(i24_roundtrip(x >> 7)))
    prove_sat("Z2.i24_const_over_fails", z3.Not(i24_roundtrip(z3.BitVecVal(1 << 23, 32))))
    prove_sat("Z2.i24_const_under_fails", z3.Not(i24_roundtrip(z3.BitVecVal(-(1 << 23) - 1, 32))))


def check_z3_saturate_ieee() -> None:
    print("== Z3: IEEE-754 binary16 & binary32 saturate folds & NaN / -0.0 safety ==")
    for label, sort in [("f16", z3.FPSort(5, 11)), ("f32", z3.FPSort(8, 24))]:
        x = z3.FP(f"x_{label}", sort)
        pzero = z3.fpPlusZero(sort)
        nzero = z3.fpMinusZero(sort)
        one = z3.FPVal(1.0, sort)

        # Metal/IEEE fmax/fmin (minNum/maxNum) with +0.0 winning over -0.0 in fmax(x, +0.0)
        def fmax_metal(a, b):
            return z3.If(
                z3.fpIsNaN(a),
                b,
                z3.If(
                    z3.fpIsNaN(b),
                    a,
                    z3.If(z3.fpGT(a, b), a, z3.If(z3.fpLT(a, b), b, z3.If(z3.fpIsNegative(a), b, a))),
                ),
            )

        def fmin_metal(a, b):
            return z3.If(
                z3.fpIsNaN(a),
                b,
                z3.If(
                    z3.fpIsNaN(b),
                    a,
                    z3.If(z3.fpLT(a, b), a, z3.If(z3.fpGT(a, b), b, z3.If(z3.fpIsNegative(a), a, b))),
                ),
            )

        # AGX saturate (fma.py saturate64): negative or NaN -> +0.0; > 1.0 -> 1.0; else x
        def agx_sat(v):
            return z3.If(
                z3.Or(z3.fpIsNaN(v), z3.fpIsNegative(v)),
                pzero,
                z3.If(z3.fpGT(v, one), one, v),
            )

        # Pattern 1: fmin(fmax(x, +0.0), +1.0) == agx_sat(x) for ALL x (bit-exact!)
        p1 = fmin_metal(fmax_metal(x, pzero), one)
        prove_unsat(f"Z3.{label}.fmin_fmax_all_inputs", z3.fpToIEEEBV(p1) != z3.fpToIEEEBV(agx_sat(x)))

        # Pattern 2: fmax(fmin(x, +1.0), +0.0) == agx_sat(x) when NOT NaN
        p2 = fmax_metal(fmin_metal(x, one), pzero)
        prove_unsat(
            f"Z3.{label}.fmax_fmin_non_nan",
            z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpToIEEEBV(p2) != z3.fpToIEEEBV(agx_sat(x))),
        )

        # Necessity 1: Pattern 2 FAILS on NaN (returns 1.0 != 0.0)
        prove_sat(f"Z3.{label}.fmax_fmin_fails_on_nan", z3.fpToIEEEBV(p2) != z3.fpToIEEEBV(agx_sat(x)))

        # Necessity 2: fmin(fmax(x, -0.0), +1.0) FAILS on -0.0 (returns -0.0 != +0.0)
        p_nzero = fmin_metal(fmax_metal(x, nzero), one)
        prove_sat(f"Z3.{label}.fmin_fmax_nzero_fails", z3.fpToIEEEBV(p_nzero) != z3.fpToIEEEBV(agx_sat(x)))

        # The assumption the bit-exact proofs rest on: fmax(-0, +0) = fmax(+0, -0) = +0.
        bits = z3.fpToIEEEBV
        prove_unsat(
            f"Z3.{label}.fmax_signed_zero_assumed",
            z3.Or(bits(fmax_metal(nzero, pzero)) != bits(pzero), bits(fmax_metal(pzero, nzero)) != bits(pzero)),
        )
        # Without it (an fmax free to return either zero on a zero tie): not bit-exact...
        tie = z3.Bool(f"tie_{label}")

        def fmax_loose(a, b):
            both_zero = z3.And(z3.fpIsZero(a), z3.fpIsZero(b))
            return z3.If(both_zero, z3.If(tie, a, b), fmax_metal(a, b))

        q1 = fmin_metal(fmax_loose(x, pzero), one)
        q2 = fmax_loose(fmin_metal(x, one), pzero)
        prove_sat(f"Z3.{label}.fmax_signed_zero_needed", bits(q1) != bits(agx_sat(x)))
        # ...but equal as values, which D3D's min/max allow.
        prove_unsat(f"Z3.{label}.fmin_fmax_value_exact_any_fmax", z3.Not(z3.fpEQ(q1, agx_sat(x))))
        prove_unsat(
            f"Z3.{label}.fmax_fmin_value_exact_any_fmax_non_nan",
            z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpEQ(q2, agx_sat(x)))),
        )


# The fold states the assumption it rests on (removing it fails the check).
FOLD_ASSUMPTION = (
    "crates/victory-shader/src/msl/ops.rs",
    "    /// Bit for bit this equals the unfolded form only if Metal's `fmax(-0.0, +0.0)` is `+0.0`,\n"
    "    /// which the MSL spec does not promise; as values (D3D's min/max may give either zero) it\n"
    "    /// holds either way (`scripts/formal/agx_fp16_sat_opt/check.py`, `fmax_signed_zero`).\n"
    "    fn try_fold_saturate(",
)


def check_fold_assumption_pinned(repo: Path = REPO) -> None:
    rel, text = FOLD_ASSUMPTION
    if (repo / rel).read_text().count(text) != 1:
        raise AssertionError(f"FAIL fmax_signed_zero pin: {rel} no longer states the fold's fmax(-0, +0) assumption")
    print("  [PASS pin]   fmax_signed_zero assumption stated at try_fold_saturate")


def check_z4_f16_abs_neg() -> None:
    print("== Z4: IEEE-754 binary16 FloatSrc16 fabs and (-0.0h - h) sign-bit equivalence ==")
    f16 = z3.FPSort(5, 11)
    bv = z3.BitVec("bv", 16)
    h = z3.fpToFP(bv, f16)
    nzero = z3.fpMinusZero(f16)

    # For all non-NaN half-floats (including +0.0, -0.0, +/-inf, subnormals, normals):
    not_nan = z3.Not(z3.fpIsNaN(h))
    prove_unsat("Z4.f16_fabs_eq_and_7fff", z3.And(not_nan, z3.fpToIEEEBV(z3.fpAbs(h)) != (bv & 0x7FFF)))
    prove_unsat(
        "Z4.f16_neg_sub_eq_xor_8000",
        z3.And(not_nan, z3.fpToIEEEBV(z3.fpSub(z3.RNE(), nzero, h)) != (bv ^ 0x8000)),
    )
    prove_unsat(
        "Z4.f16_abs_neg_eq",
        z3.And(not_nan, z3.fpToIEEEBV(z3.fpSub(z3.RNE(), nzero, z3.fpAbs(h))) != ((bv & 0x7FFF) ^ 0x8000)),
    )


MUTANTS = [
    (
        "M1_parse_fp16_as_all",
        "crates/victory-shader/src/emit/agx_fp16_sat.rs",
        '        } else if raw.eq_ignore_ascii_case("fp16") {\n            Self::Fp16',
        '        } else if raw.eq_ignore_ascii_case("fp16") {\n            Self::All',
    ),
    (
        "M2_parse_sat_as_off",
        "crates/victory-shader/src/emit/agx_fp16_sat.rs",
        '        } else if raw.eq_ignore_ascii_case("sat") {\n            Self::Sat',
        '        } else if raw.eq_ignore_ascii_case("sat") {\n            Self::Off',
    ),
    (
        "M3_mask24_swaps_signedness",
        "crates/victory-shader/src/emit/lower/f16_packed.rs",
        'let op = if signed { Bin::AShr } else { Bin::LShr };',
        'let op = if signed { Bin::LShr } else { Bin::AShr };',
    ),
    (
        "M4_ushort_add_widens",
        "crates/victory-shader/src/msl/ops.rs",
        'Bin::Add if native_u16 => format!("ushort({xs} + {ys})"),',
        'Bin::Add if native_u16 => plain("+"),',
    ),
    (
        "M5_mask24_skips_mask",
        "crates/victory-shader/src/emit/lower/f16_packed.rs",
        'let t = self.s.m.bin(c, Bin::Shl, v, sh);\n        self.s.m.bin(c, op, t, sh)',
        'let _ = (c, sh, op);\n        v',
    ),
    (
        "M6_half_neg_zero_wrong_bits",
        "crates/victory-shader/src/msl/ops.rs",
        'matches!(cv, ConstView::Float(bits) if bits as u16 == 0x8000)',
        'matches!(cv, ConstView::Float(bits) if bits as u16 == 0x0000)',
    ),
    (
        "M7_sat_fmax_fmin_skips_nan_check",
        "crates/victory-shader/src/msl/ops.rs",
        '35 => (zero_bits, 36i64, one_bits, true),',
        '35 => (zero_bits, 36i64, one_bits, false),',
    ),
    (
        "M8_sat_matches_neg_zero",
        "crates/victory-shader/src/msl/ops.rs",
        'TyView::Float => (0x0000_0000u32, 0x3F80_0000u32, "dx.op.binary.f32"),',
        'TyView::Float => (0x8000_0000u32, 0x3F80_0000u32, "dx.op.binary.f32"),',
    ),
    (
        "M9_known_u24_const_off_by_one",
        "crates/victory-shader/src/emit/bitcode/opt/int_opt.rs",
        'return (k as u32) < (1u32 << 24);',
        'return (k as u32) <= (1u32 << 24);',
    ),
    (
        "M10_known_i24_lshr8_unsound",
        "crates/victory-shader/src/emit/bitcode/opt/int_opt.rs",
        'Bin::LShr => self.int_k(b).is_some_and(|(_, s)| (9..32).contains(&s)),',
        'Bin::LShr => self.int_k(b).is_some_and(|(_, s)| (8..32).contains(&s)),',
    ),
    (
        "M11_known_i24_ashr7_unsound",
        "crates/victory-shader/src/emit/bitcode/opt/int_opt.rs",
        'Bin::AShr => self.int_k(b).is_some_and(|(_, s)| (8..32).contains(&s)),',
        'Bin::AShr => self.int_k(b).is_some_and(|(_, s)| (7..32).contains(&s)),',
    ),
    (
        "M12_opt_mul24_elision_disabled",
        "crates/victory-shader/src/emit/bitcode/opt.rs",
        '&& crate::emit::agx_fp16_sat_opt().sat()\n                    && let Some(v) = self.elide_mul24_shift(i)',
        '&& false\n                    && let Some(v) = self.elide_mul24_shift(i)',
    ),
]


def run_mutations() -> None:
    print(f"== Running {len(MUTANTS)} real-source cargo test mutants in tempfile.TemporaryDirectory() ==")
    # Use a temporary directory for both the mutated checkout and the external CARGO_TARGET_DIR
    # (never REPO/target).
    with tempfile.TemporaryDirectory(prefix="agx-fp16-sat-mutants-") as tmp:
        tmp_path = Path(tmp)
        work = tmp_path / "repo"
        target = tmp_path / "target"
        target.mkdir()

        # Lightweight copy of only what cargo test -p victory-shader needs (or git archive / copy).
        shutil.copytree(
            REPO / "crates" / "victory-shader",
            work / "crates" / "victory-shader",
            ignore=shutil.ignore_patterns("target", "__pycache__", "*.pyc"),
        )
        # victory-shader has no path dependencies on other workspace crates, so a
        # single-member Cargo.toml with the workspace Cargo.lock suffices.
        shutil.copy2(REPO / "Cargo.lock", work / "Cargo.lock")
        shutil.copy2(REPO / "rust-toolchain.toml", work / "rust-toolchain.toml")
        root_toml = (REPO / "Cargo.toml").read_text()
        # Keep [workspace.package] / [workspace.dependencies] / [profile.*], replace members with ["crates/victory-shader"]
        import re

        mutated_toml = re.sub(
            r"members\s*=\s*\[.*?\]",
            'members = ["crates/victory-shader"]',
            root_toml,
            count=1,
            flags=re.DOTALL,
        )
        (work / "Cargo.toml").write_text(mutated_toml)

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(target)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("VICTORY_SHADER_AGX_FP16_SAT_OPT", None)

        # Baseline sanity check: unmutated tests MUST pass.
        base = subprocess.run(
            ["cargo", "test", "--offline", "-p", "victory-shader", "--lib", "agx_fp16_sat"],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
        )
        if base.returncode != 0:
            raise RuntimeError(f"Baseline test failed in temp dir:\n{base.stdout}\n{base.stderr}")
        print("  [PASS baseline] unmutated agx_fp16_sat tests pass")

        killed = 0
        for name, rel_path, old, new in MUTANTS:
            fpath = work / rel_path
            orig = fpath.read_text()
            if orig.count(old) != 1:
                raise RuntimeError(f"Mutant {name}: target not uniquely found in {rel_path} (count={orig.count(old)})")
            try:
                fpath.write_text(orig.replace(old, new, 1))
                res = subprocess.run(
                    ["cargo", "test", "--offline", "-p", "victory-shader", "--lib", "agx_fp16_sat"],
                    cwd=work,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    raise AssertionError(f"SURVIVED mutant {name}!")
                killed += 1
                print(f"  [KILLED {killed}/{len(MUTANTS)}] {name}")
            finally:
                fpath.write_text(orig)

        print(f"All {killed}/{len(MUTANTS)} real-source mutants killed (100%).")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", action="store_true", help="Run real-source cargo test mutants")
    args = ap.parse_args()

    check_z1_ushort_bv16()
    check_z2_known_24()
    check_z3_saturate_ieee()
    check_fold_assumption_pinned()
    check_z4_f16_abs_neg()
    if args.mutations:
        run_mutations()
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
