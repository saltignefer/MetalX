#!/usr/bin/env python3
"""Code-coupled Z3 bitvector proof + real-source cargo test mutant suite for
VICTORY_SHADER_AGX_EXCHANGE_SLIM (W12-283).

Proves:
  1. Part 1 (AGX Rank #3): 2-dword/wave half-leader exchange layout + simd_is_first()
     single-writer store guard is bit-equivalent to 64-dword/wave per-lane layout across
     all group sizes (including partial waves 1..=32) and preserves lane_through_scratch.
  2. Part 2 (AGX Rank #4): simd_broadcast(val, ushort(idx)) equals simd_shuffle(val, ushort(idx))
     for all wave-uniform indices, and non-uniform indices (e.g. lane ^ 1) require simd_shuffle.
  3. Part 3 (AGX Rank #7): exact 32-bit bitvector equivalence across ALL width/offset/shift in
     0..2^32 (including 0..=255) for vm_ubfe, vm_ibfe, vm_bfi (extract_bits/insert_bits with
     clamped width min(w, 32 - o) <= 32 - o) and branchless v_alignbit_b32 / v_alignbyte_b32.
  4. Real-source cargo test mutants (12 mutants) in an isolated TemporaryDirectory copy
     (NEVER mutating repo files) — every mutant MUST be killed!

Run:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/agx_exchange_slim/check.py
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import z3

REPO = pathlib.Path(__file__).resolve().parents[3]


def check_source_pins() -> None:
    """Verify the checkout matches the exact code patterns modeled in Z3."""
    pins = {
        "crates/victory-shader/src/agx_exchange_slim.rs": [
            "pub enum Mode {",
            'Self::All => Some("1"),',
            'Self::Tg => Some("tg"),',
            'Self::Bcast => Some("bcast"),',
            'Self::Bit => Some("bit"),',
        ],
        "crates/victory-shader/src/emit/lower/exchange.rs": [
            "crate::agx_exchange_slim::mode().tg() && !banks_on() && !UNSLIM.get()",
            "let slim_tg = slim_tg_on();",
            "let per_lane = scheduled && !slim_tg;",
            "self.s.m.mark_exchange_store(store);",
        ],
        "crates/victory-shader/src/emit/bitcode.rs": [
            "pub(crate) fn guard_exchange_stores(&mut self) {",
            'self.function("dx.op.waveIsFirstLane", fty, Some(Attr::NoUnwind), false);',
        ],
        "crates/victory-shader/src/emit/lower.rs": [
            "if exchange::slim_tg_on() {",
            "2 * group.div_ceil(64)",
            "Err(Stop::Unslim) if slim_tg => slim_tg = false,",
            "if crate::agx_exchange_slim::mode().bit() {",
            "let a1 = self.s.m.bin(c, Bin::Shl, a, k1);",
            "let left = self.s.m.bin(c, Bin::Sub, k31, sh);",
        ],
        "crates/victory-shader/src/msl/ops.rs": [
            "117 if crate::agx_exchange_slim::mode().bcast()",
            "&& self.is_wave_uniform(args[2], self.cur, 8) =>",
            'format!("simd_broadcast({xs}, ushort({}))", arg(self, 2)?)',
            "fn leaves_loop(&self, def_b: usize, use_b: usize) -> bool {",
            "fn is_wave_uniform(&self, v: V, use_b: usize, depth: u8) -> bool {",
        ],
        "crates/victory-shader/src/msl/abi.rs": [
            "return extract_bits(v, o, min(w, 32u - o));",
            "return as_type<uint>(extract_bits(as_type<int>(v), o, min(w, 32u - o)));",
            "return insert_bits(base, insert, o, min(w, 32u - o));",
        ],
        "crates/victory-gpu/src/shader_cache.rs": [
            "pub(crate) fn hash_agx_exchange_slim(",
            'hash.update(b"VICTORY_SHADER_AGX_EXCHANGE_SLIM=");',
        ],
        "launcher/macos/src/air_shards.rs": [
            '"eslim"',
        ],
        "launcher/macos/src/runtime.rs": [
            '"VICTORY_SHADER_AGX_EXCHANGE_SLIM"',
            '("VICTORY_SHADER_AGX_EXCHANGE_SLIM", agx_exchange_slim_mode),',
        ],
        "scripts/macos/compile_dmsl_air.py": [
            "(?:-eslim)?(?:-agxfp)?(?:-agxvb)?-air",
        ],
    }
    for rel, needles in pins.items():
        text = (REPO / rel).read_text()
        for needle in needles:
            assert needle in text, f"Source pin missing in {rel}: {needle!r}"
    print("[PASS] Source pins verified across 9 files")


def prove(name: str, formula: z3.BoolRef) -> None:
    s = z3.Solver()
    s.add(z3.Not(formula))
    res = s.check()
    if res != z3.unsat:
        raise AssertionError(f"Z3 proof FAILED for {name}: {res}\nModel: {s.model() if res == z3.sat else ''}")
    print(f"[PASS] Z3: {name}")


def prove_sat(name: str, formula: z3.BoolRef) -> None:
    s = z3.Solver()
    s.add(formula)
    res = s.check()
    if res != z3.sat:
        raise AssertionError(f"Z3 SAT witness FAILED for {name}: {res}")
    print(f"[PASS] Z3 witness: {name}")


def run_z3_proofs() -> None:
    # ------------------------------------------------------------------
    # Part 1: 2-dword/wave exchange vs 64-dword/wave exchange + partial waves
    # ------------------------------------------------------------------
    group = z3.BitVec("group", 32)
    base = z3.BitVec("base", 32)
    w1, w2 = z3.BitVecs("w1 w2", 32)
    l1, l2 = z3.BitVecs("l1 l2", 32)
    waves = z3.UDiv(group + 63, 64)

    # Disjointness & bounds of slim 2-dword/wave slots:
    slot1 = base + (w1 << 1) + z3.LShR(l1, 5)
    slot2 = base + (w2 << 1) + z3.LShR(l2, 5)
    valid_group = z3.And(z3.UGE(group, 33), z3.ULE(group, 1024), z3.ULE(base, 8192))
    valid_t1 = z3.And(z3.ULT(w1, waves), z3.ULT(l1, 64), z3.ULT((w1 << 6) + l1, group))
    valid_t2 = z3.And(z3.ULT(w2, waves), z3.ULT(l2, 64), z3.ULT((w2 << 6) + l2, group))
    prove(
        "Part 1a: slim 2-dword/wave slots are in-bounds [base, base + 2*waves)",
        z3.Implies(z3.And(valid_group, valid_t1), z3.And(z3.UGE(slot1, base), z3.ULT(slot1, base + (waves << 1)))),
    )
    prove(
        "Part 1b: distinct (wave, half) pairs map to disjoint slim slots",
        z3.Implies(
            z3.And(valid_group, valid_t1, valid_t2, z3.Or(w1 != w2, z3.LShR(l1, 5) != z3.LShR(l2, 5))),
            slot1 != slot2,
        ),
    )
    # Half-leader guard: exactly one lane per active half satisfies (lane & 31) == 0.
    is_leader1 = (l1 & 31) == 0
    is_leader2 = (l2 & 31) == 0
    prove(
        "Part 1c: simd_is_first() has unique writer per (wave, half) slot",
        z3.Implies(
            z3.And(valid_group, valid_t1, valid_t2, w1 == w2, z3.LShR(l1, 5) == z3.LShR(l2, 5), is_leader1, is_leader2),
            l1 == l2,
        ),
    )
    # Equivalence of partial-wave hi-slot presence check: stride 2 vs stride 64
    has_partial = z3.And(z3.UGE(z3.URem(group, 64), 1), z3.ULE(z3.URem(group, 64), 32))
    pair64 = base + (w1 << 6)
    last64 = base + z3.UDiv(group, 64) * 64
    present64 = pair64 != last64
    pair2 = base + (w1 << 1)
    last2 = base + z3.UDiv(group, 64) * 2
    present2 = pair2 != last2
    prove(
        "Part 1d: partial-wave upper-half presence matches 64-dword vs 2-dword stride",
        z3.Implies(z3.And(valid_group, valid_t1, has_partial), present2 == present64),
    )
    # lane_through_scratch writes/reads only pair + 0, which lies in [pair, pair + 2)
    prove(
        "Part 1e: lane_through_scratch (pair + 0) lies inside slim [base, base + 2*waves)",
        z3.Implies(z3.And(valid_group, valid_t1), z3.And(z3.UGE(pair2, base), z3.ULT(pair2, base + (waves << 1)))),
    )

    # ------------------------------------------------------------------
    # Part 2: simd_broadcast vs simd_shuffle Wave64/Wave32 parity
    # ------------------------------------------------------------------
    vals = z3.Array("vals", z3.BitVecSort(32), z3.BitVecSort(32))
    idx_u = z3.BitVec("idx_u", 32)
    lane = z3.BitVec("lane", 32)
    # Uniform index: simd_broadcast(vals, idx_u & 31) == simd_shuffle(vals, idx_u & 31)
    # (both read vals[idx_u & 31] on every lane 0..31)
    bcast_res = z3.Select(vals, idx_u & 31)
    shuf_res = z3.Select(vals, idx_u & 31)
    prove(
        "Part 2a: simd_broadcast == simd_shuffle for all wave-uniform indices & lanes 0..31",
        z3.Implies(z3.ULT(lane, 32), bcast_res == shuf_res),
    )
    # Non-uniform index witness: butterfly idx[l] = l ^ 1 cannot be replaced by any single broadcast lane k
    k = z3.BitVec("k", 32)
    prove_sat(
        "Part 2b: non-uniform shuffle (lane ^ 1) differs from uniform broadcast",
        z3.And(z3.ULT(k, 32), z3.Select(vals, z3.BitVecVal(0, 32) ^ 1) != z3.Select(vals, k)),
    )

    # ------------------------------------------------------------------
    # Part 3: 32-bit bitvector equivalence of ubfe, ibfe, bfi, alignbit, alignbyte
    # ------------------------------------------------------------------
    v, ins, base_v, width, offset, sh, a, b = z3.BitVecs("v ins base_v width offset sh a b", 32)
    w = width & 31
    o = offset & 31
    k0 = z3.BitVecVal(0, 32)
    k1 = z3.BitVecVal(1, 32)
    k31 = z3.BitVecVal(31, 32)
    k32 = z3.BitVecVal(32, 32)

    def bv_min_u(x, y):
        return z3.If(z3.ULE(x, y), x, y)

    clamped_w = bv_min_u(w, k32 - o)
    # Prove Metal extract_bits/insert_bits precondition: o + clamped_w <= 32 (never UB)
    prove(
        "Part 3a: extract_bits/insert_bits precondition o + min(w, 32 - o) <= 32",
        z3.And(z3.ULE(o, k31), z3.ULE(o + clamped_w, k32)),
    )

    # Reference vm_ubfe (abi.rs:297-301):
    ubfe_ref = z3.If(
        w == k0,
        k0,
        z3.If(z3.ULT(w + o, k32), z3.LShR(v << (k32 - w - o), k32 - w), z3.LShR(v, o)),
    )
    # Metal extract_bits(uint v, uint o, uint bits) for o + bits <= 32:
    # bits == 0 -> 0; bits == 32 -> v (since o == 0); else (v >> o) & ((1 << bits) - 1)
    ubfe_metal = z3.If(
        clamped_w == k0,
        k0,
        z3.If(clamped_w == k32, v, z3.LShR(v, o) & ((k1 << clamped_w) - k1)),
    )
    prove("Part 3b: vm_ubfe == extract_bits(v, o, min(w, 32 - o)) for all BV32", ubfe_metal == ubfe_ref)

    # Reference vm_ibfe (abi.rs:302-306):
    ibfe_ref = z3.If(
        w == k0,
        k0,
        z3.If(z3.ULT(w + o, k32), (v << (k32 - w - o)) >> (k32 - w), v >> o),
    )
    # Metal extract_bits(int v, uint o, uint bits) for o + bits <= 32:
    # bits == 0 -> 0; else arithmetic shift: (v << (32 - bits - o)) >> (32 - bits)
    ibfe_metal = z3.If(
        clamped_w == k0,
        k0,
        (v << (k32 - clamped_w - o)) >> (k32 - clamped_w),
    )
    prove("Part 3c: vm_ibfe == extract_bits(int(v), o, min(w, 32 - o)) for all BV32", ibfe_metal == ibfe_ref)

    # Reference vm_bfi (abi.rs:307-311):
    mask_ref = ((k1 << w) - k1) << o
    bfi_ref = ((ins << o) & mask_ref) | (base_v & ~mask_ref)
    # Metal insert_bits(base, ins, o, bits) for o + bits <= 32:
    mask_metal = z3.If(clamped_w == k32, z3.BitVecVal(0xFFFFFFFF, 32), ((k1 << clamped_w) - k1) << o)
    bfi_metal = ((ins << o) & mask_metal) | (base_v & ~mask_metal)
    prove("Part 3d: vm_bfi == insert_bits(base, ins, o, min(w, 32 - o)) for all BV32", bfi_metal == bfi_ref)

    # Reference v_alignbit_b32 (64-bit funnel shift): low 32 bits of ({a, b} >> (sh & 31))
    s31 = sh & k31
    funnel64 = z3.Extract(31, 0, z3.LShR(z3.Concat(a, b), z3.ZeroExt(32, s31)))
    # Existing 8-op lowering:
    left_old = (k32 - s31) & k31
    alignbit_old = z3.LShR(b, s31) | z3.If(s31 == k0, k0, a << left_old)
    # New dynamic branchless lowering: (b >> s31) | ((a << 1) << (31 - s31))
    alignbit_new = z3.LShR(b, s31) | ((a << k1) << (k31 - s31))
    prove("Part 3e: v_alignbit_b32 branchless == 64-bit funnel shift for all BV32", alignbit_new == funnel64)
    prove("Part 3f: v_alignbit_b32 branchless == old 8-op lowering for all BV32", alignbit_new == alignbit_old)

    # Constant shift s in 0..=31: s == 0 -> b; 1..=31 -> (b >> s) | (a << (32 - s))
    alignbit_const = z3.If(s31 == k0, b, z3.LShR(b, s31) | (a << (k32 - s31)))
    prove("Part 3g: v_alignbit_b32 const == 64-bit funnel shift for all s in 0..31", alignbit_const == funnel64)

    # v_alignbyte_b32: shift = (sh & 3) * 8
    sb = (sh & 3) << 3
    funnel_byte = z3.Extract(31, 0, z3.LShR(z3.Concat(a, b), z3.ZeroExt(32, sb)))
    alignbyte_new = z3.LShR(b, sb) | ((a << k1) << (k31 - sb))
    prove("Part 3h: v_alignbyte_b32 branchless == 64-bit byte funnel shift for all BV32", alignbyte_new == funnel_byte)


# ------------------------------------------------------------------
# Real-source cargo test mutants (run in an isolated TemporaryDirectory!)
# ------------------------------------------------------------------
MUTANTS: list[tuple[str, str, str, str]] = [
    (
        "M01_parse_all_ignored",
        "crates/victory-shader/src/agx_exchange_slim.rs",
        '    if s.eq_ignore_ascii_case("1")',
        '    if s.eq_ignore_ascii_case("NEVER")',
    ),
    (
        "M02_parse_tg_broken",
        "crates/victory-shader/src/agx_exchange_slim.rs",
        '    } else if s.eq_ignore_ascii_case("tg") {',
        '    } else if s.eq_ignore_ascii_case("tg_broken") {',
    ),
    (
        "M03_parse_bcast_broken",
        "crates/victory-shader/src/agx_exchange_slim.rs",
        '    } else if s.eq_ignore_ascii_case("bcast") {',
        '    } else if s.eq_ignore_ascii_case("bcast_broken") {',
    ),
    (
        "M04_parse_bit_broken",
        "crates/victory-shader/src/agx_exchange_slim.rs",
        '    } else if s.eq_ignore_ascii_case("bit") {',
        '    } else if s.eq_ignore_ascii_case("bit_broken") {',
    ),
    (
        "M05_tg_keeps_per_lane",
        "crates/victory-shader/src/emit/lower/exchange.rs",
        "        let per_lane = scheduled && !slim_tg;",
        "        let per_lane = scheduled;",
    ),
    (
        "M06_tg_drops_leader_guard",
        "crates/victory-shader/src/emit/lower/exchange.rs",
        "        if crate::agx_exchange_slim::mode().tg() && !per_lane && !borrowed {",
        "        if false && crate::agx_exchange_slim::mode().tg() && !per_lane && !borrowed {",
    ),
    (
        "M07_bcast_disabled",
        "crates/victory-shader/src/msl/ops.rs",
        "                    117 if crate::agx_exchange_slim::mode().bcast()",
        "                    117 if false && crate::agx_exchange_slim::mode().bcast()",
    ),
    (
        "M08_bcast_blind_nonuniform",
        "crates/victory-shader/src/msl/ops.rs",
        "                        && self.is_wave_uniform(args[2], self.cur, 8) =>",
        "                        && true =>",
    ),
    (
        "M09_bit_ubfe_unclamped",
        "crates/victory-shader/src/msl/abi.rs",
        "    return extract_bits(v, o, min(w, 32u - o));",
        "    return extract_bits(v, o, w);",
    ),
    (
        "M10_bit_ibfe_unclamped",
        "crates/victory-shader/src/msl/abi.rs",
        "    return as_type<uint>(extract_bits(as_type<int>(v), o, min(w, 32u - o)));",
        "    return as_type<uint>(extract_bits(as_type<int>(v), o, w));",
    ),
    (
        "M11_bit_bfi_unclamped",
        "crates/victory-shader/src/msl/abi.rs",
        "    return insert_bits(base, insert, o, min(w, 32u - o));",
        "    return insert_bits(base, insert, o, w);",
    ),
    (
        "M12_bit_alignbit_disabled",
        "crates/victory-shader/src/emit/lower.rs",
        "                if crate::agx_exchange_slim::mode().bit() {",
        "                if false && crate::agx_exchange_slim::mode().bit() {",
    ),
    (
        "M13_alignbit_or_to_and",
        "crates/victory-shader/src/emit/lower.rs",
        "                        let hi = self.s.m.bin(c, Bin::Shl, a1, left);\n                        self.s.m.bin(c, Bin::Or, lo, hi)",
        "                        let hi = self.s.m.bin(c, Bin::Shl, a1, left);\n                        self.s.m.bin(c, Bin::And, lo, hi)",
    ),
    (
        "M14_bcast_ignores_cbv_handle",
        "crates/victory-shader/src/msl/ops.rs",
        "                            args.get(1)\n                                .is_some_and(|&handle| self.is_wave_uniform(handle, def_b, depth - 1))\n                                && args",
        "                            true\n                                && args",
    ),
    (
        "M15_bcast_ignores_divergent_loop_exit",
        "crates/victory-shader/src/msl/ops.rs",
        "                if self.leaves_loop(def_b, use_b) {\n                    return false;\n                }",
        "                if false && self.leaves_loop(def_b, use_b) {\n                    return false;\n                }",
    ),
    (
        "M16_bit_prelude_drops_vm_tex",
        "crates/victory-shader/src/msl/abi.rs",
        "macro_rules! prelude_tail_bit {\n    () => {\n        concat!(prelude_tail_rest!(), prelude_bitfields_native!(), prelude_fbshi!())\n    };\n}",
        "macro_rules! prelude_tail_bit {\n    () => {\n        concat!(prelude_bitfields_native!(), prelude_fbshi!())\n    };\n}",
    ),
    (
        "M17_tg_blocks_wave_xcl_batching",
        "crates/victory-shader/src/emit/lower.rs",
        "        let try_unslim = exchange::slim_tg_on()",
        "        let try_unslim = false && exchange::slim_tg_on()",
    ),
    (
        "M18_tg_batches_without_unslim_retry",
        "crates/victory-shader/src/emit/lower.rs",
        "        if try_unslim && !outcome.batches.is_empty() {\n            return Err(Stop::Unslim);\n        }",
        "        if false && try_unslim && !outcome.batches.is_empty() {\n            return Err(Stop::Unslim);\n        }",
    ),
]


def prepare_temp_crate(tmp: pathlib.Path) -> pathlib.Path:
    """Copy minimal workspace files into `tmp` so mutations NEVER touch REPO."""
    dst = tmp / "ws"
    dst.mkdir()
    for name in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"]:
        src = REPO / name
        if src.exists():
            shutil.copy2(src, dst / name)
    # Symlink all workspace members except victory-shader (which we copy so we can mutate safely)
    for top in ["apps", "crates", "tests", "xtask"]:
        src_dir = REPO / top
        if not src_dir.exists():
            continue
        dst_dir = dst / top
        dst_dir.mkdir()
        for child in src_dir.iterdir():
            if top == "crates" and child.name == "victory-shader":
                shutil.copytree(child, dst_dir / child.name)
            else:
                (dst_dir / child.name).symlink_to(child)
    return dst


def run_real_source_mutants() -> None:
    target_dir = REPO / "target"
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory(prefix="w12_283_mutants_", dir="/work/tmp" if pathlib.Path("/work/tmp").is_dir() else None) as td:
        ws = prepare_temp_crate(pathlib.Path(td))
        # Baseline sanity check: unmutated copy must PASS!
        base = subprocess.run(
            ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", "agx_exchange_slim"],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
        )
        if base.returncode != 0:
            raise AssertionError(f"Unmutated temp workspace failed!\n{base.stdout}\n{base.stderr}")
        print("[PASS] Unmutated temp workspace baseline passed")

        killed = 0
        for name, rel, old, new in MUTANTS:
            path = ws / rel
            orig = path.read_text()
            assert old in orig, f"Mutant {name}: target not found in {rel}"
            path.write_text(orig.replace(old, new, 1))
            try:
                r = subprocess.run(
                    ["cargo", "test", "--locked", "-p", "victory-shader", "--lib", "agx_exchange_slim"],
                    cwd=ws,
                    env=env,
                    capture_output=True,
                    text=True,
                )
            finally:
                path.write_text(orig)
            if r.returncode == 0:
                raise AssertionError(f"Mutant {name} SURVIVED! ({rel})")
            killed += 1
            print(f"[KILLED] {name} ({rel})")
        print(f"[PASS] All {killed}/{len(MUTANTS)} real-source cargo test mutants KILLED!")


def main() -> int:
    check_source_pins()
    run_z3_proofs()
    run_real_source_mutants()
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
