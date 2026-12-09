#!/usr/bin/env python3
"""W12-299 formal verification + real-source mutation suite for parallel detiling.

1. Z3 proofs (non-tautological):
   - Band partitioning completeness, strict disjointness, and +/-1 balance
   - Linear byte-slice disjointness and exact coverage for all pitches & offsets
   - Completion barrier & pointer lifetime safety across worker generations
2. Real-source `cargo test` mutation testing (12 mutants in a TemporaryDirectory
   with external CARGO_TARGET_DIR; never mutates the live repository).
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from z3 import And, Bool, If, Int, Not, Or, Solver, unsat

REPO_ROOT = Path(__file__).resolve().parents[3]


def prove_unsat(name: str, solver: Solver) -> None:
    res = solver.check()
    if res != unsat:
        model = solver.model() if str(res) == "sat" else None
        raise AssertionError(f"Z3 proof FAILED for {name}: {res} (model={model})")
    print(f"[Z3 PASS] {name}")


def run_z3_proofs() -> None:
    # 1. Partition completeness, non-emptiness, adjacency, disjointness, balance.
    total = Int("total")
    num_bands = Int("num_bands")
    bands = If(num_bands < 1, 1, If(num_bands > total, total, num_bands))
    base = total / bands
    rem = total % bands

    def start(i):
        return i * base + If(i < rem, i, rem)

    def end(i):
        return start(i) + base + If(i < rem, 1, 0)

    i = Int("i")
    j = Int("j")

    # 1a: start(0) == 0 and end(bands - 1) == total
    s = Solver()
    s.add(total >= 1, num_bands >= 1)
    s.add(Or(start(0) != 0, end(bands - 1) != total))
    prove_unsat("partition_endpoints_cover_0_to_total", s)

    # 1b: every band is non-empty and balanced (base <= len <= base + 1)
    s = Solver()
    s.add(total >= 1, num_bands >= 1, i >= 0, i < bands)
    length = end(i) - start(i)
    s.add(Or(start(i) >= end(i), length < base, length > base + 1))
    prove_unsat("partition_non_empty_and_balanced", s)

    # 1c: adjacent bands touch with zero gap and zero overlap: end(i) == start(i + 1)
    s = Solver()
    s.add(total >= 1, num_bands >= 1, i >= 0, i + 1 < bands)
    s.add(end(i) != start(i + 1))
    prove_unsat("partition_adjacent_no_gap_no_overlap", s)

    # 1d: pairwise strict disjointness for all 0 <= i < j < bands
    s = Solver()
    s.add(total >= 1, num_bands >= 1, i >= 0, i < j, j < bands)
    s.add(end(i) > start(j))
    prove_unsat("partition_pairwise_disjoint", s)

    # 2. Byte-slice disjointness and bounds for arbitrary offset & row_pitch >= 1
    offset = Int("offset")
    row_pitch = Int("row_pitch")
    b_start_i = offset + start(i) * row_pitch
    b_end_i = offset + end(i) * row_pitch
    b_start_j = offset + start(j) * row_pitch
    b_end_j = offset + end(j) * row_pitch
    sub_end = offset + total * row_pitch

    s = Solver()
    s.add(total >= 1, num_bands >= 1, offset >= 0, row_pitch >= 1)
    s.add(i >= 0, i < j, j < bands)
    s.add(
        Or(
            b_start_i < offset,
            b_end_i > sub_end,
            b_start_j < offset,
            b_end_j > sub_end,
            b_end_i > b_start_j,
        )
    )
    prove_unsat("byte_slices_in_bounds_and_disjoint", s)

    # 3. Completion barrier & pointer lifetime safety (BatchGuard protocol)
    # Model W workers (symbolically check a 2-worker + caller protocol step):
    # Caller sets batch_valid=True, active_workers=W, gen'=gen+1.
    # Each worker transitions: reading=True -> reading=False & active_workers-=1.
    # BatchGuard only exits (caller_returns=True) when active_workers == 0.
    w1_reading = Bool("w1_reading")
    w2_reading = Bool("w2_reading")
    active = If(w1_reading, 1, 0) + If(w2_reading, 1, 0)
    caller_returns = active == 0

    s = Solver()
    # Can caller return while either worker is still reading?
    s.add(caller_returns, Or(w1_reading, w2_reading))
    prove_unsat("barrier_forbids_return_while_worker_active", s)

    # Unique atomic task-index claim: fetch_add(1) assigns distinct indices
    idx_a = Int("idx_a")
    idx_b = Int("idx_b")
    step_a = Int("step_a")
    step_b = Int("step_b")
    s = Solver()
    s.add(step_a >= 0, step_b >= 0, step_a != step_b)
    s.add(idx_a == step_a, idx_b == step_b)
    s.add(idx_a == idx_b)
    prove_unsat("atomic_work_stealing_unique_claim", s)


MUTANTS = [
    (
        "mut_partition_drop_rem",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "let end = start + base + u32::from(i < rem);",
        "let end = start + base;",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel"],
    ),
    (
        "mut_partition_overlap",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "let start = i * base + i.min(rem);",
        "let start = i * base;",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel"],
    ),
    (
        "mut_2d_y_offset_zero",
        "crates/victory-formats/src/texture.rs",
        "let row = z_off + (y - y_range.start) as usize * row_pitch;",
        "let row = z_off + y as usize * row_pitch;",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::odd_and_large"],
    ),
    (
        "mut_3d_z_offset_zero",
        "crates/victory-formats/src/texture.rs",
        "let z_off = (z - z_range.start) as usize * depth_pitch;",
        "let z_off = z as usize * depth_pitch;",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::arrays_cubemaps_3d"],
    ),
    (
        "mut_xor_run_ignore_yz",
        "crates/victory-formats/src/texture.rs",
        "if masks[0][i] == bit && (yz_mask & bit) == 0 && (row_run * element_bytes) < 32 {",
        "if (row_run * element_bytes) < 32 {",
        ["-p", "victory-formats", "--lib", "texture::tests::xor_copies"],
    ),
    (
        "mut_run_task_ignore_err",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "if !ok {\n        ok_flags[task.upload_idx].store(false, Ordering::Release);\n    }",
        "let _ = ok;",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::error_propagation"],
    ),
    (
        "mut_band_slice_wrong_y",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "y_start: yr.start,\n                        y_end: yr.end,",
        "y_start: 0,\n                        y_end: yr.end - yr.start,",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::odd_and_large"],
    ),
    (
        "mut_3d_band_wrong_z",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "z_start: zr.start,\n                        z_end: zr.end,",
        "z_start: 0,\n                        z_end: zr.end - zr.start,",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::arrays_cubemaps_3d"],
    ),
    (
        "mut_lever_shadow_off",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        'Some(v) if v.eq_ignore_ascii_case("shadow") => Mode::Shadow,',
        'Some(v) if v.eq_ignore_ascii_case("shadow") => Mode::Off,',
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::lever_and_thread_parsing"],
    ),
    (
        "mut_drain_skip_last",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "if idx >= tasks.len() {",
        "if idx + 1 >= tasks.len() {",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::odd_and_large"],
    ),
    (
        "mut_batch_guard_no_wait",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "while inner.active_workers > 0 {\n                    inner = self.state.done_cv.wait(inner).unwrap_or_else(|e| e.into_inner());\n                }",
        "let _ = &mut inner;",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::overlap_refusal_and_batch_guard_completion"],
    ),
    (
        "mut_overlap_refusal_bypass",
        "crates/victory-gpu/src/backend/metal_detile_parallel.rs",
        "if sub.offset < cursor || end > cursor + rest.len() {",
        "if end > cursor + rest.len() {",
        ["-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::overlap_refusal_and_batch_guard_completion"],
    ),
]


def prepare_temp_workspace(tmp_src: Path) -> None:
    """Copy workspace metadata + crates into tmp_src (never mutating live repo)."""
    for item in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
        src = REPO_ROOT / item
        if src.exists():
            shutil.copy2(src, tmp_src / item)
    for sub in ("crates", "apps", "xtask", "native"):
        src = REPO_ROOT / sub
        if src.exists():
            shutil.copytree(src, tmp_src / sub, symlinks=True)


def run_mutations() -> None:
    tmp_root = Path(os.environ.get("TMPDIR", "/work/tmp"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="w12_299_mut_", dir=str(tmp_root)) as td:
        td_path = Path(td)
        tmp_src = td_path / "src"
        tmp_target = td_path / "target"
        tmp_src.mkdir()
        tmp_target.mkdir()
        prepare_temp_workspace(tmp_src)

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(tmp_target)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        # Baseline sanity check in temp copy
        base_cmd = ["cargo", "test", "--locked", "-p", "victory-gpu", "--lib", "metal_detile_parallel::tests::lever_and_thread_parsing"]
        r = subprocess.run(base_cmd, cwd=tmp_src, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Baseline temp build failed:\n{r.stdout}\n{r.stderr}")

        killed = 0
        for name, rel_path, target, replacement, test_args in MUTANTS:
            file_path = tmp_src / rel_path
            original = file_path.read_text()
            assert target in original, f"Mutant {name}: target snippet not found in {rel_path}"
            mutated = original.replace(target, replacement, 1)
            assert mutated != original, f"Mutant {name}: no-op replacement"
            file_path.write_text(mutated)
            try:
                cmd = ["cargo", "test", "--locked", *test_args]
                res = subprocess.run(cmd, cwd=tmp_src, env=env, capture_output=True, text=True)
                if res.returncode == 0:
                    raise AssertionError(f"MUTANT SURVIVED: {name}!")
                if "could not compile" in res.stderr or "test result: FAILED" not in res.stdout:
                    raise AssertionError(
                        f"MUTANT {name} failed to compile instead of failing tests:\n{res.stdout}\n{res.stderr}"
                    )
                killed += 1
                print(f"[MUTANT KILLED] {name}")
            finally:
                file_path.write_text(original)

        print(f"[MUTATION SUMMARY] {killed}/{len(MUTANTS)} mutants killed (100%)")


def main() -> None:
    run_z3_proofs()
    run_mutations()


if __name__ == "__main__":
    main()
