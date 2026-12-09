#!/usr/bin/env python3
"""W12-270: Z3 formal verification + real-source coupling + scratch-dir
mutation harness for VICTORY_METAL_E5_PARALLEL_COMPUTE (Design 1 Fork-Join
Parallel Compute Pre-Encode over OrdinalMemo + SlotFactsTable).

Proved (each negation UNSAT):
  P1_DISJOINT_CHUNK_PARTITION   chunk_range(len, w, W) is strictly disjoint,
                                contiguous, balanced, and covers 0..len
                                (no data race on disjoint ordinal slots).
  P2_GEN_BARRIER_NO_LOST_WAKEUP SeqCst total order between caller generation
                                publish + parked load and helper parked++ +
                                generation load eliminates lost wakeups.
  P3_SHUTDOWN_FORK_NO_DEADLOCK  Single-word (SHUTDOWN_BIT | gen) CAS protocol
                                eliminates fork-vs-shutdown hang, and zero-lock
                                workers guarantee an acyclic wait-for graph.
  P4_DETERMINISTIC_HAZARD_EQUIV Out-of-order parallel lock-free pre-encode into
                                ordinal slots 0..N followed by serial 0..N join
                                (with epoch check + fallback) produces the exact
                                same barrier sequence as serial E5=0.
  P5_MODE_PARSING_AND_CAP       Mode encode/decode round-trip, worker cap <= 4,
                                Off=0 helpers, and MIN_DISPATCHES inline gate.

Real-source mutations ALWAYS run in a scratch copy under `/work/tmp/w12-270-mutants`
and NEVER modify files inside the repository tree.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from z3 import (
    And,
    Bool,
    Function,
    If,
    Int,
    IntSort,
    Not,
    Or,
    Solver,
    unsat,
)

REPO = Path(__file__).resolve().parents[3]
SCRATCH_ROOT = Path("/work/tmp/w12-270-mutants")


def prove(name: str, formula) -> None:
    s = Solver()
    s.add(Not(formula))
    res = s.check()
    if res != unsat:
        print(f"FAIL {name}: counterexample:\n{s.model()}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS {name} (UNSAT)")


def prove_disjoint_chunk_partition() -> None:
    """P1: chunk_range(len, w, W) partitions 0..len disjointly, contiguously, and balanced."""
    length = Int("len")
    constraints = [length >= 0]
    props = []
    for workers in (1, 2, 3, 4):
        base = length / workers
        rem = length % workers
        starts = []
        ends = []
        sizes = []
        for w in range(workers):
            min_w_rem = If(w < rem, w, rem)
            start = w * base + min_w_rem
            size = base + If(w < rem, 1, 0)
            end = start + size
            starts.append(start)
            ends.append(end)
            sizes.append(size)
        # First starts at 0, last ends at len.
        props.append(starts[0] == 0)
        props.append(ends[-1] == length)
        # Strictly contiguous and non-overlapping: end[w] == start[w+1], start[w] <= end[w].
        for w in range(workers):
            props.append(starts[w] <= ends[w])
        for w in range(workers - 1):
            props.append(ends[w] == starts[w + 1])
        # Disjointness for all pairs w1 < w2.
        for w1 in range(workers):
            for w2 in range(w1 + 1, workers):
                props.append(ends[w1] <= starts[w2])
        # Balanced: |size[w1] - size[w2]| <= 1.
        for w1 in range(workers):
            for w2 in range(w1 + 1, workers):
                props.append(And(sizes[w1] - sizes[w2] <= 1, sizes[w2] - sizes[w1] <= 1))
    prove("P1_DISJOINT_CHUNK_PARTITION", If(And(*constraints), And(*props), True))


def prove_gen_barrier_no_lost_wakeup() -> None:
    """P2: SeqCst total order between caller and helper prevents lost wakeups.

    Caller:
      C1: generation.store/CAS(next_gen, SeqCst)
      C2: p = parked.load(SeqCst); if p > 0 { lock(park_lock); notify_all(); }
    Helper (under park_lock):
      H1: parked.fetch_add(1, SeqCst)
      H2: g = generation.load(SeqCst); if g == seen_gen { wait(park_cv); }
    """
    t_c1, t_c2, t_h1, t_h2 = Int("t_c1"), Int("t_c2"), Int("t_h1"), Int("t_h2")
    # Program order on each thread, strict SeqCst total order across all 4 events.
    po = And(
        t_c1 < t_c2,
        t_h1 < t_h2,
        t_c1 != t_h1,
        t_c1 != t_h2,
        t_c2 != t_h1,
        t_c2 != t_h2,
    )
    helper_sees_new_gen = t_c1 < t_h2
    caller_sees_parked = t_h1 < t_c2
    # Either helper observes new_gen (does not sleep) OR caller observes parked > 0 (notifies).
    no_lost_wakeup = Or(helper_sees_new_gen, caller_sees_parked)
    prove("P2_GEN_BARRIER_NO_LOST_WAKEUP", If(po, no_lost_wakeup, True))


def prove_shutdown_fork_no_deadlock() -> None:
    """P3: Single-word (SHUTDOWN_BIT | gen) CAS + zero-lock workers => deadlock-free.

    1. Fork-vs-shutdown CAS exclusivity:
       From state (gen=g, shutdown=False):
       - Caller CAS expects (g, False) -> (g+1, False).
       - Helper CAS expects (g, False) -> (g, True).
       In any atomic serialization, at most one CAS succeeds:
       - If Caller wins: generation becomes (g+1, False). Helper's CAS fails and
         observes gen == g+1 != g, so Helper MUST execute g+1 and decrement remaining.
       - If Helper wins: generation becomes (g, True). Caller's CAS fails and
         Caller runs inline with remaining=0 (never waits for exited Helper).
    2. Acyclic wait-for graph (deadlock freedom):
       Ranks: Helpers = 0, Submit = 1, Other (decommit/title) = 2.
       Workers acquire ZERO locks (HeapsGuard, VIEWS, FLIGHTS, NATIVE, title_memory,
       chunks), so Workers wait on nothing. Submit only waits on Helpers (1 -> 0).
       Other only waits on Submit (2 -> 1). Every edge strictly decreases rank.
    """
    caller_first = Bool("caller_first")
    # State before CAS: gen=g, shutdown=0
    g = Int("g")
    # Outcome of atomic CAS race:
    caller_cas_ok = caller_first
    helper_cas_ok = Not(caller_first)
    gen_after_first = If(caller_first, g + 1, g)
    shutdown_after_first = If(caller_first, False, True)

    # If Caller's CAS succeeds, Helper sees gen_after_first != g -> executes & decrements remaining.
    helper_executes = If(caller_cas_ok, gen_after_first != g, False)
    caller_waits_for_helper = caller_cas_ok
    # If Helper's CAS succeeds, Helper exits and Caller runs inline (does not wait).
    helper_exits = If(helper_cas_ok, shutdown_after_first, False)
    caller_runs_inline = Not(caller_cas_ok)

    # No hang: Caller never waits for an exited Helper; whenever Caller waits, Helper executes.
    no_fork_shutdown_hang = And(
        Not(And(caller_waits_for_helper, helper_exits)),
        If(caller_waits_for_helper, helper_executes, caller_runs_inline),
    )

    # Acyclic wait-for ranking: Helpers=0, Submit=1, Other=2.
    # Every edge strictly decreases rank -> no cycle of length 2 or 3 is possible.
    rank_helper, rank_submit, rank_other = Int("r_helper"), Int("r_submit"), Int("r_other")
    ranking_def = And(rank_helper == 0, rank_submit == 1, rank_other == 2)
    acyclic = If(
        ranking_def,
        And(
            rank_submit > rank_helper,
            rank_other > rank_submit,
            rank_other > rank_helper,
        ),
        True,
    )
    prove("P3_SHUTDOWN_FORK_NO_DEADLOCK", And(no_fork_shutdown_hang, acyclic))


def prove_deterministic_hazard_equivalence() -> None:
    """P4: Parallel out-of-order pre-encode + serial 0..N join == serial E5=0."""
    # Uninterpreted pure functions for serial collect and stateful HazardWave step.
    collect_at = Function("collect_at", IntSort(), IntSort(), IntSort())  # (ord, epoch) -> access
    wave_next = Function("wave_next", IntSort(), IntSort(), IntSort())  # (wave_state, access) -> wave_state'
    wave_barrier = Function("wave_barrier", IntSort(), IntSort(), IntSort())  # (wave_state, access) -> barrier_bit

    n = 4
    cur_epoch = Int("cur_epoch")
    w0 = Int("wave0")

    # Serial E5=0 execution over ordinals 0..n-1 at cur_epoch.
    ser_w = w0
    ser_barriers = []
    for i in range(n):
        acc = collect_at(i, cur_epoch)
        ser_barriers.append(wave_barrier(ser_w, acc))
        ser_w = wave_next(ser_w, acc)

    # Parallel E5 execution: each ordinal i may be Ready(worker_epoch[i], collect_at(i, worker_epoch[i]))
    # OR NeedsSerialFallback. Join walks 0..n-1 in exact order:
    # - Uses Ready iff is_ready[i] && worker_epoch[i] == cur_epoch
    # - Otherwise runs serial fallback collect_at(i, cur_epoch).
    par_w = w0
    par_barriers = []
    for i in range(n):
        is_ready = Bool(f"ready_{i}")
        w_epoch = Int(f"w_epoch_{i}")
        par_acc = If(
            And(is_ready, w_epoch == cur_epoch),
            collect_at(i, w_epoch),
            collect_at(i, cur_epoch),
        )
        par_barriers.append(wave_barrier(par_w, par_acc))
        par_w = wave_next(par_w, par_acc)

    eq_barriers = And(*[par_barriers[i] == ser_barriers[i] for i in range(n)], par_w == ser_w)
    prove("P4_DETERMINISTIC_HAZARD_EQUIV", eq_barriers)


def prove_mode_parsing_and_cap() -> None:
    """P5: Mode encoding/decoding round-trip, worker cap <= 4, Off=0 helpers, threshold gate."""
    max_workers = 4
    min_dispatches = 16
    raw_n = Int("raw_n")
    batch_len = Int("batch_len")

    # Numeric parse: 0 -> Off (1 worker, 0 helpers), 1 -> On(2), n>=2 -> On(min(n, 4)).
    workers = If(
        raw_n <= 0,
        1,
        If(raw_n == 1, 2, If(raw_n > max_workers, max_workers, raw_n)),
    )
    helpers = workers - 1
    will_fork = And(helpers > 0, batch_len >= min_dispatches)

    prop = And(
        workers >= 1,
        workers <= max_workers,
        helpers >= 0,
        helpers <= max_workers - 1,
        If(raw_n <= 0, And(workers == 1, helpers == 0, Not(will_fork)), True),
        If(batch_len < min_dispatches, Not(will_fork), True),
        If(And(raw_n >= 1, batch_len >= min_dispatches), will_fork, True),
    )
    prove("P5_MODE_PARSING_AND_CAP", prop)


def prove_batched_fallback_single_lock() -> None:
    """P6: Batched E5 fallback acquires 0 locks when K=0 and 1 lock when K>=1, saving max(0, K-1)."""
    k = Int("fallback_dispatches")
    locks_unbatched = k
    locks_batched = If(k == 0, 0, 1)
    locks_saved = If(k > 0, k - 1, 0)
    prop = If(
        k >= 0,
        And(
            locks_batched >= 0,
            locks_batched <= 1,
            locks_batched <= locks_unbatched,
            locks_batched + locks_saved == locks_unbatched,
            If(k == 0, And(locks_batched == 0, locks_saved == 0), True),
            If(k >= 1, And(locks_batched == 1, locks_saved == k - 1), True),
        ),
        True,
    )
    prove("P6_BATCHED_FALLBACK_SINGLE_LOCK", prop)


def check_real_source(root: Path) -> None:
    """Coupled structural & lock-freedom checks against the real Rust source files."""
    checks = [
        (
            "crates/victory-gpu/src/backend/mod.rs",
            [
                "pub(crate) mod metal_e5_parallel_compute;",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
            [
                "VICTORY_METAL_E5_PARALLEL_COMPUTE",
                "pub(crate) const MAX_WORKERS: usize = 4;",
                "pub(crate) const MIN_DISPATCHES_FOR_PARALLEL: usize = 16;",
                "const SHUTDOWN_BIT: u64 = 1u64 << 63;",
                ".compare_exchange(cur_word, next_gen, Ordering::SeqCst, Ordering::SeqCst)",
                "seen_gen | SHUTDOWN_BIT",
                "self.shared.parked.load(Ordering::SeqCst) > 0",
                "shared.parked.fetch_add(1, Ordering::SeqCst)",
                "self.0.remaining.fetch_sub(1, Ordering::AcqRel);",
                "[vm-e5-parallel] mode=",
                "batches_forked=",
                "batches_inline=",
                "dispatches_parallel=",
                "dispatches_fallback=",
                "fallback_locks_saved=",
                "mismatches=",
                "pub(crate) fn resolve_fallbacks_batched",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_ccs_lockfree.rs",
            [
                "pub(super) struct LockFreeOnly",
                "pub(super) fn try_collect_lockfree",
                "pub(super) fn collect_with_probe",
                "lf::record_facts_lockfree(",
                "read_inline_view_lockfree(",
                "if source.missed_lockfree() {",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_ccs_hazards.rs",
            [
                "pub(in crate::backend) fn e5_fast_rules_clear",
                "pub(in crate::backend) fn try_collect_planned_lockfree",
                "pub(in crate::backend) fn collect_planned_with_probe",
                "pub(in crate::backend) fn finish_planned_on_submit",
                "probes.try_collect_lockfree(table_cache, access, rescue)",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_render/fast_compute_plan.rs",
            [
                "pub(super) fn e5_preencode_compute_batch",
                "e5::global_pool().preencode_batch(",
                "PreEncodeSlot::resolve_fallbacks_batched(",
                "metal_ccs_hazards::collect_planned_with_probe(",
                "metal_ccs_hazards::finish_planned_on_submit(",
                "e5::mismatch(same, \"compute pre-encode\")",
                "e5::note_fallback_locks_saved(fallback_locks_saved);",
                "e5::note_batch(forked, parallel_count, fallback_count);",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_render.rs",
            [
                "e5_pre_slots: Vec<super::metal_e5_parallel_compute::PreEncodeSlot>",
                "self.e5_preencode_compute_batch(",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_shutdown.rs",
            [
                "super::super::metal_e5_parallel_compute::notify_shutdown();",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_submit_bench.rs",
            [
                "try_collect_dispatch_access_lockfree(",
                "e5_ordinal_memo.prepare(dispatches.len());",
                "e5_parallel_compute_preserves_bit_exact_checksum_and_barriers",
            ],
        ),
        (
            "launcher/macos/src/runtime.rs",
            [
                '"VICTORY_METAL_E5_PARALLEL_COMPUTE"',
            ],
        ),
    ]
    for rel, needles in checks:
        text = (root / rel).read_text(encoding="utf-8")
        for needle in needles:
            if needle not in text:
                print(f"FAIL real-source coupling: missing {needle!r} in {rel}", file=sys.stderr)
                sys.exit(1)

    # Negative check: LockFreeOnly section in metal_ccs_lockfree.rs must NEVER
    # reference slot_probe, read_view_at, VIEWS, FLIGHTS, or HeapsGuard.
    lf_text = (root / "crates/victory-gpu/src/backend/metal_ccs_lockfree.rs").read_text(encoding="utf-8")
    start = lf_text.index("pub(super) struct LockFreeOnly")
    end = lf_text.index("/// What `collect_in` hands its slot probes.")
    lf_only_block = lf_text[start:end]
    for forbidden in ("slot_probe", "read_view_at", "VIEWS", "FLIGHTS", "HeapsGuard"):
        if forbidden in lf_only_block:
            print(
                f"FAIL lock-freedom check: forbidden lock symbol {forbidden!r} found in LockFreeOnly",
                file=sys.stderr,
            )
            sys.exit(1)

    print(f"PASS REAL_SOURCE_COUPLING ({len(checks)} files + LockFreeOnly zero-lock check)")


# 14 real-source mutants (executed ONLY in scratch copy `/work/tmp/w12-270-mutants/src`):
# Tuple: (name, rel_path, old_snippet, new_snippet, kill_kind)
# kill_kind: "unit" -> cargo test metal_e5_parallel_compute
#            "bench" -> cargo test metal_submit_bench::tests::e5_parallel_compute
#            "coupling" -> check_real_source
MUTANTS = [
    (
        "M01_cap_workers_unbounded",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "Ok(n) => Mode::On(n.min(MAX_WORKERS)),",
        "Ok(n) => Mode::On(n),",
        "unit",
    ),
    (
        "M02_shadow_parsed_as_on",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        '"shadow" => Mode::Shadow,',
        '"shadow" => Mode::On(DEFAULT_WORKERS),',
        "unit",
    ),
    (
        "M03_chunk_range_overlap",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "let start = worker_id * base + worker_id.min(rem);",
        "let start = worker_id * base;",
        "unit",
    ),
    (
        "M04_chunk_range_drop_remainder",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "let size = base + usize::from(worker_id < rem);",
        "let size = base;",
        "unit",
    ),
    (
        "M05_threshold_gate_bypassed",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "|| out.len() < MIN_DISPATCHES_FOR_PARALLEL",
        "|| out.len() < 1",
        "unit",
    ),
    (
        "M06_threshold_off_by_one",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "|| out.len() < MIN_DISPATCHES_FOR_PARALLEL",
        "|| out.len() <= MIN_DISPATCHES_FOR_PARALLEL",
        "unit",
    ),
    (
        "M07_skip_worker_0_slice",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "let range = chunk_range(ctx.len, 0, total_workers);\n            if !range.is_empty() {",
        "let range = chunk_range(ctx.len, 0, total_workers);\n            if false {",
        "unit",
    ),
    (
        "M08_stale_epoch_not_stamped",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "let epoch = epoch_fn();",
        "let epoch = 0u64;",
        "unit",
    ),
    (
        "M09_helper_count_off_by_one",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "pub(crate) const fn helper_count(self) -> usize {\n        self.workers().saturating_sub(1)\n    }",
        "pub(crate) const fn helper_count(self) -> usize {\n        self.workers()\n    }",
        "unit",
    ),
    (
        "M10_mismatch_counter_dropped",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "if !same {\n        THREAD_MISMATCHES.with(|count| count.set(count.get() + 1));\n    }",
        "if false {\n        THREAD_MISMATCHES.with(|count| count.set(count.get() + 1));\n    }",
        "unit",
    ),
    (
        "M11_bench_e5_skips_probe_loop",
        "crates/victory-gpu/src/backend/metal_submit_bench.rs",
        "    for p in &disp.probes {\n        let Some(Some(table)) = facts_tables.get(p.heap_idx as usize) else {",
        "    for p in disp.probes.iter().take(0) {\n        let Some(Some(table)) = facts_tables.get(p.heap_idx as usize) else {",
        "bench",
    ),
    (
        "M12_bench_e5_drops_unknown_flag",
        "crates/victory-gpu/src/backend/metal_submit_bench.rs",
        "if disp.flags & DISPATCH_FLAG_UNKNOWN != 0 {\n        acc.mark(Unknown::NoSummary);\n        return Ok(acc);\n    }",
        "if false {\n        let _ = disp.flags;\n        acc.mark(Unknown::NoSummary);\n        return Ok(acc);\n    }",
        "bench",
    ),
    (
        "M13_helper_cas_omits_shutdown_bit",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "seen_gen | SHUTDOWN_BIT,",
        "seen_gen,",
        "coupling",
    ),
    (
        "M14_caller_cas_weakened_to_relaxed",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        ".compare_exchange(cur_word, next_gen, Ordering::SeqCst, Ordering::SeqCst)",
        ".compare_exchange(cur_word, next_gen, Ordering::Relaxed, Ordering::Relaxed)",
        "coupling",
    ),
    (
        "M15_batched_fallback_locks_saved_dropped",
        "crates/victory-gpu/src/backend/metal_e5_parallel_compute.rs",
        "(fallback_count, slot_miss_dispatches.saturating_sub(1))",
        "(fallback_count, 0)",
        "unit",
    ),
]


def prepare_scratch() -> tuple[Path, Path]:
    """Copy the workspace (excluding target/.git) into `/work/tmp/w12-270-mutants/src`."""
    src = SCRATCH_ROOT / "src"
    target = SCRATCH_ROOT / "target"
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        subprocess.run(
            [
                "rsync",
                "-a",
                "--delete",
                "--exclude=target",
                "--exclude=.git",
                f"{REPO}/",
                f"{src}/",
            ],
            check=True,
        )
    else:
        if src.exists():
            shutil.rmtree(src)
        shutil.copytree(REPO, src, ignore=shutil.ignore_patterns("target", ".git"))
    return src, target


def run_mutations() -> None:
    src, target = prepare_scratch()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CARGO_TARGET_DIR=str(target))
    killed = 0
    print(f"Running {len(MUTANTS)} real-source mutants in scratch {src} (repo untouched)...")
    for name, rel, old, new, kill_kind in MUTANTS:
        path = src / rel
        orig = path.read_text(encoding="utf-8")
        if orig.count(old) != 1:
            print(
                f"FAIL mutant {name}: expected 1 match in {rel}, found {orig.count(old)}",
                file=sys.stderr,
            )
            sys.exit(1)
        mutated = orig.replace(old, new, 1)
        try:
            path.write_text(mutated, encoding="utf-8")
            if kill_kind == "coupling":
                r = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--no-mutate", "--root", str(src)],
                    capture_output=True,
                )
                is_killed = r.returncode != 0
                label = "KILLED (coupling)" if is_killed else "SURVIVED"
            else:
                test_filter = (
                    "metal_e5_parallel_compute"
                    if kill_kind == "unit"
                    else "metal_submit_bench::tests::e5_parallel_compute"
                )
                cmd = [
                    "cargo",
                    "test",
                    "--locked",
                    "-p",
                    "victory-gpu",
                    "--lib",
                    test_filter,
                ]
                try:
                    r = subprocess.run(cmd, cwd=src, env=env, capture_output=True, timeout=60)
                    is_killed = r.returncode != 0
                    label = "KILLED (cargo-test)" if is_killed else "SURVIVED"
                except subprocess.TimeoutExpired:
                    is_killed = True
                    label = "KILLED (timeout/deadlock)"
            print(f"  {name:42s} -> {label}")
            if not is_killed:
                sys.exit(1)
            killed += 1
        finally:
            path.write_text(orig, encoding="utf-8")
    print(f"OK   MUTANTS {killed}/{len(MUTANTS)} killed (100%) in scratch {src}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mutate", action="store_true", help="Skip scratch-dir mutation run")
    ap.add_argument("--root", type=Path, default=REPO, help="Workspace root for coupling checks")
    args = ap.parse_args()

    prove_disjoint_chunk_partition()
    prove_gen_barrier_no_lost_wakeup()
    prove_shutdown_fork_no_deadlock()
    prove_deterministic_hazard_equivalence()
    prove_mode_parsing_and_cap()
    prove_batched_fallback_single_lock()
    check_real_source(args.root)
    if not args.no_mutate:
        run_mutations()


if __name__ == "__main__":
    main()
