#!/usr/bin/env python3
"""#5918 VICTORY_METAL_STALE_SLOTS (lever B): formal check.

The model is Loopy's TLA+ spec `stale_slots.tla` (outside this repo, in
`metalvi-team/loopy/formal/`): `SkippedIsFresh` (a slot whose bit is clear
has the publication a full translation would give now) and `StaleClears`.
Its three bug configurations name the forbidden shapes:

- `clear_at_pick`: the bit cleared before the publication is known good;
- `blind_clear`:   the bit cleared without the sequence check;
- `skip_remap`:    a change of the resource behind a slot marks nothing.

Three parts:

1. `--tlc` (optional; needs java, `~/formal/tla2tools.jar` and the Loopy
   spec): the design configuration holds, the three bug ones fail.
2. Wiring (text): the Windows-only call sites the host tests cannot reach
   (`MetalSlotCache` writes route through the marking helpers; the two
   stamp writers past the cache mark; the boundary calls the lever in
   order; `metal/stale_boundary.rs` hands its loops to `Run`).
3. Mutants: each guard of `metal_stale_slots.rs` is broken alone in a copy
   of the workspace and `cargo test -p victory-gpu --lib metal_stale_slots`
   must fail (red tests, not a compile error).

Usage: python3 -I -B scripts/formal/stale_slots/check.py [--tlc] [--no-mutants]
Exit 0 when the wiring holds and every mutant is killed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GPU = ROOT / "crates/victory-gpu/src"
LEVER = GPU / "backend/metal_stale_slots.rs"
LOOPY = Path(os.environ.get("STALE_SLOTS_TLA_DIR", "/work/metalvi-team/loopy/formal"))
TLC_JAR = Path(os.environ.get("TLA2TOOLS_JAR", str(Path.home() / "formal/tla2tools.jar")))

# (file, substring, why): each must occur in the file.
WIRING = [
    ("backend/metal.rs",
     "super::metal_stale_slots::invalidate([self.stamp(index), self.shadow_stamp(index)], self.stale.as_ref(), index);",
     "MetalSlotCache::invalidate marks (source b)"),
    ("backend/metal.rs",
     "super::metal_stale_slots::invalidate_if_published([self.stamp(index), self.shadow_stamp(index)], self.stale.as_ref(), index);",
     "MetalSlotCache::invalidate_if_published marks (source b)"),
    ("backend/metal.rs", "super::metal_stale_slots::note_title_write([self.stamp(index), self.shadow_stamp(index)],",
     "MetalSlotCache::note_title_write marks (source a)"),
    ("backend/metal.rs", "super::metal_stale_slots::marked(self.stale.as_ref(), index as u32);",
     "MetalSlotCache::publish marks"),
    ("backend/metal.rs",
     "stale: super::metal_stale_slots::active().then(|| super::metal_stale_slots::StaleSlots::new(memory_base)),",
     "the table is made only with the lever on"),
    ("backend/metal/parallel_sync_heap.rs", "                heap.freshness.mark_stale(index);",
     "the parallel pending commit marks its direct withdrawal"),
    ("backend/metal/parallel_sync_heap.rs", "ctx_ref.heap.freshness.mark_stale(index);",
     "the parallel ordinary commit marks its direct withdrawal"),
    ("backend/metal/pure_slots.rs", "freshness.mark_stale(index);\n    write_fast::Parts {",
     "pool_parts marks before metal_pure_write_fast withdraws the stamps"),
    ("descriptor.rs", "cache.note_title_write(index, handle + u64::from(index - first) * step);",
     "a title descriptor write reaches the cache (source a)"),
    ("backend/metal/stale_boundary.rs", "let run = Run::begin(mode, &self.boundary_heaps(state), token_now(&self.heap_epoch), named(plan),",
     "the boundary's verdicts are Run::begin's"),
    ("backend/metal/stale_boundary.rs", "run.run.catch_up(&self.boundary_heaps(state), token_now(&self.heap_epoch), plan.ordinary())",
     "the catch-up list is Run::catch_up's"),
    ("backend/metal/stale_boundary.rs", "run.settle_all(&self.boundary_heaps(state), named(plan));",
     "the clears are Run::settle_all's"),
    ("backend/metal/stale_boundary.rs", "run.run.note_bypass();", "a bypass reaches the run"),
    ("backend/metal/stale_boundary.rs", "run.and_then(|run| run.run.skips(positional))", "the skip list is Run::skips'"),
]

# The boundary's calls, in this order.
BOUNDARY_ORDER = [
    "self.refresh_evicted_slots_locked(used, &mut state, &mut uploads, plan);",
    "let mut stale_run = self.stale_slots_begin(plan, &state);",
    "StaleRun::note_bypass(stale_run.as_mut());",
    "let requests = crate::backend::metal_stale_slots::SkipClean {",
    "skip: StaleRun::skips(stale_run.as_ref(), !v4_commit_on),",
    "self.stale_slots_catch_up(stale_run.as_mut(), plan, &mut state, &mut uploads, publish);",
    "self.publish_slots(&state, epoch, publish.drain(..));",
    "cache.publish(index, key, pending_epoch, memory, scope);",
    "self.stale_slots_finish(stale_run, plan, &state);",
]

# (name, old, new): each `old` must occur exactly once in metal_stale_slots.rs.
MUTANTS = [
    ("M01_clear_at_pick", "let Some(buffer) = stamps.global_hold(index, key) else {",
     "let Some(buffer) = stamps.global_hold(index, key).or(Some(false)) else {"),
    ("M02_blind_clear", "cell.state.compare_exchange(snapshot, clean, Ordering::AcqRel, Ordering::Relaxed).is_ok()",
     "{ cell.state.store(clean, Ordering::Release); true }"),
    ("M03_skip_remap_invalidate", "        stamp.invalidate_locked();\n    }\n    marked(table, index);",
     "        stamp.invalidate_locked();\n    }"),
    ("M04_skip_remap_if_published", "            stamp.invalidate_locked();\n        }\n    }\n    marked(table, index);",
     "            stamp.invalidate_locked();\n        }\n    }"),
    ("M05_title_write_unmarked", "        stamp.note_title_write(key);\n    }\n    marked(table, index);",
     "        stamp.note_title_write(key);\n    }"),
    ("M06_epoch_era_frozen", "if first || old[0] != parts[0] {", "if first {"),
    ("M07_memory_era_frozen", "if first || old[1..] != parts[1..] {", "if first {"),
    ("M08_no_revision_check", "if rev != Some(cell.rev.load(Ordering::Relaxed)) { return Verdict::RevCaught; }", ""),
    ("M09_era_ignored", "            || at.global != eras.global\n", "\n"),
    ("M10_key_ignored", "if cell.key.load(Ordering::Relaxed) != packed(key)\n", "if false\n"),
    ("M11_mark_keeps_bit", ".wrapping_add(SEQ) | STALE)", ".wrapping_add(SEQ))"),
    ("M12_mark_is_noop", "    if let Some(table) = table {\n        table.mark(index);\n    }", "    let _ = (table, index);"),
    ("M13_skip_misaligned", "            self.at += 1;\n", ""),
    ("M14_buffer_era_ignored", "\n            || (state & BUFFER != 0 && at.memory != eras.memory)", ""),
    ("M15_record_liveness_ignored", "Some(key) if crate::descriptor::record_is_live(key) => table.verdict(",
     "Some(key) => table.verdict("),
    ("G1_every_slot_clean", "let is_clean = judged == Verdict::Clean;", "let is_clean = true;"),
    ("G2_catch_up_never", "        if !moved { return Vec::new(); }\n", "        let _ = moved;\n        return Vec::new();\n"),
    ("G3_catch_up_after_bypass", "if self.mode != Mode::On || self.bypassed || self.census.skipped == 0 {",
     "if self.mode != Mode::On || self.census.skipped == 0 {"),
    ("G4_skips_ignore_positional", "(self.mode == Mode::On && positional && !self.bypassed)", "(self.mode == Mode::On && !self.bypassed)"),
    ("G5_shadow_skips", "(self.mode == Mode::On && positional && !self.bypassed)",
     "(self.mode != Mode::Off && positional && !self.bypassed)"),
    ("G6_bypass_unflagged", "            self.bypassed = true;\n", ""),
    ("G7_settle_nothing", "            if self.left_out(position) { continue; }", "            if true { continue; }"),
    ("G8_begin_no_sync", "let (at, moved) = table.sync(token);", "let (at, moved) = (table.eras(), 0u32);"),
    ("G9_catch_up_wrong_slots", ".filter(|&(_, &skip)| skip).map(|(slot, _)| slot)", ".filter(|&(_, &skip)| !skip).map(|(slot, _)| slot)"),
]


def check_wiring() -> list[str]:
    errors = []
    for rel, needle, why in WIRING:
        if needle not in (GPU / rel).read_text():
            errors.append(f"wiring: {why}: `{needle.strip()[:90]}` not in {rel}")
    boundary = (GPU / "backend/metal/boundary.rs").read_text()
    at = -1
    for needle in BOUNDARY_ORDER:
        found = boundary.find(needle, at + 1)
        if found < 0:
            errors.append(f"boundary order: `{needle}` missing or out of order")
            break
        at = found
    return errors


def run_tlc() -> list[str]:
    errors = []
    spec = LOOPY / "stale_slots.tla"
    if not spec.exists() or not TLC_JAR.exists():
        return [f"--tlc: need {spec} and {TLC_JAR}"]
    for cfg, want_ok in [("stale_slots.cfg", True), ("stale_slots_bug_clear_at_pick.cfg", False),
                         ("stale_slots_bug_blind_clear.cfg", False), ("stale_slots_bug_skip_remap.cfg", False)]:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/work/tmp")) as tmp:
            out = subprocess.run(["java", "-XX:+UseParallelGC", "-cp", str(TLC_JAR), "tlc2.TLC", "-workers", "4",
                                  "-metadir", tmp, "-config", str(LOOPY / cfg), str(spec)],
                                 capture_output=True, text=True, cwd=tmp, timeout=1800)
        ok = "Model checking completed. No error has been found." in out.stdout
        print(f"tlc {cfg}: {'holds' if ok else 'violated'}")
        if ok != want_ok:
            errors.append(f"tlc {cfg}: expected {'no error' if want_ok else 'a violation'}")
    return errors


def run_mutants() -> list[str]:
    src = LEVER.read_text()
    errors = [f"{name}: anchor occurs {src.count(old)} times" for name, old, _ in MUTANTS if src.count(old) != 1]
    if errors:
        return errors
    scratch = Path(tempfile.mkdtemp(prefix="stale-slots-mut-", dir=os.environ.get("TMPDIR", "/work/tmp")))
    try:
        ignore = shutil.ignore_patterns("target", ".git", "__pycache__")
        for part in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "rustfmt.toml"):
            if (ROOT / part).exists():
                shutil.copy2(ROOT / part, scratch / part)
        for part in ("crates", "apps", "xtask", "launcher", "native", "tests"):
            if (ROOT / part).exists():
                shutil.copytree(ROOT / part, scratch / part, ignore=ignore, symlinks=True)
        lever = scratch / LEVER.relative_to(ROOT)
        env = dict(os.environ, CARGO_TARGET_DIR=str(scratch / "target"))
        cmd = ["cargo", "test", "--offline", "-p", "victory-gpu", "--lib", "metal_stale_slots"]
        control = subprocess.run(cmd, cwd=scratch, env=env, capture_output=True, text=True, timeout=3600)
        if control.returncode != 0 or "test result: ok" not in control.stdout:
            return ["control run is not green:\n" + control.stdout[-2000:] + control.stderr[-2000:]]
        for name, old, new in MUTANTS:
            lever.write_text(src.replace(old, new, 1))
            run = subprocess.run(cmd, cwd=scratch, env=env, capture_output=True, text=True, timeout=3600)
            killed = "test result: FAILED" in run.stdout
            print(f"{name}: {'killed' if killed else 'SURVIVED'}", flush=True)
            if not killed:
                errors.append(f"{name} survived" + ("" if "error[" not in run.stderr else " (did not compile)"))
        lever.write_text(src)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tlc", action="store_true", help="also run the Loopy TLA+ configurations")
    ap.add_argument("--no-mutants", action="store_true", help="wiring (and --tlc) only")
    args = ap.parse_args()
    errors = check_wiring()
    print("wiring:", "ok" if not errors else "FAILED", flush=True)
    if args.tlc:
        errors += run_tlc()
    if not args.no_mutants:
        errors += run_mutants()
    for error in errors:
        print("ERROR:", error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
