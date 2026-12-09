#!/usr/bin/env python3
"""L1c VICTORY_METAL_ORDINARY_VIEW_SAME: formal check.

The invariant is local to a slot: a hit (the slot keeps its entry, its
side keys move to the title's record key) only where a full resolve would
give the same entry and the same side keys. It is the pending view-same
predictor's invariant, now also in the deferred ordinary refresh. The
decision is the host function `metal_view_same::ordinary_decision`; its
tests and the one-slot proptest (`metal_view_same_ordinary_tests.rs`) close
it. No TLA+ model.

Three parts:

1. Wiring (text, whole lines, comments removed): the Windows-only glue the
   host tests cannot reach. The deferred refresh gets the predictor only
   from `boundary_slots`, with a `DeferredSetup` taken after the remap and
   alias phases and an `aliases_clean` each slot reads before its
   prediction; the catch-up, record and helper refreshes pass `None`; a
   slot whose evicted or provisional mark the boundary took for the plan
   loses its cached view; a hit ends the slot before the plain-buffer
   writer; under `1` a miss takes the pending writer's tail, under `shadow`
   the base's `write_slot`, then compares; the pending predictor goes
   through `ordinary_decision`.
2. Text mutants of that glue (M8, G1..G4, the review's W1..W7, P1, D1):
   each must break the wiring. M8 builds the deferred environment from
   the pending phase's (`view_same_env`, made before the remap and alias
   phases): its `aliases_clean` is stale by then.
3. Cargo mutants (`--no-mutants` skips): each guard of
   `metal_view_same.rs` broken alone in a copy of the workspace;
   `cargo test -p victory-gpu --lib metal_view_same` must fail.

Usage: python3 -I -B scripts/formal/ordinary_view_same/check.py [--no-mutants]
Exit 0 when the wiring holds, every text mutant breaks it and every cargo
mutant is killed.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GPU = ROOT / "crates/victory-gpu/src"
LEVER = GPU / "backend/metal_view_same.rs"

BOUNDARY = "backend/metal/boundary.rs"
SYNC = "backend/metal/descriptor_sync.rs"
PATHS = "backend/metal/slot_fast_paths.rs"
STALE = "backend/metal/stale_boundary.rs"

# (file, needles in this order). A needle is one or more whole lines, matched
# against the file with `//` comments removed and each line stripped, so an
# edit inside a needle line (a `true ||`, an argument) or commenting it out
# breaks it.
ORDERS = [
    (BOUNDARY, [
        "let view_same_env = LiveGuardEnv {",
        "let ordinary_view_same = super::metal_view_same::ordinary_mode();",
        "written.insert((ptr, index));",
        "self.process_guest_remaps_locked(&mut state, &mut uploads);",
        "remapped_none = remapped.ids.is_empty() && remapped.addresses.is_empty();\n"
        "self.refresh_texture_aliases_locked(remapped, &mut state, &mut uploads);",
        "let ordinary_view_same = super::metal_view_same::DeferredSetup::at_boundary(ordinary_view_same, remapped_none)\n"
        ".map(|setup| OrdinaryViewSame { setup, pending_offlock_v2: po2, after_pending: pending_written.as_ref() });",
        "super::metal_refresh_ahead::Role::Submit, prepared, skip_recheck_holds, ordinary_view_same.as_ref(), |heap, index, publication| {",
        "super::metal_refresh_ahead::Role::Submit, prepared, skip_recheck_holds, ordinary_view_same.as_ref(), |heap, index, publication| {",
    ]),
    (SYNC, [
        # refresh_evicted_slots_locked: a slot the plan names loses its marks and its cached view.
        "if plan.contains(ptr, slot) {\nheap.freshness.invalidate(slot);\n"
        "heap.view_same.plan_took_mark(slot, super::metal_view_same::ordinary_mode());\nheap.provisional_tokens.remove(&slot);\ncontinue;",
        "if plan.contains(ptr, slot) {\nheap.freshness.invalidate(slot);\n"
        "heap.view_same.plan_took_mark(slot, super::metal_view_same::ordinary_mode());\ncontinue;",
        "super::metal_refresh_ahead::Role::Record, None, false, None, |heap, index, publication| { publish.insert((heap, index), publication); });",
        "view_same: Option<&OrdinaryViewSame<'_>>,",
        "debug_assert!(view_same.is_none() || role == Role::Submit);",
        "if let Some(vs) = view_same {\n{\nlet _record = frame_profile::sub(DeferredSub::Record);\n"
        "record.scope = Some(resource_slot_scope(&record));\n}\n"
        "match self.ordinary_view_same(heap_ptr, h, encoded, index, &record, vs, &mut vs_counts, &mut vs_scratch) {\n"
        "OrdinaryStep::Hit(write) => break 'write write,\nOrdinaryStep::Shadow(shadow) => vs_shadow = Some(shadow),\n"
        "OrdinaryStep::Miss => {}",
        "if buffer_fast && (described.is_none() || prepare_on) {",
        "if view_same.is_none() {\nlet _record = frame_profile::sub(DeferredSub::Record);\nrecord.scope = Some(resource_slot_scope(&record));",
        "let write = match view_same.filter(|vs| vs.setup.mode.takes_hits()) {",
        "self.write_slot_pending_fast_after(heap_ptr, h, encoded, index, old, &record, uploads,\n"
        "super::metal_pending_fast::PendingFast::On, &self.ordinary_guard_env(vs), &mut vs_scratch.pending,\n"
        "&mut vs_scratch.view_same, None, &mut vs_scratch.po2)",
        "None => self.write_slot(h, encoded, index, &record, uploads),",
        "if let Some(shadow) = vs_shadow {\nordinary_view_same_shadow(h, heap_ptr, index, &shadow, &write, &mut vs_counts);\n}",
        "if view_same.is_some() {\nvs_counts.flush();",
        "let epoch = self.refresh_slots_locked(requests.map(|r| (r, None)), None, &mut state, &mut uploads, None, Role::Ahead, None, false, None,",
    ]),
    (STALE, ["super::metal_refresh_ahead::Role::Submit, None, false, None, |heap, index, publication| {"]),
    (PATHS, [
        "let key_matched = ordinary_decision([old.gpu_va, old.texture_view_id, old.metadata], record.key, live, cached, || {",
        "match self.take_view_same(heap, encoded, index, old, record, env, stamps_on, stats, view_same_stats, po2_stats) {",
        "heap.view_same.take_hit(index, hit.key, hit.guard_kind, hit.key_matched, view_same_stats);",
        "pub(super) fn ordinary_guard_env(&self, vs: &OrdinaryViewSame<'_>) -> LiveGuardEnv {\nLiveGuardEnv {\n"
        "aliases_clean: vs.setup.aliases_clean(self.changed_color_targets.pending(), self.pending_regrow_rebind.pending()),\n"
        "pending_offlock_v2: vs.pending_offlock_v2,\n}\n}",
        "let env = self.ordinary_guard_env(vs);\nif vs.setup.mode.takes_hits() {\n"
        "return match self.take_view_same(heap, encoded, index, old, record, &env, true, &mut scratch.pending,",
        "match try_predict_view_same(heap, index, old, record, &env, true) {",
        "if super::metal_view_same::shadow_agrees((words(shadow.hit.entry), shadow.hit.scope, &shadow.expected),\n"
        "(words(write.entry), write.scope, &actual)) {\nreturn;\n}\ncounts.mismatch += 1;",
    ]),
]

# Text that must not occur between two needles of a file (`None`: to the
# end; comments removed): (file, start, end, forbidden, why).
FORBIDDEN = [
    (BOUNDARY, "self.refresh_texture_aliases_locked(remapped, &mut state, &mut uploads);", None, "view_same_env",
     "the deferred refresh reads the pending phase's guard environment"),
    (BOUNDARY, ".map(|setup| OrdinaryViewSame {", None, "ordinary_view_same =",
     "the deferred setup is changed after it is made"),
    (BOUNDARY, ".map(|setup| OrdinaryViewSame {", None, "aliases_clean",
     "the deferred refresh's aliases_clean is set outside DeferredSetup"),
    (SYNC, "None => 'write: {", "OrdinaryStep::Hit(write) => break 'write write,", "write_plain_buffer",
     "a plain buffer write runs before the view-same step"),
    (PATHS, "let env = self.ordinary_guard_env(vs);", None, "LiveGuardEnv {",
     "a deferred ordinary prediction builds a guard environment of its own"),
]

# (name, file, old, new[, old, new]): each `old` occurs exactly once; the wiring must then fail.
# M8 and G1..G4 are the worker's; W1..W7 are the review's needle-keeping
# mutants of `15baf921`, ported to this glue; P1 and D1 pin the review fixes.
TEXT_MUTANTS = [
    ("M8_pending_env", BOUNDARY,
     "DeferredSetup::at_boundary(ordinary_view_same, remapped_none)",
     "DeferredSetup::at_boundary(ordinary_view_same, view_same_env.aliases_clean)"),
    ("G1_ahead_predicts", SYNC, "None, Role::Ahead, None, false, None,", "None, Role::Ahead, None, false, view_same,"),
    ("G2_plain_buffer_first", SYNC,
     "                    // L1c: a slot whose cached view still holds keeps its entry (`1`).\n",
     "                    if buffer_fast { let _ = self.write_plain_buffer(h, encoded, index, &record, uploads); }\n"),
    ("G3_no_shadow_compare", SYNC,
     "                ordinary_view_same_shadow(h, heap_ptr, index, &shadow, &write, &mut vs_counts);\n", "                let _ = shadow;\n"),
    ("G4_miss_skips_cache", SYNC, "let write = match view_same.filter(|vs| vs.setup.mode.takes_hits()) {",
     "let write = match view_same.filter(|_| false) {"),
    ("W1_aliases_always_clean", BOUNDARY,
     "after_pending: pending_written.as_ref() });\n",
     "after_pending: pending_written.as_ref() });\n"
     "        let ordinary_view_same = ordinary_view_same.map(|mut vs| { vs.setup = super::metal_view_same::DeferredSetup::at_boundary(vs.setup.mode, true).unwrap(); vs });\n"),
    ("W2_pending_env_value", BOUNDARY,
     "        let ordinary_view_same = super::metal_view_same::ordinary_mode();\n",
     "        let ordinary_view_same = super::metal_view_same::ordinary_mode();\n        let rv_stale_clean = view_same_env.aliases_clean;\n",
     "DeferredSetup::at_boundary(ordinary_view_same, remapped_none)",
     "DeferredSetup::at_boundary(ordinary_view_same, rv_stale_clean)"),
    ("W3_shadow_takes_hits", BOUNDARY, "DeferredSetup::at_boundary(ordinary_view_same, remapped_none)",
     "DeferredSetup::at_boundary(super::metal_view_same::OrdinaryMode::On, remapped_none)"),
    ("W4_no_scope", SYNC,
     "                            record.scope = Some(resource_slot_scope(&record));\n                        }\n                        match self.ordinary_view_same(",
     "                        }\n                        match self.ordinary_view_same("),
    ("W5_shadow_compares_nothing", PATHS, "    if super::metal_view_same::shadow_agrees(",
     "    if true || super::metal_view_same::shadow_agrees("),
    ("W6_hit_own_env", PATHS,
     "            return match self.take_view_same(heap, encoded, index, old, record, &env, true, &mut scratch.pending,",
     "            return match self.take_view_same(heap, encoded, index, old, record, &LiveGuardEnv { aliases_clean: true, pending_offlock_v2: vs.pending_offlock_v2 }, true, &mut scratch.pending,"),
    ("W7_counts_not_flushed", SYNC, "            vs_counts.flush();\n", "            let _ = &vs_counts; // vs_counts.flush();\n"),
    ("P1_evicted_take_keeps_cache", SYNC,
     "                    heap.freshness.invalidate(slot);\n                    heap.view_same.plan_took_mark(slot, super::metal_view_same::ordinary_mode());\n                    continue;\n",
     "                    heap.freshness.invalidate(slot);\n                    continue;\n"),
    ("D1_no_role_assert", SYNC, "        debug_assert!(view_same.is_none() || role == Role::Submit);\n", ""),
]

# (name, old, new): each `old` occurs exactly once in metal_view_same.rs.
CARGO_MUTANTS = [
    ("M1_no_buffer_bytes",
     "                if let Some((r, data, width)) = resource_buf\n                    && env.buffer_bytes(r) != Some((data, width))\n"
     "                {\n                    return Err(MissReason::BufMemory);\n                }\n"
     "                let Some(before) = env.mapping_version(check_at, check_len) else {\n"
     "                    return Err(MissReason::BufSnapshot);\n                };\n"
     "                if env.range_memory(check_at, check_len) != memory {\n                    return Err(MissReason::BufMemory);\n                }\n"
     "                std::sync::atomic::fence(Ordering::SeqCst);\n"
     "                if env.mapping_version(check_at, check_len).as_ref() != Some(&before) {\n"
     "                    return Err(MissReason::BufSnapshot);\n                }\n                Ok(())\n            }\n"
     "            Self::Texture { resource_bucket",
     "                let _ = resource_buf;\n"
     "                let Some(before) = env.mapping_version(check_at, check_len) else {\n"
     "                    return Err(MissReason::BufSnapshot);\n                };\n"
     "                if env.range_memory(check_at, check_len) != memory {\n                    return Err(MissReason::BufMemory);\n                }\n"
     "                std::sync::atomic::fence(Ordering::SeqCst);\n"
     "                if env.mapping_version(check_at, check_len).as_ref() != Some(&before) {\n"
     "                    return Err(MissReason::BufSnapshot);\n                }\n                Ok(())\n            }\n"
     "            Self::Texture { resource_bucket"),
    ("M2_no_entry_check", "    if old != cached.entry {", "    if false {"),
    ("M3_no_view_compare", "    if !key_matched {\n        let Some((view, address)) = view_now()",
     "    if false {\n        let Some((view, address)) = view_now()"),
    ("M4_no_aliases_clean", "                if alias.is_some() && !env.aliases_clean() {", "                if false {"),
    ("M5_no_record_live", "    let Some(key) = key.filter(|_| live) else {", "    let Some(key) = key.filter(|_| live || true) else {"),
    ("M6_no_update_key", "        self.update_key(index, key);\n        stats.record_hit", "        stats.record_hit"),
    ("M7_pool_allowed", "    if matches!(cached.guard, ViewGuard::Buffer { is_pool, .. } if is_pool || state.pool) {",
     "    if false {"),
    ("M9_provisional_evicted_hit", "    if state.provisional || (state.evicted && old[0] == 0) {", "    if false {"),
    ("M10_shadow_applies", "        self == Self::On\n", "        self != Self::Off\n"),
    ("M11_plan_took_mark_keeps_cache", "        if mode != OrdinaryMode::Off {\n            self.clear(index);\n        }",
     "        let _ = (mode, index);"),
    ("M12_aliases_clean_ignores_queue", "        self.remapped_none && !color_targets_pending && !regrow_rebind_pending",
     "        self.remapped_none"),
    ("M13_shadow_ignores_snapshot", "    predicted.0 == written.0 && predicted.1 == written.1 && predicted.2 == written.2",
     "    predicted.0 == written.0 && predicted.1 == written.1"),
]


def code_lines(text: str) -> list[str]:
    """`text` with `//` comments removed, each line stripped, empty lines dropped."""
    lines = []
    for line in text.splitlines():
        code = re.sub(r"//.*", "", line).strip()
        if code:
            lines.append(code)
    return lines


def find_lines(lines: list[str], needle: str, after: int) -> int:
    want = code_lines(needle)
    for at in range(after + 1, len(lines) - len(want) + 1):
        if lines[at:at + len(want)] == want:
            return at
    return -1


def wiring_errors(texts: dict[str, str]) -> list[str]:
    errors = []
    lines = {rel: code_lines(text) for rel, text in texts.items()}
    for rel, needles in ORDERS:
        at = -1
        for needle in needles:
            found = find_lines(lines[rel], needle, at)
            if found < 0:
                errors.append(f"{rel}: `{needle.splitlines()[0].strip()[:100]}` missing or out of order")
                break
            at = found
    for rel, start, end, forbidden, why in FORBIDDEN:
        code = "\n".join(lines[rel])
        at = code.find(start)
        stop = len(code) if end is None else code.find(end, at + 1)
        if at < 0:
            errors.append(f"{rel}: `{start[:60]}` missing")
        elif forbidden in code[at + len(start):stop]:
            errors.append(f"{rel}: {why} (`{forbidden}` after `{start[:60]}`)")
    return errors


def check_text_mutants(texts: dict[str, str]) -> list[str]:
    errors = []
    for name, rel, *edits in TEXT_MUTANTS:
        text = texts[rel]
        pairs = list(zip(edits[::2], edits[1::2]))
        bad = [old for old, _ in pairs if text.count(old) != 1]
        if bad:
            errors.append(f"{name}: anchor `{bad[0][:60]}` does not occur once in {rel}")
            continue
        for old, new in pairs:
            text = text.replace(old, new, 1)
        mutated = dict(texts, **{rel: text})
        caught = bool(wiring_errors(mutated))
        print(f"{name}: {'killed' if caught else 'SURVIVED'}", flush=True)
        if not caught:
            errors.append(f"{name} survived the wiring check")
    return errors


def run_cargo_mutants() -> list[str]:
    src = LEVER.read_text()
    errors = [f"{name}: anchor occurs {src.count(old)} times" for name, old, _ in CARGO_MUTANTS if src.count(old) != 1]
    if errors:
        return errors
    scratch = Path(tempfile.mkdtemp(prefix="ordinary-view-same-mut-", dir=os.environ.get("TMPDIR", "/work/tmp")))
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
        env.pop("VICTORY_METAL_ORDINARY_VIEW_SAME", None)
        cmd = ["cargo", "test", "--offline", "-p", "victory-gpu", "--lib", "metal_view_same"]
        control = subprocess.run(cmd, cwd=scratch, env=env, capture_output=True, text=True, timeout=3600)
        if control.returncode != 0 or "test result: ok" not in control.stdout:
            return ["control run is not green:\n" + control.stdout[-2000:] + control.stderr[-2000:]]
        for name, old, new in CARGO_MUTANTS:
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
    ap.add_argument("--no-mutants", action="store_true", help="wiring and text mutants only")
    args = ap.parse_args()
    texts = {rel: (GPU / rel).read_text() for rel in (BOUNDARY, SYNC, PATHS, STALE)}
    errors = wiring_errors(texts)
    print("wiring:", "ok" if not errors else "FAILED", flush=True)
    errors += check_text_mutants(texts)
    if not args.no_mutants:
        errors += run_cargo_mutants()
    for error in errors:
        print("ERROR:", error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
