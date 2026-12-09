#!/usr/bin/env python3
"""#5981 L9 C2-2 VICTORY_METAL_ASYNC_AS_ENCODE: formal check.

The model is Loopy's TLA+ spec `async_as_encode.tla` (outside this repo, in
`metalvi-team/loopy/formal/`): R1 (a published TLAS is built over built
BLASes), R2 (ids only for ops[0..done) after the status word was read),
NoBadRead (no stale or unbuilt AS, never ahead of the AS encoder). Its four
bug configurations and the mutant that re-creates each here:

- `bug_early_publish`:       R01 (Rust `settle` publishes the prediction
                             unanswered), N03 (native: a later ticket reads an
                             older pass's word);
- `bug_continue_after_fail`: N01 (native `vm_as_run` encodes past a failure);
- `bug_old_as_on_fail`:      N02 (native: no stand-in for the failed TLAS);
- `bug_no_event_barrier`:    R02 (Rust `fenced` drops the barrier after the pass).

The rest pin the withdrawal and the failure paths the review (fix round)
named: R03 shadow blind, R04 no withdrawal, R05 late stubs lost, R06 a
withdrawal rewrites kept stubs, R07 late stubs after the run's own, R08 no
top-level propagation, R09 a refit's stand-in on refit-sized scratch, R10
missed stand-ins not counted, R11 run waits in the seal column; N04 the
word drops `missed`, N05 a stand-in on any refit's scratch.

Parts:
1. `--tlc` (optional; java, `~/formal/tla2tools.jar`, the Loopy spec): the
   design configuration holds, the four bug ones fail.
2. Wiring (text): the Windows- and Mac-only sites no host test reaches.
3. Mutants: each is applied alone, in place (restored after), and must turn
   a test red: Rust ones `cargo test -p victory-gpu --lib` (filtered), native
   ones the host harness `native/victorymetal/tests/as_async.c`.

Usage: python3 -I -B scripts/formal/async_as_encode/check.py [--tlc] [--no-mutants]
CARGO_TARGET_DIR is honoured (default: the workspace's). Exit 0 when the
wiring holds and every mutant is killed.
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
GPU = ROOT / "crates/victory-gpu/src/backend"
NATIVE = ROOT / "native/victorymetal"
LOOPY = Path(os.environ.get("ASYNC_AS_TLA_DIR", "/work/metalvi-team/loopy/formal"))
TLC_JAR = Path(os.environ.get("TLA2TOOLS_JAR", str(Path.home() / "formal/tla2tools.jar")))

WIRING = [
    (NATIVE / "split/split_proxy.m", "NTSTATUS_T st = ring_sel(w, 167);", "the async pass is a ring record"),
    (NATIVE / "split/split_proxy.m", "if (as_mode() && vm_as_mode_of(P->pad) == VM_AS_QUERY)", "the query path"),
    (NATIVE / "split/split_proxy.m", "if (m && !(daemon_selectors & SB_HELLO_AS_STATUS)) {", "off without a daemon that answers"),
    (NATIVE / "split/split_daemon.m",
     "vm_as_publish(ctl->as_status, vm_as_ticket_of(ep->pad), ep->done, r.failed, r.standins - r.missed, r.missed);",
     "the daemon answers every ticket, missed stand-ins included"),
    (NATIVE / "split/split_daemon.m", "    as_refused(m, avail);\n    m->status = st;\n    return st;",
     "a ticket whose record fails relocation is answered"),
    (NATIVE / "split/split_daemon.m", "        as_refused(m, avail);\n        m->status = st; /* a sync caller",
     "a ticket whose record names a dead handle is answered"),
    (NATIVE / "split/split_proxy.m", "if (sizeof(struct sb_rec) + sb_align16(m->bytes) <= ring_bytes / 4) {",
     "a record too big for the ring takes the bounded sync call"),
    (NATIVE / "src/unix/rt_unix.m", "if (!vm_as_standin_fits(op->type == VM_RT_OP_REFIT_TLAS, op->reserved))",
     "a refit's stand-in only on build-sized scratch"),
    (GPU / "metal_rt_bridge.rs", "RtOp { reserved, ..RtOp::refit_tlas(build, 0) }", "the refit op says its scratch is build-sized"),
    (GPU / "metal_rt_bridge.rs", "metal_frame_profile::wall_us(|| accel::as_query(query))", "the wait is frame-profile time"),
    (NATIVE / "split/split_daemon.m", '(vm_as_parse_mode(getenv("VICTORY_METAL_ASYNC_AS_ENCODE")) ? SB_HELLO_AS_STATUS : 0)',
     "the HELLO bit only with the switch set"),
    (NATIVE / "src/unix/rt_unix.m", "r = vm_as_run(p->count, mode, &ops);", "the daemon's pass loop is as_async.h's"),
    (NATIVE / "split/split_proto.h", "SB_LINE_ALIGN _Atomic uint64_t as_status[64];", "status words in the ctl page"),
    (GPU / "metal_rt_bridge.rs", "settle_pending(&mut e.state, metal_as_async::Wait::Seal);\n            e.state.seal(serial);",
     "settled at seal"),
    (GPU / "metal_rt_bridge.rs", "settle_pending(state, metal_as_async::Wait::Run);\n            let report = state.run(",
     "settled before the next run"),
    (GPU / "metal_rt_bridge.rs", "metal_as_async::fenced(&mut |outside| barrier(cb, outside), || unsafe {", "the pass is fenced"),
    (GPU / "metal_rt_bridge.rs", "accel::encode_ticketed(cb, &c, &uses, Some(&tables.fence), Some(label))", "the ticket is taken"),
    (GPU / "metal_as_async.rs", "note_drop(DropSite::Encode);", "a withdrawal is a drop"),
    (GPU / "metal_as_async.rs", "note_drop(DropSite::RtStandin);", "a missed stand-in is a drop"),
]

AS = GPU / "metal_as_async.rs"
EXEC = GPU / "metal_rt_exec.rs"
HDR = NATIVE / "src/as_async.h"

# (name, file, old, new, test filter or None for the native harness)
MUTANTS = [
    ("R01_early_publish", AS, "let keep = answer.map_or(0, |a| a.done.min(predicted));",
     "let keep = answer.map_or(predicted, |a| a.done.min(predicted));", "metal_as_async"),
    ("R02_no_event_barrier", AS, "    let out = encode();\n    barrier(true);\n", "    let out = encode();\n", "metal_as_async"),
    ("R03_shadow_blind", AS, "let mismatch = answer.is_none_or(|a| a.done != predicted);", "let mismatch = false;", "metal_as_async"),
    ("R04_no_withdraw", EXEC, "if settled.keep < pending.predicted {", "if false {", "metal_rt_exec"),
    ("R05_late_stubs_lost", EXEC, "for write in late.writes.iter().chain(&writes) {",
     "for write in late.writes.iter().take(0).chain(&writes) {", "metal_rt_exec"),
    ("R06_withdraw_rewrites_kept", EXEC, "        writes.retain(|w| w.object.is_some_and(|o| objects.contains(&o)));\n", "", "metal_rt_exec"),
    ("R07_late_stubs_after_own", EXEC, "for write in late.writes.iter().chain(&writes) {",
     "for write in writes.iter().chain(late.writes.iter()) {", "metal_rt_exec"),
    ("R08_no_top_propagation", EXEC,
     "flat_map(|&o| self.registry.addresses_of(o)).collect();\n        for (top, read) in top_reads {\n"
     "            if !objects.contains(top) && !read.is_disjoint(&gone) {",
     "flat_map(|&o| self.registry.addresses_of(o)).collect();\n        for (top, read) in top_reads {\n"
     "            if false {", "metal_rt_exec"),
    ("R09_refit_scratch", EXEC, "(true, true) => refit_scratch.max(build_scratch),", "(true, true) => refit_scratch,",
     "metal_rt_exec"),
    ("R10_missed_uncounted", AS, "        note(Census::Missed, u64::from(a.missed));\n", "", "metal_as_async"),
    ("R11_wait_column", AS, "note(if at == Wait::Seal { Census::SealWaitUs } else { Census::RunWaitUs }, waited_us);",
     "note(Census::SealWaitUs, waited_us);", "metal_rt_exec"),
    ("N01_continue_after_fail", HDR, "  while (r.done < count && ops->encode(ops->ctx, r.done))\n    r.done++;",
     "  while (r.done < count) {\n    ops->encode(ops->ctx, r.done);\n    r.done++;\n  }", None),
    ("N02_old_as_on_fail", HDR, "if (mode == VM_AS_ASYNC && !ops->standin(ops->ctx, i))", "if (mode == VM_AS_ASYNC && 0)", None),
    ("N03_early_publish_any_word", HDR, " || (uint32_t)(w >> 32 & VM_AS_TICKET_MASK) != (ticket & VM_AS_TICKET_MASK)", "",
     None),
    # (the parameters stay used: the harness builds with -Werror)
    ("N04_word_drops_missed", HDR, "(uint64_t)vm_as_count(missed) << 24 | ", "(uint64_t)vm_as_count(missed) * 0 | ", None),
    ("N05_standin_on_any_refit", HDR, "return !refit || (reserved & VM_RT_OP_STANDIN_SCRATCH) != 0;",
     "(void)refit;\n  (void)reserved;\n  return 1;", None),
]

# What a failing proptest leaves in the checkout (a mutant run makes one).
REGRESSIONS = ROOT / "crates/victory-gpu/proptest-regressions"


def check_wiring() -> list[str]:
    return [f"wiring: {why}: `{needle.splitlines()[0][:80]}` not in {path.relative_to(ROOT)}"
            for path, needle, why in WIRING if needle not in path.read_text()]


def run_tlc() -> list[str]:
    errors = []
    spec = LOOPY / "async_as_encode.tla"
    if not spec.exists() or not TLC_JAR.exists():
        return [f"--tlc: need {spec} and {TLC_JAR}"]
    cfgs = [("async_as_encode.cfg", True)] + [(f"async_as_encode_bug_{b}.cfg", False) for b in
                                              ("early_publish", "continue_after_fail", "old_as_on_fail", "no_event_barrier")]
    for cfg, want_ok in cfgs:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/work/tmp")) as tmp:
            out = subprocess.run(["java", "-XX:+UseParallelGC", "-cp", str(TLC_JAR), "tlc2.TLC", "-workers", "2",
                                  "-metadir", tmp, "-config", str(LOOPY / cfg), str(spec)],
                                 capture_output=True, text=True, cwd=tmp, timeout=1800)
        ok = "Model checking completed. No error has been found." in out.stdout
        print(f"tlc {cfg}: {'holds' if ok else 'violated'}", flush=True)
        if ok != want_ok:
            errors.append(f"tlc {cfg}: expected {'no error' if want_ok else 'a violation'}")
    return errors


def harness(out_dir: Path) -> subprocess.CompletedProcess:
    cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("clang-22") or "cc"
    exe = out_dir / "as_async_test"
    build = subprocess.run([cc, "-std=gnu2x", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{NATIVE / 'src'}",
                            "-o", str(exe), str(NATIVE / "tests/as_async.c")], capture_output=True, text=True,
                           timeout=300)
    if build.returncode:
        return build
    return subprocess.run([str(exe), "2000"], capture_output=True, text=True, timeout=300)


def cargo(filter_: str) -> subprocess.CompletedProcess:
    return subprocess.run(["cargo", "test", "--offline", "-p", "victory-gpu", "--lib", filter_], cwd=ROOT,
                          capture_output=True, text=True, timeout=3600)


def run_mutants() -> list[str]:
    errors = [f"{name}: anchor occurs {path.read_text().count(old)} times"
              for name, path, old, _, _ in MUTANTS if path.read_text().count(old) != 1]
    if errors:
        return errors
    had_regressions = REGRESSIONS.exists()
    try:
        return mutate()
    finally:
        if not had_regressions:
            shutil.rmtree(REGRESSIONS, ignore_errors=True)


def mutate() -> list[str]:
    errors: list[str] = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/work/tmp")) as tmp:
        if harness(Path(tmp)).returncode:
            return ["native control run is not green"]
        for f in {m[4] for m in MUTANTS if m[4]}:
            control = cargo(f)
            if control.returncode or "test result: ok" not in control.stdout:
                return [f"control run of {f} is not green:\n" + control.stdout[-2000:] + control.stderr[-2000:]]
        for name, path, old, new, filter_ in MUTANTS:
            src = path.read_text()
            try:
                path.write_text(src.replace(old, new, 1))
                if filter_ is None:
                    run = harness(Path(tmp))
                    killed = run.returncode != 0 and "FAIL" in run.stderr
                else:
                    run = cargo(filter_)
                    killed = "test result: FAILED" in run.stdout
            finally:
                path.write_text(src)
            print(f"{name}: {'killed' if killed else 'SURVIVED'}", flush=True)
            if not killed:
                errors.append(f"{name} survived" + ("" if "error" not in run.stderr else " (did not build)"))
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
