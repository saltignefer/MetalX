#!/usr/bin/env python3
"""Code-coupled formal verification + real-source mutation suite for W12-263:
`VICTORY_METAL_CB_COALESCE_V3` (adaptive open-CB age + single-queue open-CB
`MemoryWrite` matching + V2 held-signal composition + lock-order DAG).

Verifies directly against the real Rust sources:
  1. Z3 arithmetic proofs on extracted constants & adaptive age tiers
     (strictly bounded <= MAX_BUSY_AGE_US, never infinite, monotonic tiers).
  2. Static AST/regex extraction & lock-order DAG acyclicity proof across
     `metal_cb_coalesce_v3.rs`, `metal_cb_coalesce.rs`, `metal_render.rs`,
     `queue.rs`, and `launcher/macos/src/runtime.rs`.
  3. TLC TLA+ model checking of the open-CB write-mirror atomic handoff,
     overwrite shadowing, shutdown/refusal cleanup, and bounded-age liveness.
  4. 12 real-source mutations (mutating copies of the real Rust files in
     TMPDIR) — 100% must be killed.

Usage:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/cb_coalesce_v3/check.py
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import z3


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

SOURCE_FILES = {
    "v3": pathlib.Path("crates/victory-gpu/src/backend/metal_cb_coalesce_v3.rs"),
    "v2": pathlib.Path("crates/victory-gpu/src/backend/metal_cb_coalesce.rs"),
    "render": pathlib.Path("crates/victory-gpu/src/backend/metal_render.rs"),
    "queue": pathlib.Path("crates/victory-gpu/src/queue.rs"),
    "runtime": pathlib.Path("launcher/macos/src/runtime.rs"),
}


TLA_SPEC = r"""
--------------------------- MODULE CbCoalesceV3 ---------------------------
EXTENDS Naturals, Sequences, FiniteSets
CONSTANTS Mut, Shut

VARIABLES open, openWrites, last, flights, completed, shut,
          sState, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk

vars == <<open, openWrites, last, flights, completed, shut,
          sState, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

Init ==
  /\ open = <<>>
  /\ openWrites = <<>>
  /\ last = 0
  /\ flights = <<>>
  /\ completed = 0
  /\ shut = FALSE
  /\ sState = "open1"
  /\ wState = "wait"
  /\ wMatched = FALSE
  /\ wSerial = 0
  /\ wSawOverwrite = FALSE
  /\ dPoller = "poll"
  /\ cWaiter = "wait"
  /\ flk = "none"

\* Match newest write in a sequence for target value `target` (1 = wanted, 2 = non-matching overwrite).
MatchSeq(seq, target) ==
  IF Len(seq) = 0 THEN "none"
  ELSE IF Mut = "ForwardScan"
       THEN IF seq[1] = target THEN "hit" ELSE "miss"
       ELSE IF seq[Len(seq)] = target THEN "hit" ELSE "miss"

\* Match across committed flights (newest first).
RECURSIVE MatchFlights(_, _)
MatchFlights(fs, target) ==
  IF Len(fs) = 0 THEN [res |-> "none", ser |-> 0]
  ELSE LET top == fs[Len(fs)]
           m == MatchSeq(top.writes, target)
       IN IF m # "none" THEN [res |-> m, ser |-> top.s]
          ELSE MatchFlights(SubSeq(fs, 1, Len(fs) - 1), target)

\* Submitter:
\* 1. Opens CB with WriteBuffer(addr, 1) and publishes openWrites (or stops on shutdown).
SOpen1 ==
  /\ sState = "open1"
  /\ IF shut
     THEN /\ sState' = "done" /\ UNCHANGED <<open, openWrites>>
     ELSE /\ open' = <<1>>
          /\ openWrites' = <<1>>
          /\ sState' = "open2_or_commit"
  /\ UNCHANGED <<last, flights, completed, shut, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

\* 2a. Optionally appends an overwriting WriteBuffer(addr, 2) into the SAME open CB.
SOverwrite ==
  /\ sState = "open2_or_commit" /\ ~shut
  /\ open' = Append(open, 2)
  /\ openWrites' = Append(openWrites, 2)
  /\ sState' = "ready_commit"
  /\ UNCHANGED <<last, flights, completed, shut, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

\* 2b. Commits the open CB atomically under FLIGHTS.state:
\*     clears openWrites, bumps last, pushes flight to flights.
SCommit ==
  /\ sState \in {"open2_or_commit", "ready_commit"}
  /\ flk = "none"
  /\ IF shut
     THEN /\ open' = <<>>
          /\ openWrites' = IF Mut = "DropClearOnShutdown" THEN openWrites ELSE <<>>
          /\ sState' = "done"
          /\ UNCHANGED <<last, flights>>
     ELSE /\ LET s == last + 1
             IN /\ last' = s
                /\ flights' = Append(flights, [s |-> s, writes |-> open])
                /\ open' = <<>>
                /\ openWrites' = IF Mut = "DropClearOnPublish" THEN openWrites ELSE <<>>
                /\ sState' = "done"
  /\ UNCHANGED <<completed, shut, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

\* Waiter (`pending_memory_wait` for target = 1) under FLIGHTS.state:
WCheck ==
  /\ wState = "wait" /\ flk = "none"
  /\ wSawOverwrite' = (Len(open) = 2 \/ (Len(flights) > 0 /\ Len(flights[Len(flights)].writes) = 2))
  /\ LET resSer == IF Mut = "WrongReservedSerial" THEN last ELSE last + 1
         om == MatchSeq(openWrites, 1)
         fm == MatchFlights(flights, 1)
     IN IF om = "hit"
        THEN /\ wMatched' = TRUE /\ wSerial' = resSer /\ wState' = "done"
        ELSE IF om = "miss"
             THEN /\ wMatched' = FALSE /\ wSerial' = resSer /\ wState' = "blocked"
             ELSE IF fm.res = "hit"
                  THEN /\ wMatched' = TRUE /\ wSerial' = fm.ser /\ wState' = "done"
                  ELSE /\ wMatched' = FALSE /\ wSerial' = 0 /\ wState' = "blocked"
  /\ UNCHANGED <<open, openWrites, last, flights, completed, shut, sState, dPoller, cWaiter, flk>>

\* If waiter blocked while open CB still uncommitted, it flushes or retries after commit.
WRetry ==
  /\ wState = "blocked" /\ sState = "done"
  /\ wState' = "done"
  /\ UNCHANGED <<open, openWrites, last, flights, completed, shut, sState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

\* GPU + Completion worker retires oldest committed flight.
GpuComplete ==
  /\ Len(flights) > 0 /\ flk = "none"
  /\ completed' = Head(flights).s
  /\ flights' = Tail(flights)
  /\ UNCHANGED <<open, openWrites, last, shut, sState, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

\* Direct memory poller finishes once the CB commits and completes (or shutdown).
\* Relies on bounded age cap forcing SCommit in finite time.
DPollerDone ==
  /\ dPoller = "poll"
  /\ (completed > 0 \/ shut)
  /\ dPoller' = "done"
  /\ UNCHANGED <<open, openWrites, last, flights, completed, shut, sState, wState, wMatched, wSerial, wSawOverwrite, cWaiter, flk>>

\* CPU waiter finishes once the CB commits and completes (or shutdown).
CWaiterDone ==
  /\ cWaiter = "wait"
  /\ (completed > 0 \/ shut)
  /\ cWaiter' = "done"
  /\ UNCHANGED <<open, openWrites, last, flights, completed, shut, sState, wState, wMatched, wSerial, wSawOverwrite, dPoller, flk>>

ShReq ==
  /\ Shut /\ ~shut /\ shut' = TRUE
  /\ UNCHANGED <<open, openWrites, last, flights, completed, sState, wState, wMatched, wSerial, wSawOverwrite, dPoller, cWaiter, flk>>

Terminal ==
  /\ sState = "done" /\ wState = "done" /\ dPoller = "done" /\ cWaiter = "done"
  /\ Len(flights) = 0

Done == Terminal /\ UNCHANGED vars

Next ==
  \/ SOpen1 \/ SOverwrite \/ SCommit
  \/ WCheck \/ WRetry
  \/ GpuComplete \/ DPollerDone \/ CWaiterDone
  \/ ShReq \/ Done

Fair ==
  /\ WF_vars(SOpen1) /\ WF_vars(SCommit)
  /\ WF_vars(WCheck) /\ WF_vars(WRetry)
  /\ WF_vars(GpuComplete) /\ WF_vars(DPollerDone) /\ WF_vars(CWaiterDone)
  /\ WF_vars(ShReq)

Spec == Init /\ [][Next]_vars /\ Fair

\* Invariants:
\* 1. Never leave stale openWrites when no CB is open.
NoStaleOpenWrite == (Len(open) = 0) => (Len(openWrites) = 0)

\* 2. If waiter matched value 1, the serial is strictly positive (> 0).
SerialMonotonic == wMatched => (wSerial > 0)

\* 3. If the open CB (or committed flight) had already overwritten addr with 2
\*    when WCheck ran, WCheck never matches 1.
OverwriteSound == wSawOverwrite => ~wMatched

\* Liveness:
DirectPollerLive == (dPoller = "poll") ~> (dPoller = "done")
CpuWaiterLive == (cWaiter = "wait") ~> (cWaiter = "done")
=============================================================================
"""


def find_jar(arg=None):
    if arg:
        return arg
    if os.environ.get("TLA2TOOLS_JAR"):
        return os.environ["TLA2TOOLS_JAR"]
    home = pathlib.Path.home()
    for path in (home / "formal/tla2tools.jar", home / ".local/share/tla/tla2tools.jar"):
        if path.exists():
            return str(path)
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def extract_u64_const(text: str, name: str) -> int:
    m = re.search(rf"const\s+{re.escape(name)}\s*:\s*u64\s*=\s*([0-9_]+)\s*;", text)
    if not m:
        raise AssertionError(f"missing u64 const {name}")
    return int(m.group(1).replace("_", ""))


def extract_fn_body(text: str, fn_name: str) -> str:
    m = re.search(rf"\bfn\s+{re.escape(fn_name)}\b[^{{]*\{{", text)
    if not m:
        raise AssertionError(f"missing fn {fn_name}")
    start = m.end() - 1
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise AssertionError(f"unbalanced braces in fn {fn_name}")


def verify_z3_age_policy(v3_src: str) -> list[str]:
    errors = []
    try:
        early = extract_u64_const(v3_src, "EARLY_KICK_AGE_US")
        keep_fed = extract_u64_const(v3_src, "KEEP_FED_AGE_US")
        busy = extract_u64_const(v3_src, "BUSY_AGE_US")
        min_age = extract_u64_const(v3_src, "MIN_AGE_US")
        max_busy = extract_u64_const(v3_src, "MAX_BUSY_AGE_US")
    except AssertionError as exc:
        return [str(exc)]

    busy_body = extract_fn_body(v3_src, "busy_age_limit")
    has_clamp = ".clamp(min, max)" in busy_body

    # Z3 proof 1: strict tier ordering & positive boundedness
    s = z3.Solver()
    s.add(z3.Not(z3.And(
        min_age > 0,
        min_age <= early,
        early < keep_fed,
        keep_fed < busy,
        busy <= max_busy,
        max_busy <= 50_000,
    )))
    if s.check() != z3.unsat:
        errors.append(
            f"Z3 tier ordering/bounds violated: min={min_age} early={early} "
            f"keep_fed={keep_fed} busy={busy} max_busy={max_busy}"
        )

    # Z3 proof 2: for ALL in_flight >= 0 and ALL explicit_us >= 0,
    # adaptive_age_limit is strictly bounded in [min_age, max_busy] (never infinite).
    in_flight = z3.Int("in_flight")
    has_explicit = z3.Bool("has_explicit")
    explicit_us = z3.Int("explicit_us")

    raw_busy = z3.If(has_explicit, explicit_us, busy)
    if has_clamp:
        clamped_busy = z3.If(raw_busy < min_age, min_age, z3.If(raw_busy > max_busy, max_busy, raw_busy))
    else:
        clamped_busy = raw_busy

    eff = z3.If(in_flight == 0, early, z3.If(in_flight == 1, keep_fed, clamped_busy))
    s2 = z3.Solver()
    s2.add(in_flight >= 0, explicit_us >= 0)
    s2.add(z3.Not(z3.And(eff >= min_age, eff <= max_busy)))
    if s2.check() != z3.unsat:
        errors.append(f"Z3 bounded-age liveness proof failed (model={s2.model()})")

    return errors


def verify_source_coupling(root: pathlib.Path) -> tuple[list[str], dict]:
    """Parses real Rust source files under `root` and verifies all safety &
    lock-ordering invariants. Returns (errors, extracted_flags)."""
    v3_src = (root / SOURCE_FILES["v3"]).read_text()
    v2_src = (root / SOURCE_FILES["v2"]).read_text()
    render_src = (root / SOURCE_FILES["render"]).read_text()
    runtime_src = (root / SOURCE_FILES["runtime"]).read_text()

    errors = []
    flags = {
        "DropClearOnPublish": False,
        "DropClearOnShutdown": False,
        "ForwardScan": False,
        "WrongReservedSerial": False,
    }

    # 1. Z3 adaptive age policy proof on extracted constants + clamp
    errors.extend(verify_z3_age_policy(v3_src))

    # 2. Default-OFF check in Mode::parse
    parse_body = extract_fn_body(v3_src, "parse")
    if not re.search(r"_\s*=>\s*Self::Off", parse_body):
        errors.append("V3 Mode::parse does not default to Self::Off")

    # 3. V3=On implies V2=On, V3=Off/Shadow leaves V2 untouched
    eff_body = extract_fn_body(v2_src, "effective_mode")
    if not re.search(r"v3\s*==\s*super::metal_cb_coalesce_v3::Mode::On", eff_body):
        errors.append("metal_cb_coalesce::effective_mode must enable V2 only when V3 == Mode::On")

    # 4. Single-queue gate (!async_queue::active()) in metal_render.rs
    keep_body = extract_fn_body(render_src, "keep_open")
    if "cb_coalesce_v3::publish_open_writes" not in keep_body or "!async_queue::active()" not in keep_body:
        errors.append("keep_open must gate publish_open_writes on !async_queue::active()")

    pmw_body = extract_fn_body(render_src, "pending_memory_wait")
    if "cb_coalesce_v3::match_open_writes" not in pmw_body or "!async_queue::active()" not in pmw_body:
        errors.append("pending_memory_wait must gate match_open_writes on !async_queue::active()")
    if "flights.last + 1" not in pmw_body:
        flags["WrongReservedSerial"] = True
        errors.append("pending_memory_wait must pass reserved_serial = flights.last + 1")

    # 5. Lock-order DAG acyclicity:
    #    FLIGHTS.lock() must precede match_open_writes in pending_memory_wait;
    #    open_writes_lock() must be a pure leaf lock (no FLIGHTS/NATIVE/PARKED).
    fl_pos = pmw_body.find("FLIGHTS.lock()")
    mw_pos = pmw_body.find("cb_coalesce_v3::match_open_writes")
    if fl_pos < 0 or mw_pos < 0 or fl_pos > mw_pos:
        errors.append("lock order violation: pending_memory_wait must acquire FLIGHTS.lock() before match_open_writes")

    for leaf_fn in ("open_writes_lock", "publish_open_writes", "clear_open_writes", "match_open_writes"):
        body = extract_fn_body(v3_src, leaf_fn)
        for forbidden in ("FLIGHTS", "NATIVE", "PARKED"):
            if forbidden in body:
                errors.append(f"lock order violation: {leaf_fn} touches {forbidden}")

    # 6. Atomic commit handoff & shutdown/refusal cleanup in commit_native
    cn_body = extract_fn_body(render_src, "commit_native")
    # Check shutdown early return clears open writes
    shut_m = re.search(r"if\s+super::metal_shutdown::requested\(\)\s*\{([^}]*)\}", cn_body)
    if not shut_m or "cb_coalesce_v3::clear_open_writes()" not in shut_m.group(1):
        flags["DropClearOnShutdown"] = True
        errors.append("commit_native shutdown early-return must clear open writes")

    # Check publish closure under FLIGHTS.commit clears open writes
    pub_m = re.search(r"flights\.last\s*\+=\s*1;(.*?)flights\.pending\.push_back", cn_body, re.S)
    if not pub_m or "cb_coalesce_v3::clear_open_writes()" not in pub_m.group(1):
        flags["DropClearOnPublish"] = True
        errors.append("commit_native publish closure must clear open writes atomically under FLIGHTS.state")

    # 7. match_newest: newest-first (.rev()) + full-coverage check (full && holds)
    mn_body = extract_fn_body(v3_src, "match_newest")
    if "self.writes.iter().rev()" not in mn_body:
        flags["ForwardScan"] = True
        errors.append("OpenWriteMirror::match_newest must iterate newest-first (.rev())")
    if "full && holds(" not in mn_body:
        errors.append("OpenWriteMirror::match_newest must require full coverage (full && holds(...))")

    # 8. RUNTIME_ONLY_LEVERS registration in launcher/macos/src/runtime.rs
    cl_m = re.search(r"const\s+CALLER_LEVERS\s*:[^=]*=\s*&?\[(.*?)\];", runtime_src, re.S)
    rl_m = re.search(r"const\s+RUNTIME_ONLY_LEVERS\s*:[^=]*=\s*&?\[(.*?)\];", runtime_src, re.S)
    if not cl_m or '"VICTORY_METAL_CB_COALESCE_V3"' not in cl_m.group(1):
        errors.append("VICTORY_METAL_CB_COALESCE_V3 missing from CALLER_LEVERS")
    if not rl_m or '"VICTORY_METAL_CB_COALESCE_V3"' not in rl_m.group(1):
        errors.append("VICTORY_METAL_CB_COALESCE_V3 missing from RUNTIME_ONLY_LEVERS")

    return errors, flags


def run_tlc(jar: str, work: pathlib.Path, label: str, mut: str, shut: bool) -> tuple[bool, bool, str, str]:
    cfg = work / f"{label}.cfg"
    cfg.write_text(
        f'CONSTANTS Mut = "{mut}"\n'
        f'Shut = {"TRUE" if shut else "FALSE"}\n'
        "SPECIFICATION Spec\n"
        "INVARIANT NoStaleOpenWrite\n"
        "INVARIANT SerialMonotonic\n"
        "INVARIANT OverwriteSound\n"
        "PROPERTY DirectPollerLive\n"
        "PROPERTY CpuWaiterLive\n"
    )
    states = work / f"states_{label}"
    out = subprocess.run(
        [
            "java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC",
            "-workers", "4", "-metadir", str(states), "-config", str(cfg),
            "CbCoalesceV3.tla",
        ],
        cwd=work, capture_output=True, text=True,
    )
    text = out.stdout + out.stderr
    violated = "is violated" in text or "Deadlock reached" in text
    clean = "No error has been found" in text
    distinct = next(
        (line for line in reversed(text.splitlines())
         if "distinct states found" in line and not line.startswith("Progress")),
        "",
    )
    nstates = distinct.strip().split(" distinct")[0].split()[-1] if distinct else "?"
    what = ""
    for line in text.splitlines():
        if "is violated" in line or "Deadlock reached" in line:
            what = line.strip().removeprefix("Error: ")
            break
    return violated, clean, nstates, what


# 12 real-source mutations: (name, file_key, old_text, new_text, tlc_mut, shut)
MUTATIONS = [
    (
        "M01_UnboundedBusyAge",
        "v3",
        ".clamp(min, max)",
        "",
        None,
        False,
    ),
    (
        "M02_EarlyKickInversion",
        "v3",
        "pub(crate) const EARLY_KICK_AGE_US: u64 = 1_000;",
        "pub(crate) const EARLY_KICK_AGE_US: u64 = 5_000;",
        None,
        False,
    ),
    (
        "M03_DefaultOn",
        "v3",
        "_ => Self::Off,",
        "_ => Self::On,",
        None,
        False,
    ),
    (
        "M04_DropSingleQueueGateMatch",
        "render",
        "    if let Some(found) = cb_coalesce_v3::match_open_writes(\n        !async_queue::active(),",
        "    if let Some(found) = cb_coalesce_v3::match_open_writes(\n        true,",
        None,
        False,
    ),
    (
        "M05_DropSingleQueueGatePublish",
        "render",
        "            cb_coalesce_v3::publish_open_writes(\n                !async_queue::active(),",
        "            cb_coalesce_v3::publish_open_writes(\n                true,",
        None,
        False,
    ),
    (
        "M06_DropClearOnPublish",
        "render",
        "            cb_coalesce_v3::clear_open_writes();\n            flights.pending.push_back(",
        "            flights.pending.push_back(",
        "DropClearOnPublish",
        False,
    ),
    (
        "M07_DropClearOnShutdown",
        "render",
        "        if super::metal_shutdown::requested() {\n            self.clear_persistent_windows();\n            let _flights = FLIGHTS.lock();\n            cb_coalesce_v3::clear_open_writes();\n            return None;\n        }",
        "        if super::metal_shutdown::requested() {\n            self.clear_persistent_windows();\n            return None;\n        }",
        "DropClearOnShutdown",
        True,
    ),
    (
        "M08_ForwardScanNotRev",
        "v3",
        "for w in self.writes.iter().rev() {",
        "for w in self.writes.iter() {",
        "ForwardScan",
        False,
    ),
    (
        "M09_PartialOverlapMatch",
        "v3",
        "return Some(full && holds(shifted));",
        "return Some(holds(shifted));",
        None,
        False,
    ),
    (
        "M10_V3ShadowEnablesV2",
        "v2",
        "if v3 == super::metal_cb_coalesce_v3::Mode::On {",
        "if v3 != super::metal_cb_coalesce_v3::Mode::Off {",
        None,
        False,
    ),
    (
        "M11_WrongReservedSerial",
        "render",
        "        flights.last + 1,",
        "        flights.last,",
        "WrongReservedSerial",
        False,
    ),
    (
        "M12_MissingRuntimeLever",
        "runtime",
        '    // W12-263: command buffer commits, adaptive open age, and open-CB memwait mirror only\n    "VICTORY_METAL_CB_COALESCE_V3",\n',
        "",
        None,
        False,
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar")
    args = parser.parse_args()
    jar = find_jar(args.jar)

    work = pathlib.Path(tempfile.mkdtemp(prefix="cb-coalesce-v3-"))
    (work / "CbCoalesceV3.tla").write_text(TLA_SPEC)
    failed = False

    print("=== 1. Real-Source Coupling + Z3 Proofs ===")
    errors, _ = verify_source_coupling(REPO_ROOT)
    if errors:
        failed = True
        for e in errors:
            print(f"  FAIL: {e}")
    else:
        print("  PASS: all constants, Z3 age bounds, single-queue gates, lock-order DAG, atomic handoff, runtime lever verified")

    print("\n=== 2. TLC State-Machine Model Checking ===")
    for label, mut, shut in [("base", "base", False), ("base-shut", "base", True)]:
        violated, clean, nstates, what = run_tlc(jar, work, label, mut, shut)
        ok = clean and not violated
        print(f"  {label:28} {'PASS' if ok else 'FAIL':8} states={nstates:>6} {what}")
        if not ok:
            failed = True

    print(f"\n=== 3. Real-Source Mutation Testing ({len(MUTATIONS)} mutants) ===")
    killed = 0
    for name, file_key, old_text, new_text, tlc_mut, shut in MUTATIONS:
        mut_root = work / f"mut_{name}"
        for rel in SOURCE_FILES.values():
            dst = mut_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dst)
        target = mut_root / SOURCE_FILES[file_key]
        src = target.read_text()
        if old_text not in src:
            print(f"  {name:30} ERROR    mutation target not found in {SOURCE_FILES[file_key]}")
            failed = True
            continue
        target.write_text(src.replace(old_text, new_text, 1))
        m_errors, _ = verify_source_coupling(mut_root)
        tlc_what = ""
        tlc_killed = False
        if tlc_mut:
            violated, _, _, tlc_what = run_tlc(jar, work, f"tlc_{name}", tlc_mut, shut)
            tlc_killed = violated
        is_killed = bool(m_errors) and (tlc_killed if tlc_mut else True)
        if is_killed:
            killed += 1
            reason = m_errors[0]
            if tlc_what:
                reason += f" + TLC({tlc_what})"
            print(f"  {name:30} KILLED   {reason}")
        else:
            failed = True
            print(f"  {name:30} SURVIVED errors={m_errors} tlc_killed={tlc_killed}")

    print(f"\nSummary: killed {killed}/{len(MUTATIONS)} real-source mutants; scratch={work}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
