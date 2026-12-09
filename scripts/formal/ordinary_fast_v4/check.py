#!/usr/bin/env python3
"""W12-259b VICTORY_METAL_ORDINARY_FAST_V4 (P4-A): code-coupled formal model
checking with real Rust boolean-expression parsing, call-order verification,
and an in-memory real-source mutant suite (100% kill bar).

Verifies:
  1. Persistent cross-boundary FAST_WINDOWS + FAST_RADIX provenance invalidation,
     pressure-reclaim ordering (`retarget_pressure` -> `clear_persistent_windows`
     -> `reclaim_at_boundary`), `retire_title_backing` & shutdown clears,
     hit-only periodic touch (no blanket touch on clear or idle windows),
     proactive idle-window eviction, and `Mode::Shadow` baseline isolation.
  2. Submit-thread `TypedMirror` + `typed_evict_gen` protocol (`get` calls
     `sync` before lookup, `sync` uses `||`, `insert` rejects concurrent
     eviction, all evictions bump `typed_evict_gen`, zero direct leaks).
  3. Single-pass Direct/Typed fast writer (`fast_direct_eligible` parsed
     boolean expression including `has_texture_key`, `has_depth_view`,
     `has_writeback_view`, plus `write_direct_or_typed_fast` call-site coupling).
  4. Off-lock pre-resolution -> HeapsGuard revalidation (`revalidate_pre_resolved`
     parsed conditions for BOTH typed and plain Direct slots, plus
     `commit_pre_resolved_ordinary` verdict-before-write coupling).

Pure Python, no external dependencies, writes nothing (`PYTHONDONTWRITEBYTECODE=1`).
usage: check.py [--root REPO] [--quiet] [--no-mutants]
"""

import argparse
import os
import re
import sys
from collections import deque


def read_text(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def strip_comments(code):
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return code


def extract_fn_body(src, fn_name, occurrence=0):
    """Extract the body `{...}` of `fn <fn_name>(...)` up to its matching brace."""
    matches = list(re.finditer(rf"\bfn\s+{re.escape(fn_name)}\b", src))
    if occurrence >= len(matches):
        return ""
    m = matches[occurrence]
    idx = src.find("{", m.end())
    if idx == -1:
        return ""
    depth = 0
    for i in range(idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    return ""


def extract_impl_block(src, type_name):
    """Extract concatenated `impl ... <type_name>` blocks."""
    out = []
    for m in re.finditer(rf"\bimpl\b[^{{]*\b{re.escape(type_name)}\b[^{{]*\{{", src):
        idx = m.end() - 1
        depth = 0
        for i in range(idx, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    out.append(src[idx : i + 1])
                    break
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Minimal recursive-descent parser/evaluator for Rust boolean expressions
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r"\s*(?:(\|\||&&|!=|==|[!()\[\]])|([A-Za-z_][A-Za-z0-9_:.]*)|(\d+))"
)


def tokenize_expr(expr):
    tokens = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"unexpected token at {expr[pos:pos+20]!r}")
        tok = m.group(1) or m.group(2) or m.group(3)
        tokens.append(tok)
        pos = m.end()
    return tokens


class BoolExprParser:
    """Parses Rust boolean expressions (`||`, `&&`, `!`, `(...)`, atoms/comparisons)."""

    def __init__(self, tokens, env):
        self.tokens = tokens
        self.pos = 0
        self.env = env

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected=None):
        tok = self.peek()
        if expected is not None and tok != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse_or(self):
        val = self.parse_and()
        while self.peek() == "||":
            self.consume("||")
            rhs = self.parse_and()
            val = val or rhs
        return val

    def parse_and(self):
        val = self.parse_not()
        while self.peek() == "&&":
            self.consume("&&")
            rhs = self.parse_not()
            val = val and rhs
        return val

    def parse_not(self):
        if self.peek() == "!":
            self.consume("!")
            return not self.parse_not()
        return self.parse_atom()

    def parse_operand(self):
        tok = self.consume()
        # Handle indexing like `old_entry[0]` or calls like `Some(pre.key)`
        if self.peek() == "[":
            self.consume("[")
            idx = self.consume()
            self.consume("]")
            tok = f"{tok}[{idx}]"
        elif self.peek() == "(":
            self.consume("(")
            inner = []
            depth = 1
            while depth > 0 and self.peek() is not None:
                t = self.consume()
                if t == "(":
                    depth += 1
                elif t == ")":
                    depth -= 1
                    if depth == 0:
                        break
                inner.append(t)
            tok = f"{tok}({''.join(inner)})"
        return tok

    def parse_atom(self):
        if self.peek() == "(":
            self.consume("(")
            val = self.parse_or()
            self.consume(")")
            return val
        lhs = self.parse_operand()
        if self.peek() in ("==", "!="):
            op = self.consume()
            rhs = self.parse_operand()
            atom_key = f"{lhs} {op} {rhs}"
            if atom_key in self.env:
                return bool(self.env[atom_key])
            raise ValueError(f"unknown comparison atom: {atom_key!r}")
        if lhs in self.env:
            return bool(self.env[lhs])
        raise ValueError(f"unknown boolean atom: {lhs!r}")


def eval_rust_bool(expr, env):
    tokens = tokenize_expr(expr)
    if not tokens:
        raise ValueError("empty boolean expression")
    parser = BoolExprParser(tokens, env)
    res = parser.parse_or()
    if parser.peek() is not None:
        raise ValueError(f"trailing tokens: {parser.tokens[parser.pos:]}")
    return res


def extract_if_condition(body, must_contain):
    """Extract the `<cond>` of the first `if <cond> {` containing `must_contain`."""
    for m in re.finditer(r"\bif\s+([^{]+?)\s*\{", body, flags=re.S):
        cond = " ".join(m.group(1).split())
        if must_contain in cond:
            return cond
    return ""


def extract_if_return_conditions(body, return_expr_regex):
    """Extract all `<cond>` from `if <cond> { return <ret>; }` matching regex."""
    conds = []
    for m in re.finditer(r"\bif\s+([^{]+?)\s*\{\s*return\s+([^;]+);\s*\}", body, flags=re.S):
        cond = " ".join(m.group(1).split())
        ret = " ".join(m.group(2).split())
        if re.search(return_expr_regex, ret):
            conds.append((cond, ret))
    return conds


# ---------------------------------------------------------------------------
# Source extraction (operates on in-memory source dict for real + mutant runs)
# ---------------------------------------------------------------------------

REQUIRED_FILES = {
    "v4": "crates/victory-gpu/src/backend/metal_ordinary_fast_v4.rs",
    "fast_slots": "crates/victory-gpu/src/backend/metal_fast_slots.rs",
    "metal": "crates/victory-gpu/src/backend/metal.rs",
    "render": "crates/victory-gpu/src/backend/metal_render.rs",
    "pin": "crates/victory-gpu/src/backend/metal/direct_pin.rs",
}


# `metal.rs` and the modules scripts/refactor/split_metal_rs.py moved out of it.
METAL_PARTS = [
    "crates/victory-gpu/src/backend/metal.rs",
    "crates/victory-gpu/src/backend/metal/boundary.rs",
    "crates/victory-gpu/src/backend/metal/descriptor_sync.rs",
    "crates/victory-gpu/src/backend/metal/heaps_and_pins.rs",
    "crates/victory-gpu/src/backend/metal/pso_and_archives.rs",
    "crates/victory-gpu/src/backend/metal/residency_and_retire.rs",
    "crates/victory-gpu/src/backend/metal/slot_fast_paths.rs",
    "crates/victory-gpu/src/backend/metal/view_and_sampler_caches.rs",
]


def read_metal(root):
    return "\n".join(open(f"{root}/{p}", encoding="utf-8").read() for p in METAL_PARTS)


def load_sources(root):
    return {k: read_metal(root) if k == "metal" else read_text(os.path.join(root, rel))
            for k, rel in REQUIRED_FILES.items()}


def extract_model(raw_sources):
    """Parse real Rust sources into executable predicates & structural facts."""
    v4 = strip_comments(raw_sources["v4"])
    fast_slots = strip_comments(raw_sources["fast_slots"])
    metal = strip_comments(raw_sources["metal"])
    render = strip_comments(raw_sources["render"])
    pin = strip_comments(raw_sources["pin"])

    # Cut 1: PersistentWindows + pressure ordering + idle eviction + shadow baseline
    pw_impl = extract_impl_block(v4, "PersistentWindows")
    take_body = extract_fn_body(pw_impl, "take_for_boundary")
    ret_body = extract_fn_body(pw_impl, "return_after_boundary")
    take_cond = extract_if_condition(take_body, "force_clear")
    ret_cond = extract_if_condition(ret_body, "force_clear")

    epochs_body = extract_fn_body(metal, "current_window_epochs")
    clear_pred_body = extract_fn_body(metal, "persistent_windows_must_clear")
    clear_helper_body = extract_fn_body(metal, "clear_persistent_windows")
    reclaim_body = extract_fn_body(metal, "reclaim_wrapped_at_boundary")
    retire_body = extract_fn_body(metal, "retire_title_backing")
    boundary_body = extract_fn_body(metal, "boundary_slots")

    pfs_impl = extract_impl_block(metal, "PersistentFastScope")
    pfs_enter = extract_fn_body(pfs_impl, "enter")
    pfs_drop = extract_fn_body(pfs_impl, "drop")
    end_boundary_body = extract_fn_body(fast_slots, "end_boundary")

    # Pressure ordering in reclaim_wrapped_at_boundary:
    # retarget_pressure MUST precede clear_persistent_windows, which MUST precede reclaim_at_boundary.
    off_retarget = reclaim_body.find("retarget_pressure(")
    off_clear = reclaim_body.find("clear_persistent_windows()")
    off_reclaim = reclaim_body.find("reclaim_at_boundary(")
    clear_before_reclaim = (
        off_retarget != -1
        and off_clear != -1
        and off_reclaim != -1
        and off_retarget < off_clear < off_reclaim
    )
    clear_gated_by_target = (
        "target != 0" in reclaim_body and "clear_persistent_windows()" in reclaim_body
    )

    # Shutdown clear in metal_render.rs:
    shutdown_blocks = re.findall(r"if\s+super::metal_shutdown::requested\(\)\s*\{([^}]*)\}", render, flags=re.S)
    shutdown_clears_pw = bool(shutdown_blocks) and any("clear_persistent_windows()" in b for b in shutdown_blocks)

    # No blanket touch on clear / enter / dropped:
    no_touch_on_enter = "touch_spans" not in pfs_enter
    no_touch_on_clear_helper = "touch_spans" not in clear_helper_body
    drop_touches_only_hit = (
        "touch_spans(&outcome.to_touch)" in pfs_drop
        and "touch_spans(&dropped)" not in pfs_drop
        and "touch_spans(&outcome.dropped)" not in pfs_drop
    )
    ret_clear_no_touch = "to_touch: Vec::new()" in ret_body
    end_boundary_hit_only_touch = (
        "if entry.hit_since_touch" in end_boundary_body
        and "entry.idle_boundaries >= idle_limit" in end_boundary_body
    )
    ret_clears_radix_on_idle_drop = (
        "if !dropped_idle.is_empty()" in ret_body and "radix.clear()" in ret_body
    )

    # Mode::Shadow must NOT persist FAST_WINDOWS:
    shadow_no_persist = (
        "let persist_windows = v4_mode == super::metal_ordinary_fast_v4::Mode::On && !pin_sole;" in boundary_body
        and "let fast_windows = (!persist_windows).then(|| self.fast_windows());"
        in boundary_body
    )

    # Cut 2: TypedMirror + typed_evict_gen
    tm_impl = extract_impl_block(v4, "TypedMirror")
    sync_body = extract_fn_body(tm_impl, "sync")
    sync_cond = extract_if_condition(sync_body, "evict_gen")
    get_body = extract_fn_body(tm_impl, "get")
    insert_body = extract_fn_body(tm_impl, "insert")
    off_sync_in_get = get_body.find("self.sync(backend_id, current_gen)")
    off_entries_in_get = get_body.find("self.entries.get(&key)")
    tm_get_calls_sync_first = (
        off_sync_in_get != -1 and off_entries_in_get != -1 and off_sync_in_get < off_entries_in_get
    )

    evict_body = extract_fn_body(metal, "evict_typed_locked")
    cap_body = extract_fn_body(pin, "typed_cap_boundary")
    metal_no_helper = metal.replace(evict_body, "") if evict_body else metal
    direct_evict_leaks = len(re.findall(r"metal_retire::evict_typed\s*\(", metal_no_helper)) + len(
        re.findall(r"metal_retire::evict_typed\s*\(", pin)
    )

    # Cut 3: fast_direct_eligible + write_direct_or_typed_fast
    elig_body = extract_fn_body(v4, "fast_direct_eligible")
    elig_false_conds = [c for c, _ in extract_if_return_conditions(elig_body, r"^false$")]
    # Extract trailing boolean expression of fast_direct_eligible (after last `;` or `}`)
    elig_tail = elig_body.strip()
    if elig_tail.startswith("{") and elig_tail.endswith("}"):
        elig_tail = elig_tail[1:-1].strip()
    # Find last `}` or `;` before the final return expression
    last_sep = max(elig_tail.rfind("}"), elig_tail.rfind(";"))
    elig_final_expr = " ".join(elig_tail[last_sep + 1 :].split()) if last_sep != -1 else ""
    elig_old_tex_def = "let old_is_texture = old_entry[0] == 0 && old_entry[1] != 0;" in elig_body

    fast_writer_body = extract_fn_body(metal, "write_direct_or_typed_fast")
    fast_writer_wires_all_side_tables = all(
        tok in fast_writer_body
        for tok in (
            "in_encoded_records:",
            "has_texture_key:",
            "has_depth_view:",
            "has_writeback_view:",
            "has_provisional:",
            "has_provisional_token:",
            "has_evicted:",
            "has_texture_retry:",
            "has_alias:",
            "if !eligible",
            "return None;",
        )
    )

    # Cut 4: revalidate_pre_resolved + commit_pre_resolved_ordinary
    reval_body = extract_fn_body(v4, "revalidate_pre_resolved")
    reval_checks = extract_if_return_conditions(reval_body, r"RevalidateResult::Raced")
    commit_body = extract_fn_body(metal, "commit_pre_resolved_ordinary")
    off_verdict_guard = commit_body.find("if verdict != RevalidateResult::Valid")
    off_commit_write = commit_body.find("write_direct_or_typed_fast(")
    commit_enforces_verdict = (
        off_verdict_guard != -1
        and off_commit_write != -1
        and off_verdict_guard < off_commit_write
        and "continue;" in commit_body[off_verdict_guard:off_commit_write]
    )

    return {
        # Cut 1
        "epoch_title_mem": "title_memory_generation()" in epochs_body,
        "epoch_wrapper": "SlotMemory::now().wrappers" in epochs_body,
        "epoch_alloc": "allocation_generation.load" in epochs_body,
        "epoch_pool_retire": "section_retires()" in epochs_body,
        "take_cond": take_cond,
        "ret_cond": ret_cond,
        "pw_stale_def": "let stale_epoch = self.epochs.is_some_and(|saved| saved != current);" in take_body,
        "pw_moved_def": "let epoch_moved = self.epochs.is_some_and(|saved| saved != end_epochs);" in ret_body,
        "pw_pressure_pred": ("pressure_hint.load" in clear_pred_body) and ("metal_shutdown::requested()" in clear_pred_body),
        "clear_before_reclaim": clear_before_reclaim and clear_gated_by_target,
        "retire_clears_pw": "clear_persistent_windows()" in retire_body,
        "shutdown_clears_pw": shutdown_clears_pw,
        "no_blanket_touch": no_touch_on_enter and no_touch_on_clear_helper and drop_touches_only_hit and ret_clear_no_touch,
        "idle_evict_and_hit_touch": end_boundary_hit_only_touch and ret_clears_radix_on_idle_drop,
        "shadow_no_persist": shadow_no_persist,
        # Cut 2
        "tm_sync_cond": sync_cond,
        "tm_sync_clears": "self.entries.clear()" in sync_body,
        "tm_get_calls_sync_first": tm_get_calls_sync_first,
        "tm_insert_race": "gen_before != gen_after" in insert_body and "return false" in insert_body,
        "evict_bumps_gen": "typed_evict_gen.fetch_add(1" in evict_body and direct_evict_leaks == 0,
        "cap_bumps_gen": "typed_evict_gen.fetch_add(1" in cap_body,
        # Cut 3
        "elig_old_tex_def": elig_old_tex_def,
        "elig_false_conds": elig_false_conds,
        "elig_final_expr": elig_final_expr,
        "fast_writer_wires_all": fast_writer_wires_all_side_tables,
        # Cut 4
        "reval_checks": reval_checks,
        "commit_enforces_verdict": commit_enforces_verdict,
    }


# ---------------------------------------------------------------------------
# Formal Checkers
# ---------------------------------------------------------------------------

def check_persistent_windows(m):
    """Exhaustive BFS of Cut 1 (PersistentWindows + pressure ordering + idle eviction + shadow)."""
    if not m["clear_before_reclaim"]:
        return False, 0, "PressureReclaimOrdering violated: clear_persistent_windows must run after retarget_pressure and before reclaim_at_boundary"
    if not m["retire_clears_pw"]:
        return False, 0, "RetireClearsPersistentWindows violated: retire_title_backing must call clear_persistent_windows()"
    if not m["shutdown_clears_pw"]:
        return False, 0, "ShutdownClearsPersistentWindows violated: metal_shutdown::requested() must call clear_persistent_windows()"
    if not m["no_blanket_touch"]:
        return False, 0, "NoBlanketTouchOnClear violated: dropped/cleared windows must NEVER be passed to touch_spans"
    if not m["idle_evict_and_hit_touch"]:
        return False, 0, "IdleEvictionAndHitOnlyTouch violated: only hit windows may be touched and idle windows must drop + clear radix"
    if not m["shadow_no_persist"]:
        return False, 0, "ShadowBaselineIsolation violated: Mode::Shadow must NOT persist FAST_WINDOWS across boundaries"
    if not m["take_cond"] or not m["ret_cond"]:
        return False, 0, "PersistentWindows missing take_for_boundary or return_after_boundary guard condition"

    # Verify parsed Rust boolean expressions for take_for_boundary and return_after_boundary!
    def eval_take_clear(force_clear, stale_epoch, over_cap):
        return eval_rust_bool(
            m["take_cond"],
            {"force_clear": force_clear, "stale_epoch": stale_epoch, "over_cap": over_cap},
        )

    def eval_ret_clear(force_clear, epoch_moved, over_cap):
        return eval_rust_bool(
            m["ret_cond"],
            {"force_clear": force_clear, "epoch_moved": epoch_moved, "over_cap": over_cap},
        )

    states = 0
    # Exhaustively verify return_after_boundary guard expression on all 8 truth-table assignments:
    for fc in (False, True):
        for em in (False, True):
            for oc in (False, True):
                states += 1
                try:
                    clears = eval_ret_clear(fc, em and m["pw_moved_def"], oc)
                except ValueError as exc:
                    return False, states, f"return_after_boundary parse error: {exc}"
                if (fc or em or oc) and not clears:
                    return False, states, f"return_after_boundary failed to clear on (force_clear={fc}, epoch_moved={em}, over_cap={oc})"

    # Exhaustive BFS across boundaries (Cut 1 state space):
    init = (0, 0, 0, 0, False, None, None, 0)
    q = deque([(init, [])])
    seen = {init}

    def obs_epochs(tm, wr, al, pr):
        return (
            tm if m["epoch_title_mem"] else 0,
            wr if m["epoch_wrapper"] else 0,
            al if m["epoch_alloc"] else 0,
            pr if m["epoch_pool_retire"] else 0,
        )

    while q:
        s, trace = q.popleft()
        states += 1
        tm, wr, al, pr, pressure, cver, cep, step = s
        true_ver = (tm, wr, al, pr)
        if step >= 3:
            continue

        if cver is None and not pressure:
            nxt = (tm, wr, al, pr, pressure, true_ver, obs_epochs(tm, wr, al, pr), step + 1)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, trace + ["fill"]))

        for label, d_tm, d_wr, d_al, d_pr, d_p in [
            ("bump_title_mem", 1, 0, 0, 0, pressure),
            ("bump_wrapper", 0, 1, 0, 0, pressure),
            ("bump_alloc", 0, 0, 1, 0, pressure),
            ("bump_pool_retire", 0, 0, 0, 1, pressure),
            ("vram_pressure", 0, 0, 0, 0, True),
        ]:
            if tm + d_tm <= 1 and wr + d_wr <= 1 and al + d_al <= 1 and pr + d_pr <= 1:
                nxt = (tm + d_tm, wr + d_wr, al + d_al, pr + d_pr, d_p, cver, cep, step + 1)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, trace + [label]))

        if cver is not None:
            cur_obs = obs_epochs(tm, wr, al, pr)
            force = pressure and m["pw_pressure_pred"]
            stale = m["pw_stale_def"] and (cep != cur_obs)
            try:
                cleared_take = eval_take_clear(force, stale, False)
            except ValueError as exc:
                return False, states, f"take_for_boundary parse error: {exc}"
            if not cleared_take:
                if cver != true_ver:
                    return False, states, f"NoStaleWindow violated (stale={cver} != true={true_ver}) via {trace + ['boundary_hit']}"
                if pressure:
                    return False, states, f"NoStaleWindow violated (held buffer under VRAM pressure) via {trace + ['boundary_hit']}"

    return True, states, "OK"


def check_typed_mirror(m):
    """Exhaustive BFS of Cut 2 (TypedMirror + typed_evict_gen protocol)."""
    if not m["tm_sync_cond"] or not m["tm_sync_clears"]:
        return False, 0, "TypedMirror::sync missing invalidation condition or clear"

    def eval_sync(backend_diff, gen_diff):
        return eval_rust_bool(
            m["tm_sync_cond"],
            {
                "self.backend_id != backend_id": backend_diff,
                "self.evict_gen != current_gen": gen_diff,
            },
        )

    init = (1, 1, 1, 1, None, None, None, 0)
    q = deque([(init, [])])
    seen = {init}
    states = 0

    while q:
        s, trace = q.popleft()
        states += 1
        cval, egen, mbe, mgen, mval, rval, rgb, step = s
        if step >= 4:
            continue

        if rval is None and cval is not None:
            nxt = (cval, egen, mbe, mgen, mval, cval, egen, step + 1)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, trace + ["locked_read"]))

        if rval is not None:
            ga = egen
            if m["tm_insert_race"] and rgb != ga:
                nxt = (cval, egen, 1, ga, None, None, None, step + 1)
            else:
                nxt = (cval, egen, 1, ga, rval, None, None, step + 1)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, trace + ["mirror_insert"]))

        if cval is not None and cval < 2:
            for label, bumps in [("evict_typed_locked", m["evict_bumps_gen"]), ("typed_cap_boundary", m["cap_bumps_gen"])]:
                nxt_gen = egen + (1 if bumps else 0)
                nxt = (None, nxt_gen, mbe, mgen, mval, rval, rgb, step + 1)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, trace + [label]))

        if cval is None:
            nxt = (2, egen, mbe, mgen, mval, rval, rgb, step + 1)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, trace + ["recreate_typed"]))

        if mval is not None:
            # Same-backend lookup:
            try:
                cleared_same = m["tm_get_calls_sync_first"] and eval_sync(False, mgen != egen)
                cleared_other = m["tm_get_calls_sync_first"] and eval_sync(True, mgen != egen)
            except ValueError as exc:
                return False, states, f"TypedMirror::sync parse error: {exc}"
            if not cleared_same and mval != cval:
                return False, states, f"NoStaleTypedHandle violated (mirror={mval} != canonical={cval}) via {trace + ['mirror_get']}"
            if not cleared_other:
                return False, states, f"NoStaleTypedHandle violated (cross-backend leak) via {trace + ['mirror_get_other_backend']}"

    return True, states, "OK"


def check_fast_writer(m):
    """Exhaustive evaluation of parsed Cut 3 (`fast_direct_eligible`) + writer coupling."""
    if not m["fast_writer_wires_all"]:
        return False, 0, "FastWriterCoupling violated: write_direct_or_typed_fast missing side-table checks or !eligible guard"
    if not m["elig_old_tex_def"] or not m["elig_final_expr"]:
        return False, 0, "fast_direct_eligible missing old_is_texture definition or final predicate"

    side_fields = [
        "in_encoded_records",
        "has_texture_key",
        "has_depth_view",
        "has_writeback_view",
        "has_provisional",
        "has_provisional_token",
        "has_evicted",
        "has_texture_retry",
        "has_alias",
    ]
    states = 0
    # Test all 2^11 = 2048 combinations of (old_is_texture, new_is_null, 9 side-table flags)
    for mask in range(1 << (2 + len(side_fields))):
        states += 1
        old_tex = bool(mask & 1)
        new_null = bool(mask & 2)
        env = {
            "old_is_texture": old_tex,
            "new_entry[0] == 0": new_null,
        }
        any_side = False
        for i, field in enumerate(side_fields):
            val = bool(mask & (1 << (2 + i)))
            env[f"side.{field}"] = val
            any_side = any_side or val

        try:
            admitted = True
            for cond in m["elig_false_conds"]:
                if eval_rust_bool(cond, env):
                    admitted = False
                    break
            if admitted:
                admitted = eval_rust_bool(m["elig_final_expr"], env)
        except ValueError as exc:
            return False, states, f"fast_direct_eligible parse error: {exc}"

        unsafe = old_tex or new_null or any_side
        if admitted and unsafe:
            return False, states, f"NoCorruptSideTable violated on mask={mask:#x} (old_tex={old_tex}, new_null={new_null}, any_side={any_side})"
        if not admitted and not unsafe:
            return False, states, f"FastDirectOverReject: clean buffer transition rejected on mask={mask:#x}"

    return True, states, "OK"


def check_offlock_revalidation(m):
    """Exhaustive evaluation of parsed Cut 4 (`revalidate_pre_resolved`) + commit coupling."""
    if not m["commit_enforces_verdict"]:
        return False, 0, "CommitVerdictCoupling violated: commit_pre_resolved_ordinary must check `verdict != RevalidateResult::Valid` and `continue` before writing"
    if not m["reval_checks"]:
        return False, 0, "revalidate_pre_resolved has no parsed race checks"

    states = 0
    for is_typed in (False, True):
        for key_changed in (False, True):
            for dead_rec in (False, True):
                for epoch_moved in (False, True):
                    for mem_moved in (False, True):
                        for typed_evicted in (False, True):
                            for in_enc in (False, True):
                                for pool_stamp in (False, True):
                                    states += 1
                                    env = {
                                        "cur_key != Some(pre.key)": key_changed,
                                        "record_live": not dead_rec,
                                        "cur_epochs != pre.window_epochs": epoch_moved,
                                        "cur_slot_memory != pre.window_memory": mem_moved,
                                        "pre.is_typed": is_typed,
                                        "pre.typed_gen != Some(cur_typed_gen)": typed_evicted,
                                        "in_encoded_records": in_enc,
                                        "is_pool_stamp": pool_stamp,
                                    }
                                    try:
                                        raced_by_code = False
                                        for cond, _ in m["reval_checks"]:
                                            if eval_rust_bool(cond, env):
                                                raced_by_code = True
                                                break
                                    except ValueError as exc:
                                        return False, states, f"revalidate_pre_resolved parse error: {exc}"

                                    must_race = (
                                        key_changed
                                        or dead_rec
                                        or epoch_moved
                                        or mem_moved
                                        or (is_typed and typed_evicted)
                                        or in_enc
                                        or pool_stamp
                                    )
                                    if must_race and not raced_by_code:
                                        return (
                                            False,
                                            states,
                                            f"NoRacedOfflockCommit violated (is_typed={is_typed}, key_changed={key_changed}, "
                                            f"dead_rec={dead_rec}, epoch_moved={epoch_moved}, mem_moved={mem_moved}, "
                                            f"typed_evicted={typed_evicted}, in_enc={in_enc}, pool_stamp={pool_stamp})",
                                        )
    return True, states, "OK"


def run_all_checks(raw_sources):
    model = extract_model(raw_sources)
    checks = [
        ("PersistentWindows", check_persistent_windows),
        ("TypedMirror", check_typed_mirror),
        ("FastWriter", check_fast_writer),
        ("OfflockRevalidation", check_offlock_revalidation),
    ]
    results = []
    total_states = 0
    for name, fn in checks:
        ok, states, msg = fn(model)
        total_states += states
        results.append((name, ok, states, msg))
    return results, total_states


# ---------------------------------------------------------------------------
# In-memory real-source mutant suite (100% kill bar)
# ---------------------------------------------------------------------------

MUTANTS = [
    (
        "M01_take_or_to_and",
        "v4",
        "if force_clear || stale_epoch || over_cap {",
        "if force_clear && stale_epoch || over_cap {",
    ),
    (
        "M02_return_or_to_and",
        "v4",
        "if force_clear || epoch_moved || over_cap {",
        "if force_clear && epoch_moved || over_cap {",
    ),
    (
        "M03_pressure_clear_after_reclaim",
        "metal",
        "        let target = self.chunks().retarget_pressure(allocated, limit, retired);\n"
        "        if target != 0 || self.persistent_windows_must_clear() {\n"
        "            self.clear_persistent_windows();\n"
        "        }",
        "        let target = self.chunks().retarget_pressure(allocated, limit, retired);",
    ),
    (
        "M04_blanket_touch_on_enter",
        "metal",
        "drop(dropped);",
        "self.chunks().touch_spans(&dropped);",
    ),
    (
        "M05_blanket_touch_idle_windows",
        "fast_slots",
        "                if entry.hit_since_touch {",
        "                if true {",
    ),
    (
        "M06_shadow_persists_windows",
        "metal",
        "let persist_windows = v4_mode == super::metal_ordinary_fast_v4::Mode::On && !pin_sole;",
        "let persist_windows = v4_mode != super::metal_ordinary_fast_v4::Mode::Off && !pin_sole;",
    ),
    (
        "M07_typed_mirror_get_drops_sync",
        "v4",
        "        self.sync(backend_id, current_gen);\n        self.entries.get(&key).copied()",
        "        self.entries.get(&key).copied()",
    ),
    (
        "M08_typed_mirror_sync_or_to_and",
        "v4",
        "if self.backend_id != backend_id || self.evict_gen != current_gen {",
        "if self.backend_id != backend_id && self.evict_gen != current_gen {",
    ),
    (
        "M09_evict_typed_drops_gen_bump",
        "metal",
        "        if !views.is_empty() {\n            self.typed_evict_gen.fetch_add(1, Ordering::Release);\n        }",
        "        let _ = views.is_empty();",
    ),
    (
        "M10_fast_eligible_drops_depth_view",
        "v4",
        "        && !side.has_depth_view\n",
        "",
    ),
    (
        "M11_plain_slot_skips_epoch_reval",
        "v4",
        "    if cur_epochs != pre.window_epochs {",
        "    if pre.is_typed && cur_epochs != pre.window_epochs {",
    ),
    (
        "M12_plain_slot_skips_slot_memory_reval",
        "v4",
        "    if cur_slot_memory != pre.window_memory {",
        "    if pre.is_typed && cur_slot_memory != pre.window_memory {",
    ),
    (
        "M13_commit_ignores_reval_verdict",
        "metal",
        "            if verdict != RevalidateResult::Valid {\n"
        "                count(Count::OfflockRaced, 1);\n"
        "                continue;\n"
        "            }",
        "            let _ = verdict;",
    ),
    (
        "M14_retire_drops_pw_clear",
        "metal",
        "        Chunks::wait_pending_wraps(&self.chunks, at, len);\n        self.clear_persistent_windows();",
        "        Chunks::wait_pending_wraps(&self.chunks, at, len);",
    ),
]


def run_mutant_suite(raw_sources, quiet=False):
    killed = 0
    survived = []
    for name, key, old, new in MUTANTS:
        src = raw_sources[key]
        if old not in src:
            survived.append((name, f"mutant target snippet not found in {REQUIRED_FILES[key]}"))
            continue
        mutated = dict(raw_sources)
        mutated[key] = src.replace(old, new, 1)
        results, _ = run_all_checks(mutated)
        failures = [(cname, msg) for cname, ok, _, msg in results if not ok]
        if failures:
            killed += 1
            if not quiet:
                cname, msg = failures[0]
                print(f"[KILLED] {name} -> {cname}: {msg}")
        else:
            survived.append((name, "all checks passed on mutated source!"))
    return killed, survived


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-mutants", action="store_true")
    args = ap.parse_args()

    raw_sources = load_sources(args.root)
    results, total_states = run_all_checks(raw_sources)
    failed = [(name, msg) for name, ok, _, msg in results if not ok]
    if not args.quiet:
        for name, ok, states, msg in results:
            if ok:
                print(f"[PASS] {name}: {states} states explored")

    if failed:
        for name, msg in failed:
            print(f"[FAIL] {name}: {msg}", file=sys.stderr)
        return 1

    if not args.no_mutants:
        killed, survived = run_mutant_suite(raw_sources, quiet=args.quiet)
        if survived:
            for name, reason in survived:
                print(f"[SURVIVED] {name}: {reason}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"[OK] ordinary_fast_v4 formal check passed: {total_states} states verified, {killed}/{len(MUTANTS)} real-source mutants killed (100%)")
    elif not args.quiet:
        print(f"[OK] ordinary_fast_v4 formal check passed: {total_states} states verified")

    return 0


if __name__ == "__main__":
    sys.exit(main())
