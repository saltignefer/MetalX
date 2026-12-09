#!/usr/bin/env python3
"""Split `crates/victory-gpu/src/backend/metal.rs` into child modules by symbol.

Pure code move: every top-level item and every method of an inherent `impl`
block keeps its bytes. The script only routes items to files, adds the
visibility a moved item needs to stay reachable, and writes the module glue.

Routing is by symbol name (the `ROUTES` table: exact names and family
prefixes), never by line number, so it re-applies to a branch that edited
`metal.rs`. After the rules, two passes shrink the cross-module surface:

- absorb: a private parent item whose every user lives in one child moves
  into that child (it needs no visibility there);
- hoist: a child item that would need new `pub(super)` moves back into the
  parent when nothing it uses in a child is child-private (a child sees every
  private parent item, so the parent is the free place for shared helpers).

Visibility rules (Rust privacy is by module ancestry):
- an item that stays in `metal.rs` keeps its text; every child sees it;
- a moved item used outside its child gets `pub(super)` (if it was private);
- a moved item that was `pub(super)` in `metal.rs` (reachable from
  `backend`) becomes `pub(in crate::backend)`: the same reach;
- `pub(crate)` and `pub` items keep their visibility;
- a moved free item that external code names at `backend::metal::X` is
  re-exported from `metal.rs` with its original visibility.

Modes:
  --report   print the plan: sizes, routes, visibility, edges, cycles
  --check    plan in memory and verify (conservation, DAG, sizes); with
             --from REV and an applied tree, also verify the tree equals the
             plan of REV's `metal.rs`
  --apply    verify, then write the files (refuses on any failed proof)

Zero dependencies; Python 3.9+. Run with PYTHONDONTWRITEBYTECODE=1.
"""
import argparse
from fnmatch import fnmatchcase
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

METAL = "crates/victory-gpu/src/backend/metal.rs"
CHILD_DIR = "crates/victory-gpu/src/backend/metal"
GENERATED_MARK = "// @generated-split: scripts/refactor/split_metal_rs.py"
FORMAL_SCRIPTS = [
    "scripts/formal/deferred_ordinary_v3/check.py",
    "scripts/formal/ordinary_fast_v4/check.py",
    "scripts/formal/ordinary_flat_v5/check.py",
    "scripts/formal/pending_offlock_v2/check.py",
    "scripts/formal/plan_pso_depth_fast/check.py",
    "scripts/formal/tbdr_depth_uav_scope/check.py",
]

MAX_PARENT = 100 * 1024
MAX_CHILD = 200 * 1024
HARD_LIMIT = 524288
HOIST_BUDGET = 95 * 1024  # leaves room under MAX_PARENT for branches that grow metal.rs

# ---------------------------------------------------------------------------
# Lexing: a mask of the source with comments and literals blanked out.
# ---------------------------------------------------------------------------


def mask_source(text):
    """Return (masked, strings): masked has comments and string/char literal
    bodies replaced by spaces (newlines kept), strings holds literal bodies."""
    out = list(text)
    strings = []
    i, n = 0, len(text)

    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(i, j)
            i = j
            continue
        prev_ident = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
        m = None if prev_ident else re.compile(r'(?:b|c)?r(#*)"').match(text, i)
        if m:
            close = '"' + m.group(1)
            j = text.find(close, m.end())
            assert j >= 0, f"unterminated raw string at {i}"
            strings.append(text[m.end():j])
            blank(i, j + len(close))
            i = j + len(close)
            continue
        if c == '"' or (c in "bc" and not prev_ident and i + 1 < n and text[i + 1] == '"'):
            j = i + (2 if c != '"' else 1)
            start = j
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            strings.append(text[start:j])
            blank(i, j + 1)
            i = j + 1
            continue
        if c == "'" or (c == "b" and not prev_ident and i + 1 < n and text[i + 1] == "'"):
            q = i if c == "'" else i + 1
            if text[q + 1] == "\\":
                j = q + 2
                while text[j] != "'":
                    j += 1
                blank(i, j + 1)
                i = j + 1
                continue
            if q + 2 < n and text[q + 2] == "'":
                blank(i, q + 3)
                i = q + 3
                continue
        i += 1
    return "".join(out), strings


IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
FORMAT_ARG = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)")
KEYWORDS = set("""as async await break const continue crate dyn else enum extern false fn for if impl in let loop
match mod move mut pub ref return self Self static struct super trait true type union unsafe use where while
macro_rules""".split())


def call_arity(seg, k, angles=False):
    """Arguments of the call (or parameters of the signature, `angles=True`)
    whose `(` is at seg[k]."""
    depth, commas, last = 0, 0, ""
    j = k - 1
    while j + 1 < len(seg):
        j += 1
        c = seg[j]
        if c == "|" and depth == 1 and re.search(r"(?:^|[,(]|\bmove)\s*$", seg[k + 1:j]):
            if seg.startswith("||", j):  # `||` closure: no parameters
                last = c
                j += 1
                continue
            j = seg.index("|", j + 1)  # skip a closure's parameter list
            last = "|"
            continue
        if c in OPEN or (angles and c == "<"):
            depth += 1
        elif angles and c == ">" and seg[j - 1] != "-":
            depth -= 1
        elif c in CLOSE:
            depth -= 1
            if depth == 0:
                break
        elif c == "," and depth == 1:
            commas += 1
        if depth >= 1 and j > k and not c.isspace():
            last = c
    if last == "":
        return 0
    return commas + (0 if last == "," else 1)


def skip_generics(seg, k):
    """Index after a `<...>` starting at seg[k] (turbofish or generics)."""
    depth = 0
    for j in range(k, len(seg)):
        if seg[j] == "<":
            depth += 1
        elif seg[j] == ">" and seg[j - 1] != "-":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(seg)


class Refs:
    """What an item names: free identifiers, `.m(..)` calls by arity,
    `Prefix::name` paths, and `.field` accesses."""

    def __init__(self):
        self.free, self.dots, self.paths, self.fields = set(), set(), set(), set()


def references(masked, text, a, b):
    refs = Refs()
    seg = masked[a:b]
    for m in IDENT.finditer(seg):
        name = m.group(0)
        if name in KEYWORDS and name != "Self":
            continue
        if m.start() > 0 and (seg[m.start() - 1].isalnum() or seg[m.start() - 1] in "_'"):
            continue
        k = m.start() - 1
        while k >= 0 and seg[k] in " \t\n":
            k -= 1
        before = seg[k] if k >= 0 else ""
        j = m.end()
        while j < len(seg) and seg[j] in " \t\n":
            j += 1
        if before == "." and (k == 0 or seg[k - 1] != "."):
            if seg.startswith("::", j):
                g = j + 2
                while g < len(seg) and seg[g] in " \t\n":
                    g += 1
                if g < len(seg) and seg[g] == "<":
                    j = skip_generics(seg, g)
                    while j < len(seg) and seg[j] in " \t\n":
                        j += 1
            if j < len(seg) and seg[j] == "(":
                q = k - 1
                while q >= 0 and seg[q] in " \t\n":
                    q -= 1
                recv_self = seg[max(0, q - 3):q + 1] == "self" and (q < 4 or not (seg[q - 4].isalnum() or seg[q - 4] in "_."))
                refs.dots.add((name, call_arity(seg, j), recv_self))
            else:
                refs.fields.add(name)
            continue
        refs.free.add(name)
        if before == ":" and k > 0 and seg[k - 1] == ":":
            p = k - 2
            while p >= 0 and seg[p] in " \t\n":
                p -= 1
            if p >= 0 and seg[p] == ">":  # `Type::<..>::name`: take the type before the generics
                depth = 0
                while p >= 0:
                    if seg[p] == ">":
                        depth += 1
                    elif seg[p] == "<":
                        depth -= 1
                        if depth == 0:
                            break
                    p -= 1
                p -= 1
                while p >= 0 and seg[p] in ": \t\n":
                    p -= 1
            e = p + 1
            while p >= 0 and (seg[p].isalnum() or seg[p] == "_"):
                p -= 1
            prefix = seg[p + 1:e]
            if prefix:
                refs.paths.add((prefix, name))
    for m in re.finditer(r"(?<!\.)\.\s*([0-9]+)\b", seg):
        refs.fields.add(m.group(1))
    if text is not None:
        _, strings = mask_source(text[a:b])
        for s in strings:
            for m in FORMAT_ARG.finditer(s):
                refs.free.add(m.group(1))
    return refs


def struct_fields(masked, u):
    """Field names of a struct unit (tuple fields as "0", "1", ...)."""
    body_at = u.body_open
    if body_at is not None:
        body = masked[body_at + 1:match_close(masked, body_at, u.end)]
        names, depth, start = [], 0, 0
        parts = []
        for k, c in enumerate(body):
            if c in OPEN or c == "<":
                depth += 1
            elif c in CLOSE or (c == ">" and body[k - 1] != "-"):
                depth -= 1
            elif c == "," and depth == 0:
                parts.append(body[start:k])
                start = k + 1
        parts.append(body[start:])
        for part in parts:
            m = re.match(r"\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub\s*(?:\([^)]*\))?\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*:", part)
            if m:
                names.append(m.group(1))
        return set(names)
    m = re.compile(r"\bstruct\s+[A-Za-z_][A-Za-z0-9_]*\s*(<[^(]*>)?\s*\(").search(masked, u.head_at, u.end)
    if not m:
        return set()
    n = call_arity(masked, m.end() - 1, angles=True)
    return {str(k) for k in range(n)}


def signature(masked, u):
    """(has_self, arity) of a fn unit."""
    m = re.compile(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*").search(masked, u.head_at, u.end)
    k = m.end()
    if masked[k] == "<":
        k = skip_generics(masked, k)
        while masked[k] in " \t\n":
            k += 1
    close = match_close(masked, k, u.end)
    params = masked[k + 1:close]
    n = call_arity(masked, k, angles=True)
    first = params.split(",")[0]
    has_self = bool(re.fullmatch(r"\s*(&\s*('[A-Za-z_]+\s*)?)?(mut\s+)?self\s*(:.*)?", first, re.S))
    return has_self, n - (1 if has_self else 0)


# ---------------------------------------------------------------------------
# Item segmentation.
# ---------------------------------------------------------------------------

OPEN, CLOSE = "([{", ")]}"
BRACE_KINDS = {"fn", "impl", "trait", "mod", "enum", "struct", "union", "macro"}
QUALIFIERS = {"pub", "unsafe", "async", "default", "extern", "crate", "auto"}


class Item:
    def __init__(self, start, code, end):
        self.start, self.code, self.end = start, code, end  # text spans
        self.kind = None      # fn struct enum static const type use impl trait mod macro
        self.name = None      # defined name (methods: method name)
        self.names = []       # every defined name (thread_local! may define several)
        self.vis = None       # visibility text or None
        self.vis_at = None    # offset of the visibility token, or of the keyword
        self.kw_at = None
        self.methods = None   # inherent impl: list of method Items
        self.body_open = None
        self.impl_type = None
        self.owner = None     # inherent method: its impl Item
        self.cfg_test = False
        self.macro_name = None

    def key(self):
        return f"{self.impl_type}::{self.name}" if self.owner else self.name


def skip_ws(masked, i, hi):
    while i < hi and masked[i] in " \t\r\n":
        i += 1
    return i


def match_close(masked, i, hi):
    depth = 0
    for j in range(i, hi):
        c = masked[j]
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f"unbalanced from {i}")


def line_end(text, masked, j, hi):
    """Extend an item end over trailing spaces/comment to the newline."""
    k = j
    while k < hi and masked[k] in " \t\r":
        k += 1
    if k < hi and masked[k] == "\n":
        return k + 1
    if k >= hi:
        return hi
    return j


def segment(text, masked, lo, hi):
    items, prev = [], lo
    i = skip_ws(masked, lo, hi)
    while i < hi:
        code = i
        # attributes
        while masked.startswith("#", i):
            k = skip_ws(masked, i + 1, hi)
            if masked[k] == "!":
                k = skip_ws(masked, k + 1, hi)
            i = skip_ws(masked, match_close(masked, k, hi) + 1, hi)
        item = Item(prev, code, None)
        item.head_at = i
        words, j, kind = [], i, None
        vis_at = None
        while j < hi:
            c = masked[j]
            if c == ";":
                end = j + 1
                break
            if c == "{" and (kind in BRACE_KINDS or (kind is None and words and words[-1] == "!")):
                if kind is None:
                    kind = "macro"
                end = match_close(masked, j, hi) + 1
                item.body_open = j
                break
            if c in OPEN:
                if c == "(" and words and words[-1] == "pub" and vis_at is not None:
                    pass
                j = match_close(masked, j, hi) + 1
                if c == "(" and words and words[-1] == "pub":
                    words[-1] = "pub" + re.sub(r"\s+", "", masked[vis_at + 3:j])
                continue
            m = IDENT.match(masked, j)
            if m and (j == 0 or not (masked[j - 1].isalnum() or masked[j - 1] == "_")):
                w = m.group(0)
                if kind is None:
                    if w == "pub":
                        vis_at = j
                    elif w in QUALIFIERS:
                        pass
                    elif w in ("fn", "impl", "trait", "mod", "enum", "struct", "union", "static", "const",
                               "type", "use", "let", "macro_rules"):
                        if w == "const" and re.match(r"const\s+(unsafe\s+|async\s+)*fn\b", masked[j:j + 40]):
                            pass
                        else:
                            kind = "macro" if w == "macro_rules" else w
                            item.kw_at = j
                            if w not in ("impl", "use"):
                                nm = IDENT.match(masked, skip_ws(masked, m.end(), hi))
                                if w == "macro_rules":
                                    nm = IDENT.match(masked, skip_ws(masked, m.end() + 1, hi))
                                item.name = nm.group(0) if nm else None
                    elif words and words[-1] == "!":
                        pass
                    else:
                        if item.kw_at is None:
                            item.kw_at = j
                            item.name = w
                words.append(w)
                j = m.end()
                continue
            if c == "!":
                words.append("!")
            if c == "=" and kind is None:
                kind = "expr"
            j += 1
        else:
            raise ValueError(f"unterminated item at {i}")
        if kind is None:
            kind = "macro"
        item.kind = kind
        item.vis_at = vis_at
        if vis_at is not None:
            vm = re.match(r"pub(\s*\([^)]*\))?", masked[vis_at:])
            item.vis = re.sub(r"\s+", "", vm.group(0))
        item.end = line_end(text, masked, end, hi)
        if item.name:
            item.names = [item.name]
        item.macro_name = item.name if kind == "macro" else None
        if kind == "macro" and item.name == "thread_local":
            body = masked[item.body_open:end]
            item.names = re.findall(r"static\s+([A-Za-z_][A-Za-z0-9_]*)", body)
            item.name = item.names[0] if item.names else None
        attrs = masked[code:i]
        item.cfg_test = bool(re.search(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]", attrs)) or \
            bool(re.search(r"#\s*\[\s*test\s*\]", attrs))
        if kind == "impl":
            header = masked[item.kw_at:item.body_open]
            if not re.search(r"\bfor\b", header):
                hm = re.match(r"impl\s*(<[^{]*?>)?\s*([A-Za-z_][A-Za-z0-9_]*)", header)
                item.impl_type = hm.group(2)
                item.name = f"impl {item.impl_type}"
                item.methods = segment(text, masked, item.body_open + 1, end - 1)
                for meth in item.methods:
                    meth.owner = item
                    meth.impl_type = item.impl_type
            else:
                tm = re.search(r"\bfor\s+(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)", header)
                item.impl_type = tm.group(1)
                item.name = f"impl for {item.impl_type}"
        items.append(item)
        prev = item.end
        i = skip_ws(masked, prev, hi)
    if items:
        items[-1].tail = (prev, hi)
    return items


class Source:
    def __init__(self, text):
        self.text = text
        self.masked, _ = mask_source(text)
        self.items = segment(text, self.masked, 0, len(text))
        self.trailer = self.text[self.items[-1].end:]

    def units(self):
        """Movable units: top-level items, with inherent impls replaced by their methods."""
        for item in self.items:
            if item.methods is not None:
                yield from item.methods
            else:
                yield item

    def rebuild(self):
        """Concatenate every segment back: must equal the text (conservation)."""
        parts = []
        for item in self.items:
            if item.methods is None:
                parts.append(self.text[item.start:item.end])
                continue
            head_end = item.methods[0].start if item.methods else item.body_open + 1
            parts.append(self.text[item.start:head_end])
            for meth in item.methods:
                parts.append(self.text[meth.start:meth.end])
            parts.append(self.text[item.methods[-1].end if item.methods else head_end:item.end])
        parts.append(self.trailer)
        return "".join(parts)


# ---------------------------------------------------------------------------
# Routing table: symbol name -> module. Patterns are `fnmatch` globs over the
# unit key: `Type::method` for inherent methods, the item name otherwise.
# First match wins. Unmatched units stay in `metal.rs` (the coordinator)
# unless the absorb pass moves them. Types are never routed here: a type moves
# only when every user of it lives in one child (absorb), so no field ever
# needs new visibility.
# ---------------------------------------------------------------------------

PARENT = "metal"
TESTS = "tests"  # `#[cfg(test)] mod tests;`: the inline Windows integration tests

MODULES = {}   # filled below: name -> one-line responsibility
ROUTES = []    # (module, pattern)


def module(name, doc, *patterns):
    if name != PARENT:
        MODULES[name] = doc
    ROUTES.extend((name, p) for p in patterns)


# Shared table types whose methods several children call keep their methods
# next to the struct in the coordinator: no child owns them.
module(PARENT, "", "MetalSlotCache::*")


module(
    "boundary",
    "Submission boundary: lock the descriptor heaps, refresh the slots a submission names, and stage\n"
    "the off-lock pre-pass (`boundary_slots`, `pending_before_lock`, `lock_heaps_at_boundary`).",
    "MetalBackend::boundary_slots", "MetalBackend::pending_before_lock", "MetalBackend::lock_heaps_at_boundary",
)
module(
    "descriptor_sync",
    "Descriptor slot refresh drivers: refresh-ahead, guest remaps, evicted and denied slots, batched and\n"
    "single slot refresh, texture alias rebinds.",
    "refresh_ahead_job", "refresh_ahead_on",
    "MetalBackend::process_guest_remaps*", "MetalBackend::refresh_evicted_slots*",
    "MetalBackend::retry_denied_texture_slots", "MetalBackend::refresh_sampled_cpu_textures",
    "MetalBackend::refresh_slots*", "MetalBackend::publish_slots", "MetalBackend::refresh_ahead",
    "MetalBackend::write_rest_*", "MetalBackend::rest_window", "MetalBackend::refresh_slot",
    "MetalBackend::refresh_texture_aliases*", "MetalBackend::rebind_texture_views*",
)
module(
    "slot_fast_paths",
    "Per-slot write machinery: resolve, record and encode one descriptor slot, the pending/view-same\n"
    "fast paths, twin writes, and the off-lock ordinary pre-resolve.",
    "provisional_levels", "pending_stamp*", "trace_slot_init", "entry_now", "provisional_mismatch",
    "CellCount::*", "SlotFacts::*", "SlotRecord::*", "PreGuard::*", "ResolvedSummary::*",
    "view_texture", "resource_slot_scope", "same_binding_eligible", "classify_pending_fast*",
    "apply_pending_fast_parts", "try_apply_pending_fast", "effective_guard_kind", "try_predict_view_same",
    "try_pending_exact_skip", "record_view_same_slot", "finish_min_lod", "same_entry_tables",
    "shadow_same_entry", "snapshot_slot",
    "MetalBackend::same_entry_shortcut", "MetalBackend::count_null_view", "MetalBackend::write_twin",
    "MetalBackend::texture_retry_clock", "MetalBackend::fresh_slot*", "MetalBackend::classify_half_twin",
    "MetalBackend::classify_twin_locked", "MetalBackend::half_twin", "MetalBackend::refresh_record_cell",
    "MetalBackend::write_slot*", "MetalBackend::finish_pending_fast_mode", "MetalBackend::write_record*",
    "MetalBackend::resolve_slot", "MetalBackend::finish_write_record", "MetalBackend::encode_slot*",
    "MetalBackend::write_direct_or_typed_fast", "MetalBackend::pre_resolve_ordinary_offlock",
    "MetalBackend::commit_pre_resolved_ordinary", "MetalBackend::shadow_check_pre_resolved_ordinary",
)
module(
    "residency_and_retire",
    "Title memory and residency: title-memory change hooks, deferred frees, residency sets, wrapper\n"
    "reclaim, VRAM admission, and texture retirement.",
    "title_memory_remapped", "streamed_texture_bytes_written", "title_memory_changed", "catalogue_changed",
    "take_title_memory_changes", "REMAPPED", "TITLE_RETIRE_WAKE", "RELEASED_ALIASES", "RESOURCE_FREES",
    "defer_resource_free", "reclaim_resource_frees", "release_alias_title_memory", "wake_title_retirement",
    "decommit_title_memory", "release_direct_title_memory", "wrapped_reclaim_floor", "system_limit",
    "wrapper_evictable", "pool_slots_naming", "compare_*_sets", "HARD_VRAM_LIMIT", "LAST_RECLAIM_SERIAL",
    "FORCE_RETIREMENT", "CEILING_RECLAIM_WAIT", "retired_wait_limit", "retired_backlog_limit",
    "texture_released",
    "MetalBackend::add_*_residency", "MetalBackend::flush_*_residency", "MetalBackend::has_guest_changes",
    "MetalBackend::evict_guest_changes_locked", "MetalBackend::retire_title_backing",
    "MetalBackend::reclaim_title_backing", "MetalBackend::*reclaim_wrapped_*", "MetalBackend::residency_headroom",
    "MetalBackend::allocated_bytes", "MetalBackend::note_commit_residency", "MetalBackend::seal_title_releases",
    "MetalBackend::release_direct_title_memory_on_submit", "MetalBackend::boundary_reclaim_wanted",
    "MetalBackend::retirement_pending", "MetalBackend::due_retirements", "MetalBackend::reclaim_at_present",
    "MetalBackend::reclaim_retired", "MetalBackend::admit_*", "MetalBackend::relieve_allocation_pressure",
    "MetalBackend::over_budget", "MetalBackend::invalidate_reused_textures", "MetalBackend::release_retired*",
    "MetalBackend::evict_texture_reuse",
)
module(
    "heaps_and_pins",
    "Descriptor heaps: heap and slot-cache tables, view tables and their snapshots, title-memory\n"
    "readiness, capture and trace probes, heap creation.",
    "view_min_lod", "table_entry", "texture_id", "HeapViews::*", "MetalHeap::*", "MetalSlotCache::*",
    "SlotProbe::*",
    "MetalBackend::heap_entry", "MetalBackend::slot_holds", "MetalBackend::memory_ready",
    "MetalBackend::memory_run", "MetalBackend::view_tables", "MetalBackend::adopt_gained_views",
    "MetalBackend::gained_views", "MetalBackend::forget_heap_views", "MetalBackend::view_heaps",
    "MetalBackend::snapshot_views_locked", "MetalBackend::prebuild_view_snapshot", "MetalBackend::probe_*",
    "MetalBackend::capture_slot_locked", "MetalBackend::scan_capture_*", "MetalBackend::slot_probe",
    "MetalBackend::deferred_locked", "MetalBackend::slot_view_locked", "MetalBackend::slot_key_locked",
    "MetalBackend::slot_fact_locked", "MetalBackend::trace_descriptor", "MetalBackend::trace_locked",
    "MetalBackend::new_heap",
)
module(
    "view_and_sampler_caches",
    "Window, typed-view and sampler caches: descriptor and fast windows with their scopes, typed buffer\n"
    "views and the typed mirror, persistent windows, sampler entries and static sampler tables.",
    "CAPTURE_WINDOW_GUARD", "SlotGuest::*", "DESCRIPTOR_HOLES", "FAST_WINDOWS", "clear_fast_radix",
    "PersistentFastScope::*", "count_guest_over_alias", "fast_check_range",
    "MetalBackend::descriptor_window*", "MetalBackend::fast_window*", "MetalBackend::fast_fill",
    "MetalBackend::typed_*", "MetalBackend::entry_words", "MetalBackend::words_entry",
    "MetalBackend::current_window_epochs", "MetalBackend::persistent_windows_must_clear",
    "MetalBackend::clear_persistent_windows", "MetalBackend::evict_typed_locked",
    "MetalBackend::sampler_entry", "MetalBackend::make_sampler_entry",
)
module(
    "pso_and_archives",
    "Pipelines: the PSO compiler and its binary archives, the PSO failure cache, Metal Shader Converter\n"
    "conversion with its disk cache and census, static sampler tables, render pipeline descriptors.",
    "begin_pso_frame", "MetalBackend::compute_pipeline*", "MetalBackend::request_archive_save",
    "record_used_shader", "prewarm_pipeline", "archive_shard", "render_archive_slot", "CACHE_DIR",
    "configure_cache", "metal_cache_dir", "compute_pso_key", "convert_compute", "LIBRARY_CACHE_BYTES",
    "PipelineCompiler::*", "report_pso_times", "CACHED_PSO_FAILURE", "hash_pso_sources", "FailedPsos::*",
    "hash_tg_cap", "hash_mesh_tg_cap", "hash_mesh_compact", "archive_format_error", "PipelineArchive::*",
    "wine_unix_path", "msc_cache_dir", "msc_cache_key", "root_params", "static_samplers", "census_graphics",
    "Census::*", "CONVERSION_CACHE_BYTES", "CONVERSIONS", "convert_cached", "convert_with_cache",
    "load_or_convert", "save_conversion", "render_desc",
    "MetalBackend::bind_static_samplers", "MetalBackend::static_sampler_table", "STATIC_SAMPLER_TABLES",
    "backend_made", "bind_static_samplers",
)
module(
    TESTS,
    "Inline Windows integration tests of the backend (slot refresh, placed and bindless textures,\n"
    "remapped texture eviction).",
)


# ---------------------------------------------------------------------------
# Planning.
# ---------------------------------------------------------------------------

TYPE_KINDS = {"struct", "enum", "type", "trait", "union"}
PINNED_TEXT = re.compile(r"include_str!|include_bytes!|module_path!|#\s*\[\s*path\b|\bself::")


class Plan:
    def __init__(self, root, text, old_children):
        self.root = root
        self.src = Source(text)
        self.text = text
        self.units = [u for u in self.src.units()]
        self.place = {}
        self.why = {}
        self.old_refs = old_children  # name sets referenced from pre-existing children
        self._index()

    # -- reference graph ---------------------------------------------------
    def _index(self):
        t, mk = self.text, self.src.masked
        self.refs = {}
        free_def, meth_def = defaultdict(list), defaultdict(list)
        self.impl_types = set()
        for u in self.units:
            refs = references(mk, t, u.start, u.end)
            if u.owner is not None:
                refs.free.add(u.impl_type)  # the impl header names its type
                self.impl_types.add(u.impl_type)
            self.refs[id(u)] = refs
            if u.kind in ("use", "mod"):
                continue
            if u.owner is not None:
                if u.name:
                    u.sig = signature(mk, u) if u.kind == "fn" else (False, -1)
                    meth_def[u.name].append(u)
            else:
                for nm in u.names:
                    free_def[nm].append(u)
        self.free_def, self.meth_def = free_def, meth_def
        self.deref_types = {u.impl_type for u in self.units if u.kind == "impl" and u.methods is None
                            and re.search(r"\bDeref(Mut)?\b", mk[u.kw_at:u.body_open])}
        self.uses = defaultdict(set)    # id(u) -> units u depends on
        self.users = defaultdict(set)   # id(u) -> units depending on u
        self.by_id = {id(u): u for u in self.units}
        for v in self.units:
            targets = {id(x) for x in self.resolve(self.refs[id(v)], v.impl_type)}
            if v.kind == "impl" and v.methods is None:
                targets.update(id(x) for x in free_def.get(v.impl_type, ()))
            targets.discard(id(v))
            for tid in targets:
                self.uses[id(v)].add(tid)
                self.users[tid].add(id(v))
        self.old_users = set()
        for refs in self.old_refs:
            for x in self.resolve(refs, None, any_self=True):
                self.old_users.add(id(x))

    def resolve(self, refs, self_type, any_self=False):
        """Units a reference set can name."""
        out = []
        for nm in refs.free:
            out.extend(self.free_def.get(nm, ()))
        for nm, arity, recv_self in refs.dots:
            for m in self.meth_def.get(nm, ()):
                if not (m.sig[0] and m.sig[1] == arity):
                    continue
                if recv_self and self_type is not None and self_type not in self.deref_types \
                        and m.impl_type != self_type:
                    continue
                out.append(m)
        for prefix, nm in refs.paths:
            for m in self.meth_def.get(nm, ()):
                if prefix == m.impl_type or (prefix == "Self" and (any_self or self_type == m.impl_type)):
                    out.append(m)
        return out

    # -- placement ---------------------------------------------------------
    def pinned(self, u):
        if u.kind in ("use", "mod"):
            return "use/mod declaration"
        if u.kind == "macro" and u.macro_name != "thread_local":
            return "macro"
        if PINNED_TEXT.search(self.src.masked[u.code:u.end]) or "include_str!" in self.text[u.code:u.end]:
            return "path-relative text (include_str!/module_path!/self::)"
        return None

    def route(self):
        for u in self.units:
            pin = self.pinned(u)
            if pin:
                self.place[id(u)], self.why[id(u)] = PARENT, "pin: " + pin
                continue
            if u.kind == "impl" and u.methods is None:
                self.place[id(u)], self.why[id(u)] = None, "follows type"
                continue
            key = u.key()
            dest = None
            if u.cfg_test and u.owner is None and u.kind == "fn":
                dest, pat = TESTS, "#[cfg(test)] fn"
            elif u.kind not in TYPE_KINDS:
                for mod, pat in ROUTES:
                    if fnmatchcase(key, pat):
                        dest = mod
                        break
            self.place[id(u)] = dest or PARENT
            self.why[id(u)] = f"rule {pat}" if dest and dest != PARENT else \
                "rule! stays with its type" if dest else "default"
        self._absorb()
        self._follow_types()
        self._hoist()
        self._follow_types()

    def movable(self, u):
        return self.why[id(u)] in ("default",) or self.why[id(u)].startswith("absorb")

    def _homes(self, u):
        homes = set()
        for vid in self.users[id(u)]:
            v = self.by_id[vid]
            p = self.place[vid]
            if v.kind == "impl" and v.methods is None:  # trait impl: wherever its type is
                p = self._type_home(v)
            homes.add(p)
        if id(u) in self.old_users:
            homes.add("<existing child>")
        return homes

    def _type_home(self, impl_unit):
        for x in self.free_def.get(impl_unit.impl_type, ()):
            return self.place.get(id(x)) or PARENT
        return PARENT

    def _absorb(self):
        changed = True
        while changed:
            changed = False
            for u in self.units:
                if self.place[id(u)] != PARENT or not self.movable(u) or self.pinned(u):
                    continue
                if u.vis is not None:
                    continue  # API (any visibility) moves only by a rule
                homes = self._homes(u)
                if len(homes) == 1:
                    (home,) = homes
                    if home in (PARENT, "<existing child>", None):
                        continue
                    if u.kind in ("struct", "union") and self._fields_used_outside(u, home):
                        continue
                    if True:
                        self.place[id(u)] = home
                        self.why[id(u)] = "absorb: only " + home + " uses it"
                        changed = True

    def _fields_used_outside(self, u, home):
        """A value of the struct can reach code that never names the type:
        any access to one of its field names outside `home` keeps it put."""
        fields = struct_fields(self.src.masked, u)
        for v in self.units:
            if self.place[id(v)] != home and self.refs[id(v)].fields & fields:
                return True
        return any(r.fields & fields for r in self.old_refs)

    def needs_vis(self, u):
        """A child unit used outside its child."""
        home = self.place[id(u)]
        if home == PARENT or home is None:
            return False
        return any(h != home for h in self._homes(u))

    def new_vis(self, u):
        return self.needs_vis(u) and u.vis is None

    def parent_bytes(self):
        return sum(len(self.emit_parent()))

    def _hoist(self):
        budget = HOIST_BUDGET
        changed = True
        while changed:
            changed = False
            size = len(emit(self).files[METAL].encode())
            cands = sorted((u for u in self.units if self.new_vis(u) and u.kind not in TYPE_KINDS
                            and not self.why[id(u)].startswith("rule!")),
                           key=lambda u: (u.end - u.start, u.start))
            for u in cands:
                if size + (u.end - u.start) > budget:
                    break
                ok = True
                for tid in self.uses[id(u)]:
                    t = self.by_id[tid]
                    p = self.place[tid]
                    if p == PARENT or t.kind in ("use", "mod") or (t.kind == "impl" and t.methods is None):
                        continue
                    if not self.needs_vis(t):
                        ok = False
                        break
                if not ok:
                    continue
                self.place[id(u)] = PARENT
                self.why[id(u)] = "hoist: shared across modules"
                size += u.end - u.start
                changed = True

    def _estimate_parent(self):
        return sum(u.end - u.start for u in self.units if self.place[id(u)] in (PARENT,)) + 3000

    def _follow_types(self):
        for u in self.units:
            if u.kind == "impl" and u.methods is None and not self.pinned(u):
                self.place[id(u)] = self._type_home(u)
                self.why[id(u)] = "trait impl follows its type"

    # -- graph checks ------------------------------------------------------
    def edges(self, include_tests=False):
        e = defaultdict(set)
        for v in self.units:
            a = self.place[id(v)]
            if a == PARENT or (v.cfg_test and not include_tests):
                continue
            for tid in self.uses[id(v)]:
                b = self.place[tid]
                if b != PARENT and b != a:
                    e[(a, b)].add((v.key(), self.by_id[tid].key()))
        return e

    def cycles(self):
        graph = defaultdict(set)
        for a, b in self.edges():
            graph[a].add(b)
        index, low, stack, on, out = {}, {}, [], set(), []
        counter = [0]

        def strong(v):
            index[v] = low[v] = counter[0]
            counter[0] += 1
            stack.append(v)
            on.add(v)
            for w in sorted(graph[v]):
                if w not in index:
                    strong(w)
                    low[v] = min(low[v], low[w])
                elif w in on:
                    low[v] = min(low[v], index[w])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    out.append(sorted(comp))

        for v in sorted(MODULES):
            if v not in index:
                strong(v)
        return out


# ---------------------------------------------------------------------------
# Emission.
# ---------------------------------------------------------------------------

VIS_RANK = {None: 0, "pub(super)": 1, "pub(incrate::backend)": 2, "pub(crate)": 3, "pub": 4}
SUPER_HEAD = re.compile(r"(?<![:A-Za-z0-9_])super::([A-Za-z_][A-Za-z0-9_]*)")


def use_leaves(text):
    """Names a `use` item binds (leaf segments, aliases, `self` -> module)."""
    body = re.sub(r"^\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\s*\([^)]*\))?\s+)?use\s+", "", text.strip())
    body = body.rstrip().rstrip(";")
    out = []

    def walk(tree, prefix):
        tree = tree.strip()
        if not tree:
            return
        brace = tree.find("{")
        if brace >= 0 and tree.endswith("}"):
            path = tree[:brace].rstrip(":").strip()
            depth, start, parts = 0, brace + 1, []
            for k in range(brace + 1, len(tree) - 1):
                c = tree[k]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                elif c == "," and depth == 0:
                    parts.append(tree[start:k])
                    start = k + 1
            parts.append(tree[start:len(tree) - 1])
            for part in parts:
                walk(part, path)
            return
        m = re.match(r"(.*?)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$", tree, re.S)
        if m:
            out.append(m.group(2))
            return
        last = tree.split("::")[-1].strip()
        if last == "self":
            out.append(prefix.split("::")[-1].strip())
        elif last != "*":
            out.append(last)

    walk(body, "")
    return out


class Emitted:
    def __init__(self):
        self.files = {}          # path -> text
        self.vis_new = []        # (module, key, kind) private -> pub(super)
        self.vis_reach = []      # (module, key) pub(super) -> pub(in crate::backend)
        self.glue_imports = []   # backend module names the parent imports for children
        self.reexports = {}      # child -> glob visibility


def edit_unit(plan, u, em, dest):
    """Text of a moved unit with its visibility edits."""
    t, mk = plan.text, plan.src.masked
    a, b = u.start, u.end
    edits = []  # (pos, old_len, new_text)
    for m in re.finditer(r"pub\s*\(\s*super\s*\)", mk[a:b]):
        edits.append((a + m.start(), m.end() - m.start(), "pub(in crate::backend)"))
        if m.start() + a == u.vis_at:
            em.vis_reach.append((dest, u.key()))
    if plan.new_vis(u):
        if u.kind == "macro":  # thread_local!
            for m in re.finditer(r"(?<![A-Za-z0-9_])static\s", mk[a:b]):
                edits.append((a + m.start(), 0, "pub(super) "))
        else:
            edits.append((u.head_at, 0, "pub(super) "))
        em.vis_new.append((dest, u.key(), u.kind))
    out, pos = [], a
    for at, ln, new in sorted(edits):
        out.append(t[pos:at])
        out.append(new)
        pos = at + ln
    out.append(t[pos:b])
    return "".join(out)


def wrap_list(prefix, names, suffix, width=118, indent="    "):
    line, lines = prefix, []
    for k, nm in enumerate(names):
        piece = nm + (", " if k + 1 < len(names) else "")
        if len(line) + len(piece.rstrip()) > width:
            lines.append(line.rstrip())
            line = indent
        line += piece
    lines.append(line.rstrip() + suffix)
    return "\n".join(lines) + "\n"


def emit(plan):
    em = Emitted()
    t = plan.text
    place = plan.place
    children = sorted({p for p in place.values() if p != PARENT}, key=list(MODULES).index)

    # children
    chunks = defaultdict(list)
    open_impl = {}
    for item in plan.src.items:
        units = item.methods if item.methods is not None else [item]
        for u in units:
            dest = place[id(u)]
            if dest == PARENT:
                continue
            body = edit_unit(plan, u, em, dest)
            if u.owner is not None:
                if open_impl.get(dest) is not item:
                    if open_impl.get(dest) is not None:
                        chunks[dest].append("}\n")
                    head = t[item.code:item.body_open + 1]
                    if all(place[id(m)] != PARENT for m in item.methods) and \
                            next(place[id(m)] for m in item.methods) == dest:
                        head = t[item.start:item.body_open + 1]
                    chunks[dest].append(("\n" if not head.startswith("\n") else "") + head + "\n")
                    open_impl[dest] = item
                chunks[dest].append(body.lstrip("\n") if chunks[dest][-1].endswith("{\n") else body)
            else:
                if open_impl.get(dest) is not None:
                    chunks[dest].append("}\n")
                    open_impl[dest] = None
                chunks[dest].append(body)
    for dest in children:
        if open_impl.get(dest) is not None:
            chunks[dest].append("}\n")
        doc = "".join(f"//! {line}\n" if line else "//!\n" for line in MODULES[dest].split("\n"))
        body = "".join(chunks[dest]).lstrip("\n")
        em.files[f"{CHILD_DIR}/{dest}.rs"] = doc + "use super::*;\n\n" + body

    # parent
    parts = []
    kept_names = set()
    for item in plan.src.items:
        if item.methods is None:
            if place[id(item)] == PARENT:
                parts.append((item, t[item.start:item.end]))
                if item.kind == "use":
                    kept_names.update(use_leaves(t[item.code:item.end]))
                kept_names.update(item.names)
            continue
        kept = [m for m in item.methods if place[id(m)] == PARENT]
        if not kept:
            continue
        txt = [t[item.start:item.methods[0].start]]
        txt += [t[m.start:m.end] for m in kept]
        txt.append(t[item.methods[-1].end:item.end])
        parts.append((item, "".join(txt)))
    # backend modules that moved `super::` paths name
    heads = set()
    for u in plan.units:
        if place[id(u)] != PARENT:
            heads.update(SUPER_HEAD.findall(plan.src.masked[u.start:u.end]))
    em.glue_imports = sorted(h for h in heads if h not in kept_names)
    # child visibility of the glob re-export
    for dest in children:
        rank = 0
        for u in plan.units:
            if place[id(u)] != dest or u.owner is not None or u.kind in ("impl",):
                continue
            v = u.vis
            if v == "pub(super)":
                v = "pub(incrate::backend)"
            if v is None and plan.needs_vis(u):
                v = "pub(super)"
            rank = max(rank, VIS_RANK.get(v, 0))
        em.reexports[dest] = rank
    glue = "\n"
    for dest in children:
        glue += ("#[cfg(test)]\n" if dest == TESTS else "") + f"mod {dest};\n"
    for dest in children:
        rank = em.reexports[dest]
        if rank == 0:
            continue
        vis = {1: "", 2: "pub(super) ", 3: "pub(crate) ", 4: "pub "}[rank]
        glue += f"{vis}use {dest}::*;\n"
    if em.glue_imports:
        glue += wrap_list("use super::{", em.glue_imports, "};")
    # insert after the last leading `mod` declaration
    out, inserted = [], False
    lead = True
    last_mod = None
    for k, (item, txt) in enumerate(parts):
        if item.kind not in ("use", "mod"):
            break
        if item.kind == "mod":
            last_mod = k
    for k, (item, txt) in enumerate(parts):
        if item.kind == "const" and item.name == "PSO_BUILD_SOURCES":
            txt = add_pso_sources(txt, children)
        out.append(txt)
        if k == last_mod:
            out.append(glue)
            inserted = True
    assert inserted, "no leading mod declaration to anchor the glue"
    out.append(plan.src.trailer)
    em.files[METAL] = "".join(out)
    return em


def add_pso_sources(txt, children):
    anchor = 'include_str!("metal.rs"),'
    k = txt.index(anchor)
    eol = txt.index("\n", k) + 1
    names = [f'include_str!("metal/{c}.rs")' for c in children]
    return txt[:eol] + wrap_list("    ", names, ",") + txt[eol:]


# ---------------------------------------------------------------------------
# Proofs and report.
# ---------------------------------------------------------------------------

def normalize(text):
    text = re.sub(r"pub\s*\(\s*(?:super|in\s+crate::backend)\s*\)\s*", "", text)
    text = re.sub(r'\s*include_str!\("metal/[a-z_]+\.rs"\),', "", text)
    return text.strip()


def unit_texts(text, generated=()):
    src = Source(text)
    out = Counter()
    for u in src.units():
        body = text[u.start:u.end]
        if text[u.code:u.end].strip() in generated:
            continue
        out[normalize(body)] += 1
    return out


def prove(plan, em):
    """Return a list of failures (empty = all proofs hold)."""
    fails = []
    # 1. the parser round-trips the input
    if plan.src.rebuild() != plan.text:
        fails.append("parser does not round-trip metal.rs")
    # 2. conservation: every unit exactly once in the output, bytes kept up to visibility
    before = unit_texts(plan.text)
    after = Counter()
    gen = {"use super::*;"}
    for path, text in em.files.items():
        if path == METAL:
            glue_units = Source(text)
            for u in glue_units.units():
                body = text[u.code:u.end].strip()
                m = re.fullmatch(r"(?:#\[cfg\(test\)\]\s*)?mod ([a-z_]+);", body)
                if m and m.group(1) in MODULES:
                    gen.add(body)
                if re.fullmatch(r"(pub(\([a-z]+\))? )?use [a-z_]+::\*;", body) and \
                        body.split("use ")[1].split("::")[0] in MODULES:
                    gen.add(body)
                if body.startswith("use super::{") and all(
                        n.strip() in em.glue_imports for n in body[len("use super::{"):-2].split(",")):
                    gen.add(body)
        after += unit_texts(text, gen)
    if before != after:
        lost = before - after
        extra = after - before
        fails.append(f"conservation: {sum(lost.values())} unit(s) lost, {sum(extra.values())} added")
        for k in list(lost)[:3]:
            fails.append("  lost: " + k[:120].replace("\n", " "))
        for k in list(extra)[:3]:
            fails.append("  added: " + k[:120].replace("\n", " "))
    # 3. no cycle between the new children
    for comp in plan.cycles():
        fails.append("cycle: " + " <-> ".join(comp))
    # 4. sizes
    for path, text in em.files.items():
        size = len(text.encode())
        limit = MAX_PARENT if path == METAL else MAX_CHILD
        if size >= limit:
            fails.append(f"size: {path} is {size} B (limit {limit})")
    return fails


def report(plan, em, out=sys.stdout):
    w = out.write
    w("== files (bytes)\n")
    for path in sorted(em.files, key=lambda p: (p != METAL, p)):
        w(f"  {len(em.files[path].encode()):>8}  {path}\n")
    w(f"  {len(plan.text.encode()):>8}  (input {METAL})\n")
    w("== visibility\n")
    w(f"  new pub(super): {len(em.vis_new)}\n")
    for mod, key, kind in em.vis_new:
        w(f"    {mod}: {kind} {key}\n")
    w(f"  pub(super) -> pub(in crate::backend) (same reach): {len(em.vis_reach)}\n")
    w("  new pub(crate): 0, new pub: 0\n")
    w("  glob re-exports: " + ", ".join(
        f"{m}={['none', 'use', 'pub(super) use', 'pub(crate) use', 'pub use'][r]}" for m, r in em.reexports.items()) + "\n")
    w(f"  backend modules imported for `super::` paths: {len(em.glue_imports)}\n")
    w("== routes\n")
    why = Counter()
    for u in plan.units:
        why[(plan.place[id(u)], plan.why[id(u)].split(":")[0].split(" ")[0])] += 1
    for (mod, reason), n in sorted(why.items()):
        w(f"  {mod:<28} {reason:<8} {n}\n")
    w("== cross-module edges (child -> child, non-test)\n")
    edges = plan.edges()
    w(f"  {len(edges)} module edges, {sum(len(v) for v in edges.values())} item references\n")
    for (a, b), refs in sorted(edges.items()):
        sample = ", ".join(sorted(f"{x}->{y}" for x, y in refs)[:4])
        w(f"    {a} -> {b}: {len(refs)}  [{sample}{' ...' if len(refs) > 4 else ''}]\n")
    cyc = plan.cycles()
    w(f"== cycles: {len(cyc)}\n")
    for comp in cyc:
        w("    " + " <-> ".join(comp) + "\n")
    tracing = sum(1 for u in plan.units if plan.place[id(u)] != PARENT
                  and re.search(r"\btracing::|\b(warn|info|debug|trace|error)!", plan.src.masked[u.start:u.end]))
    w(f"== moved units with tracing macros (log target gains a `::<child>` suffix): {tracing}\n")


def old_children_refs(root, generated, text):
    """References from the modules that already sit under `backend::metal`:
    files under `metal/` and `#[path]` modules declared in `metal.rs`."""
    out = []
    d = root / CHILD_DIR
    files = sorted(d.rglob("*.rs")) if d.is_dir() else []
    for m in re.finditer(r'#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]', text):
        files.append((root / METAL).parent / m.group(1))
    for f in files:
        if f.parent == d and f.stem in generated:
            continue
        if True:
            text = f.read_text(encoding="utf-8")
            mk, _ = mask_source(text)
            out.append(references(mk, text, 0, len(text)))
    return out


def git_show(root, rev, path):
    return subprocess.run(["git", "-C", str(root), "show", f"{rev}:{path}"], check=True,
                          capture_output=True, text=True).stdout


def build_plan(root, text):
    plan = Plan(root, text, old_children_refs(root, set(MODULES), text))
    plan.route()
    return plan, emit(plan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", action="store_true", help="print the plan")
    mode.add_argument("--check", action="store_true", help="verify the plan (no writes)")
    mode.add_argument("--apply", action="store_true", help="verify, then write the split")
    ap.add_argument("--root", default=".", help="repository root (default: .)")
    ap.add_argument("--from", dest="rev", help="plan from REV's metal.rs (with --check: compare the tree)")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if args.rev:
        text = git_show(root, args.rev, METAL)
    else:
        text = (root / METAL).read_text(encoding="utf-8")
        for name in MODULES:
            if (root / CHILD_DIR / f"{name}.rs").exists():
                sys.exit(f"{CHILD_DIR}/{name}.rs exists: already split (use --check --from REV)")
    plan, em = build_plan(root, text)
    fails = prove(plan, em)
    patches, patch_fails = formal_patches(root, em, args.rev if args.check else None)
    fails += patch_fails
    if args.report:
        report(plan, em)
    if args.rev and args.check:
        for path, want in sorted(em.files.items()):
            have = (root / path).read_text(encoding="utf-8") if (root / path).exists() else None
            if have != want:
                fails.append(f"tree differs from the plan of {args.rev}: {path}")
        for path, want in patches.items():
            if (root / path).read_text(encoding="utf-8") != want:
                fails.append(f"tree differs from the plan of {args.rev}: {path}")
    if fails:
        print("FAIL", file=sys.stderr)
        for f in fails:
            print("  " + f, file=sys.stderr)
        return 1
    if args.apply:
        for path, text in em.files.items():
            (root / path).write_text(text, encoding="utf-8")
        for path, text in patches.items():
            (root / path).write_text(text, encoding="utf-8")
    if args.check or args.apply:
        print(f"OK: {len(plan.units)} units conserved, {len(em.files) - 1} children, 0 cycles, "
              f"{len(em.vis_new)} new pub(super), 0 new pub(crate)")
    return 0


def metal_parts_block(em):
    parts = [METAL] + sorted(p for p in em.files if p != METAL and not p.endswith(f"/{TESTS}.rs"))
    return ("# `metal.rs` and the modules scripts/refactor/split_metal_rs.py moved out of it.\n"
            "METAL_PARTS = [\n" + "".join(f'    "{p}",\n' for p in parts) + "]\n\n\n"
            "def read_metal(root):\n"
            '    return "\\n".join(open(f"{root}/{p}", encoding="utf-8").read() for p in METAL_PARTS)\n\n\n')


# (script, helper anchor, [(old, new), ...]): the helper block goes before the
# anchor line; each `old` must occur once. A script that lacks an anchor or an
# `old` fails the run before anything is written.
FORMAL_EDITS = [
    ("scripts/formal/ordinary_fast_v4/check.py", "def load_sources(root):", [
        ("return {k: read_text(os.path.join(root, rel)) for k, rel in REQUIRED_FILES.items()}",
         "return {k: read_metal(root) if k == \"metal\" else read_text(os.path.join(root, rel))\n"
         "            for k, rel in REQUIRED_FILES.items()}"),
    ]),
    ("scripts/formal/ordinary_flat_v5/check.py", "def read_text(path: str) -> str:", [
        ("sources = {k: read_text(p) for k, p in paths.items()}",
         "sources = {k: read_metal(repo) if k == \"metal\" else read_text(p) for k, p in paths.items()}"),
    ]),
    ("scripts/formal/pending_offlock_v2/check.py", "def read_code(root: Path, key: str) -> str:", [
        ('    return strip_rust_comments(p.read_text(encoding="utf-8"))\n',
         '    return strip_rust_comments(read_metal(root) if key == "metal" else p.read_text(encoding="utf-8"))\n'),
        ("    for rel in REL_FILES.values():\n        dst = scratch / rel",
         "    for rel in [*REL_FILES.values(), *METAL_PARTS[1:]]:\n        dst = scratch / rel"),
        ("        dst = scratch / REL_FILES[file_key]\n",
         "        dst = scratch / REL_FILES[file_key]\n"
         "        if file_key == \"metal\":\n"
         "            dst = next(scratch / p for p in METAL_PARTS if target in (scratch / p).read_text(encoding=\"utf-8\"))\n"),
    ]),
    ("scripts/formal/plan_pso_depth_fast/check.py", "PIPELINES_RS = REPO /", [
        ('    metal = METAL_RS.read_text(encoding="utf-8")\n', "    metal = read_metal(REPO)\n"),
    ]),
    ("scripts/formal/tbdr_depth_uav_scope/check.py", "PURE_FAST_RS = REPO /", [
        ('        "metal": METAL_RS.read_text(),\n', '        "metal": read_metal(REPO),\n'),
    ]),
]
BINDING = re.compile(r'\("crates/victory-gpu/src/backend/metal\.rs",\s*("(?:[^"\\\\]|\\\\.)*")\)')


def formal_patches(root, em, rev):
    """Point the formal checks that read `metal.rs` at the split files.

    Returns the patched texts and the problems; a problem fails the run."""
    import ast
    out = {}
    problems = []
    for path in FORMAL_SCRIPTS:
        try:
            text = git_show(root, rev, path) if rev else (root / path).read_text(encoding="utf-8")
        except (OSError, subprocess.CalledProcessError):
            problems.append(f"{path}: missing")
            continue
        new = text
        for script, anchor, edits in FORMAL_EDITS:
            if script != path:
                continue
            missing = [a for a in [anchor, *(old for old, _ in edits)] if new.count(a) != 1]
            if missing:
                problems.append(f"{path}: formal anchor not found exactly once: {missing[0]!r}")
                break
            line = new.rindex("\n", 0, new.index(anchor)) + 1
            new = new[:line] + metal_parts_block(em) + new[line:]
            for old, rep in edits:
                new = new.replace(old, rep, 1)

        def rebind(m):
            anchor = ast.literal_eval(m.group(1))
            homes = [p for p, t in em.files.items() if anchor in t]
            if len(homes) != 1:
                problems.append(f"{path}: binding {anchor!r} found in {len(homes)} files")
                return m.group(0)
            return f'("{homes[0]}", {m.group(1)})'
        new = BINDING.sub(rebind, new)
        if new != text:
            out[path] = new
    return out, problems


if __name__ == "__main__":
    sys.exit(main())
