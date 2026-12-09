#!/usr/bin/env python3
"""Split `crates/victory-shader/src/emit/lower.rs` by a pure move of `impl Lower` methods.

Only methods of the main `impl<'a> Lower<'a>` block move. Free functions, types, consts and
statics stay in `lower.rs`, where every child module reads them without any visibility change.
Each moved method goes to a child module `lower/<name>.rs` chosen by method name (`ROUTES`);
a method no route names stays in `lower.rs`, so a branch that adds or renames methods still
splits. A method keeps its text; the mover changes three things only:

* `super::` paths in a moved method gain one `super::` (the method sits one module deeper);
* a moved method called from outside its new module gets `pub(super)`, and only then;
* `lower.rs` gains the `mod` lines, `lib.rs` the new `DXIL_SOURCES` paths, and
  `xtask/src/policy.rs` loses the `lower.rs` size exemption and its test.

Before writing, the mover proves the move conserves every item: the methods of the new files,
with the three changes undone, are the original methods, each once, in their original order.

    split_lower_rs.py --apply  [--root R]   write the split
    split_lower_rs.py --check  [--root R]   plan and verify without writing (exit 1 on a problem)
    split_lower_rs.py --report [--root R]   per-file bytes, cross-module calls, visibility diff
"""

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path

LOWER = "crates/victory-shader/src/emit/lower.rs"
CHILD_DIR = "crates/victory-shader/src/emit/lower"
LIB = "crates/victory-shader/src/lib.rs"
POLICY = "xtask/src/policy.rs"
LIMIT = 512 * 1024

FORMAL = "scripts/formal"


def formal_pins(root):
    """String literals of the `scripts/formal` scripts that read `lower.rs`: text they may look
    up or mutate there. A literal with regex escapes also counts as a pattern."""
    pins = []
    for f in sorted((root / FORMAL).rglob("*.py")):
        src = f.read_text()
        if "emit/lower.rs" not in src:
            continue
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                lit = node.value
                if len(lit.strip()) >= 8 and "emit/lower" not in lit:
                    pins.append((lit, f.relative_to(root)))
    return pins


def pinned_in(text, lit):
    if lit in text:
        return True
    if len(lit) >= 20 and re.search(r"\\[(\[.]", lit):
        try:
            return re.search(lit, text) is not None
        except re.error:
            return False
    return False


# Child modules of `lower`, each with its doc line and the methods it takes, by name. A name
# no route lists, or one whose text a formal script reads (`formal_pins`), stays in `lower.rs`, as do the hubs most modules call (operand reads, writes,
# guards, `inst` and the VALU dispatch `valu_op`), so the cut crosses few call edges.
ROUTES = {
    "program": (
        "The program as a whole: building the emitter, the block walk, inputs and exports.",
        [
            "with_lanes", "code_table_start", "code_dword", "runs_at_entry", "run", "exported_out",
            "has_done_export", "next_done", "finish_wave_schedule", "per_lane_exchange_fits",
            "inputs", "input", "one_dimensional", "discarded_at_done", "export", "emit_indices",
            "unnamed_row",
        ],
    ),
    "cross_lane": (
        "Code that depends on the lane layout: whole-wave sections, lane masks as data, wave\n"
        "//! tickets, mesh lanes and LDS.",
        [
            "section_inst", "shape", "active_f64_sum", "add_halves", "half_sum_here", "half_sum",
            "mask_dword", "atom", "wave_base", "take_wave_ticket", "scc_some", "wave_wide",
            "lane_bit", "mask_bit", "mesh_prologue", "mesh_first_lane", "source_lane_active",
            "lds_start", "first_thread_init", "ds", "lds_float_min_max", "lds_float_pick",
        ],
    ),
    "memory": (
        "Title memory by address, buffer loads and stores, format conversion and vertex fetch.",
        [
            "flat", "memory", "memory_view", "memory_page", "memory_entry", "memory_entry_view",
            "memory_handle", "on_next_page", "memory_tail", "memory_dword", "memory_load",
            "memory_load_from", "memory_near", "memory_near_view", "memory_joined",
            "memory_near_words", "look_before", "memory_flat", "format_load", "norm_quotient",
            "exact_norm", "d16_channels", "built_bounds", "buffer", "vertex_fetch",
        ],
    ),
    "descriptors": (
        "User data, scalar loads and descriptors: which view a descriptor names and its handle.",
        [
            "user", "host_word", "user_at", "computed_with", "view_address", "view_address_at",
            "scalar_memory", "smem", "descriptor_data", "load_reads_only_word",
            "width_bits_or_null_test", "descriptor_words", "code_smem", "table_image_kind",
            "handle", "title_heap_handle", "computed_heap_index", "descriptor_phi", "slot_stride",
            "integer_view", "slot_word", "lane_heap_index", "fetched_index",
        ],
    ),
    "alu": (
        "Vector ALU forms: VALU wrappers, DPP, 64-bit, 16-bit and packed math.",
        [
            "round_half", "f16_nearest", "scc_in", "valu", "dpp", "f64_to_f32_bits",
            "f32_to_f64_bits", "f64_bits_to_f32_bits", "valu16", "valu16_op", "cvt_norm16",
            "packed16",
        ],
    ),
    "interp_sample": (
        "Attribute interpolation and image sampling.",
        [
            "interp", "per_vertex", "interpolated", "eval_channel", "vertex_input", "low_half",
            "image_with_sampler", "sample_quad_shape", "console_quad", "compute_sample",
            "cube_direction",
        ],
    ),
    "control": (
        "Control flow: exits, loop limits, branch edges and the constants a path proves.",
        [
            "exit", "limit_leaves_by_exit", "enter_loop", "two_back_edges", "count_iteration",
            "abort_block", "edge", "dead_on_edge", "touches", "can_be", "known_atom", "konst",
            "konst_operand", "compared",
        ],
    ),
}

ANCHOR = "\ntype Why = &'static str;\n"
IMPL_HEAD = "impl<'a> Lower<'a> {"



# ---- lexing -------------------------------------------------------------------------------

TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<line>//[^\n]*)
  | (?P<block>/\*)
  | (?P<raw>b?r(?P<hashes>\#*)")
  | (?P<str>b?"(?:[^"\\]|\\.)*")
  | (?P<char>b?'(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.))')
  | (?P<life>'[A-Za-z_][A-Za-z0-9_]*)
  | (?P<ident>r\#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>[0-9][0-9A-Za-z_]*(?:\.[0-9][0-9A-Za-z_]*)?)
  | (?P<punct>::|.)
    """,
    re.X | re.S,
)


def lex(text):
    """(kind, start, end) over all of `text`: ws, comment, str, char, life, ident, num, punct."""
    out, i, n = [], 0, len(text)
    while i < n:
        m = TOKEN.match(text, i)
        kind = m.lastgroup
        if kind == "hashes":
            kind = "raw"
        if kind == "block":
            depth, j = 1, i + 2
            while depth:
                if j >= n:
                    raise SystemExit(f"unterminated block comment at {i}")
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(("comment", i, j))
            i = j
            continue
        if kind == "raw":
            close = '"' + m.group("hashes")
            j = text.find(close, m.end())
            if j < 0:
                raise SystemExit(f"unterminated raw string at {i}")
            out.append(("str", i, j + len(close)))
            i = j + len(close)
            continue
        if kind == "line":
            kind = "comment"
        out.append((kind, i, m.end()))
        i = m.end()
    return out


def code(tokens):
    return [t for t in tokens if t[0] not in ("ws", "comment")]


# ---- parsing ------------------------------------------------------------------------------


class Item:
    """One item of the main impl block: its full text (leading comments, attributes and the
    blank lines before it included) and, for a method, its name."""

    def __init__(self, text, name):
        self.text, self.name = text, name


def main_impl(text, tokens):
    """(start of the body, end of the body) of `impl<'a> Lower<'a> {` at the top level."""
    c = code(tokens)
    depth = 0
    for k, (kind, s, e) in enumerate(c):
        tok = text[s:e]
        if tok in "{([":
            depth += 1
        elif tok in "})]":
            depth -= 1
        elif depth == 0 and tok == "impl":
            head = "".join(text[x[1]:x[2]] for x in c[k:k + 9])
            if head.startswith("impl<'a>Lower<'a>{"):
                open_k = k + 8
                assert text[c[open_k][1]:c[open_k][2]] == "{"
                d = 0
                for kind2, s2, e2 in c[open_k:]:
                    t2 = text[s2:e2]
                    if t2 in "{([":
                        d += 1
                    elif t2 in "})]":
                        d -= 1
                        if d == 0:
                            return c[open_k][2], s2
    raise SystemExit("no top-level `impl<'a> Lower<'a> {` in lower.rs")


def split_items(text, tokens, body_start, body_end):
    """The items of the impl body. Each starts right after the previous item's end (so it
    carries its blank lines, comments and attributes) and ends at its closing `}` or `;`."""
    items, depth, start, name, seen_fn = [], 0, body_start, None, False
    pending_name = False
    for kind, s, e in tokens:
        if s < body_start or e > body_end or kind in ("ws", "comment"):
            continue
        tok = text[s:e]
        if pending_name:
            name, pending_name = tok, False
        if depth == 0 and tok == "fn" and not seen_fn:
            seen_fn, pending_name = True, True
        if tok in "{([":
            depth += 1
        elif tok in "})]":
            depth -= 1
            if depth == 0 and tok == "}" and seen_fn:
                items.append(Item(text[start:e], name))
                start, name, seen_fn = e, None, False
        elif tok == ";" and depth == 0:
            items.append(Item(text[start:e], name if seen_fn else None))
            start, name, seen_fn = e, None, False
    tail = text[start:body_end]
    if code(lex(tail)):
        raise SystemExit("impl body ends with an unfinished item")
    return items, tail


MOD_DECL = re.compile(r'(?:#\[path = "([^"]+)"\]\s*)?(?:pub(?:\([^)]*\))?\s+)?mod (\w+);')


def subtree_files(path, text):
    """The files of the modules under `path` (its `mod x;` lines, `#[path]` honoured)."""
    out = []
    own_dir = path.parent if path.name == "mod.rs" else path.with_suffix("")
    for m in MOD_DECL.finditer(strip_comments(text)):
        child = path.parent / m.group(1) if m.group(1) else own_dir / f"{m.group(2)}.rs"
        if child.exists():
            out.append(child)
            out += subtree_files(child, child.read_text())
    return out


def strip_comments(text):
    return "".join(" " if k == "comment" else text[s:e] for k, s, e in lex(text))


def references(text, names):
    """Method names of `names` that `text` reaches as a method: `.n(`, `.n::<`, `Self::n`,
    `Lower::n` (a call or a path to the method). Name-based, so it over-counts a name that
    another type's method shares, never under-counts."""
    c = [text[s:e] for k, s, e in lex(text) if k not in ("ws", "comment", "str", "char")]
    found = set()
    for k in range(1, len(c)):
        n = c[k]
        if n not in names:
            continue
        prev = c[k - 1]
        nxt = c[k + 1] if k + 1 < len(c) else ""
        if prev == "." and nxt in ("(", "::"):
            found.add(n)
        elif prev == "::" and k >= 2 and c[k - 2] in ("Self", "Lower"):
            found.add(n)
    return found


# ---- the plan -----------------------------------------------------------------------------


def deepen(text):
    """`super::` at a path start becomes `super::super::` (code and comments, not strings)."""
    out = []
    toks = lex(text)
    for k, (kind, s, e) in enumerate(toks):
        piece = text[s:e]
        if kind == "comment":
            piece = re.sub(r"(?<![\w:])super::", "super::super::", piece)
        elif kind == "ident" and piece == "super":
            prev = next((text[a:b] for kd, a, b in reversed(toks[:k]) if kd not in ("ws", "comment")), "")
            if prev != "::":
                piece = "super::super"
        out.append(piece)
    return "".join(out)


def shallow(text):
    """The inverse of `deepen`."""
    out = []
    toks = lex(text)
    skip = 0
    for k, (kind, s, e) in enumerate(toks):
        if skip:
            skip -= 1
            continue
        piece = text[s:e]
        if kind == "comment":
            piece = re.sub(r"(?<![\w:])super::super::", "super::", piece)
        elif kind == "ident" and piece == "super":
            if k + 2 < len(toks) and text[toks[k + 1][1]:toks[k + 1][2]] == "::" \
                    and text[toks[k + 2][1]:toks[k + 2][2]] == "super":
                skip = 2
        out.append(piece)
    return "".join(out)


def nested_super(text):
    return re.search(r"(?<![\w:])super::super", text) is not None


def publish(item_text):
    """Adds `pub(super) ` before the item's `fn`."""
    m = re.search(r"(?m)^(    )((?:const |unsafe |async )*fn )", item_text)
    assert m and "pub" not in item_text[m.start():m.start(2)], item_text[:200]
    return item_text[:m.start(2)] + "pub(super) " + item_text[m.start(2):]


def unpublish(item_text):
    return re.sub(r"(?m)^(    )pub\(super\) ((?:const |unsafe |async )*fn )", r"\1\2", item_text, count=1)


class Plan:
    pass


def plan(root):
    pl = Plan()
    pl.root = root
    lp = root / LOWER
    pl.lower = lp.read_text()
    toks = lex(pl.lower)
    pl.bs, pl.be = main_impl(pl.lower, toks)
    pl.items, pl.tail = split_items(pl.lower, toks, pl.bs, pl.be)
    names = [i.name for i in pl.items]
    if None in names:
        raise SystemExit("the impl block holds an item that is not a method")
    if len(set(names)) != len(names):
        raise SystemExit("a method name repeats in the impl block")
    route = {}
    for mod, (_, methods) in ROUTES.items():
        for n in methods:
            if n in route:
                raise SystemExit(f"{n} routed twice")
            route[n] = mod
    pl.missing = sorted(set(route) - set(names))
    pl.pins = [(lit, f) for lit, f in formal_pins(root) if pinned_in(pl.lower, lit)]
    # A literal found in one method only is a lookup anchor: that method stays. A literal found
    # in several only has to stay findable in lower.rs, which `verify` checks.
    pl.pinned = {}
    for lit, f in pl.pins:
        hits = [i.name for i in pl.items if pinned_in(i.text, lit)]
        if len(hits) == 1 and hits[0] in route:
            pl.pinned.setdefault(hits[0], set()).add(str(f))
    for n in pl.pinned:
        del route[n]
    pl.home = {n: route.get(n, None) for n in names}  # None: stays in lower.rs
    # Methods each method reaches, and who outside the impl block reaches them.
    nameset = set(names)
    pl.calls = {i.name: references(i.text, nameset) - {i.name} for i in pl.items}
    outside = pl.lower[:pl.bs] + pl.lower[pl.be:]
    pl.ext = {}
    for n in references(outside, nameset):
        pl.ext.setdefault(n, set()).add("lower.rs")
    for f in subtree_files(lp, pl.lower):
        for n in references(f.read_text(), nameset):
            pl.ext.setdefault(n, set()).add(str(f.relative_to(root)))
    # A moved method needs `pub(super)` when anything outside its module reaches it.
    pl.public = set()
    for n in names:
        mod = pl.home[n]
        if mod is None:
            continue
        if n in pl.ext or any(pl.home[m] != mod for m in names if n in pl.calls[m]):
            pl.public.add(n)
    return pl


def render(pl):
    """{path: new text} of every file the split writes."""
    out = {}
    kept = [i.text for i in pl.items if pl.home[i.name] is None]
    lower = pl.lower[:pl.bs] + "".join(kept) + pl.tail + pl.lower[pl.be:]
    if lower.count(ANCHOR) != 1:
        raise SystemExit("lower.rs: the `type Why` anchor is not there once")
    mods = "".join(f"mod {m};\n" for m in ROUTES)
    lower = lower.replace(ANCHOR, "\n" + mods + ANCHOR, 1)
    out[LOWER] = lower
    for mod, (doc, _) in ROUTES.items():
        body = []
        for i in pl.items:
            if pl.home[i.name] != mod:
                continue
            t = deepen(i.text)
            if not body:
                t = "\n" + t.lstrip("\n")  # no blank line right after the impl's `{`
            body.append(publish(t) if i.name in pl.public else t)
        text = f"//! {doc}\n\nuse super::*;\n\n{IMPL_HEAD}" + "".join(body) + "\n}\n"
        out[f"{CHILD_DIR}/{mod}.rs"] = text
    lib = (pl.root / LIB).read_text()
    entry = '    "emit/lower.rs",\n'
    if lib.count(entry) != 1:
        raise SystemExit("lib.rs: `\"emit/lower.rs\",` is not in DXIL_SOURCES once")
    added = "".join(f'    "emit/lower/{m}.rs",\n' for m in sorted(ROUTES))
    out[LIB] = lib.replace(entry, entry + added, 1)
    out[POLICY] = unexempt((pl.root / POLICY).read_text())
    return out


POLICY_ARM = re.compile(
    r"    let size_limit = match path \{\n"
    r"        // The unified RDNA2 shader lowering source exceeds the default size limit\.\n"
    r'        "crates/victory-shader/src/emit/lower\.rs" => \d+ \* 1024,\n'
    r"        _ => MAX_FILE_SIZE,\n"
    r"    \};\n"
)
POLICY_TEST = re.compile(
    r"\n    #\[test\]\n    fn shader_lowering_has_a_larger_size_limit_and_still_rejects_binary_data\(\) \{\n"
    r"(?:        [^\n]*\n|\n)*?    \}\n"
)


def unexempt(text):
    text, n = POLICY_ARM.subn("    let size_limit = MAX_FILE_SIZE;\n", text)
    if n != 1:
        raise SystemExit("policy.rs: the lower.rs size arm is not there once")
    text, n = POLICY_TEST.subn("", text)
    if n != 1:
        raise SystemExit("policy.rs: the lower.rs size test is not there once")
    return text


# ---- verification -------------------------------------------------------------------------


def verify(pl, out):
    """Problems with the rendered split; empty when it is a pure move."""
    problems = []
    if any(nested_super(i.text) for i in pl.items if pl.home[i.name]):
        problems.append("a moved method already says `super::super`; `shallow` would not undo it")
    # 1. Conservation: undo the move and get lower.rs back, byte for byte.
    lower = out[LOWER]
    mods = "".join(f"mod {m};\n" for m in ROUTES)
    lower = lower.replace("\n" + mods + ANCHOR, ANCHOR, 1)
    ltoks = lex(lower)
    bs, be = main_impl(lower, ltoks)
    got, tail = split_items(lower, ltoks, bs, be)
    seen = {i.name: i.text for i in got}
    for mod in ROUTES:
        text = out[f"{CHILD_DIR}/{mod}.rs"]
        ctoks = lex(text)
        cbs, cbe = main_impl(text, ctoks)
        citems, ctail = split_items(text, ctoks, cbs, cbe)
        if ctail != "\n":
            problems.append(f"{mod}.rs: unexpected text after its last method")
        orig = {i.name: i.text for i in pl.items}
        for k, i in enumerate(citems):
            if k == 0 and i.name in orig:
                lead = orig[i.name][: len(orig[i.name]) - len(orig[i.name].lstrip("\n"))]
                i.text = lead + i.text.lstrip("\n")
            if i.name in seen:
                problems.append(f"{i.name}: twice")
            if pl.home.get(i.name) != mod:
                problems.append(f"{i.name}: in {mod}.rs but routed elsewhere")
            t = shallow(i.text)
            if i.name in pl.public:
                t = unpublish(t)
            seen[i.name] = t
    if len(seen) != len(pl.items):
        problems.append(f"{len(pl.items)} methods before, {len(seen)} after")
    rebuilt = lower[:bs] + "".join(seen.get(i.name, "") for i in pl.items) + tail + lower[be:]
    if rebuilt != pl.lower:
        problems.append("undoing the move does not give lower.rs back")
    # 2. Token conservation: the tokens after the move are the tokens before, plus exactly the
    #    added visibility, the deeper `super::` paths, the `mod` lines and each child's header.
    def tokens(text):
        return Counter(text[s:e] for k, s, e in lex(text) if k not in ("ws", "comment"))
    before, after = tokens(pl.lower), Counter()
    for path, text in out.items():
        if path not in (LIB, POLICY):
            after += tokens(text)
    added = Counter()
    for _ in pl.public:
        added += tokens("pub(super)")
    for m in ROUTES:
        added += tokens(f"mod {m};") + tokens(f"use super::*; {IMPL_HEAD} }}")
    for i in pl.items:
        if pl.home[i.name]:
            added += tokens(deepen(i.text)) - tokens(i.text)
    if after - before != added or before - after:
        problems.append(f"tokens: +{dict(after - before - added)} -{dict(before - after)}")
    # 3. Size limit, and the text the formal scripts read from lower.rs.
    for path, text in out.items():
        if len(text.encode()) >= LIMIT:
            problems.append(f"{path}: {len(text.encode())} bytes, limit {LIMIT}")
    for lit, f in pl.pins:
        if not pinned_in(out[LOWER], lit):
            problems.append(f"{f} reads text that left lower.rs: {lit[:60]!r}")
    for path in out:
        if path.startswith(CHILD_DIR + "/") and (pl.root / path).exists():
            problems.append(f"{path} exists already")
    return problems


# ---- report -------------------------------------------------------------------------------


FIELD_WRITE = re.compile(
    r"self\.(\w+)(?:\.\w+|\[[^\]]*\])*\s*(?:[-+*/|&^]?=(?!=)|\.(?:insert|push|push_str|extend|remove|"
    r"entry|clear|take|retain|pop|truncate|append|get_mut|drain|swap|replace|or_insert\w*|"
    r"sort\w*|dedup)\b)"
)


def report(pl, out):
    print("== bytes")
    for path in [LOWER] + [f"{CHILD_DIR}/{m}.rs" for m in ROUTES]:
        old = len(pl.lower.encode()) if path == LOWER else 0
        print(f"  {path:58s} {len(out[path].encode()):8d}  (was {old})")
    mod_of = {n: (pl.home[n] or "lower") for n in pl.home}
    print("== methods per module")
    for m in ["lower"] + list(ROUTES):
        print(f"  {m:14s} {sum(1 for n in mod_of if mod_of[n] == m):4d}")
    edges = {}
    for a, cs in pl.calls.items():
        for b in cs:
            if mod_of[a] != mod_of[b]:
                edges[(mod_of[a], mod_of[b])] = edges.get((mod_of[a], mod_of[b]), 0) + 1
    def total(pred):
        return sum(v for (a, b), v in edges.items() if pred(a, b))
    print("== cross-module method edges (caller -> callee, distinct method pairs)")
    print(f"  child -> other child  {total(lambda a, b: a != 'lower' and b != 'lower')}")
    print(f"  lower -> child        {total(lambda a, b: a == 'lower')}")
    print(f"  child -> lower        {total(lambda a, b: b == 'lower')}  (no visibility needed)")
    for (a, b), v in sorted(edges.items()):
        if a != "lower" and b != "lower":
            print(f"    {a} -> {b}: {v}")
    print(f"== visibility: +{len(pl.public)} pub(super), +0 pub, +0 pub(crate)")
    for m in ROUTES:
        ns = [n for n in pl.home if pl.home[n] == m and n in pl.public]
        for n in ns:
            why = sorted({mod_of[c] for c in pl.calls if n in pl.calls[c] and mod_of[c] != m})
            why += sorted(pl.ext.get(n, ()))
            print(f"  {m}::{n:26s} <- {', '.join(why)}")
    print("== Lower fields each module writes (heuristic: assignment or mutating call on self.f)")
    writers = {}
    for i in pl.items:
        for f in set(FIELD_WRITE.findall(i.text)):
            writers.setdefault(f, set()).add(mod_of[i.name])
    for m in ["lower"] + list(ROUTES):
        own = sorted(f for f, ms in writers.items() if m in ms)
        print(f"  {m:14s} {len(own):3d}  {' '.join(own)}")
    shared = sorted(f for f, ms in writers.items() if len(ms - {"lower"}) > 1)
    print(f"  fields written by two or more child modules: {len(shared)}  {' '.join(shared)}")
    for n, fs in sorted(pl.pinned.items()):
        print(f"== {n} stays in lower.rs: {', '.join(sorted(fs))} reads its text")
    if pl.missing:
        print(f"== routed names not in this lower.rs (left out): {' '.join(pl.missing)}")
    unrouted = [n for n in pl.home if pl.home[n] is None]
    print(f"== {len(unrouted)} methods stay in lower.rs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--apply", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    a = ap.parse_args()
    root = a.root.resolve()
    if all((root / CHILD_DIR / f"{m}.rs").exists() for m in ROUTES):
        if not a.check:
            print("already split")
            return 0
        lower = (root / LOWER).read_text()
        ok = all(f"\nmod {m};\n" in lower for m in ROUTES) and all(
            len((root / p).read_bytes()) < LIMIT for p in [LOWER] + [f"{CHILD_DIR}/{m}.rs" for m in ROUTES])
        print("already split" + ("" if ok else ": but a mod line is missing or a file is over the limit"))
        return 0 if ok else 1
    pl = plan(root)
    out = render(pl)
    problems = verify(pl, out)
    if a.report:
        report(pl, out)
    for p in problems:
        print("problem:", p, file=sys.stderr)
    if problems:
        return 1
    if a.apply:
        for path, text in out.items():
            (root / path).write_text(text)
        print(f"split lower.rs: {len(pl.items) - sum(1 for n in pl.home if pl.home[n] is None)} of "
              f"{len(pl.items)} methods into {len(ROUTES)} modules, +{len(pl.public)} pub(super)")
    elif a.check:
        print(f"ok: the split is a pure move (+{len(pl.public)} pub(super))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
