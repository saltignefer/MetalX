#!/usr/bin/env python3
"""Checks the DXIL / direct-MSL split of the translator's cache keys (W12-196).

The DXIL cache key (`victory-gpu` `shader_cache::build`) hashes `victory_shader::dxil_sources()`
only: the translator's non-test files outside `src/msl/`. That is sound only while nothing the
DXIL path compiles reaches `src/msl/` and every file left out really is the printer's or a
test's. This script proves, from the sources:

1. The module tree of `crates/victory-shader/src` (following `mod`, `#[path]`, `#[cfg(test)]`)
   reaches every `.rs` file exactly once; `src/msl/` is exactly the subtree of `mod msl`.
2. A file is a test file only when every way it is compiled is under `cfg(test)` (or a
   `cfg(all(.., test, ..))`), so no test file is in a non-test build.
3. The lists in `src/lib.rs` (`DXIL_SOURCES`, `MSL_SOURCES`, `TEST_SOURCES`) are exactly that
   partition.
4. No DXIL file (comments and string literals stripped) names the `msl` module, includes or
   `#[path]`s a file under `src/msl/`; `lib.rs` only declares it (`pub mod msl;`, no
   `#[macro_use]`). `src/msl/` exports no macro, and every `impl` item in it (attributes
   ignored) is for an unqualified struct, enum or union defined in the same file (a `type`
   alias does not count) or, in a child module file taking `use super::*;` and importing the
   name no other way, in its `src/msl/` parent's file, so no method of a DXIL type lives in
   `src/msl/`.
5. The printer hooks (`emit/printer_hook.rs` `with_compute_printer`, `with_pixel_printer`) are
   installed only from `src/msl/`, and the entry points that install them (`msl::capture`,
   `capture_fragments`, `fragment_for`, `kernel_for`, `kernel_for_program`) are called in
   `victory-gpu` only from the direct-MSL backend files, which never write the DXIL cache.
   So the printer runs only inside reprints, whose DXIL is compared and dropped.
6. In `victory-gpu`, the DXIL cache keys (`shader_cache.rs`, `pipeline/rectangle_pixel.rs`,
   the warm test's copy) hash `dxil_sources()`; the printer version hashes `sources()`.

`--mutations` copies the tree and checks that each of a set of breaking edits fails the check.
Exit 0 when all hold.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


RAW = re.compile(r'(b?r)(#*)"')
CHAR = re.compile(r"'(\\u\{[0-9a-fA-F]+\}|\\x[0-9a-fA-F]{2}|\\.|[^\\'])'")


def strip(text: str) -> str:
    """`text` with comments and string/char literal contents blanked (newlines kept)."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif (m := RAW.match(text, i)) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            close = '"' + m.group(2)
            j = text.find(close, m.end())
            j = n if j < 0 else j + len(close)
            out.append(text[i : m.end()] + re.sub(r"[^\n]", " ", text[m.end() : j - len(close)]) + close)
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            j += 1
            out.append('"' + re.sub(r"[^\n]", " ", text[i + 1 : j - 1]) + '"')
            i = j
        elif c == "'":
            m = CHAR.match(text, i)
            if m:
                out.append("' '" + " " * (m.end() - i - 3))
                i = m.end()
            else:  # a lifetime or label
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


@dataclass
class Unit:
    path: Path
    test: bool
    via: list[tuple[Path, str]] = field(default_factory=list)


ATTR = re.compile(r"#\s*\[(?P<body>(?:[^\[\]]|\[[^\[\]]*\])*)\]")
MOD = re.compile(r"(?P<attrs>(?:#\s*\[(?:[^\[\]]|\[[^\[\]]*\])*\]\s*)*)(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?P<name>\w+)\s*(?P<end>[;{])")


def cfg_is_test(attrs: str) -> bool:
    for a in ATTR.finditer(attrs):
        body = re.sub(r"\s+", "", a.group("body"))
        if body == "cfg(test)":
            return True
        m = re.fullmatch(r"cfg\(all\((.*)\)\)", body)
        if m and "test" in split_top(m.group(1)):
            return True
    return False


def split_top(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    parts.append(cur)
    return parts


def path_attr(attrs: str, raw_attrs: str) -> str | None:
    m = re.search(r'#\s*\[\s*path\s*=\s*"([^"]*)"\s*\]', raw_attrs)
    return m.group(1) if m else None


def module_tree(src: Path, errors: list[str]) -> dict[Path, Unit]:
    units: dict[Path, Unit] = {}
    todo = [(src / "lib.rs", False, (src, "crate"))]
    while todo:
        path, test, via = todo.pop()
        path = path.resolve()
        if path in units:
            flips = units[path].test and not test
            units[path].test &= test
            units[path].via.append(via)
            if flips:
                # Reached again outside tests: its children are not test-only either.
                todo.extend((p, False, v) for p, t, v in children(path, errors) if not t)
            continue
        if not path.is_file():
            errors.append(f"{via}: module file {path} missing")
            continue
        units[path] = Unit(path, test, [via])
        todo.extend((p, test or t, v) for p, t, v in children(path, errors))
    return units


def children(path: Path, errors: list[str]) -> list[tuple[Path, bool, str]]:
    raw = path.read_text()
    text = strip(raw)
    out = []
    mod_rs = path.name in ("lib.rs", "mod.rs")
    base = path.parent if mod_rs else path.parent / path.stem
    depth_at = brace_depths(text)
    for m in MOD.finditer(text):
        name, end = m.group("name"), m.group("end")
        if end == "{":
            continue
        if depth_at[m.start("name")] != 0:
            # A file module inside an inline module or item: resolution rules differ.
            errors.append(f"{path}: `mod {name};` nested in a block is not modelled")
            continue
        raw_attrs = raw[m.start("attrs") : m.end("attrs")]
        test = cfg_is_test(m.group("attrs"))
        p = path_attr(m.group("attrs"), raw_attrs)
        if p is not None:
            child = path.parent / p
        elif (base / f"{name}.rs").is_file():
            child = base / f"{name}.rs"
        else:
            child = base / name / "mod.rs"
        out.append((child, test, (path.resolve(), name)))
    return out


def brace_depths(text: str) -> list[int]:
    depth, out = 0, []
    for ch in text:
        out.append(depth)
        depth += ch == "{"
        depth -= ch == "}"
    return out


def listed(lib: str, name: str) -> list[str]:
    m = re.search(rf"{name}\s*:[^=]*=\s*(?:\w+!\s*|&)\[(.*?)\]", lib, re.S)
    if not m:
        return []
    return re.findall(r'"([^"]+\.rs)"', m.group(1))


MSL_ENTRIES = ("capture", "capture_fragments", "fragment_for", "kernel_for", "kernel_for_program")


def blank_attributes(text: str) -> str:
    """`text` (already `strip`ped) with every `#[...]` / `#![...]` blanked, newlines kept."""
    out, i = [], 0
    for m in re.finditer(r"#\s*!?\s*\[", text):
        if m.start() < i:
            continue
        depth, j = 0, m.end() - 1
        while j < len(text):
            depth += {"[": 1, "]": -1}.get(text[j], 0)
            j += 1
            if not depth:
                break
        out.append(text[i : m.start()] + re.sub(r"[^\n]", " ", text[m.start() : j]))
        i = j
    return "".join(out) + text[i:]


def impl_headers(text: str) -> list[tuple[int, str]]:
    """The `impl` items of `text` (already `strip`ped): offset and the header up to its `{`.

    An `impl` keyword starts an item when, attributes blanked, it follows the start of the
    file, `;`, `{` or `}` (optionally through `unsafe` / `default`); `impl Trait` in a type
    position follows `:`, `->`, `(`, `<`, `,`, `&` or `=` instead.
    """
    text = blank_attributes(text)
    heads = []
    for m in re.finditer(r"(?<![\w$])impl\b", text):
        before = re.sub(r"(?:\b(?:unsafe|default)\s*)+$", "", text[: m.start()].rstrip()).rstrip()
        if before and before[-1] not in ";{}":
            continue
        h = re.match(r"\s*(?:<[^{]*?>)?\s*([^{;]*?)\s*(?:\bwhere\b[^{]*)?\{", text[m.end():])
        heads.append((m.start(), h.group(1) if h else text[m.end():m.end() + 40].strip()))
    return heads


def check(root: Path) -> list[str]:
    errors: list[str] = []
    src = root / "crates/victory-shader/src"
    msl_dir = (src / "msl").resolve()
    units = module_tree(src, errors)
    files = {p.resolve() for p in src.rglob("*.rs")}
    for p in sorted(files - set(units)):
        errors.append(f"{p.relative_to(src)}: not reached by the module tree")
    for p in sorted(set(units) - files):
        errors.append(f"{p}: module outside src/")

    def rel(p: Path) -> str:
        return p.relative_to(src.resolve()).as_posix()

    in_msl = lambda p: p.is_relative_to(msl_dir)
    lib = (src / "lib.rs").resolve()
    # src/msl/ is exactly the subtree of `mod msl`: every declaration of a file agrees.
    for u in units.values():
        for parent, name in u.via:
            declared_msl = (parent == lib and name == "msl") or (parent != src and in_msl(parent))
            if declared_msl != in_msl(u.path):
                errors.append(f"{rel(u.path)}: declared as `{name}` in {parent}, across the src/msl/ boundary")

    tests = sorted(rel(u.path) for u in units.values() if u.test)
    msl = sorted(rel(u.path) for u in units.values() if not u.test and in_msl(u.path))
    dxil = sorted(rel(u.path) for u in units.values() if not u.test and not in_msl(u.path))

    lib_raw = (src / "lib.rs").read_text()
    for name, want in (("DXIL_SOURCES", dxil), ("MSL_SOURCES", msl), ("TEST_SOURCES", tests)):
        got = listed(lib_raw, name)
        if sorted(got) != want:
            errors.append(
                f"lib.rs {name} differs from the module tree: "
                f"extra {sorted(set(got) - set(want))}, missing {sorted(set(want) - set(got))}"
            )

    # 4. No DXIL file reaches msl.
    for f in dxil:
        raw = (src / f).read_text()
        text = strip(raw)
        if f == "lib.rs":
            decl = re.findall(r"(?:#\s*\[[^\]]*\]\s*)*pub\s+mod\s+msl\s*;", text)
            if len(decl) != 1 or "#" in decl[0]:
                errors.append("lib.rs: `pub mod msl;` must be declared once, with no attribute")
            text = text.replace(decl[0], " " * len(decl[0])) if decl else text
            # The source lists name msl files as data only.
            for block in re.finditer(r"MSL_SOURCES\s*:[^=]*=\s*\w+!\s*\[.*?\]", raw, re.S):
                text = text[: block.start()] + " " * (block.end() - block.start()) + text[block.end() :]
        for m in re.finditer(r"\bmsl\b", text):
            line = text.count("\n", 0, m.start()) + 1
            errors.append(f"{f}:{line}: DXIL source names `msl`")
        for m in re.finditer(r'(include(?:_str|_bytes)?!\s*\(\s*"([^"]*)"|#\s*\[\s*path\s*=\s*"([^"]*)")', raw):
            target = (src / f).parent / (m.group(2) or m.group(3))
            if target.resolve().is_relative_to(msl_dir):
                errors.append(f"{f}: includes {target.resolve().relative_to(src.resolve())}")
    for f in msl:
        text = strip((src / f).read_text())
        if re.search(r"#\s*\[\s*macro_export", text):
            errors.append(f"{f}: exports a macro")
        # A name the file defines cannot also be imported into it, so an unqualified self type
        # whose struct, enum or union is in the same file is the printer's own; a path
        # (`crate::io::Io`, `super::X`), an imported name or a `type` alias may name a DXIL type.
        own = set(re.findall(r"\b(?:struct|enum|union)\s+(\w+)", text))
        # A child module file (`#[path = "narrow.rs"] mod narrow;` in `msl/ops.rs`) that takes
        # its parent's items by `use super::*;` and names `base` in no other `use` or `type`:
        # an explicit import would shadow the glob, so `base` is then the parent's own type.
        uses = re.findall(r"\buse\b[^;]*;", text)
        parents = [parent for parent, _ in units[(src / f).resolve()].via]
        inherited = set.intersection(*(
            set(re.findall(r"\b(?:struct|enum|union)\s+(\w+)", strip(parent.read_text())))
            for parent in parents
        )) if parents and all(in_msl(parent) for parent in parents) else set()
        for pos, head in impl_headers(text):
            parts = re.split(r"\s+for\s+", head)
            self_ty = parts[-1].strip().lstrip("&").strip()
            self_ty = re.sub(r"^(?:'\w+\s+)?(?:mut\s+)?", "", self_ty)
            base = re.split(r"[<\s]", self_ty)[0]
            from_parent = (
                base in inherited
                and any(re.fullmatch(r"use\s+super\s*::\s*\*\s*;", u) for u in uses)
                and not any(re.search(rf"\b{re.escape(base)}\b", u) for u in uses)
                and not re.search(rf"\btype\s+{re.escape(base)}\b", text)
            )
            if "::" in base or (base not in own and not from_parent):
                line = text.count("\n", 0, pos) + 1
                errors.append(f"{f}:{line}: `impl {head}` is not for a type this file defines")

    # 5. Printer installation.
    for u in units.values():
        f = rel(u.path)
        if in_msl(u.path) or u.test or f == "emit/printer_hook.rs":
            continue
        if re.search(r"\bwith_(?:compute|pixel)_printer\b", strip(u.path.read_text())):
            errors.append(f"{f}: installs a printer outside src/msl/")
    allowed = {"crates/victory-gpu/src/backend/metal_direct_msl.rs"}
    entry = re.compile(r"\b(?:victory_shader::)?msl::(?:%s)\b" % "|".join(MSL_ENTRIES))
    for p in sorted((root / "crates").rglob("*.rs")):
        r = p.relative_to(root).as_posix()
        if r.startswith("crates/victory-shader/") or "tests" in Path(r).stem or "/tests/" in r:
            continue
        text = strip(p.read_text())
        if entry.search(text) and r not in allowed:
            errors.append(f"{r}: calls the direct MSL printer outside the direct-MSL backend")
    for r in allowed:
        if re.search(r"\b(?:host_shader(?:_container)?|cached(?:_kept)?|has_valid_disk_entry)\s*\(", strip((root / r).read_text())):
            errors.append(f"{r}: a printer caller touches the DXIL cache")

    # 6. Keys.
    gpu = root / "crates/victory-gpu/src"
    for r in ("shader_cache.rs", "pipeline/rectangle_pixel.rs", "pipeline/dxil_warm/tests.rs"):
        text = strip((gpu / r).read_text())
        if re.search(r"victory_shader::sources\(\)", text):
            errors.append(f"victory-gpu/{r}: a DXIL key hashes `sources()` (the printer's too)")
        if not re.search(r"victory_shader::dxil_sources\(\)", text):
            errors.append(f"victory-gpu/{r}: a DXIL key does not hash `dxil_sources()`")
    text = strip((gpu / "backend/metal_direct_msl_cache.rs").read_text())
    if not re.search(r"victory_shader::sources\(\)", text):
        errors.append("victory-gpu/backend/metal_direct_msl_cache.rs: printer version lacks `sources()`")
    return errors


MUTATIONS = [
    ("use of msl in lowering", "crates/victory-shader/src/emit/lower.rs", "\nuse crate::msl::ENTRY as _E;\n", None),
    ("call into msl from the emitter", "crates/victory-shader/src/emit/shader.rs",
     "\nfn _w12_196() -> usize { crate::msl::ENTRY.len() }\n", None),
    ("glob import of msl", "crates/victory-shader/src/emit/sampler.rs", "\nuse crate::msl::*;\n", None),
    ("aliased crate path", "crates/victory-shader/src/emit/rect.rs",
     "\nuse crate as c;\nfn _w12_196() -> usize { c::msl::ENTRY.len() }\n", None),
    ("msl file pulled into DXIL by #[path]", "crates/victory-shader/src/emit/mod.rs",
     '\n#[path = "../msl/ops.rs"]\nmod w12_196_ops;\n', None),
    ("msl file included as text", "crates/victory-shader/src/emit/wave.rs",
     '\nconst _W: &str = include_str!("../msl/mod.rs");\n', None),
    ("inherent method on a DXIL type in msl", "crates/victory-shader/src/msl/ops.rs",
     "\nimpl crate::emit::bitcode::Module { pub fn w12_196(&self) {} }\n", None),
    ("inherent method on a DXIL type named like a printer type", "crates/victory-shader/src/msl/fragment.rs",
     "\nimpl crate::io::Io { pub fn default() -> Self { unreachable!() } }\n", None),
    ("inherent method on an imported printer-named type", "crates/victory-shader/src/msl/ops.rs",
     "\nimpl Io { pub fn w12_196(&self) {} }\n", None),
    ("inherent method on a DXIL type through a type alias", "crates/victory-shader/src/msl/ops.rs",
     "\ntype DxilIo = crate::io::Io;\nimpl DxilIo { pub fn w12_196(&self) {} }\n", None),
    ("inherent method on a DXIL type behind a same-line attribute", "crates/victory-shader/src/msl/rays.rs",
     "\n#[allow(dead_code)] impl crate::io::Io { pub fn w12_196(&self) {} }\n", None),
    ("inherent method on a DXIL type behind a multi-line attribute", "crates/victory-shader/src/msl/cfg.rs",
     "\n#[cfg_attr(\n    all(),\n    allow(dead_code)\n)] impl crate::io::Io { pub fn w12_196(&self) {} }\n", None),
    ("exported macro in msl", "crates/victory-shader/src/msl/cfg.rs",
     "\n#[macro_export]\nmacro_rules! w12_196 { () => {} }\n", None),
    ("printer installed from DXIL", "crates/victory-shader/src/emit/lds.rs",
     "\nfn _w12_196() { super::printer_hook::with_compute_printer(|_, _, _, _| {}, || ()); }\n", None),
    ("test file compiled outside tests", "crates/victory-shader/src/emit/mod.rs", None,
     ("#[cfg(test)]\nmod paired_tests;", "mod paired_tests;")),
    ("DXIL file listed as the printer's", "crates/victory-shader/src/lib.rs", None,
     ('    "emit/lower/sample.rs",\n', "")),
    ("DXIL cache keyed by every source", "crates/victory-gpu/src/shader_cache.rs", None,
     ("victory_shader::dxil_sources()", "victory_shader::sources()")),
    ("DXIL cache code calling the printer", "crates/victory-gpu/src/pipeline.rs",
     "\nfn _w12_196(c: &[u8], d: &[u8]) { let _ = victory_shader::msl::kernel_for(c, d); }\n", None),
]


def mutations() -> list[str]:
    failures = []
    for name, rel, append, replace in MUTATIONS:
        with tempfile.TemporaryDirectory(dir=REPO / "target" if (REPO / "target").is_dir() else None) as tmp:
            root = Path(tmp)
            for part in ("crates/victory-shader/src", "crates/victory-gpu/src"):
                shutil.copytree(REPO / part, root / part)
            p = root / rel
            text = p.read_text()
            if append is not None:
                text += append
            else:
                old, new = replace
                if old not in text:
                    failures.append(f"mutation `{name}`: anchor not found in {rel}")
                    continue
                text = text.replace(old, new, 1)
            p.write_text(text)
            errors = check(root)
            print(f"  mutation {name!r}: {'caught' if errors else 'MISSED'}"
                  + (f" ({errors[0]})" if errors else ""))
            if not errors:
                failures.append(f"mutation `{name}` passed the check")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mutations", action="store_true", help="also check that breaking edits fail")
    ap.add_argument("--list", action="store_true", help="print the partition")
    args = ap.parse_args()
    errors = check(REPO)
    if args.list:
        src = REPO / "crates/victory-shader/src"
        units = module_tree(src, [])
        for u in sorted(units.values(), key=lambda u: u.path):
            r = u.path.relative_to(src.resolve()).as_posix()
            kind = "test" if u.test else "msl" if r.startswith("msl/") else "dxil"
            print(f"{kind:5} {r}")
    for e in errors:
        print(f"FAIL {e}")
    if not errors:
        print("ok: DXIL sources never reach src/msl/; lists match the module tree")
    if args.mutations:
        failures = mutations()
        for f in failures:
            print(f"FAIL {f}")
        errors += failures
        if not failures:
            print(f"ok: all {len(MUTATIONS)} mutations caught")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
