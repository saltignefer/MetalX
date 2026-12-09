#!/usr/bin/env python3
"""Remove the reads of a dead default-on VICTORY_* lever (AST codemod).

    scripts/lint/dead_flag.py VICTORY_FIRST_HALF            # dry run: the reads it would rewrite
    scripts/lint/dead_flag.py VICTORY_FIRST_HALF --apply    # rewrite in place

Only a flag the registry (crates/victory-flags/src/lib.rs) builds with
`dead(..)` (OffBranch::Dead) is accepted. The codemod (.ast-grep/codemods/
dead-default-on.yml) turns `std::env::var_os(FLAG).is_none_or(|v| v != "0")`
into `true` (`false` under `!`) and replaces an `if` on it with its block. It does not touch
other mentions of the name: a shader translation switch keeps its entry in
`TRANSLATION_SWITCHES` until the owner drops it (that re-keys every shader
cache), and the registry entry goes with the last read. The script lists
those mentions after the rewrite.

Python 3.9 compatible.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from ast_grep_gate import find_ast_grep

ROOT = Path(__file__).resolve().parents[2]
CODEMOD = ROOT / ".ast-grep/codemods/dead-default-on.yml"
REGISTRY = ROOT / "crates/victory-flags/src/lib.rs"
TIMEOUT_S = 120


def dead_flags(registry_text):
    """Names the registry builds with `dead(..)` (OffBranch::Dead). `dead_hashed`
    names re-key the shader cache and `live` ones are set by runs: not these."""
    return set(re.findall(r'^\s*dead\("(VICTORY_[A-Z0-9_]+)"\),', registry_text, re.M))


def rules_for(flag):
    if not re.fullmatch(r"VICTORY_[A-Z0-9_]+", flag):
        raise ValueError(f"not a VICTORY_* name: {flag!r}")
    return CODEMOD.read_text().replace("__FLAG__", flag)


def scan(ast_grep, rules, paths, apply):
    args = [ast_grep, "scan", "--inline-rules", rules]
    args += ["-U"] if apply else ["--json=stream"]
    result = subprocess.run(args + paths, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT_S)
    if result.returncode not in (0, 1):
        raise RuntimeError(f"ast-grep failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("flag")
    parser.add_argument("--apply", action="store_true", help="rewrite the files (default: dry run)")
    args = parser.parse_args(argv)

    if args.flag not in dead_flags(REGISTRY.read_text()):
        print(f"{args.flag}: not OffBranch::Dead in {REGISTRY.relative_to(ROOT)}", file=sys.stderr)
        return 2
    ast_grep = find_ast_grep()
    if ast_grep is None:
        print("dead_flag: ast-grep is not installed", file=sys.stderr)
        return 2
    rules = rules_for(args.flag)
    paths = ["crates", "apps", "launcher"]

    hits = [json.loads(line) for line in scan(ast_grep, rules, paths, apply=False).splitlines()]
    for hit in hits:
        line = hit["range"]["start"]["line"] + 1
        after = (hit.get("replacement") or "").strip().splitlines() or [""]
        print(f"{hit['file']}:{line}: {hit['ruleId']}: {hit['text'].splitlines()[0].strip()}  ->  {after[0]}")
    if not hits:
        print(f"{args.flag}: no read in the dead form")
        return 0
    if args.apply:
        scan(ast_grep, rules, paths, apply=True)
        print(f"rewrote {len(hits)} read(s) in {len({hit['file'] for hit in hits})} file(s)")
    left = subprocess.run(
        ["git", "grep", "-n", f'"{args.flag}"', "--", "crates", "apps", "launcher"],
        cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT_S,
    ).stdout
    if left:
        print("other mentions (by hand):\n" + left.rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
