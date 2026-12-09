#!/usr/bin/env python3
"""Ratchet over the ast-grep rules in .ast-grep/rules (see sgconfig.yml).

The rules are warnings: what the tree held when a rule landed is the
baseline in .ast-grep/baseline.txt, one `rule<TAB>path<TAB>label<TAB>count`
line per file and label. The label is the text a rule binds to `$KEY` (the
switch name of `victory-env-adhoc`), empty for rules without one: swapping
one baselined switch read for a new one in the same file is a new finding.
This gate runs `ast-grep scan` and fails when

* a file holds more findings of a rule and label than its baseline line
  allows (new code broke the rule);
* a file holds fewer (the baseline is stale: run `--update` so it shrinks);
* a baseline line holds more than HEAD's line for the same rule, label and
  file (followed through renames), hand-edited or written by `--update`.
  Code that moves a baselined finding into another file fixes it there. A
  rule new since HEAD, or whose rule file differs from HEAD's (a widened
  pattern), brings its own baseline: its lines are recounted, not ratcheted;
* a line suppresses a rule with ast-grep's ignore comment: in `--staged`
  mode an added line, otherwise any line of a tracked or untracked file.
  A finding goes into the baseline or is fixed, never hidden.

Modes:

* `--staged` (the pre-commit hook): what is staged, not the working tree.
  The staged files (and the rules and baseline from the index) are checked
  out into a temporary directory and only they are scanned; a change to the
  rules or the baseline scans the whole index.
* no flag (scripts/macos/check.sh, CI): the whole working tree.
* `--update`: rewrite the baseline from the working tree. It refuses when a
  rule's total would grow.

Without ast-grep the gate prints how to get it and passes. Never call `sg`:
on Linux that is util-linux.

Python 3.9 compatible: the Mac runs it with /usr/bin/python3.
"""

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASELINE = ".ast-grep/baseline.txt"
RULES_DIR = ".ast-grep/rules"
CONFIG = ("sgconfig.yml", ".ast-grep/")
HEADER = (
    "# ast-grep findings the tree held when each rule landed: rule<TAB>path<TAB>label<TAB>count.\n"
    "# Written by scripts/lint/ast_grep_gate.py --update. Counts may only shrink.\n"
)
TIMEOUT_S = 60
# ast-grep's suppression comment, spelled so this file does not hold it.
SUPPRESS = "ast-grep-" + "ignore"


def fallback_dirs(home):
    """Where ast-grep lands when PATH (a GUI git client, a cleared env) misses it:
    pip --user, cargo install, Homebrew on Apple Silicon and on Intel."""
    return [home / ".local" / "bin", home / ".cargo" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]


def find_ast_grep():
    found = shutil.which("ast-grep")
    if found:
        return found
    for directory in fallback_dirs(Path.home()):
        candidate = directory / "ast-grep"
        if os.access(str(candidate), os.X_OK):
            return str(candidate)
    return None


def parse_baseline(text, legacy=False):
    """{(rule, path, label): count} from baseline text. With `legacy`, a line of
    the earlier `rule<TAB>path<TAB>count` form reads with label None (a HEAD
    from before labels)."""
    counts = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if legacy and len(parts) == 3 and parts[2].isdigit():
            counts[(parts[0], parts[1], None)] = int(parts[2])
            continue
        if len(parts) != 4 or not parts[3].isdigit():
            raise ValueError(f"{BASELINE}:{number}: expected rule<TAB>path<TAB>label<TAB>count, got {line!r}")
        counts[(parts[0], parts[1], parts[2])] = int(parts[3])
    return counts


def format_baseline(counts):
    lines = [f"{rule}\t{path}\t{label}\t{n}\n" for (rule, path, label), n in sorted(counts.items()) if n > 0]
    return HEADER + "".join(lines)


def label_of(hit):
    """What a finding is about: the text bound to `$KEY`, or the finding's own
    text for a rule with `metadata: {label: text}`, else empty."""
    bound = ((hit.get("metaVariables") or {}).get("single") or {}).get("KEY")
    if bound:
        text = bound["text"]
    elif (hit.get("metadata") or {}).get("label") == "text":
        text = hit["text"]
    else:
        return ""
    return text.replace("\t", " ").replace("\n", " ")


def compare(current, baseline, lines=None, paths=None):
    """Problems of the tree (`current`) against `baseline`, both {(rule, path, label): count};
    `lines` lists each key's finding lines for the message; `paths`, when given,
    limits the comparison to those files (the staged ones)."""
    problems = []
    for key in sorted(set(current) | set(baseline)):
        rule, path, label = key
        if paths is not None and path not in paths:
            continue
        what = f"{rule} {label}" if label else rule
        have, allowed = current.get(key, 0), baseline.get(key, 0)
        if have > allowed:
            where = ", ".join(str(n) for n in (lines or {}).get(key, []))
            problems.append(
                f"{path}: {have - allowed} new {what} finding(s) ({have} > baseline {allowed})"
                + (f"; lines {where}" if where else "")
            )
        elif have < allowed:
            problems.append(
                f"{path}: {what} baseline is stale ({have} < {allowed}); "
                "run scripts/lint/ast_grep_gate.py --update"
            )
    return problems


def growth(baseline, head, head_rules, renamed=None):
    """Baseline lines above HEAD's line for the same rule, file and label.
    `head_rules`: ids of the rules as at HEAD (any other brings its baseline);
    `renamed`: {path now: path at HEAD}."""
    problems = []
    renamed = renamed or {}
    per_file = collections.Counter()
    for (rule, path, label), n in sorted(baseline.items()):
        if rule not in head_rules:
            continue
        old = renamed.get(path, path)
        if (rule, old, None) in head:  # HEAD's baseline predates labels: per file
            per_file[(rule, path, old)] += n
            continue
        before = head.get((rule, old, label), 0)
        if n > before:
            what = f"{rule} {label}" if label else rule
            problems.append(f"{BASELINE}: {path}: {what} grew from {before} to {n} findings")
    for (rule, path, old), n in sorted(per_file.items()):
        if n > head[(rule, old, None)]:
            problems.append(f"{BASELINE}: {path}: {rule} grew from {head[(rule, old, None)]} to {n} findings")
    return problems


def scan(ast_grep, root, paths=None):
    """{(rule, path): count} and the finding lines per key, for `paths` (all when None)."""
    result = subprocess.run(
        [ast_grep, "scan", "--json=stream", "--include-metadata", *(paths or [])],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    if result.returncode not in (0, 1) or (result.returncode and not result.stdout):
        raise RuntimeError(f"ast-grep scan failed ({result.returncode}): {result.stderr.strip()}")
    counts = collections.Counter()
    lines = collections.defaultdict(list)
    for raw in result.stdout.splitlines():
        hit = json.loads(raw)
        key = (hit["ruleId"], hit["file"], label_of(hit))
        counts[key] += 1
        lines[key].append(hit["range"]["start"]["line"] + 1)
    return dict(counts), lines


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=TIMEOUT_S)


def git_z(root, command, *args):
    """NUL-separated names from `git <command> -z <args>`."""
    out = git(root, command, "-z", *args).stdout
    return [name for name in out.split("\0") if name]


def rule_ids(text):
    """The `id:` of each rule document in a rule file."""
    return set(re.findall(r"^id:\s*['\"]?([^'\"\s#]+)", text, re.M))


def head_state(root, staged):
    """HEAD's baseline and the ids of the rules that are as at HEAD: their rule
    file is unchanged (in the index when `staged`, else in the working tree).
    ({}, set()) without a HEAD."""
    shown = git(root, "show", f"HEAD:{BASELINE}")
    head = parse_baseline(shown.stdout, legacy=True) if shown.returncode == 0 else {}
    frozen = set()
    for name in git_z(root, "ls-tree", "--name-only", "HEAD", f"{RULES_DIR}/"):
        if not name.endswith((".yml", ".yaml")):
            continue
        before = git(root, "show", f"HEAD:{name}").stdout
        if staged:
            now = git(root, "show", f":{name}")
            now = now.stdout if now.returncode == 0 else None
        else:
            path = root / name
            now = path.read_text() if path.exists() else None
        if now == before:
            frozen |= rule_ids(before)
    return head, frozen


def added_suppressions(diff):
    """`path:line` of each added line of a unified diff (`-U0`) that holds SUPPRESS."""
    found, path, line = [], None, 0
    for text in diff.splitlines():
        if text.startswith("+++ "):
            path = text[6:] if text.startswith("+++ b/") else None
        elif text.startswith("@@"):
            # @@ -a,b +c,d @@
            line = int(text.split("+", 1)[1].split(" ", 1)[0].split(",", 1)[0])
        elif text.startswith("+") and path is not None:
            if SUPPRESS in text:
                found.append(f"{path}:{line}")
            line += 1
    return found


def suppressions(root, staged):
    """Problems for suppression comments (added ones when `staged`)."""
    if staged:
        diff = git(root, "diff", "--cached", "-U0", "--no-color", "--no-ext-diff").stdout
        where = added_suppressions(diff)
    else:
        out = git(root, "grep", "-n", "-I", "--untracked", "-F", SUPPRESS).stdout
        where = [":".join(hit.split(":", 2)[:2]) for hit in out.splitlines()]
    return [f"{place}: {SUPPRESS} hides a finding; fix the finding instead" for place in where]


def renames(root, staged):
    """{path now: path at HEAD} for files renamed since HEAD (in the index when `staged`)."""
    args = ["diff", "--name-status", "-M", "--diff-filter=R"] + (["--cached"] if staged else []) + ["HEAD"]
    out = git_z(root, *args)  # R<score>, old, new for each rename
    pairs = {}
    for i in range(0, len(out) - 2, 3):
        pairs[out[i + 2]] = out[i + 1]
    return pairs


def is_config(path):
    return path == CONFIG[0] or path.startswith(CONFIG[1])


def staged_scan(ast_grep, root):
    """Scan the index. Returns (current, lines, baseline, paths): `paths` is the set
    of files the comparison covers (None: all)."""
    changed = git_z(root, "diff", "--cached", "--name-only", "--no-renames", "--diff-filter=ACMRTD")
    present = set(git_z(root, "diff", "--cached", "--name-only", "--no-renames", "--diff-filter=ACMRT"))
    whole = any(is_config(path) for path in changed)
    with tempfile.TemporaryDirectory(prefix="ast-grep-gate-") as tmp:
        prefix = tmp + os.sep
        config = git_z(root, "ls-files", "--cached", "--", *CONFIG)
        if whole:
            checkout = subprocess.run(
                ["git", "checkout-index", "-a", f"--prefix={prefix}"], cwd=root, timeout=TIMEOUT_S
            )
        else:
            files = sorted(set(config) | present)
            checkout = subprocess.run(
                ["git", "checkout-index", f"--prefix={prefix}", "-z", "--stdin"],
                cwd=root,
                input="\0".join(files).encode(),
                timeout=TIMEOUT_S,
            )
        if checkout.returncode != 0:
            raise RuntimeError("git checkout-index failed")
        baseline_path = Path(tmp) / BASELINE
        baseline = parse_baseline(baseline_path.read_text()) if baseline_path.exists() else {}
        if whole:
            current, lines = scan(ast_grep, tmp)
            return current, lines, baseline, None
        targets = sorted(path for path in present if not is_config(path))
        if not targets:
            return {}, {}, baseline, set(changed)
        current, lines = scan(ast_grep, tmp, targets)
        return current, lines, baseline, set(changed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true", help="rewrite the baseline from the working tree")
    mode.add_argument("--staged", action="store_true", help="check the index (the pre-commit hook)")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]

    ast_grep = find_ast_grep()
    if ast_grep is None:
        print(
            "ast-grep gate: ast-grep is not installed; skipping the static rules "
            "(cargo install ast-grep --locked, or brew install ast-grep)",
            file=sys.stderr,
        )
        return 0

    if args.staged:
        current, lines, baseline, paths = staged_scan(ast_grep, root)
    else:
        path = root / BASELINE
        baseline = parse_baseline(path.read_text(), legacy=args.update) if path.exists() else {}
        current, lines = scan(ast_grep, root)
        paths = None

    head, head_rules = head_state(root, args.staged)
    renamed = renames(root, args.staged)
    if args.update:
        grown = growth(current, head, head_rules, renamed)
        if grown:
            print("ast-grep gate: refusing to grow the baseline:\n  " + "\n  ".join(grown), file=sys.stderr)
            return 1
        (root / BASELINE).write_text(format_baseline(current))
        print(f"ast-grep gate: baseline rewritten ({sum(current.values())} findings)")
        return 0

    problems = suppressions(root, args.staged) + compare(current, baseline, lines, paths)
    problems += growth(baseline, head, head_rules, renamed)
    if problems:
        print(f"ast-grep gate: {len(problems)} problem(s):", file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        print("  details: ast-grep scan <path>", file=sys.stderr)
        return 1
    scope = "all files" if paths is None else f"{len(paths)} staged file(s)"
    print(f"ast-grep gate: 0 errors ({scope}; {sum(current.values())} findings, all in the baseline)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
