#!/usr/bin/env python3
"""Check MetalVI writer branches, merge inputs, and file ownership before dispatch."""

import argparse
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import tempfile


UNIX_HEADERS = ":(glob)native/victorymetal/src/**/*.h"
UNIX_SELECTOR = re.compile(
    r"^\+[ \t]*#[ \t]*define[ \t]+(VM_UNIX_[A-Z0-9_]+)[ \t]+([0-9]+)"
    r"[ \t]*(?://.*|/\*.*\*/[ \t]*)?$", re.M,
)


def git(repo: Path, *args: str, allowed: tuple[int, ...] = (0,), env=None):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env=env)
    if result.returncode not in allowed:
        message = os.fsdecode(result.stderr).strip() or f"exit {result.returncode}"
        raise ValueError(f"git {' '.join(args)}: {message}")
    return result


def resolve_commit(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").stdout.decode().strip()


def added_selectors(repo: Path, *revs: str):
    # The C headers assign the selectors. The Rust profiling table mirrors their names.
    diff = git(repo, "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames",
               "--output-indicator-new=+", "-U0", *revs, "--", UNIX_HEADERS).stdout
    for name, slot in UNIX_SELECTOR.findall(os.fsdecode(diff)):
        if name != "VM_UNIX_CALL_CODES":
            yield int(slot), name


def selector_slot(value: str) -> int:
    slot = int(value)
    if slot < 0:
        raise argparse.ArgumentTypeError("expected a non-negative selector number")
    return slot


def repo_path(path: str) -> str:
    normalized = posixpath.normpath(path)
    if posixpath.isabs(normalized) or normalized in (".", "..") or normalized.startswith("../"):
        raise ValueError(f"expected a repository-relative file path, got {path!r}")
    return normalized


def worker_entry(value: str) -> tuple[str, str]:
    worker, _, item = value.partition(":")
    if not worker.strip() or not item:
        raise argparse.ArgumentTypeError("expected WORKER:VALUE")
    return worker, item


def check_ownership(repo: Path, base_ref: str, ownership: list[tuple[str, str]],
                    symbols: list[tuple[str, str]], new_paths: list[str]) -> list[str]:
    base = resolve_commit(repo, base_ref)
    owners: dict[str, set[str]] = {}
    for worker, path in ownership:
        owners.setdefault(repo_path(path), set()).add(worker)
    declared_new = {repo_path(path) for path in new_paths}
    tree = git(repo, "ls-tree", "--full-tree", "-r", "--name-only", "-z", base).stdout
    base_paths = set(os.fsdecode(tree).split("\0")[:-1])
    errors = []
    for path, workers in owners.items():
        owner_list = ", ".join(sorted(workers))
        if len(workers) > 1:
            errors.append(f"path {path!r} is claimed by multiple workers: {owner_list}")
        if path not in base_paths and path not in declared_new:
            errors.append(f"owned path {path!r} ({owner_list}) is absent at {base_ref!r}; declare it with --new-path")
    for worker, pattern in symbols:
        matches = git(repo, "grep", "--no-color", "--no-column", "--full-name", "-I", "-n", "-z", "-E",
                      "-e", pattern, base, "--", allowed=(0, 1))
        if matches.returncode == 1:
            errors.append(f"--symbol {worker}:{pattern} has no matches at {base_ref!r}")
            continue
        # With -z, grep emits <commit>:<path> NUL <line> NUL <content> LF.
        for path_bytes, line in re.findall(rb"[^:\x00]+:([^\x00]+)\x00([0-9]+)\x00[^\n]*\n", matches.stdout):
            path = os.fsdecode(path_bytes)
            workers = owners.get(path, set())
            if worker not in workers:
                owner_list = ", ".join(sorted(workers)) or "unowned"
                errors.append(f"--symbol {worker}:{pattern} matches {path}:{line.decode()} (owner: {owner_list})")
    return errors


def preflight(repo: Path, base_ref: str, target_branch: str | None, merges: list[str],
              new_paths: list[str], reservations: list[int], report_overlaps: bool) -> list[str]:
    worktrees = os.fsdecode(git(repo, "worktree", "list", "--porcelain", "-z").stdout) if target_branch else ""
    base = resolve_commit(repo, base_ref)
    errors = []
    occupied = []
    for record in worktrees.rstrip("\0").split("\0\0"):
        fields = {}
        for line in record.split("\0"):
            key, _, value = line.partition(" ")
            fields[key] = value
        if "detached" in fields:
            head = fields["HEAD"]
            ancestry = git(repo, "merge-base", "--is-ancestor", head, base, allowed=(0, 1))
            if ancestry.returncode == 1:
                short = git(repo, "rev-parse", "--short", head).stdout.decode().strip()
                print(f"warning: detached HEAD {short} at {fields['worktree']!r} is outside {base_ref}", file=sys.stderr)
        if fields.get("branch") == f"refs/heads/{target_branch}":
            occupied.append(fields["worktree"])
    if occupied:
        errors.append(f"target branch {target_branch!r} is checked out at {', '.join(map(repr, occupied))}")

    added: dict[str, list[str]] = {}
    selectors: dict[int, list[tuple[str | None, str]]] = {}
    touched: dict[str, dict[str, None]] = {}

    def record_path(path: str, source: str):
        normalized = repo_path(path)
        sources = added.setdefault(normalized, [])
        for prior in sources:
            errors.append(f"added path collision for {normalized!r}: {prior} and {source}")
        sources.append(source)

    def record_selector(slot: int, name: str | None, source: str):
        entries = selectors.setdefault(slot, [])
        for prior_name, prior_source in entries:
            if name is None or prior_name != name or prior_source == source:
                errors.append(f"unix-call selector {slot} collision: "
                              f"{prior_name or 'reservation'} ({prior_source}) and "
                              f"{name or 'reservation'} ({source})")
        entries.append((name, source))

    if merges or reservations:
        empty_tree = git(repo, "hash-object", "-t", "tree", os.devnull).stdout.decode().strip()
        for slot, name in added_selectors(repo, empty_tree, base):
            record_selector(slot, name, f"base ref {base_ref!r}")

    for ref in merges:
        commit = resolve_commit(repo, ref)
        if int(git(repo, "rev-list", "--count", f"{base}..{commit}").stdout) == 0:
            errors.append(f"merge ref {ref!r} ({commit}) has zero commits outside {base_ref!r}")
            continue
        for slot, name in added_selectors(repo, f"{base}...{commit}"):
            record_selector(slot, name, f"merge ref {ref!r}")
        paths = git(repo, "diff", "--name-only", "--diff-filter=A", "-z", f"{base}...{commit}", "--").stdout
        for path in paths.split(b"\0")[:-1]:
            record_path(os.fsdecode(path), ref)
        if report_overlaps and len(merges) >= 2:
            paths = git(repo, "diff", "--name-only", "-z", f"{base}...{commit}", "--").stdout
            for path in paths.split(b"\0")[:-1]:
                touched.setdefault(os.fsdecode(path), {})[ref] = None
    for path in new_paths:
        record_path(path, f"--new-path {path!r}")
    for index, slot in enumerate(reservations, 1):
        record_selector(slot, None, f"--selector {slot}, option {index}")
    overlaps = [(path, refs) for path, refs in touched.items() if len(refs) >= 2]
    for path, refs in sorted(overlaps, key=lambda item: (-len(item[1]), item[0])):
        print(f"overlap ({len(refs)}): {path}: {', '.join(refs)}")
    return errors


def selftest():
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        repo = root / "repo"
        repo.mkdir()

        def fixture_git(*args: str) -> str:
            return git(repo, *args, env=env).stdout.decode().strip()

        def check(*args: str, error: str | tuple[str, ...] | None = None, directory: Path = repo,
                  stdout: str = "", rc: int = 1):
            result = subprocess.run(
                [sys.executable, __file__, "--repo", str(directory), "--base", "base",
                 "--target-branch", "writer", *args],
                capture_output=True, text=True, env=env,
            )
            expected_rc = 0 if error is None else rc
            assert result.returncode == expected_rc, result
            if error is not None:
                for message in (error,) if isinstance(error, str) else error:
                    assert message in result.stderr, result
            assert result.stdout == stdout, result
            return result.stderr

        fixture_git("init", "--initial-branch=base")
        fixture_git("config", "user.name", "Wave Preflight Selftest")
        fixture_git("config", "user.email", "selftest@example.invalid")
        headers = repo / "native/victorymetal/src"
        (headers / "nested").mkdir(parents=True)
        header = headers / "unix_calls.h"
        header.write_text("#define VM_UNIX_BASE 8\n#define VM_UNIX_CALL_CODES 256\n")
        nested_header = headers / "nested/calls.h"
        nested_header.write_text("#define VM_UNIX_ALIAS VM_UNIX_BASE\n#define VM_UNIX_EXPR 9 + 1\n")
        fixture_git("add", "--", "native")
        fixture_git("commit", "-m", "base")
        fixture_git("branch", "writer-longer")
        fixture_git("worktree", "add", str(root / "prefix match"), "writer-longer")
        merged = root / "merged detached"
        fixture_git("worktree", "add", "--detach", str(merged), "base")

        fixture_git("switch", "-c", "one", "base")
        (repo / "shared path").write_text("one")
        fixture_git("add", "--", "shared path")
        fixture_git("commit", "-m", "add first path")
        detached = root / "unmerged detached"
        fixture_git("worktree", "add", "--detach", str(detached), "one")
        short = fixture_git("rev-parse", "--short", "one")
        fixture_git("switch", "-c", "two", "base")
        (repo / "shared path").write_text("two")
        fixture_git("add", "--", "shared path")
        fixture_git("commit", "-m", "add second path")

        stderr = check("--merge", "one", "--new-path", "other path")
        assert str(detached) in stderr and short in stderr and str(merged) not in stderr, stderr
        check("--merge", "base", error="zero commits")
        check("--merge", "one", "--merge", "two", error="added path collision")
        check("--merge", "one", "--new-path", "./dir/../shared path", error="added path collision")
        check("--new-path", "./same", "--new-path", "same", error="added path collision")
        check("--base", "missing", error="git rev-parse")
        check("--merge", "missing", error="git rev-parse")
        check(directory=root, error="git worktree list")

        def selector_branch(ref: str, definitions: str, parent: str = "base"):
            fixture_git("switch", "-c", ref, parent)
            with nested_header.open("a") as stream:
                stream.write(definitions)
            fixture_git("add", "--", "native")
            fixture_git("commit", "-m", ref)

        selector_branch("slot-a", " # define VM_UNIX_A 20 /* first caller */\n")
        selector_branch("slot-b", "#define VM_UNIX_B 20\n")
        selector_branch("slot-c", "#define VM_UNIX_C 21\n")
        selector_branch("slot-base", "#define VM_UNIX_OVER_BASE 8\n")
        selector_branch("slot-double", "#define VM_UNIX_D 22\n#define VM_UNIX_E 22\n")
        selector_branch("slot-shared-a", "#define VM_UNIX_SHARED_A 23\n", parent="slot-a")
        selector_branch("slot-shared-b", "#define VM_UNIX_SHARED_B 24\n", parent="slot-a")
        check("--merge", "slot-a", "--merge", "slot-c", "--selector", "0", "--selector", "9", "--selector", "256")
        check("--merge", "slot-shared-a", "--merge", "slot-shared-b")
        check("--report-overlaps", "--merge", "slot-a", "--merge", "slot-c",
              stdout="overlap (2): native/victorymetal/src/nested/calls.h: slot-a, slot-c\n")
        check("--merge", "slot-a", "--merge", "slot-b",
              error="selector 20 collision: VM_UNIX_A (merge ref 'slot-a') and VM_UNIX_B (merge ref 'slot-b')")
        check("--merge", "slot-a", "--selector", "20",
              error="selector 20 collision: VM_UNIX_A (merge ref 'slot-a') and reservation (--selector 20")
        check("--merge", "slot-double",
              error="selector 22 collision: VM_UNIX_D (merge ref 'slot-double') and VM_UNIX_E (merge ref 'slot-double')")
        check("--merge", "slot-base", error="selector 8 collision: VM_UNIX_BASE (base ref 'base') and VM_UNIX_OVER_BASE")
        check("--selector", "8", error="selector 8 collision: VM_UNIX_BASE (base ref 'base') and reservation")
        check("--selector", "42", "--selector", "042",
              error="selector 42 collision: reservation (--selector 42, option 1) and reservation (--selector 42, option 2)")
        check("--selector", "-1", error="non-negative", rc=2)
        check("--selector", "abc", error="invalid selector_slot value", rc=2)

        fixture_git("branch", "writer", "base")
        fixture_git("worktree", "add", str(root / "exact match"), "writer")
        check(error="target branch 'writer' is checked out")
        check("--report-overlaps", "--merge", "base", "--merge", "slot-a", "--merge", "slot-b",
              "--merge", "slot-c", "--merge", "one", "--merge", "two",
              error=("target branch 'writer' is checked out", "has zero commits outside 'base'",
                     "selector 20 collision:", "added path collision for 'shared path': one and two"),
              stdout="overlap (3): native/victorymetal/src/nested/calls.h: slot-a, slot-b, slot-c\n"
                     "overlap (2): shared path: one, two\n")

        (repo / "definition.rs").write_text("impl Api::Target {}\n")
        (repo / "caller.rs").write_text("fn call() { Api::Target::run(); }\n")
        (repo / "other:definition.rs").write_text("impl Api::Target {}\n")
        fixture_git("add", "--", "definition.rs", "caller.rs", "other:definition.rs")
        fixture_git("commit", "-m", "add symbol fixtures")
        fixture_git("branch", "symbols")
        (repo / "working-only.rs").write_text("struct WorkingOnly;\n")
        (repo / "other:definition.rs").write_text("struct Replacement;\n")

        def check_plan(*args: str, errors: tuple[str, ...] = (), rc: int = 1):
            result = subprocess.run(
                [sys.executable, __file__, "--repo", str(repo), "--base", "symbols", *args],
                capture_output=True, text=True, env=env,
            )
            assert result.returncode == (rc if errors else 0), result
            for message in errors:
                assert message in result.stderr, result
            if not errors:
                assert not result.stderr, result

        symbol = "api:^impl Api::Target"
        check_plan("--own", "api:./definition.rs", "--own", "api:other:definition.rs",
                   "--own", "client:caller.rs", "--symbol", symbol)
        check_plan("--own", "api:definition.rs", "--own", "writer:nested/../definition.rs",
                   errors=("path 'definition.rs' is claimed by multiple workers: api, writer",))
        check_plan("--own", "api:working-only.rs", errors=("absent at 'symbols'",))
        check_plan("--own", "api:working-only.rs", "--new-path", "./working-only.rs")
        check_plan("--own", "api:../outside.rs", errors=("expected a repository-relative file path",))
        check_plan("--own", "api:definition.rs", "--own", "writer:other:definition.rs", "--symbol", symbol,
                   errors=("other:definition.rs:1 (owner: writer)",))
        check_plan("--symbol", symbol, errors=("definition.rs:1 (owner: unowned)", "other:definition.rs:1 (owner: unowned)"))
        check_plan("--symbol", "api:^struct WorkingOnly", errors=("has no matches at 'symbols'",))
        check_plan("--target-branch", "writer", "--own", "api:definition.rs",
                   errors=("target branch 'writer' is checked out",))
        check_plan(errors=("--repo, --base and --target-branch are required",), rc=2)
    print("wave-preflight selftest passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--base")
    parser.add_argument("--target-branch")
    parser.add_argument("--merge", action="append", default=[])
    parser.add_argument("--new-path", action="append", default=[])
    parser.add_argument("--own", action="append", type=worker_entry, metavar="WORKER:PATH", default=[],
                        help="Assign a repository-relative file path to a worker. Repeat for each file.")
    parser.add_argument("--symbol", action="append", type=worker_entry, metavar="WORKER:REGEX", default=[],
                        help="Match definition lines (fn, struct, or impl) in files owned by the worker.")
    parser.add_argument("--report-overlaps", action="store_true", help="List paths touched by multiple merge refs.")
    parser.add_argument("--selector", action="append", type=selector_slot, metavar="N", default=[],
                        help="Reserve a non-negative Wine unix-call selector. Repeat for each slot.")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    plan = bool(args.own or args.symbol)
    if args.repo is None or not args.base or (not args.target_branch and not plan):
        parser.error("--repo, --base and --target-branch are required")
    try:
        errors = []
        if args.target_branch or args.merge or args.selector:
            errors.extend(preflight(args.repo, args.base, args.target_branch, args.merge, args.new_path,
                                    args.selector, args.report_overlaps))
        if plan:
            errors.extend(check_ownership(args.repo, args.base, args.own, args.symbol, args.new_path))
    except (OSError, ValueError) as error:
        errors = [str(error)]
    for error in errors:
        print(f"wave-preflight: {error}", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
