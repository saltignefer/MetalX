#!/usr/bin/env python3
"""List unmerged patches and whole-branch merge status for upstream/*."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


GIT_ENV = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}


def git(repo, *args, env=GIT_ENV, allowed=(0,)):
    result = subprocess.run(
        ["git", *args], cwd=repo, env=env, capture_output=True
    )
    if result.returncode not in allowed:
        raise RuntimeError(f"git {' '.join(args)}: {os.fsdecode(result.stderr).strip()}")
    return result


def paths_from_git(output):
    return sorted({os.fsdecode(path) for path in output.split(b"\0") if path})


def commit_paths(repo, sha):
    files = paths_from_git(
        git(repo, "diff-tree", "--root", "--no-commit-id", "--no-renames",
            "--name-only", "-r", "-z", sha, "--").stdout
    )
    crates = set()
    for file in files:
        parts = file.split("/", 2)
        if len(parts) == 3 and parts[0] in ("crates", "apps"):
            crates.add(parts[1])
    return {"sha": sha, "crates": sorted(crates), "files": files}


def branch_inventory(repo, base, ref, tip, merge_env):
    cherry = git(repo, "cherry", base, tip).stdout.decode("ascii").splitlines()
    pending = [line[2:] for line in cherry if line.startswith("+ ")]
    equivalent = sum(line.startswith("- ") for line in cherry)
    merge = git(
        repo, "merge-tree", "--write-tree", "-z", "--name-only", "--no-messages",
        "--allow-unrelated-histories", base, tip, env=merge_env, allowed=(0, 1)
    )
    _, _, conflicts = merge.stdout.partition(b"\0")
    return {
        "branch": ref.removeprefix("refs/heads/"),
        "tip": tip,
        "unmergedCount": len(pending),
        "equivalentCount": equivalent,
        "mergedOrEmpty": not pending,
        "commits": [commit_paths(repo, sha) for sha in pending],
        "mergeTree": {
            "scope": "wholeBranch",
            "status": "conflict" if merge.returncode else "clean",
            "conflictPaths": paths_from_git(conflicts),
        },
    }


def inventory(repo, base_ref):
    base = git(repo, "rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}")
    base_sha = base.stdout.decode("ascii").strip()
    refs = git(
        repo, "for-each-ref", "--format=%(refname)%09%(objectname)", "refs/heads/upstream/"
    )
    tips = [line.split("\t", 1) for line in os.fsdecode(refs.stdout).splitlines()]
    objects = git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    with TemporaryDirectory(prefix="upstream-inventory-") as object_dir:
        # merge-tree writes its result objects. Point writes at a temporary
        # store that can read the repository's objects through an alternate.
        info = Path(object_dir, "info")
        info.mkdir()
        (info / "alternates").write_bytes(objects.stdout)
        merge_env = {**GIT_ENV, "GIT_OBJECT_DIRECTORY": object_dir}
        branches = [
            branch_inventory(repo, base_sha, ref, tip, merge_env) for ref, tip in tips
        ]
    return {"base": base_ref, "baseSha": base_sha, "branchCount": len(branches), "branches": branches}


def print_inventory(data):
    print(f"Base {data['base']} ({data['baseSha']})")
    for branch in data["branches"]:
        merge = branch["mergeTree"]
        empty = " (no unique patches)" if branch["mergedOrEmpty"] else ""
        print(
            f"{branch['branch']} {branch['tip'][:12]} "
            f"+{branch['unmergedCount']} -{branch['equivalentCount']}{empty}, "
            f"whole-branch merge {merge['status']}"
        )
        for path in merge["conflictPaths"]:
            print(f"  conflict {path!r}")
        for commit in branch["commits"]:
            crates = ", ".join(commit["crates"]) or "none"
            print(f"  {commit['sha'][:12]} (crates: {crates})")
            for path in commit["files"]:
                print(f"    {path!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="worktree path")
    parser.add_argument("--base", default="local-native-metal", help="base ref")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()
    try:
        root = git(args.repo, "rev-parse", "--show-toplevel").stdout.rstrip(b"\n")
        data = inventory(Path(os.fsdecode(root)), args.base)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print_inventory(data)


if __name__ == "__main__":
    main()
