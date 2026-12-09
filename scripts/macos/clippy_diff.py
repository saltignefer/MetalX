"""Run Clippy and report warnings whose primary span is in a touched Rust file."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys


def repo_path(repo, filename):
    path = (repo / filename).resolve()
    return path.relative_to(repo) if path.is_relative_to(repo) else None


def touched_rust_files(repo, base_ref):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo)

    base = git("rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}").strip().decode()
    diff = ("diff", "--name-only", "--no-renames", "-z")
    names = set()
    for output in (
        git(*diff, base, "--"),
        git(*diff, "--cached", base, "--"),
        git(*diff, "--"),
        # Use repository ignores so a user's global bin/ rule cannot hide Rust binaries.
        git("ls-files", "--others", "--exclude-per-directory=.gitignore", "-z", "--", "*.rs"),
    ):
        names.update(os.fsdecode(name) for name in output.split(b"\0") if name.endswith(b".rs"))
    paths = {repo_path(repo, name) for name in names if (repo / name).is_file()}
    return paths - {None}


def clippy_selection(repo, touched, package_args):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"], cwd=repo,
    ))
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-p", "--package", action="append", default=[])
    parser.add_argument("--workspace", "--all", action="store_true")
    options, _ = parser.parse_known_args(package_args)
    selected_names = {spec.split("@", 1)[0] for spec in options.package}
    explicit_packages = options.workspace or bool(selected_names)
    members = set(metadata["workspace_members"])
    affected = []
    all_targets = options.workspace
    for package in metadata["packages"]:
        if package["id"] not in members:
            continue
        directory = repo_path(repo, Path(package["manifest_path"]).parent)
        if directory is None:
            continue
        has_touched_files = any(path.is_relative_to(directory) for path in touched)
        selected = options.workspace or package["name"] in selected_names
        if not selected and (explicit_packages or not has_touched_files):
            continue
        if not explicit_packages:
            affected.extend(("-p", package["name"]))
        kinds = {kind for target in package["targets"] for kind in target["kind"]}
        all_targets |= "lib" not in kinds or bool(has_touched_files and kinds & {"bin", "example", "bench"})
    if not (explicit_packages or affected):
        return []
    target_args = ["--all-targets"] if all_targets else ["--lib", "--tests"]
    return [*target_args, *affected, *package_args]


def report_diagnostics(lines, repo, touched, output):
    failed = False
    for line in lines:
        event = json.loads(line)
        if event["reason"] == "build-finished" and not event["success"]:
            failed = True
        if event["reason"] != "compiler-message":
            continue
        message = event["message"]
        level = message["level"]
        if level == "error" or (level == "warning" and any(
            span["is_primary"] and repo_path(repo, span["file_name"]) in touched
            for span in message["spans"]
        )):
            failed = True
            rendered = message["rendered"] or message["message"]
            print(rendered, end="" if rendered.endswith("\n") else "\n", file=output)
    return failed


def selftest():
    repo = Path("/repo")
    touched = {Path("crates/example/src/lib.rs")}
    changed = "/repo/crates/example/src/../src/lib.rs"
    neighbor = "crates/example/src/neighbor.rs"

    def diagnostic(level, filename, primary=True):
        return {"reason": "compiler-message", "message": {
            "level": level, "rendered": f"{level} from {filename}\n",
            "spans": [{"is_primary": primary, "file_name": filename}],
        }}

    for events, expected, rendered in (
        ([diagnostic("warning", changed)], True, f"warning from {changed}\n"),
        ([diagnostic("warning", neighbor), diagnostic("warning", changed, False)], False, ""),
        ([diagnostic("error", neighbor)], True, f"error from {neighbor}\n"),
        ([{"reason": "build-finished", "success": False}], True, ""),
    ):
        output = io.StringIO()
        result = report_diagnostics(map(json.dumps, events), repo, touched, output)
        assert (result, output.getvalue()) == (expected, rendered)
    try:
        report_diagnostics(["invalid JSON"], repo, touched, io.StringIO())
    except json.JSONDecodeError:
        pass
    else:
        raise AssertionError("Accepted malformed Cargo output")


def main(args):
    if args == ["--selftest"]:
        selftest()
        return 0
    root, jobs, base_ref, *package_args = args
    repo = Path(root).resolve()
    touched = touched_rust_files(repo, base_ref)
    if not touched:
        print("[check] No touched Rust files")
        return 0
    selection = clippy_selection(repo, touched, package_args)
    if not selection:
        print("[check] No workspace packages contain touched Rust files")
        return 0
    cmd = ["cargo", "clippy", "-j", jobs, "--locked", *selection,
           "--no-deps", "--message-format=json"]
    print(f"[check] Clippy for {len(touched)} touched Rust file(s) (-j {jobs})", flush=True)
    with subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE, text=True, encoding="utf-8") as cargo:
        failed = report_diagnostics(cargo.stdout, repo, touched, sys.stderr)
        return cargo.wait() or int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"[check] Clippy diff failed: {error}")
