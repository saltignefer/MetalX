#!/usr/bin/env python3
"""Build cached MSVC releases and development candidates. check.sh prepares xwin."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

TRIPLE = "x86_64-pc-windows-msvc"
ARTIFACTS = ("victory.exe", "victory.pdb")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def source_state(root):
    head = git(root, "rev-parse", "--verify", "HEAD").decode().strip()
    delta = git(root, "diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--")
    digest = hashlib.sha256(delta)
    paths = git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
    for name in sorted(filter(None, paths)):
        path = root / os.fsdecode(name)
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            content = hashlib.sha256(os.fsencode(os.readlink(path))).digest()
        elif stat.S_ISREG(mode):
            content = bytes.fromhex(file_hash(path))
        else:
            raise ValueError(f"unsupported untracked source entry: {path}")
        digest.update(name + b"\0" + str(mode).encode() + b"\0" + content)
    return head, git(root, "status", "--porcelain"), digest.hexdigest()


def publish(stages, tag, artifacts, manifest):
    hashes = manifest["sha256"]
    head = manifest["revision"]
    name = tag or f"{head[:8]}-{manifest['source_diff_sha256'][:12]}-{hashes['victory.exe'][:12]}-{hashes['victory.pdb'][:12]}"
    dest = stages / name
    rev_file = f"{head}{'-dirty' if manifest['dirty'] else ''}\n{hashes['victory.exe']}\n"
    if dest.exists():
        if (not tag and json.loads((dest / "candidate.json").read_text()) == manifest
                and (dest / "victory.build-rev").read_text() == rev_file
                and all(file_hash(dest / key) == hashes[key] for key in ARTIFACTS)):
            return dest
        raise ValueError(f"candidate destination already exists: {dest}")
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=stages) as temp:
        staged = Path(temp) / "files"
        staged.mkdir()
        for key in ARTIFACTS:
            shutil.copy2(artifacts / key, staged / key)
            if file_hash(staged / key) != hashes[key]:
                raise ValueError(f"{key} changed during publication")
        (staged / "victory.build-rev").write_text(rev_file)
        (staged / "candidate.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(dest)
    return dest


def build(args):
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip()).resolve()
    key = hashlib.sha256(os.fsencode(root)).hexdigest()[:20]
    lane = args.cache_root.resolve() / key
    stages, target = lane / "stages", lane / "target"
    if lane.is_relative_to(root):
        raise ValueError("candidate cache root must be outside the checkout")
    stages.mkdir(parents=True, exist_ok=True)
    with (lane / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.tag and (stages / args.tag).exists():
            raise ValueError(f"tag already published: {stages / args.tag}")
        before = source_state(root)
        env = dict(os.environ, CARGO_PROFILE_RELEASE_INCREMENTAL="true")
        if (Path(env.get("RUSTC_WRAPPER", "")).name == "sccache"
                and env.get("VICTORY_CANDIDATE_SCCACHE") != "1"):
            env.pop("RUSTC_WRAPPER")
        cmd = ["cargo", "xwin", "build", "--locked", "--release", "--target", TRIPLE,
               "--target-dir", str(target), "--timings", "-j", str(args.jobs), "-p", "victory"]
        start = time.monotonic()
        subprocess.run(cmd, cwd=root, env=env, check=True)
        seconds = time.monotonic() - start
        if source_state(root) != before:
            raise ValueError("checkout changed during compilation; retry to publish a consistent candidate")
        head, status, diff_hash = before
        artifacts = target / TRIPLE / "release"
        hashes = {key: file_hash(artifacts / key) for key in ARTIFACTS}
        manifest = dict(revision=head, dirty=bool(status), source_diff_sha256=diff_hash, sha256=hashes,
                        target=TRIPLE, profile="release", incremental=True)
        dest = publish(stages, args.tag, artifacts, manifest)
        print(f"[candidate] cargo {seconds:.3f}s; target {target}")
        print(f"[candidate] EXE {dest / 'victory.exe'}\n[candidate] PDB {dest / 'victory.pdb'}")
        print(f"[candidate] SHA-256 {hashes['victory.exe']}\n[candidate] provenance {dest / 'candidate.json'}")


def check_release_destination(dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"MSVC release already exists at {dest}. Choose a new --tag.")


def release(args):
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip()).resolve()
    stages = args.release_root.resolve()
    key = hashlib.sha256(os.fsencode(root)).hexdigest()[:20]
    lane = stages / ".release-cache" / key
    target = lane / "target"
    if lane.is_relative_to(root):
        raise ValueError("release cache root must be outside the checkout")
    lane.mkdir(parents=True, exist_ok=True)
    with (lane / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = source_state(root)
        head, status, _ = before
        suffix = "-dirty" if status else ""
        dest = stages / ((args.tag or head[:8]) + suffix)
        check_release_destination(dest)
        env = dict(os.environ, CARGO_INCREMENTAL="0")
        cmd = ["cargo", "xwin", "build", "-j", args.jobs, "--locked", "--release",
               "--target", TRIPLE, "-p", "victory", "--target-dir", str(target)]
        subprocess.run(cmd, cwd=root, env=env, check=True)
        if source_state(root) != before:
            raise ValueError("checkout changed during compilation; retry to publish a consistent release")
        artifacts = target / TRIPLE / "release"
        with tempfile.TemporaryDirectory(prefix=".msvc-release.", dir=stages) as temp:
            staged = Path(temp) / "files"
            staged.mkdir()
            for name in ARTIFACTS:
                shutil.copy2(artifacts / name, staged / name)
            digest = file_hash(staged / "victory.exe")
            (staged / "victory.build-rev").write_text(f"{head}{suffix}\n{digest}\n")
            with (lane.parent / "publish.lock").open("a") as publish_lock:
                fcntl.flock(publish_lock, fcntl.LOCK_EX)
                check_release_destination(dest)
                staged.rename(dest)
                if file_hash(dest / "victory.exe") != digest:
                    raise ValueError(f"SHA-256 mismatch for {dest / 'victory.exe'}")
        for name in (*ARTIFACTS, "victory.build-rev"):
            print(f"[check] {dest / name}")
        print(f"[check] SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roots = parser.add_mutually_exclusive_group(required=True)
    roots.add_argument("--cache-root", type=Path)
    roots.add_argument("--release-root", type=Path)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--tag")
    args = parser.parse_args()
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.tag):
        parser.error("jobs must be positive and tag must be a simple nonempty name")
    if args.release_root is not None:
        if args.tag is not None and args.tag.lower() in ("debug", "release", TRIPLE):
            parser.error("invalid MSVC release tag")
        try:
            release(args)
        except subprocess.CalledProcessError as err:
            sys.exit(err.returncode)
        except (ValueError, OSError) as err:
            sys.exit(f"[check] {err}")
        return
    try:
        args.jobs = int(args.jobs)
    except ValueError:
        parser.error("jobs must be an integer")
    if args.jobs < 1:
        parser.error("jobs must be positive and tag must be a simple nonempty name")
    try:
        build(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"[candidate] {err}")


if __name__ == "__main__":
    main()
