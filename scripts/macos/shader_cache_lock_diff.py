#!/usr/bin/env python3
"""Check Cargo.lock inputs to the victory-shader cache key and emit DXIL translator provenance."""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib


@dataclass
class Package:
    name: str = ""
    version: str = ""
    source: str = ""
    checksum: str = ""
    dependencies: list[str] = field(default_factory=list)


def dependency_entries(lock: str) -> list[str]:
    # Validate TOML before mirroring the Cargo-generated layout read by lock.rs.
    # The Rust reader uses the literal field values and ignores inline arrays.
    parsed = tomllib.loads(lock).get("package", [])
    if not isinstance(parsed, list):
        raise ValueError("expected [[package]] tables")
    for package in parsed:
        if not isinstance(package, dict) or any(
            not isinstance(package.get(key), str) or not package[key] for key in ("name", "version")
        ):
            raise ValueError("package must have a name and version")
        if any(not isinstance(package.get(key, ""), str) for key in ("source", "checksum")):
            raise ValueError(f"invalid source or checksum for {package['name']}")
        dependencies = package.get("dependencies", [])
        if not isinstance(dependencies, list) or any(not isinstance(dep, str) for dep in dependencies):
            raise ValueError(f"invalid dependencies for {package['name']}")

    packages = []
    in_dependencies = False
    for raw_line in lock.split("\n"):
        line = raw_line.strip()
        if line == "[[package]]":
            packages.append(Package())
            in_dependencies = False
        elif not packages:
            continue
        elif in_dependencies:
            if line.startswith("]"):
                in_dependencies = False
            else:
                packages[-1].dependencies.append(line.rstrip(",").strip('"'))
        else:
            key, separator, value = line.partition(" = ")
            if not separator:
                continue
            value = value.strip('"')
            if key in ("name", "version", "source", "checksum"):
                setattr(packages[-1], key, value)
            elif key == "dependencies":
                in_dependencies = not value.endswith("]")

    def find(dependency: str) -> int:
        words = iter(dependency.split())
        name = next(words, "")
        version = next(words, None)
        source = next(words, "")
        source = source[1:-1] if source.startswith("(") and source.endswith(")") else None
        for index, package in enumerate(packages):
            if (
                package.name == name
                and (version is None or package.version == version)
                and (source is None or source in (package.source, package.source.partition("#")[0]))
            ):
                return index
        raise ValueError(f"missing package: {dependency!r}")

    root = find("victory-shader")
    seen = {root}
    todo = [root]
    entries = []
    while todo:
        for dependency in packages[todo.pop()].dependencies:
            index = find(dependency)
            if index in seen:
                continue
            seen.add(index)
            todo.append(index)
            package = packages[index]
            entries.append(" ".join(filter(None, (package.name, package.version, package.source, package.checksum))))
    return sorted(entries)


def read_lock(ref: str | None) -> bytes:
    if ref is None:
        return Path("Cargo.lock").read_bytes()
    return subprocess.check_output(["git", "show", f"{ref}:Cargo.lock"])


TRANSLATOR_PATHS = ("crates/victory-shader", "crates/victory-gpu/src/shader_cache.rs", "Cargo.toml", "Cargo.lock")
SHADER_SRC = "crates/victory-shader/src/"
# The DXIL translator's sources as a git pathspec, for `git log` or `git diff -- *DXIL_SOURCES`:
# every file under src/ outside msl/ but the test files (`*tests.rs`), the rule by which lib.rs's
# `every_source_is_listed_once` holds its DXIL_SOURCES. `selftest` checks the two select alike.
DXIL_SOURCES = (
    SHADER_SRC.rstrip("/"),
    f":(exclude){SHADER_SRC}msl",
    f":(exclude,glob){SHADER_SRC}**/*tests.rs",
)


def git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE).strip()


def translator_revision(repo: Path, rev: str) -> str:
    if not rev or rev == "unknown" or rev.endswith("-dirty"):
        raise ValueError(f"unverifiable build revision: {rev}")
    return git_output(repo, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}")


def translation_switches(repo: Path, rev: str) -> list[str]:
    rev = translator_revision(repo, rev)
    source = git_output(repo, "show", f"{rev}:crates/victory-gpu/src/shader_cache.rs")
    match = re.search(r"const TRANSLATION_SWITCHES:.*?=\s*&\[(.*?)\];", source, re.S)
    if not match:
        raise ValueError("TRANSLATION_SWITCHES unavailable at build revision")
    return sorted(set(re.findall(r'"(VICTORY_[A-Z0-9_]+)"', match[1])) | {
        "VICTORY_SHADER_LOOP_LIMIT", "VICTORY_SHADER_OPT", "VICTORY_GROUP_SYNC", "VICTORY_EARLY_DEPTH",
    })


def source_list(lib: str, name: str) -> list[str] | None:
    match = re.search(rf"\bconst {name}\s*:[^=]*=\s*(?:sources!|&)\[(.*?)\]\s*;", lib, re.S)
    return None if match is None else re.findall(r'"([^"]+)"', match[1])


# The crate file outside `src/` whose bytes reach `DEPENDENCY_HASH`: build.rs hashes the manifests
# and Cargo.lock's dependency entries, not its own or lock.rs's source.
SHADER_MANIFEST = "Cargo.toml"


def shader_tree(repo: Path, rev: str) -> str:
    """victory-shader's tree entries that reach the DXIL cache key.

    Since W12-196 lib.rs lists the DXIL translator's sources as DXIL_SOURCES; the cache key hashes
    those (`dxil_sources()`) and `DEPENDENCY_HASH`, which build.rs makes from the manifests and
    Cargo.lock. So only those files' entries are kept: an edit of the direct MSL printer, a test,
    an example, a README or the build script keeps every fingerprint. A revision without
    DXIL_SOURCES keys the whole crate, so its tree id stands for it.
    """
    lib = git_output(repo, "show", f"{rev}:{SHADER_SRC}lib.rs")
    dxil = source_list(lib, "DXIL_SOURCES")
    if dxil is None:
        return git_output(repo, "ls-tree", rev, "--", TRANSLATOR_PATHS[0])
    if not dxil:
        raise ValueError("empty DXIL_SOURCES at build revision")
    entries = {line.split("\t", 1)[1]: line for line in
               git_output(repo, "ls-tree", "-r", rev, "--", TRANSLATOR_PATHS[0]).splitlines()}
    keep = {SHADER_SRC + path for path in dxil} | {f"{TRANSLATOR_PATHS[0]}/{SHADER_MANIFEST}"}
    if not keep <= entries.keys():
        raise ValueError("DXIL_SOURCES or the crate manifest name missing files at build revision")
    return "\n".join(line for path, line in sorted(entries.items()) if path in keep)


def dxil_pathspec_files(repo: Path, rev: str) -> tuple[set[str], set[str]]:
    """The files `DXIL_SOURCES` selects at `rev` and the files lib.rs's DXIL_SOURCES lists there."""
    listed = source_list(git_output(repo, "show", f"{rev}:{SHADER_SRC}lib.rs"), "DXIL_SOURCES")
    if listed is None:
        raise ValueError("no DXIL_SOURCES at revision")
    empty = subprocess.check_output(["git", "-C", str(repo), "hash-object", "-t", "tree", "--stdin"],
                                    input="", text=True).strip()  # ls-tree takes no magic pathspec
    selected = git_output(repo, "diff-tree", "-r", "--name-only", empty, rev, "--",
                          *DXIL_SOURCES).splitlines()
    return set(selected), {SHADER_SRC + path for path in listed}


def translator_fingerprint(repo: Path, rev: str, env: dict[str, str] | None = None) -> str:
    """Conservative source provenance digest of DXIL translations, independent of the Rust cache key."""
    rev = translator_revision(repo, rev)
    rest = git_output(repo, "ls-tree", rev, "--", *TRANSLATOR_PATHS[1:-1])
    if len(rest.splitlines()) != len(TRANSLATOR_PATHS) - 2:
        raise ValueError("translator inputs missing at build revision")
    inputs = {
        "tree": rest + "\n" + shader_tree(repo, rev),  # `git ls-tree` order, as before the split
        "dependencies": dependency_entries(git_output(repo, "show", f"{rev}:Cargo.lock")),
        "translation_switches": {key: (env or {}).get(key) for key in translation_switches(repo, rev)},
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def check(base_ref: str, head_ref: str | None) -> int:
    try:
        base = read_lock(base_ref)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"[check] Cargo.lock at {base_ref}: {error}", file=sys.stderr)
        return 1

    rc = 0
    comparisons = [(head_ref, head_ref)] if head_ref is not None else [
        ("HEAD", "HEAD"), ("", "index"), (None, "working tree"),
    ]
    for ref, label in comparisons:
        try:
            other = read_lock(ref)
            if base == other or dependency_entries(base.decode()) == dependency_entries(other.decode()):
                continue
            print(f"[check] Cargo.lock in {label}: victory-shader dependencies changed", file=sys.stderr)
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            print(f"[check] Cargo.lock comparison with {label} failed: {error}", file=sys.stderr)
        rc = 1
    return rc


def selftest() -> None:
    # Reduced from 5cbaf4f5 and 65db2a65, with unrelated edges pruned.
    base = """version = 4

[[package]]
name = "tempfile"
version = "3.27.0"

[[package]]
name = "victory"
version = "0.1.0"
dependencies = [
 "victory-shader",
]

[[package]]
name = "victory-shader"
version = "0.1.0"
dependencies = [
 "windows-sys",
]

[[package]]
name = "windows-link"
version = "0.2.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "f0805222e57f7521d6a62e36fa9163bc891acd422f971defe97d64e70d0a4fe5"

[[package]]
name = "windows-sys"
version = "0.61.2"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "ae137229bcbd6cdf0f7b80a31df61766145077ddf49416a728b02cb3921ff3fc"
dependencies = [
 "windows-link",
]
"""
    head = base.replace(' "victory-shader",', ' "tempfile",\n "victory-shader",')
    entries = dependency_entries(base)
    assert dependency_entries(base) == entries
    assert dependency_entries(head) == entries
    assert dependency_entries(head.replace("f0805222", "a0805222")) != entries
    assert [entry.split()[0] for entry in entries] == ["windows-link", "windows-sys"]

    git_source = "git+https://example.invalid/repo?rev=abc"
    git_lock = f"""version = 4
[[package]]
name = "victory-shader"
version = "0.1.0"
dependencies = [
 "dep 2.0.0",
 "dep 1.0.0 ({git_source})",
 "dep 1.0.0 ({git_source}#abcdef)",
]
[[package]]
name = "dep"
version = "1.0.0"
source = "registry+https://example.invalid/index"
[[package]]
name = "dep"
version = "1.0.0"
source = "{git_source}#abcdef"
dependencies = [
 "victory-shader",
]
[[package]]
name = "dep"
version = "2.0.0"
dependencies = []
"""
    assert dependency_entries(git_lock) == [f"dep 1.0.0 {git_source}#abcdef", "dep 2.0.0"]
    for invalid in (head + "[[package]", head.replace('name = "windows-link"', 'name = "other"')):
        try:
            dependency_entries(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an invalid lockfile")
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)

        def git(*args):
            return git_output(repo, "-c", "user.name=Selftest", "-c", "user.email=selftest@example.invalid",
                              "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *args)

        def commit(path: Path, text: str) -> str:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            git("add", "-A")
            git("commit", "-m", path.name)
            return translator_fingerprint(repo, "HEAD")

        git("init")
        (repo / "Cargo.lock").write_text(base)
        (repo / "Cargo.toml").write_text("[workspace]\n")
        shader = repo / "crates/victory-shader"
        src = shader / "src"
        src.mkdir(parents=True)
        (shader / "Cargo.toml").write_text("[package]\n")
        (src / "msl").mkdir()
        (src / "msl/fragment.rs").write_text("fn print() {}")
        (src / "msl/tests.rs").write_text("fn test() {}")
        (src / "dxil.rs").write_text("fn translate() {}")
        lib = src / "lib.rs"
        lib.write_text("pub fn sources() {}")
        cache = repo / "crates/victory-gpu/src/shader_cache.rs"
        cache.parent.mkdir(parents=True)
        cache.write_text('const TRANSLATION_SWITCHES: &[&str] = &["VICTORY_TEST"];')
        git("add", ".")
        git("commit", "-m", "fixture")
        fingerprint = translator_fingerprint(repo, "HEAD")
        assert translator_fingerprint(repo, "HEAD", {"VICTORY_TEST": "1"}) != fingerprint
        assert translator_fingerprint(repo, "HEAD", {"VICTORY_SHADER_OPT": "1"}) != fingerprint
        (repo / "Cargo.lock").write_text(head)
        git("add", "Cargo.lock")
        git("commit", "-m", "unrelated dependency")
        assert translator_fingerprint(repo, "HEAD") == fingerprint
        # Before the source lists every file of the crate keys the translation.
        for path in (src / "msl/fragment.rs", src / "msl/tests.rs", src / "dxil.rs"):
            assert commit(path, path.read_text() + "// edit\n") != fingerprint
            fingerprint = translator_fingerprint(repo, "HEAD")

        split = commit(lib, """pub const DXIL_SOURCES: &[Source] = sources![
    "dxil.rs",
    "lib.rs",
];
pub const MSL_SOURCES: &[Source] = sources![
    "msl/fragment.rs",
];
pub const TEST_SOURCES: &[&str] = &[
    "msl/tests.rs",
];
""")
        assert split != fingerprint
        selected, listed = dxil_pathspec_files(repo, "HEAD")
        assert selected == listed, (selected, listed)
        # The direct MSL printer's, the test files', an example's, a README's and the build
        # script's edits (or new files of theirs) keep it, as `DEPENDENCY_HASH` hashes no source;
        # a DXIL source's, the crate manifest's or the lists' own edits change it.
        for path in (src / "msl/fragment.rs", src / "msl/tests.rs", shader / "examples/msl_why.rs",
                     shader / "examples/msl_why.rs", shader / "README.md", shader / "tests/dxil.rs",
                     shader / "build.rs", shader / "build.rs", shader / "lock.rs", shader / "lock.rs"):
            assert commit(path, (path.read_text() if path.exists() else "") + "// comment\n") == split
        for path in (src / "dxil.rs", shader / "Cargo.toml", lib):
            changed = commit(path, (path.read_text() if path.exists() else "") + "// edit\n")
            assert changed != split
            split = changed
        lists = lib.read_text()
        for broken in (lists.replace('"dxil.rs"', '"gone.rs"'),  # a listed file missing
                       lists.replace("DXIL_SOURCES: &[Source] = sources![\n    \"dxil.rs\",\n    \"lib.rs\",\n]",
                                     "DXIL_SOURCES: &[Source] = sources![]")):  # an empty list
            assert broken != lists
            try:
                commit(lib, broken)
            except ValueError:
                git("reset", "-q", "--hard", "HEAD~1")
            else:
                raise AssertionError("accepted broken source lists")
    # And in this checkout, if it lists them.
    here = Path(__file__).resolve().parents[2]
    try:
        selected, listed = dxil_pathspec_files(here, "HEAD")
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    else:
        assert selected == listed, ("DXIL_SOURCES pathspec and lib.rs differ", selected ^ listed)
    print("shader_cache_lock_diff selftest passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--provenance", metavar="REV", help="emit translator provenance using JSON env from stdin")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?", help="default: compare HEAD, index, and working tree")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    if args.provenance:
        try:
            env = json.load(sys.stdin)
            rev = translator_revision(args.repo, args.provenance)
            print(json.dumps({
                "build_rev": rev,
                "translator_fingerprint": translator_fingerprint(args.repo, rev, env),
                "translation_switches": {key: env.get(key) for key in translation_switches(args.repo, rev)},
            }))
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"translator provenance unavailable: {error}", file=sys.stderr)
            return 1
        return 0
    if args.base is None:
        parser.error("a base commit is required")
    return check(args.base, args.head)


if __name__ == "__main__":
    sys.exit(main())
