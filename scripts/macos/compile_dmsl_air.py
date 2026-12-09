#!/usr/bin/env python3
"""Compile cached Direct MSL sources into sibling Metal libraries.

Both kinds of `.vmsl` entry are compiled: compute entries (`VMSL`) and pixel program
fragment entries (`VMSF`, `VICTORY_SHADER_DIRECT_MSL_PS=1`). Each library is written as
`<key>.dmsl.metallib` beside its entry, where the runtime looks for it before compiling the
source. Printer refusals are skipped.

Run between the emit-only and normal Metal warm passes, on macOS. A pipeline archive Metal
filled from `newLibraryWithSource` never matches the library compiled here (the AIR differs),
so a Direct MSL archive shard (in the cache's `<64-hex>/` archive folders) that is not newer
than the newest library of its kind is removed, and the warm pass after this script fills it
again from the libraries (`--keep-stale-archives` keeps them). Compute libraries (`VMSL`) date
the `compute-pso-dmsl-*` shards; fragment libraries (`VMSF`) date the render and mesh shards
tagged `-dps` (every shard of a run with `VICTORY_SHADER_DIRECT_MSL_PS=1`), `-dret`, `-pswf`,
`-pscmp` or `-nfcmp`. A shard as old as a library counts as older.

`--verify-only` compiles nothing: it exits 0 only when every source entry has a whole
`.dmsl.metallib`, no Direct MSL archive shard is stale, and each kind with a source has a
fresh non-empty AIR shard a run opens (the warm pass after the compile ran):
`compute-pso-dmsl-v2…-air-<0..7>` for compute, a render or mesh shard tagged `-air` after `-dps`
(shard 0 without its index, 1..7 with it, or a `.g<n>` generation of either) for fragments, its
lever tags the runtime's, each once and in its order (`COMPUTE_AIR`, `GRAPHICS_AIR`). A fresh
shard filled from source (no `-air`), or under a name no run opens, never makes the cache
ready. Shard names compare ignoring ASCII case, as a run on a case-insensitive volume opens them. The macOS launcher runs the
compile with `--strict` between its warm passes, which fails on a failed or missing library
and on a stale shard left in place; `--selftest` runs without Metal.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path


def has_air_header(path: Path) -> bool:
    """Whether `path` is a whole Metal library: an `MTLB` header whose size field (offset 0x10)
    is the file's size, with something after the header's 88 bytes (a header alone holds no
    function). As the launcher (`cache.rs`) and the runtime (`metal_direct_msl::whole_air`)
    check it."""
    try:
        with path.open("rb") as file:
            header = file.read(88)
            size = os.fstat(file.fileno()).st_size
            return (
                len(header) == 88
                and size > 88
                and header[:4] == b"MTLB"
                and int.from_bytes(header[0x10:0x18], "little") == size
            )
    except OSError:
        return False


def take_text(data: bytes, at: int) -> tuple[bytes, int]:
    """A u32 little-endian length and that many UTF-8 bytes at `at`; the text and the offset
    after it. Like `take` in metal_direct_msl_fragment_cache.rs, text that is not UTF-8 is damage."""
    if len(data) < at + 4:
        raise ValueError("truncated VMSF entry")
    size = int.from_bytes(data[at : at + 4], "little")
    end = at + 4 + size
    if len(data) < end:
        raise ValueError("truncated VMSF entry")
    text = data[at + 4 : end]
    try:
        text.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("VMSF text is not UTF-8") from None
    return text, end


def compute_source(data: bytes) -> bytes | None:
    """The MSL of a compute (`VMSL`) entry; None for a printer refusal."""
    if len(data) < 10 or data[4] != 1:
        raise ValueError("invalid VMSL header")
    size = int.from_bytes(data[6:10], "little")
    if len(data) != 10 + size:
        raise ValueError("incorrect VMSL payload length")
    if data[5] == 1:
        return None  # Printer refusal.
    if data[5] != 0 or size == 0:
        raise ValueError("invalid VMSL source entry")
    return data[10:]


def fragment_source(data: bytes) -> bytes | None:
    """The MSL of a fragment (`VMSF`, metal_direct_msl_fragment_cache.rs) entry; None for a
    printer refusal. A source entry is the varyings' count (u32), each varying's name and type,
    then the source, each text a u32 length and its bytes, with nothing after."""
    if len(data) < 6 or data[4] != 1:
        raise ValueError("invalid VMSF header")
    if data[5] == 1:
        _, at = take_text(data, 6)
        if at != len(data):
            raise ValueError("invalid VMSF refusal entry")
        return None  # Printer refusal.
    if data[5] != 0 or len(data) < 10:
        raise ValueError("invalid VMSF source entry")
    count = int.from_bytes(data[6:10], "little")
    if count > (len(data) - 10) // 8:
        raise ValueError("incorrect VMSF varying count")
    at = 10
    for _ in range(2 * count):
        _, at = take_text(data, at)
    source, at = take_text(data, at)
    if at != len(data) or not source:
        raise ValueError("invalid VMSF source entry")
    return source


def entry_source(data: bytes) -> bytes | None:
    """The MSL of a compute or fragment entry; None for a printer refusal."""
    if data.startswith(b"VMSL"):
        return compute_source(data)
    if data.startswith(b"VMSF"):
        return fragment_source(data)
    raise ValueError("invalid VMSL header")


# The two kinds of entry, library and shard.
COMPUTE, FRAGMENT = "compute", "fragment"
KINDS = (COMPUTE, FRAGMENT)


def entry_kind(data: bytes) -> str:
    return COMPUTE if data.startswith(b"VMSL") else FRAGMENT


# The archive folders (`<cache-dir>/<converter fingerprint>`, `PipelineArchive::directory`).
ARCHIVE_DIR = re.compile(r"[0-9a-f]{64}")
# The render and mesh stem tags of shards that hold direct MSL fragments (`metal.rs`
# `archive_stem`, `metal_direct_msl::fragment_archive_suffix`), each a whole part of the name.
DIRECT_GRAPHICS_TAGS = frozenset({"dps", "dret", "pswf", "pscmp", "nfcmp"})
# How many paths a report names per problem.
SAMPLES = 8


# The AIR shards a run opens (`metal.rs` `PipelineArchive::open`, `metal_archive_files.rs`), of
# `ARCHIVE_SHARDS` (8) slots, each optional lever tag at most once and in the order `metal.rs`
# `archive_stem` adds it (`launcher/macos/src/air_shards.rs`). Direct compute:
# `archive_file_name(prefix, shard, numbered=true)` opened by that exact name, never a generation.
COMPUTE_AIR = re.compile(
    r"compute-pso-dmsl-v2(?:-flags)?(?:-rtopt2)?(?:-nfcmp)?(?:-n64)?(?:-lean)?(?:-fb)?(?:-fb2)?(?:-fb3)?(?:-trh|-tr)?(?:-bd)?(?:-rv3)?(?:-tbc)?(?:-agxun)?(?:-eslim)?(?:-agxfp)?(?:-agxvb)?-air-[0-7]\.metallib",
    re.ASCII,
)
# Render and mesh: the stem and its levers, `-dps` and its pixel forms, `-air`, shard 0 without its
# index, 1..7 with it, each a base file or a generation `.g<digits>` of it
# (`RenderArchiveFiles::scan`), all matched ignoring ASCII case.
GRAPHICS_AIR = re.compile(
    r"(?:render-pso(?:-hints)?|mesh-pso(?:-hints)?(?:-mtcap)?)(?:-nfcmp)?(?:-dret)?"
    r"-dps(?:-pswf)?(?:-pscmp)?(?:-lean)?(?:-fb)?(?:-fb2)?(?:-fb3)?(?:-trh|-tr)?(?:-bd)?(?:-rv3)?(?:-tbc)?(?:-agxun)?(?:-eslim)?(?:-agxfp)?(?:-agxvb)?(?:-psopt)?-air(?:-[1-7])?(?:\.g(?P<gen>[0-9]+))?\.metallib",
    re.ASCII | re.IGNORECASE,
)


def ascii_lower(name: str) -> str:
    """`name` with its ASCII letters lowered, as `metal_archive_files.rs` compares names."""
    return "".join(c.lower() if c.isascii() else c for c in name)


def direct_archive_kind(name: str) -> str | None:
    """The kind of Direct MSL pipeline archive shard (or generation) `name` is, ignoring ASCII
    case as `metal_archive_files.rs` `RenderArchiveFiles::scan` (and a case-insensitive
    volume) does; None for any other file, one being staged or a library."""
    name = ascii_lower(name)
    if not name.endswith(".metallib") or name.endswith((".tmp.metallib", ".dmsl.metallib")):
        return None
    stem = name[: -len(".metallib")]
    if stem.startswith("compute-pso-dmsl"):
        return COMPUTE
    if stem.startswith(("render-pso", "mesh-pso")) and DIRECT_GRAPHICS_TAGS & set(re.split(r"[-.]", stem)):
        return FRAGMENT
    return None


def usable_air_archive(name: str, kind: str) -> bool:
    """Whether the Direct MSL shard `name` of `kind` (`direct_archive_kind`) is an AIR shard a
    run opens, holding pipelines built from `.dmsl.metallib` libraries: a compute
    `COMPUTE_AIR` shard, or a render or mesh `GRAPHICS_AIR` shard or generation (`-dps…-air`,
    `metal.rs` `graphics_archive_prefix`), its tags the runtime's, each once and in its order. Every other Direct MSL shard was
    filled from source or is one no run opens: it is purged when stale, but never makes the
    cache ready. `cache.rs` `air_archive`."""
    if kind == COMPUTE:
        return COMPUTE_AIR.fullmatch(name) is not None
    found = GRAPHICS_AIR.fullmatch(name)
    if found is None:
        return False
    # `generation_index`: a u64
    return found["gen"] is None or int(found["gen"]) < 1 << 64


def direct_archives(cache_dir: Path) -> list[tuple[Path, str]]:
    found = []
    for folder in sorted(cache_dir.iterdir()):
        if ARCHIVE_DIR.fullmatch(folder.name) and folder.is_dir():
            for path in sorted(folder.iterdir()):
                kind = direct_archive_kind(path.name)
                if kind and path.is_file():
                    found.append((path, kind))
    return found


def newest_air_ns(cache_dir: Path) -> dict[str, int]:
    """The newest whole `.dmsl.metallib`'s mtime in nanoseconds of each kind that has one, by
    the kind of the source entry beside it."""
    newest: dict[str, int] = {}
    for path in entries_of(cache_dir):
        library = path.with_suffix(".dmsl.metallib")
        if not has_air_header(library):
            continue
        try:
            data = path.read_bytes()
            source = entry_source(data)
            if source is None:
                continue
            kind = entry_kind(data)
            made = library.stat().st_mtime_ns
        except (OSError, ValueError):
            continue
        newest[kind] = max(newest.get(kind, made), made)
    return newest


def stale_archives(cache_dir: Path, newest: dict[str, int] | None = None) -> list[Path]:
    """The Direct MSL archive shards not newer than the newest `.dmsl.metallib` of their kind: a
    shard written in the same tick as a library may predate it, so a tie is stale."""
    if newest is None:
        newest = newest_air_ns(cache_dir)
    return [path for path, kind in direct_archives(cache_dir) if kind in newest and path.stat().st_mtime_ns <= newest[kind]]


def fresh_archives(cache_dir: Path, newest: dict[str, int] | None = None) -> dict[str, int]:
    """How many non-empty AIR archive shards (`usable_air_archive`) of each kind are not stale."""
    if newest is None:
        newest = newest_air_ns(cache_dir)
    counts = dict.fromkeys(KINDS, 0)
    for path, kind in direct_archives(cache_dir):
        if not usable_air_archive(path.name, kind):
            continue
        stat = path.stat()
        if stat.st_size > 0 and (kind not in newest or stat.st_mtime_ns > newest[kind]):
            counts[kind] += 1
    return counts


def invalidate_stale_archives(cache_dir: Path, newest: dict[str, int] | None = None) -> int:
    removed = 0
    for path in stale_archives(cache_dir, newest=newest):
        try:
            path.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    return removed


def entries_of(cache_dir: Path) -> list[Path]:
    return sorted(path for path in cache_dir.iterdir() if path.suffix == ".vmsl" and path.is_file())


def verify(cache_dir: Path, need_archives: bool = True) -> dict:
    """Whether the cache is fully AIR-warmed: every source entry (`VMSL` and `VMSF`) has a whole
    sibling `.dmsl.metallib`, no Direct MSL archive shard is as old as or older than the newest
    of those of its kind, and (`need_archives`: after the warm pass that follows the compile)
    each kind with a source has at least one fresh non-empty AIR shard (`usable_air_archive`):
    a shard filled from source never serves the libraries."""
    sources = dict.fromkeys(KINDS, 0)
    refused = 0
    missing: list[str] = []
    invalid: list[str] = []
    for path in entries_of(cache_dir):
        try:
            data = path.read_bytes()
            source = entry_source(data)
        except (OSError, ValueError) as error:
            invalid.append(f"{path.name}: {error}")
            continue
        if source is None:
            refused += 1
            continue
        sources[entry_kind(data)] += 1
        if not has_air_header(path.with_suffix(".dmsl.metallib")):
            missing.append(path.name)
    stale = [str(path.relative_to(cache_dir)) for path in stale_archives(cache_dir)]
    fresh = fresh_archives(cache_dir)
    reasons = []
    if missing:
        reasons.append(f"{len(missing)} Direct MSL source entries have no whole .dmsl.metallib (run compile_dmsl_air.py)")
    if invalid:
        reasons.append(f"{len(invalid)} .vmsl entries do not read back")
    if stale:
        reasons.append(f"{len(stale)} Direct MSL archive shards are not newer than the newest .dmsl.metallib of their kind (warm again after compile_dmsl_air.py)")
    for kind in KINDS if need_archives else ():
        if sources[kind] and not fresh[kind]:
            reasons.append(f"no Direct MSL {kind} AIR archive shard is newer than the {kind} libraries (warm again after compile_dmsl_air.py)")
    return {
        "verified": not reasons,
        "vmsl_sources": sum(sources.values()),
        "vmsl_compute_sources": sources[COMPUTE],
        "vmsl_fragment_sources": sources[FRAGMENT],
        "vmsl_refused": refused,
        "missing_air": len(missing),
        "invalid_vmsl": len(invalid),
        "stale_archives": len(stale),
        "compute_archives": fresh[COMPUTE],
        "fragment_archives": fresh[FRAGMENT],
        "reasons": reasons,
        "samples": {"missing_air": missing[:SAMPLES], "invalid_vmsl": invalid[:SAMPLES], "stale_archives": stale[:SAMPLES]},
    }


def _signal_pid(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _snapshot_children() -> dict[int, list[int]]:
    try:
        run = subprocess.run(
            ["ps", "-axo", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    children_by_ppid: dict[int, list[int]] = {}
    for line in run.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        children_by_ppid.setdefault(ppid, []).append(pid)
    return children_by_ppid


def _collect_descendants(root_pid: int, children_by_ppid: dict[int, list[int]]) -> list[int]:
    visited = {root_pid}
    descendants: list[int] = []
    queue = [root_pid]
    while queue:
        parent = queue.pop(0)
        for child in children_by_ppid.get(parent, ()):
            if child not in visited:
                visited.add(child)
                descendants.append(child)
                queue.append(child)
    return descendants


def _kill_process_tree(root_pid: int) -> None:
    if os.name != "posix":
        try:
            os.kill(root_pid, signal.SIGTERM)
        except OSError:
            pass
        return
    # Freeze root_pid and its descendants before SIGKILL so a child cannot fork
    # a grandchild into the race window between snapshotting and killing.
    _signal_pid(root_pid, signal.SIGSTOP)
    stopped = {root_pid}
    ordered: list[int] = []
    for _ in range(4):
        descendants = _collect_descendants(root_pid, _snapshot_children())
        new_pids = [pid for pid in descendants if pid not in stopped]
        if not new_pids:
            break
        for pid in new_pids:
            _signal_pid(pid, signal.SIGSTOP)
            stopped.add(pid)
            ordered.append(pid)
    for pid in reversed(ordered):
        _signal_pid(pid, signal.SIGKILL)
    _signal_pid(root_pid, signal.SIGKILL)


METAL_COMPILE_FLAGS = ("-std=metal3.2", "-w")

_CLONEFILE = None
if sys.platform == "darwin":
    try:
        _libsystem = ctypes.CDLL("libSystem.B.dylib")
        _clonefile_fn = _libsystem.clonefile
        _clonefile_fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        _clonefile_fn.restype = ctypes.c_int
        _CLONEFILE = _clonefile_fn
    except (OSError, AttributeError):
        _CLONEFILE = None


@dataclass(frozen=True)
class MetalToolchain:
    cmd_prefix: tuple[str, ...]
    version_text: str | None
    compiler_id: str | None
    resolved: bool
    sdk_path: str | None = None
    sdk_version: str | None = None


@dataclass(frozen=True)
class EntryResult:
    status: str
    diagnostic: str | None = None
    kind: str | None = None
    out_mtime_ns: int | None = None
    missing_air: bool = False
    invalid_vmsl: bool = False
    refused: bool = False
    cas_hit: bool = False
    cas_miss: bool = False


def compute_compiler_id(
    version_text: str,
    flags: tuple[str, ...] = METAL_COMPILE_FLAGS,
    metal_path: str = "",
    sdk_path: str = "",
    sdk_version: str = "",
) -> str:
    parts = (version_text, metal_path, sdk_path, sdk_version, " ".join(flags))
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def cas_key_for(compiler_id: str, source: bytes) -> str:
    return hashlib.sha256((compiler_id + "\0").encode("utf-8") + source).hexdigest()


def cas_path_for(air_cache_dir: Path, cas_key: str) -> Path:
    return air_cache_dir / cas_key[:2] / f"{cas_key}.metallib"


def _run_probe_stdout(cmd: list[str], timeout_secs: int = 10) -> str | None:
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_secs)
    except (OSError, subprocess.SubprocessError):
        return None
    if run.returncode != 0:
        return None
    value = run.stdout.strip()
    return value or None


def _run_probe_version(
    cmd: list[str],
    timeout_secs: int = 10,
    env: dict[str, str] | None = None,
) -> str | None:
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_secs, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    if run.returncode != 0:
        return None
    combined = ((run.stdout or "") + "\n" + (run.stderr or "")).strip()
    return combined or None


def resolve_metal_toolchain(timeout_secs: int = 10) -> MetalToolchain:
    """Resolve `metal` binary, macOS SDK path/version, and compiler version identity once per run."""
    metal_path = _run_probe_stdout(["xcrun", "-sdk", "macosx", "--find", "metal"], timeout_secs)
    sdk_path = _run_probe_stdout(["xcrun", "-sdk", "macosx", "--show-sdk-path"], timeout_secs) if metal_path else None
    if metal_path and sdk_path:
        sdk_version = _run_probe_stdout(["xcrun", "-sdk", "macosx", "--show-sdk-version"], timeout_secs) or ""
        probe_env = {**os.environ, "SDKROOT": sdk_path}
        version_text = _run_probe_version([metal_path, "--version"], timeout_secs, env=probe_env)
        compiler_id = (
            compute_compiler_id(
                version_text,
                METAL_COMPILE_FLAGS,
                metal_path=metal_path,
                sdk_path=sdk_path,
                sdk_version=sdk_version,
            )
            if version_text
            else None
        )
        return MetalToolchain(
            cmd_prefix=(metal_path, *METAL_COMPILE_FLAGS, "-x", "metal", "-"),
            version_text=version_text,
            compiler_id=compiler_id,
            resolved=True,
            sdk_path=sdk_path,
            sdk_version=sdk_version,
        )
    version_text = _run_probe_version(["xcrun", "-sdk", "macosx", "metal", "--version"], timeout_secs)
    compiler_id = (
        compute_compiler_id(
            version_text,
            METAL_COMPILE_FLAGS,
            metal_path=metal_path or "",
            sdk_path=sdk_path or "",
            sdk_version="",
        )
        if version_text
        else None
    )
    return MetalToolchain(
        cmd_prefix=("xcrun", "-sdk", "macosx", "metal", *METAL_COMPILE_FLAGS, "-x", "metal", "-"),
        version_text=version_text,
        compiler_id=compiler_id,
        resolved=False,
        sdk_path=sdk_path,
        sdk_version="",
    )


def _clone_or_copy(src: Path, dst: Path) -> None:
    """Materialize `src` to new path `dst` via APFS `clonefile` on Darwin, else `shutil.copy2`.
    Never uses hard links so seeds never share mutable inodes with the CAS."""
    if _CLONEFILE is not None:
        try:
            if _CLONEFILE(os.fsencode(src), os.fsencode(dst), 0) == 0:
                return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _publish_to_cas(src: Path, cas_path: Path) -> None:
    cas_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cas = cas_path.parent / f".tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(6)}"
    try:
        _clone_or_copy(src, tmp_cas)
        os.replace(tmp_cas, cas_path)
    finally:
        tmp_cas.unlink(missing_ok=True)


def _materialize_from_cas(cas_path: Path, output: Path, stem: str) -> bool:
    if not has_air_header(cas_path):
        return False
    tmp_dst = output.parent / f".{stem}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(6)}.metallib"
    try:
        _clone_or_copy(cas_path, tmp_dst)
        if not has_air_header(tmp_dst):
            return False
        os.utime(tmp_dst, None)
        os.replace(tmp_dst, output)
        return True
    except OSError:
        return False
    finally:
        tmp_dst.unlink(missing_ok=True)


def _entry_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return -1


def entries_lpt(entries: list[Path]) -> list[Path]:
    """Longest-Processing-Time-first ordering by `.vmsl` file size descending, deterministic tie-break."""
    return sorted(entries, key=lambda path: (-_entry_size(path), path.name))


def xcrun_compile(
    source: bytes,
    output: Path,
    timeout_secs: int,
    toolchain: MetalToolchain | None = None,
) -> None:
    if toolchain is not None:
        cmd = [*toolchain.cmd_prefix, "-o", str(output)]
        env = {**os.environ, "SDKROOT": toolchain.sdk_path} if toolchain.sdk_path else None
    else:
        cmd = [
            "xcrun", "-sdk", "macosx", "metal", *METAL_COMPILE_FLAGS,
            "-x", "metal", "-", "-o", str(output),
        ]
        env = None
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(input=source, timeout=timeout_secs)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc.pid)
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        except BaseException:
            _kill_process_tree(proc.pid)
            proc.wait()
            raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=stdout, stderr=stderr)


def compile_entry_detailed(
    path: Path,
    timeout_secs: int,
    compiler=xcrun_compile,
    air_cache_dir: Path | None = None,
    compiler_id: str | None = None,
    *,
    resolve_context=None,
    on_cas_publish_error=None,
) -> EntryResult:
    try:
        data = path.read_bytes()
        source = entry_source(data)
    except (OSError, ValueError) as error:
        return EntryResult(status="failed", diagnostic=f"{path}: {error}", invalid_vmsl=True)

    kind = entry_kind(data)
    if source is None:
        return EntryResult(status="skipped", kind=kind, refused=True)

    output = path.with_suffix(".dmsl.metallib")
    if has_air_header(output):
        try:
            out_mtime_ns = output.stat().st_mtime_ns
        except OSError:
            out_mtime_ns = None
        return EntryResult(status="skipped", kind=kind, out_mtime_ns=out_mtime_ns)

    if resolve_context is not None:
        compiler, air_cache_dir, compiler_id = resolve_context()

    cas_path: Path | None = None
    if air_cache_dir is not None and compiler_id is not None:
        cas_key = cas_key_for(compiler_id, source)
        cas_path = cas_path_for(air_cache_dir, cas_key)
        if _materialize_from_cas(cas_path, output, path.stem):
            try:
                out_mtime_ns = output.stat().st_mtime_ns
            except OSError:
                out_mtime_ns = None
            return EntryResult(status="compiled", kind=kind, out_mtime_ns=out_mtime_ns, cas_hit=True)

    cas_miss = cas_path is not None
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.stem}-", suffix=".metallib", delete=False
        ) as file:
            temporary = Path(file.name)
        compiler(source, temporary, timeout_secs)
        if not has_air_header(temporary):
            raise ValueError("Metal compiler did not produce a complete MTLB library")
        if cas_path is not None:
            try:
                _publish_to_cas(temporary, cas_path)
            except OSError as exc:
                if on_cas_publish_error is not None:
                    on_cas_publish_error(cas_path, exc)
                else:
                    print(f"warning: failed to publish AIR to CAS {cas_path}: {exc}", file=sys.stderr)
        temporary.replace(output)
        try:
            out_mtime_ns = output.stat().st_mtime_ns
        except OSError:
            out_mtime_ns = None
        return EntryResult(status="compiled", kind=kind, out_mtime_ns=out_mtime_ns, cas_miss=cas_miss)
    except subprocess.TimeoutExpired as error:
        return EntryResult(
            status="failed",
            diagnostic=f"{path}: metal timed out after {error.timeout} seconds",
            kind=kind,
            missing_air=True,
            cas_miss=cas_miss,
        )
    except subprocess.CalledProcessError as error:
        diagnostic = error.stderr.decode(errors="replace").strip()
        return EntryResult(
            status="failed",
            diagnostic=f"{path}: metal exited {error.returncode}: {diagnostic[-2000:]}",
            kind=kind,
            missing_air=True,
            cas_miss=cas_miss,
        )
    except (OSError, ValueError) as error:
        return EntryResult(
            status="failed",
            diagnostic=f"{path}: {error}",
            kind=kind,
            missing_air=True,
            cas_miss=cas_miss,
        )
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def compile_one(path: Path, timeout_secs: int, compiler=xcrun_compile) -> tuple[str, str | None]:
    result = compile_entry_detailed(path, timeout_secs, compiler=compiler)
    return result.status, result.diagnostic


def compile_cache(
    cache_dir: Path,
    jobs: int,
    timeout_secs: int,
    keep_stale: bool,
    compiler=xcrun_compile,
    air_cache_dir: Path | None = None,
    compiler_id: str | None = None,
) -> dict:
    """Compiles every missing library, then removes the archive shards they make stale."""
    start = time.monotonic()
    entries = entries_lpt(entries_of(cache_dir))

    resolve_lock = threading.Lock()
    resolved_ctx: tuple | None = None

    def resolve_context():
        nonlocal resolved_ctx
        if resolved_ctx is not None:
            return resolved_ctx
        with resolve_lock:
            if resolved_ctx is not None:
                return resolved_ctx
            eff_compiler = compiler
            eff_compiler_id = compiler_id
            eff_air_cache_dir = air_cache_dir
            if compiler is xcrun_compile:
                toolchain = resolve_metal_toolchain()
                eff_compiler = partial(xcrun_compile, toolchain=toolchain)
                if eff_compiler_id is None:
                    eff_compiler_id = toolchain.compiler_id
            if eff_air_cache_dir is not None and eff_compiler_id is None:
                print(
                    "warning: metal --version failed or returned empty output; disabling AIR CAS for this run",
                    file=sys.stderr,
                )
                eff_air_cache_dir = None
            resolved_ctx = (eff_compiler, eff_air_cache_dir, eff_compiler_id)
            return resolved_ctx

    cas_warn_lock = threading.Lock()
    cas_warned = False

    def warn_cas_publish(cas_path: Path, exc: OSError) -> None:
        nonlocal cas_warned
        with cas_warn_lock:
            if not cas_warned:
                cas_warned = True
                print(f"warning: failed to publish AIR to CAS {cas_path}: {exc}", file=sys.stderr)

    stats = {
        "total_vmsl": len(entries),
        "skipped": 0,
        "compiled": 0,
        "failed": 0,
        "cas_hits": 0,
        "cas_misses": 0,
    }
    newest: dict[str, int] = {}
    missing_air = 0
    worker = partial(
        compile_entry_detailed,
        timeout_secs=timeout_secs,
        compiler=compiler,
        air_cache_dir=air_cache_dir,
        compiler_id=compiler_id,
        resolve_context=resolve_context,
        on_cas_publish_error=warn_cas_publish,
    )
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for result in pool.map(worker, entries):
            stats[result.status] += 1
            if result.cas_hit:
                stats["cas_hits"] += 1
            if result.cas_miss:
                stats["cas_misses"] += 1
            if result.missing_air:
                missing_air += 1
            if result.kind is not None and result.out_mtime_ns is not None:
                prev = newest.get(result.kind)
                if prev is None or result.out_mtime_ns > prev:
                    newest[result.kind] = result.out_mtime_ns
            if result.diagnostic:
                print(result.diagnostic, file=sys.stderr)

    stale = stale_archives(cache_dir, newest=newest)
    if keep_stale:
        stats["invalidated_archives"] = 0
        stats["stale_archives"] = len(stale)
    else:
        removed = 0
        for path in stale:
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
        stats["invalidated_archives"] = removed
        stats["stale_archives"] = 0
    stats["missing_air"] = missing_air
    stats["elapsed_secs"] = round(time.monotonic() - start, 3)
    return stats


@contextlib.contextmanager
def _isolated_cas_env():
    saved = os.environ.pop("VICTORY_METAL_AIR_CAS_DIR", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["VICTORY_METAL_AIR_CAS_DIR"] = saved


def selftest() -> int:
    """Checks the entry parsing, the compile, the archive invalidation, `--strict` and
    `--verify-only` against a synthetic cache, with a stand-in for the Metal compiler."""
    with _isolated_cas_env():
        return _selftest_body()


def _selftest_body() -> int:
    def library(size: int = 120) -> bytes:
        header = bytearray(b"MTLB" + bytes(size - 4))
        header[0x10:0x18] = size.to_bytes(8, "little")
        return bytes(header)

    def compute(source: bytes | None) -> bytes:
        if source is None:
            return b"VMSL\x01\x01" + (4).to_bytes(4, "little") + b"nope"
        return b"VMSL\x01\x00" + len(source).to_bytes(4, "little") + source

    def text(data: bytes) -> bytes:
        return len(data).to_bytes(4, "little") + data

    def fragment(source: bytes | None) -> bytes:
        if source is None:
            return b"VMSF\x01\x01" + text(b"refused")
        return b"VMSF\x01\x00" + (1).to_bytes(4, "little") + text(b"v0") + text(b"float4") + text(source)

    def fake_metal(source: bytes, output: Path, _timeout: int) -> None:
        if b"#error" in source:
            raise subprocess.CalledProcessError(1, "metal", stderr=b"error: forced")
        output.write_bytes(library())

    def stamp(path: Path, ns: int) -> None:
        os.utime(path, ns=(ns, ns))

    def mtime(path: Path) -> int:
        return path.stat().st_mtime_ns

    failures: list[str] = []

    def check(condition: bool, what: str) -> None:
        if not condition:
            failures.append(what)

    with tempfile.TemporaryDirectory(prefix="dmsl-air-selftest-") as tmp:
        cache = Path(tmp)
        archives = cache / ("ab" * 32)
        archives.mkdir()
        (cache / ("zz" * 32)).mkdir()  # not hex: never an archive folder
        (cache / "a.vmsl").write_bytes(compute(b"kernel void k() {}"))
        (cache / "b.vmsl").write_bytes(fragment(b"fragment float4 f() { return 0; }"))
        (cache / "c.vmsl").write_bytes(compute(None))
        (cache / "d.vmsl").write_bytes(fragment(None))

        # parsing: both kinds, refusals, damage (a refusal cut after its 6-byte header included)
        check(entry_source(compute(b"x")) == b"x", "VMSL source")
        check(entry_source(fragment(b"y")) == b"y", "VMSF source")
        check(entry_source(compute(None)) is None and entry_source(fragment(None)) is None, "refusals")
        for damaged in (
            b"VMSL\x01\x00\x09\x00\x00\x00x", b"VMSX\x01\x00", fragment(b"y")[:-1], b"VMSF\x01\x01",
            fragment(None)[:-1], fragment(None) + b"x", b"VMSF\x01\x01" + text(b"\xff\xfe"), b"VMSL\x01\x01",
        ):
            try:
                entry_source(damaged)
                failures.append(f"damaged entry read: {damaged!r}")
            except ValueError:
                pass
        check(has_air_header(cache / "missing.dmsl.metallib") is False, "absent library")
        # an 88-byte header with no payload is no library; one byte more is
        probe = cache / "probe.metallib"
        for size, whole in ((88, False), (89, True), (120, True)):
            probe.write_bytes(library(size))
            check(has_air_header(probe) is whole, f"a {size}-byte library")
        probe.unlink()
        # shard names: whole tags only, `-dps` included
        for name, kind in (
            ("render-pso-dps-0.metallib", FRAGMENT), ("mesh-pso-hints-dps-3.g2.metallib", FRAGMENT),
            ("compute-pso-dmsl-v2-air-1.metallib", COMPUTE), ("render-pso-dpsx-0.metallib", None),
            ("render-pso-0.metallib", None), ("render-pso-dps-0.tmp.metallib", None),
        ):
            check(direct_archive_kind(name) == kind, f"shard kind of {name}")
        # only `-air` shards (after `-dps` for fragments) serve the libraries, and of those only
        # the names a run opens: compute `-air-<0..7>` without generations, render and mesh
        # shard 0 without `-0`, 1..7 with their index, either with a `.g<n>` generation
        for name, kind, usable in (
            ("compute-pso-dmsl-v2-air-1.metallib", COMPUTE, True), ("compute-pso-dmsl-v2-n64-air-0.metallib", COMPUTE, True),
            ("compute-pso-dmsl-v2-flags-rtopt2-nfcmp-n64-air-7.metallib", COMPUTE, True),
            ("compute-pso-dmsl-v2-n64-air.g3.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-8.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-air.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-1.g1.metallib", COMPUTE, False),
            ("compute-pso-dmsl-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-01.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-flags-nfcmp-n64-2.metallib", COMPUTE, False),
            ("render-pso-dps-air.metallib", FRAGMENT, True), ("render-pso-dps-air.g1.metallib", FRAGMENT, True),
            ("render-pso-dps-air-1.g1.metallib", FRAGMENT, True), ("mesh-pso-hints-dps-pswf-air-7.g2.metallib", FRAGMENT, True),
            ("render-pso-hints-dps-air.metallib", FRAGMENT, True), ("mesh-pso-dps-pswf-pscmp-air-3.g2.metallib", FRAGMENT, True),
            ("RENDER-PSO-DPS-AIR-2.G1.METALLIB", FRAGMENT, True),
            ("render-pso-dps-air-0.metallib", FRAGMENT, False), ("render-pso-dps-air-0.g1.metallib", FRAGMENT, False),
            ("render-pso-dps-air-8.metallib", FRAGMENT, False), ("mesh-pso-dps-air-0.g1.metallib", FRAGMENT, False),
            ("render-pso-dps-air.g.metallib", FRAGMENT, False), ("render-pso-dps-air-12.metallib", FRAGMENT, False),
            ("render-pso-dps-air.g18446744073709551616.metallib", FRAGMENT, False),
            ("render-pso-hints-nfcmp.metallib", FRAGMENT, False), ("render-pso-dps-0.metallib", FRAGMENT, False),
            ("render-pso-nfcmp-air-1.metallib", FRAGMENT, False), ("render-pso-dps-pswf-1.metallib", FRAGMENT, False),
            # the runtime's tags only, each once and in its order (Astra Max's `-rtopt` for
            # `-rtopt2`, and `-hints` after `-dps`)
            ("compute-pso-dmsl-v2-rtopt-air-0.metallib", COMPUTE, False),
            ("render-pso-dps-hints-air.g1.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-n64-flags-air-0.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-flags-flags-air-0.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-tgcap-air-0.metallib", COMPUTE, False),
            ("COMPUTE-PSO-DMSL-V2-AIR-0.METALLIB", COMPUTE, False),
            ("mesh-pso-mtcap-hints-dps-air.metallib", FRAGMENT, False), ("render-pso-mtcap-dps-air.metallib", FRAGMENT, False),
            ("render-pso-dret-nfcmp-dps-air.metallib", FRAGMENT, False),
            ("render-pso-dps-pscmp-pswf-air.metallib", FRAGMENT, False), ("render-pso-dps-air-lean.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-lean-n64-air-0.metallib", COMPUTE, False), ("render-pso-dps-lean-pswf-air.metallib", FRAGMENT, False), ("render-pso-dps-dps-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-fb-lean-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-fb-0.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-bd-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-bd-0.metallib", COMPUTE, False),
            ("render-pso-dps-air-fb.metallib", FRAGMENT, False), ("render-pso-dps-fb-lean-air.metallib", FRAGMENT, False), ("render-pso-dps-fb-pswf-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-tr-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-trh-tr-air-0.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-tr-trh-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-tr-0.metallib", COMPUTE, False),
            ("render-pso-dps-air-tr.metallib", FRAGMENT, False), ("render-pso-dps-trh-tr-air.metallib", FRAGMENT, False), ("render-pso-dps-tr-fb-air.metallib", FRAGMENT, False),
            ("render-pso-dps-air-bd.metallib", FRAGMENT, False), ("render-pso-dps-bd-fb-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-rv3-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-rv3-0.metallib", COMPUTE, False),
            ("render-pso-dps-air-rv3.metallib", FRAGMENT, False), ("render-pso-dps-rv3-fb-air.metallib", FRAGMENT, False), ("render-pso-dps-rv3-lean-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-tbc-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-tbc-0.metallib", COMPUTE, False),
            ("render-pso-dps-air-tbc.metallib", FRAGMENT, False), ("render-pso-dps-tbc-fb-air.metallib", FRAGMENT, False), ("render-pso-dps-tbc-lean-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-agxun-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-agxun-0.metallib", COMPUTE, False),
            ("compute-pso-dmsl-v2-agxun-agxun-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-agxsp-air-0.metallib", COMPUTE, False),
            ("render-pso-dps-air-agxun.metallib", FRAGMENT, False), ("render-pso-dps-agxun-fb-air.metallib", FRAGMENT, False),
            ("render-pso-dps-agxun-agxun-air.metallib", FRAGMENT, False), ("render-pso-dps-agxsp-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-eslim-air-0.metallib", COMPUTE, True), ("compute-pso-dmsl-v2-lean-fb-eslim-air-0.metallib", COMPUTE, True),
            ("compute-pso-dmsl-v2-eslim-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-eslim-0.metallib", COMPUTE, False),
            ("render-pso-dps-eslim-air.metallib", FRAGMENT, True), ("render-pso-dps-pswf-lean-fb-eslim-air.metallib", FRAGMENT, True),
            ("render-pso-dps-air-eslim.metallib", FRAGMENT, False), ("render-pso-dps-eslim-fb-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-agxvb-fb-air-0.metallib", COMPUTE, False), ("compute-pso-dmsl-v2-air-agxvb-0.metallib", COMPUTE, False),
            ("render-pso-dps-air-agxvb.metallib", FRAGMENT, False), ("render-pso-dps-agxvb-fb-air.metallib", FRAGMENT, False),
            ("compute-pso-dmsl-v2-psopt-air-0.metallib", COMPUTE, False),
            ("render-pso-dps-psopt-air.metallib", FRAGMENT, True), ("render-pso-dps-air-psopt.metallib", FRAGMENT, False),
            ("render-pso-dps-psopt-agxvb-air.metallib", FRAGMENT, False), ("mesh-pso-dps-agxvb-psopt-air.metallib", FRAGMENT, True),
            ("render-pso-dps-air-air.metallib", FRAGMENT, False), ("render-pso-hintsx-dps-air.metallib", FRAGMENT, False),
            ("render-pso-dps-air.g1.g2.metallib", FRAGMENT, False),
            ("mesh-pso-hints-mtcap-nfcmp-dret-dps-pswf-pscmp-air-7.g18446744073709551615.metallib", FRAGMENT, True),
            ("compute-pso-dmsl-v2-flags-rtopt2-air-6.metallib", COMPUTE, True),
        ):
            check(direct_archive_kind(name) == kind and usable_air_archive(name, kind) is usable, f"usable {name}")
        # every name `metal.rs` `archive_stem` gives an AIR shard: compute's four levers, render's
        # three and mesh's four, the two pixel forms, 8 shards and a generation
        def levers(tags: tuple[str, ...]) -> list[str]:
            found = [""]
            for tag in tags:
                found = [*found, *(f"{head}-{tag}" for head in found)]
            return found

        for head in levers(("flags", "rtopt2", "nfcmp", "n64", "lean", "fb", "fb2", "fb3")):
            for tr in ("", "-trh", "-tr"):
                for tail in levers(("bd", "rv3", "tbc", "agxun", "eslim", "agxfp", "agxvb")):
                    for shard in range(8):
                        name = f"compute-pso-dmsl-v2{head}{tr}{tail}-air-{shard}.metallib"
                        check(usable_air_archive(name, COMPUTE), f"runtime name {name}")
        for stem, tags in (("render-pso", ("hints", "nfcmp", "dret")), ("mesh-pso", ("hints", "mtcap", "nfcmp", "dret"))):
            for head in levers(tags):
                for forms in levers(("pswf", "pscmp", "lean", "fb", "fb2", "fb3")):
                    for tr in ("", "-trh", "-tr"):
                        for tail in levers(("bd", "rv3", "tbc", "agxun", "eslim", "agxfp", "agxvb", "psopt")):
                            for shard in range(8):
                                base = f"{stem}{head}-dps{forms}{tr}{tail}-air" + (f"-{shard}" if shard else "")
                                for name in (f"{base}.metallib", f"{base}.g7.metallib"):
                                    check(direct_archive_kind(name) == FRAGMENT and usable_air_archive(name, FRAGMENT), f"runtime name {name}")

        # before any compile: two sources without libraries, nothing stale yet
        old = archives / "compute-pso-dmsl-v2-flags-nfcmp-n64-air-3.metallib"
        tagged = [archives / name for name in (
            "render-pso-hints-nfcmp-0.metallib", "mesh-pso-dret-1.metallib",
            "render-pso-pswf-2.metallib", "mesh-pso-pscmp-4.metallib", "compute-pso-dmsl-v2-5.g2.metallib",
            "render-pso-dps-6.metallib", "mesh-pso-hints-dps-7.g2.metallib", "compute-pso-dmsl-v2-air-8.metallib",
            # a generation in capitals, which a run on a case-insensitive volume still opens
            "MESH-PSO-DPS-AIR-2.G1.METALLIB",
        )]
        kept = [archives / name for name in (
            "compute-pso-flags-3.metallib", "render-pso-hints-0.metallib", "mesh-pso-1.metallib",
            "compute-pso-dmsl-v2-6.tmp.metallib", "render-pso-dpsx-9.metallib",
        )] + [cache / ("zz" * 32) / "compute-pso-dmsl-v2-0.metallib"]
        for path in [old, *tagged, *kept]:
            path.write_bytes(library())
            stamp(path, 1_000_000_000)
        report = verify(cache)
        check(not report["verified"], "verify fails before the compile")
        check((report["vmsl_sources"], report["vmsl_refused"], report["missing_air"]) == (2, 2, 2), f"counts {report}")
        check((report["vmsl_compute_sources"], report["vmsl_fragment_sources"]) == (1, 1), f"kinds {report}")
        check(report["stale_archives"] == 0, "no library yet, nothing stale")

        # the compile writes both libraries, skips refusals and removes every stale direct shard
        stats = compile_cache(cache, 2, 5, keep_stale=False, compiler=fake_metal)
        check((stats["compiled"], stats["skipped"], stats["failed"]) == (2, 2, 0), f"compile {stats}")
        check(stats["invalidated_archives"] == 1 + len(tagged), f"invalidated {stats}")
        check((stats["missing_air"], stats["stale_archives"]) == (0, 0), f"after {stats}")
        check(not old.exists() and not any(path.exists() for path in tagged), "stale direct shards removed")
        check(all(path.exists() for path in kept), "MSC shards, staged saves and non-archive folders kept")
        check(verify(cache, need_archives=False)["verified"], "the libraries are whole after the compile")
        # before the warm pass: no fresh shard of either kind
        report = verify(cache)
        check(not report["verified"] and len(report["reasons"]) == 2, f"no shard yet {report}")

        # the warm pass writes a shard of each kind, 1 s newer than every library the two
        # workers wrote, whichever finished last
        later = max(mtime(cache / "a.dmsl.metallib"), mtime(cache / "b.dmsl.metallib")) + 1_000_000_000
        # fresh shards filled from source (no `-air`, or no `-dps` before it) serve no library, nor
        # does an AIR shard no run opens:
        # still not ready, and a compile removes them once the libraries are newer
        source_shards = [archives / name for name in (
            "compute-pso-dmsl-v2-0.metallib", "render-pso-hints-nfcmp.metallib", "render-pso-dps-0.metallib",
            "mesh-pso-nfcmp-air-1.metallib",
            # and AIR shards under names no run opens
            "compute-pso-dmsl-v2-n64-air.g3.metallib", "compute-pso-dmsl-v2-air-8.metallib",
            "render-pso-dps-air-0.g1.metallib", "render-pso-dps-air-8.metallib",
        )]
        for path in source_shards:
            path.write_bytes(library())
            stamp(path, later)
        report = verify(cache)
        check(not report["verified"] and (report["compute_archives"], report["fragment_archives"]) == (0, 0), f"source shards only {report}")
        check(sum("AIR archive shard" in reason for reason in report["reasons"]) == 2, f"both kinds want an AIR shard {report}")
        for path in source_shards:
            stamp(path, 1_000_000_000)
        check(stale_archives(cache) == sorted(source_shards), f"stale source shards {stale_archives(cache)}")
        check(invalidate_stale_archives(cache) == len(source_shards), "stale source shards removed")
        shard = archives / "render-pso-hints-dps-air.metallib"
        for path in (old, shard):
            path.write_bytes(library())
            stamp(path, later)
        report = verify(cache)
        check(report["verified"] and (report["compute_archives"], report["fragment_archives"]) == (1, 1), f"warmed {report}")
        # a shard as old as the newest library of its kind is stale
        stamp(old, mtime(cache / "a.dmsl.metallib"))
        report = verify(cache)
        check(not report["verified"] and report["stale_archives"] == 1, f"a tie is stale {report}")
        # a fragment library newer than every shard makes only the fragment shard stale
        stamp(old, later)
        stamp(cache / "b.dmsl.metallib", later + 1_000_000_000)
        check(stale_archives(cache) == [shard], f"fragment only {stale_archives(cache)}")
        stamp(cache / "b.dmsl.metallib", later - 1_000_000_000)
        check(verify(cache)["verified"], "both fresh again")
        # a second compile with nothing to compile keeps a stale shard under --keep-stale-archives,
        # which --strict then refuses, and removes it otherwise
        stamp(old, mtime(cache / "a.dmsl.metallib") - 1)
        stats = compile_cache(cache, 1, 5, keep_stale=True, compiler=fake_metal)
        check(stats["invalidated_archives"] == 0 and old.exists() and stats["stale_archives"] == 1, f"kept {stats}")
        check(strict_exit(stats, True) == 1 and strict_exit(stats, False) == 0, f"--strict --keep-stale-archives {stats}")
        stats = compile_cache(cache, 1, 5, keep_stale=False, compiler=fake_metal)
        check((stats["compiled"], stats["invalidated_archives"]) == (0, 1) and not old.exists(), f"second {stats}")
        check(strict_exit(stats, True) == 0, f"strict after the invalidation {stats}")

        # a missing, truncated or header-only library fails verify, as does a damaged entry
        for damaged in (library()[:100], library(88)):
            (cache / "b.dmsl.metallib").write_bytes(damaged)
            report = verify(cache)
            check(not report["verified"] and report["samples"]["missing_air"] == ["b.vmsl"], f"damaged library {report}")
        (cache / "b.dmsl.metallib").unlink()
        check(verify(cache)["missing_air"] == 1, "missing library")
        compile_cache(cache, 1, 5, keep_stale=False, compiler=fake_metal)
        check(verify(cache, need_archives=False)["verified"], "recompiled")
        for damaged in (b"VMSL\x02\x00", b"VMSF\x01\x01"):
            (cache / "e.vmsl").write_bytes(damaged)
            report = verify(cache, need_archives=False)
            check(not report["verified"] and report["invalid_vmsl"] == 1, f"damaged entry {damaged!r} {report}")
        (cache / "e.vmsl").unlink()

        # a source Metal refuses counts as failed and stays missing
        (cache / "f.vmsl").write_bytes(compute(b"#error no"))
        stats = compile_cache(cache, 1, 5, keep_stale=False, compiler=fake_metal)
        check((stats["failed"], stats["missing_air"]) == (1, 1), f"failed {stats}")
        check(strict_exit(stats, True) == 1, "a failed compile fails --strict")
        check(not verify(cache)["verified"], "a failed compile never verifies")

    # the command line, with a stand-in `xcrun` on PATH
    with tempfile.TemporaryDirectory(prefix="dmsl-air-selftest-cli-") as tmp:
        cache = Path(tmp) / "metal"
        cache.mkdir()
        tools = Path(tmp) / "bin"
        tools.mkdir()
        xcrun = tools / "xcrun"
        xcrun.write_text(
            f"#!{sys.executable} -B\n"
            "import sys\n"
            "out = sys.argv[sys.argv.index('-o') + 1]\n"
            "sys.stdin.buffer.read()\n"
            "data = bytearray(b'MTLB' + bytes(116))\n"
            "data[0x10:0x18] = (120).to_bytes(8, 'little')\n"
            "open(out, 'wb').write(data)\n"
        )
        xcrun.chmod(0o755)
        env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ.get('PATH', '')}", "PYTHONDONTWRITEBYTECODE": "1"}
        script = [sys.executable, "-B", str(Path(__file__).resolve()), "--cache-dir", str(cache)]

        def cli(*flags: str) -> tuple[int, dict, str]:
            run = subprocess.run([*script, *flags], capture_output=True, text=True, env=env)
            try:
                return run.returncode, json.loads(run.stdout), run.stderr
            except json.JSONDecodeError:
                return run.returncode, {}, run.stderr

        (cache / "a.vmsl").write_bytes(compute(b"kernel void k() {}"))
        code, report, stderr = cli("--verify-only")
        check(code != 0 and report.get("missing_air") == 1, f"cli fails: {code} {report}")
        check("no whole .dmsl.metallib" in stderr, f"cli reason: {stderr}")
        code, stats, stderr = cli("--strict", "--jobs", "2")
        check(code == 0 and stats.get("compiled") == 1, f"cli compiles: {code} {stats} {stderr}")
        # a shard of the same tick as the library: stale
        folder = cache / ("cd" * 32)
        folder.mkdir()
        shard = folder / "compute-pso-dmsl-v2-air-0.metallib"
        shard.write_bytes(library())
        stamp(shard, mtime(cache / "a.dmsl.metallib"))
        code, stats, _ = cli("--strict", "--keep-stale-archives")
        check(code == 1 and stats.get("stale_archives") == 1 and shard.exists(), f"--strict --keep-stale-archives: {code} {stats}")
        code, stats, _ = cli("--keep-stale-archives")
        check(code == 0 and stats.get("stale_archives") == 1, f"--keep-stale-archives alone: {code} {stats}")
        code, stats, _ = cli("--strict")
        check(code == 0 and stats.get("invalidated_archives") == 1 and not shard.exists(), f"--strict invalidates: {code} {stats}")
        # verified only once the warm pass wrote a fresh shard
        code, report, stderr = cli("--verify-only")
        check(code != 0 and "no Direct MSL compute AIR archive shard" in stderr, f"cli wants a shard: {code} {stderr}")
        # a fresh shard filled from source alone is no AIR shard
        source_shard = folder / "compute-pso-dmsl-v2-0.metallib"
        source_shard.write_bytes(library())
        stamp(source_shard, mtime(cache / "a.dmsl.metallib") + 1_000_000_000)
        code, report, stderr = cli("--verify-only")
        check(code != 0 and report.get("compute_archives") == 0 and "AIR archive shard" in stderr, f"cli rejects a source shard: {code} {report}")
        source_shard.unlink()
        shard.write_bytes(library())
        stamp(shard, mtime(cache / "a.dmsl.metallib") + 1_000_000_000)
        code, report, _ = cli("--verify-only")
        check(code == 0 and report.get("verified") and report.get("compute_archives") == 1, f"cli passes: {code} {report}")

        # Descendant-tree kill on timeout: a hanging grandchild (simulating `metal -cc1`) must not
        # survive as an orphan after `xcrun_compile` times out.
        if os.name == "posix":
            hang_tools = Path(tmp) / "hang_bin"
            hang_tools.mkdir()
            pid_file = Path(tmp) / "grandchild.pid"
            hang_xcrun = hang_tools / "xcrun"
            hang_xcrun.write_text(
                f"#!{sys.executable} -B\n"
                "import os, subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(60)'])\n"
                "tmp_pid = os.environ['FAKE_XCRUN_PID_FILE'] + '.tmp'\n"
                "with open(tmp_pid, 'w') as f:\n"
                "    f.write(str(child.pid))\n"
                "os.replace(tmp_pid, os.environ['FAKE_XCRUN_PID_FILE'])\n"
                "child.wait()\n"
            )
            hang_xcrun.chmod(0o755)
            hang_entry = cache / "hang.vmsl"
            hang_entry.write_bytes(compute(b"kernel void hang() {}"))
            old_path = os.environ.get("PATH")
            old_pid_file = os.environ.get("FAKE_XCRUN_PID_FILE")
            grandchild_pid: int | None = None
            try:
                os.environ["PATH"] = f"{hang_tools}{os.pathsep}{old_path or ''}"
                os.environ["FAKE_XCRUN_PID_FILE"] = str(pid_file)
                status, diag = compile_one(hang_entry, timeout_secs=1)
                check(status == "failed" and diag is not None and "timed out" in diag, f"timeout status: {status} {diag}")
                check(pid_file.exists(), "fake xcrun did not record grandchild pid")
                if pid_file.exists():
                    grandchild_pid = int(pid_file.read_text().strip())
                    dead = False
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        try:
                            os.kill(grandchild_pid, 0)
                        except ProcessLookupError:
                            dead = True
                            break
                        time.sleep(0.02)
                    check(dead, f"grandchild pid {grandchild_pid} survived xcrun timeout")
            finally:
                if old_path is None:
                    os.environ.pop("PATH", None)
                else:
                    os.environ["PATH"] = old_path
                if old_pid_file is None:
                    os.environ.pop("FAKE_XCRUN_PID_FILE", None)
                else:
                    os.environ["FAKE_XCRUN_PID_FILE"] = old_pid_file
                if grandchild_pid is not None:
                    try:
                        os.kill(grandchild_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            # Launcher-style stage group cancellation: `compile_dmsl_air.py` runs as its own
            # process-group leader, and `xcrun` stays in that group so `SIGTERM` to `-pgid`
            # terminates every `xcrun` and grandchild with 0 survivors.
            cancel_cache = Path(tmp) / "cancel_metal"
            cancel_cache.mkdir()
            (cancel_cache / "g1.vmsl").write_bytes(compute(b"kernel void g1() {}"))
            (cancel_cache / "g2.vmsl").write_bytes(compute(b"kernel void g2() {}"))
            cancel_tools = Path(tmp) / "cancel_bin"
            cancel_tools.mkdir()
            cancel_pids = Path(tmp) / "cancel_pids"
            cancel_pids.mkdir()
            cancel_xcrun = cancel_tools / "xcrun"
            cancel_xcrun.write_text(
                f"#!{sys.executable} -B\n"
                "import os, subprocess, sys\n"
                "if any(flag in sys.argv for flag in ('--find', '--show-sdk-path', '--version')):\n"
                "    sys.exit(1)\n"
                "child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(60)'])\n"
                "pid_dir = os.environ['FAKE_XCRUN_PID_DIR']\n"
                "final_path = os.path.join(pid_dir, f'{os.getpid()}.pid')\n"
                "tmp_path = final_path + '.tmp'\n"
                "with open(tmp_path, 'w') as f:\n"
                "    f.write(f'{os.getpid()} {child.pid}\\n')\n"
                "os.replace(tmp_path, final_path)\n"
                "child.wait()\n"
            )
            cancel_xcrun.chmod(0o755)
            cancel_env = {
                **os.environ,
                "PATH": f"{cancel_tools}{os.pathsep}{os.environ.get('PATH', '')}",
                "FAKE_XCRUN_PID_DIR": str(cancel_pids),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            cancel_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--cache-dir",
                    str(cancel_cache),
                    "--jobs",
                    "2",
                    "--timeout-secs",
                    "60",
                ],
                env=cancel_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **({"process_group": 0} if sys.version_info >= (3, 11) else {"start_new_session": True}),
            )
            recorded_pids: list[int] = []
            try:
                deadline = time.monotonic() + 5.0
                pid_files: list[Path] = []
                while time.monotonic() < deadline:
                    pid_files = sorted(cancel_pids.glob("*.pid"))
                    if len(pid_files) == 2:
                        break
                    if cancel_proc.poll() is not None:
                        break
                    time.sleep(0.02)
                check(len(pid_files) == 2, f"expected 2 fake xcrun pid files, got {len(pid_files)}")
                for pf in pid_files:
                    recorded_pids.extend(int(tok) for tok in pf.read_text().split())
                check(len(recorded_pids) == 4, f"expected 4 recorded pids (2 xcrun + 2 grandchildren), got {recorded_pids}")
                try:
                    os.killpg(cancel_proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    cancel_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                pgid_gone = False
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        os.killpg(cancel_proc.pid, 0)
                    except ProcessLookupError:
                        pgid_gone = True
                        break
                    time.sleep(0.02)
                check(pgid_gone, f"process group {cancel_proc.pid} did not reach ESRCH after SIGTERM")
                survivors: list[int] = []
                for pid in recorded_pids:
                    try:
                        os.kill(pid, 0)
                        survivors.append(pid)
                    except ProcessLookupError:
                        pass
                check(not survivors, f"group-cancel left surviving pids: {survivors}")
            finally:
                if cancel_proc.poll() is None:
                    try:
                        os.killpg(cancel_proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        cancel_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                if cancel_proc.stdout is not None:
                    cancel_proc.stdout.close()
                if cancel_proc.stderr is not None:
                    cancel_proc.stderr.close()
                for pid in recorded_pids:
                    _signal_pid(pid, signal.SIGKILL)

    # Phase 1 selftests: CAS hit/miss/invalidation/corruption/concurrency, LPT ordering,
    # post-compile verify parity, and single xcrun toolchain resolution.
    with tempfile.TemporaryDirectory(prefix="dmsl-air-selftest-p1-") as tmp:
        root = Path(tmp)
        cas_dir = root / "cas"

        def tagged_library(source: bytes) -> bytes:
            digest = hashlib.sha256(source).digest()
            size = 88 + len(digest)
            header = bytearray(b"MTLB" + bytes(84) + digest)
            header[0x10:0x18] = size.to_bytes(8, "little")
            return bytes(header)

        compile_lock = threading.Lock()
        compile_calls: list[bytes] = []

        def counting_metal(source: bytes, output: Path, _timeout: int) -> None:
            with compile_lock:
                compile_calls.append(source)
            if b"#error" in source:
                raise subprocess.CalledProcessError(1, "metal", stderr=b"error: forced")
            output.write_bytes(tagged_library(source))

        # (a) CAS miss -> atomic publish -> second fresh cache dir gets 100% CAS hits
        seed1 = root / "seed1"
        seed1.mkdir()
        seed1_sources = {
            "s0.vmsl": compute(b"kernel void s0() {}"),
            "s1.vmsl": compute(b"kernel void s1() {}"),
            "s2.vmsl": fragment(b"fragment float4 s2() { return 0; }"),
        }
        for name, raw in seed1_sources.items():
            (seed1 / name).write_bytes(raw)
        stats1 = compile_cache(
            seed1, 2, 5, keep_stale=False, compiler=counting_metal,
            air_cache_dir=cas_dir, compiler_id="cid-v1",
        )
        check(
            (stats1["compiled"], stats1["cas_hits"], stats1["cas_misses"], stats1["failed"], len(compile_calls))
            == (3, 0, 3, 0, 3),
            f"cas seed1 miss: {stats1} calls={len(compile_calls)}",
        )

        seed2 = root / "seed2"
        seed2.mkdir()
        for name, raw in seed1_sources.items():
            (seed2 / name).write_bytes(raw)
        seed2_arch_dir = seed2 / ("ef" * 32)
        seed2_arch_dir.mkdir()
        seed2_stale = seed2_arch_dir / "compute-pso-dmsl-v2-air-0.metallib"
        seed2_stale.write_bytes(library())
        stamp(seed2_stale, 1_000_000_000)

        compile_calls.clear()
        stats2 = compile_cache(
            seed2, 2, 5, keep_stale=False, compiler=counting_metal,
            air_cache_dir=cas_dir, compiler_id="cid-v1",
        )
        check(
            (stats2["compiled"], stats2["cas_hits"], stats2["cas_misses"], stats2["failed"], len(compile_calls))
            == (3, 3, 0, 0, 0),
            f"cas seed2 hit: {stats2} calls={len(compile_calls)}",
        )
        check(stats2["invalidated_archives"] == 1 and not seed2_stale.exists(), f"cas hit invalidates stale: {stats2}")
        for name, raw in seed1_sources.items():
            out1 = (seed1 / name).with_suffix(".dmsl.metallib")
            out2 = (seed2 / name).with_suffix(".dmsl.metallib")
            src_bytes = entry_source(raw)
            assert src_bytes is not None
            cpath = cas_path_for(cas_dir, cas_key_for("cid-v1", src_bytes))
            check(has_air_header(out2), f"cas seed2 valid header: {name}")
            check(out2.read_bytes() == out1.read_bytes(), f"cas seed2 identical bytes: {name}")
            check(out2.stat().st_ino != cpath.stat().st_ino, f"cas seed2 no hardlink: {name}")

        # (b) Changing compiler_id invalidates CAS
        seed3 = root / "seed3"
        seed3.mkdir()
        for name, raw in seed1_sources.items():
            (seed3 / name).write_bytes(raw)
        compile_calls.clear()
        stats3 = compile_cache(
            seed3, 2, 5, keep_stale=False, compiler=counting_metal,
            air_cache_dir=cas_dir, compiler_id="cid-v2",
        )
        check(
            (stats3["compiled"], stats3["cas_hits"], stats3["cas_misses"], len(compile_calls)) == (3, 0, 3, 3),
            f"cas compiler_id invalidation: {stats3} calls={len(compile_calls)}",
        )

        # (c) Corrupt/truncated CAS entry is detected, recompiled, and atomically healed
        s0_src = entry_source(seed1_sources["s0.vmsl"])
        assert s0_src is not None
        corrupt_cas_path = cas_path_for(cas_dir, cas_key_for("cid-v1", s0_src))
        corrupt_cas_path.write_bytes(b"MTLB" + bytes(16))  # truncated / invalid header
        seed4 = root / "seed4"
        seed4.mkdir()
        for name, raw in seed1_sources.items():
            (seed4 / name).write_bytes(raw)
        compile_calls.clear()
        stats4 = compile_cache(
            seed4, 2, 5, keep_stale=False, compiler=counting_metal,
            air_cache_dir=cas_dir, compiler_id="cid-v1",
        )
        check(
            (stats4["compiled"], stats4["cas_hits"], stats4["cas_misses"], stats4["failed"], len(compile_calls))
            == (3, 2, 1, 0, 1),
            f"cas corrupt heal: {stats4} calls={len(compile_calls)}",
        )
        check(
            has_air_header(corrupt_cas_path) and corrupt_cas_path.read_bytes() == tagged_library(s0_src),
            "corrupt CAS entry healed atomically",
        )

        # (d) Concurrent workers compiling identical .vmsl sources into the same CAS dir race safely
        race_cache = root / "race_cache"
        race_cache.mkdir()
        race_cas = root / "race_cas"
        same_src = b"kernel void race_identical() { /* payload */ }"
        for idx in range(12):
            (race_cache / f"r{idx:02d}.vmsl").write_bytes(compute(same_src))

        def slow_metal(source: bytes, output: Path, _timeout: int) -> None:
            time.sleep(0.01)
            output.write_bytes(tagged_library(source))

        stats_race = compile_cache(
            race_cache, 8, 5, keep_stale=False, compiler=slow_metal,
            air_cache_dir=race_cas, compiler_id="cid-race",
        )
        check(
            stats_race["failed"] == 0 and stats_race["compiled"] == 12 and stats_race["missing_air"] == 0,
            f"cas race stats: {stats_race}",
        )
        check(
            stats_race["cas_hits"] + stats_race["cas_misses"] == 12,
            f"cas race accounting: {stats_race}",
        )
        expected_race_bytes = tagged_library(same_src)
        for idx in range(12):
            out = race_cache / f"r{idx:02d}.dmsl.metallib"
            check(has_air_header(out) and out.read_bytes() == expected_race_bytes, f"cas race output r{idx:02d}")
        race_cas_path = cas_path_for(race_cas, cas_key_for("cid-race", same_src))
        check(has_air_header(race_cas_path) and race_cas_path.read_bytes() == expected_race_bytes, "cas race entry valid")
        leftover_tmps = [p for p in race_cas.rglob(".tmp.*")]
        check(not leftover_tmps, f"cas race leftover tmps: {leftover_tmps}")

        # (e) LPT ordering dispatches larger .vmsl files before smaller ones (deterministic tie-break)
        lpt_cache = root / "lpt_cache"
        lpt_cache.mkdir()
        (lpt_cache / "a_small.vmsl").write_bytes(compute(b"//small"))
        (lpt_cache / "b_medium.vmsl").write_bytes(compute(b"//med:" + b"x" * 200))
        (lpt_cache / "c_huge.vmsl").write_bytes(compute(b"//huge:" + b"y" * 1000))
        (lpt_cache / "d_tie_a.vmsl").write_bytes(compute(b"//tie1:" + b"z" * 50))
        (lpt_cache / "e_tie_b.vmsl").write_bytes(compute(b"//tie2:" + b"w" * 50))
        dispatch_order: list[bytes] = []

        def record_metal(source: bytes, output: Path, _timeout: int) -> None:
            dispatch_order.append(source.split(b":", 1)[0])
            output.write_bytes(tagged_library(source))

        stats_lpt = compile_cache(lpt_cache, 1, 5, keep_stale=False, compiler=record_metal)
        check(stats_lpt["compiled"] == 5 and stats_lpt["failed"] == 0, f"lpt stats: {stats_lpt}")
        check(
            dispatch_order == [b"//huge", b"//med", b"//tie1", b"//tie2", b"//small"],
            f"lpt dispatch order: {dispatch_order}",
        )

        # (f) Post-compile report + stale_archives() matches standalone verify(cache_dir, need_archives=False)
        mixed_cache = root / "mixed_cache"
        mixed_cache.mkdir()
        (mixed_cache / "ok_c.vmsl").write_bytes(compute(b"kernel void ok_c() {}"))
        (mixed_cache / "ok_f.vmsl").write_bytes(fragment(b"fragment float4 ok_f() { return 0; }"))
        (mixed_cache / "pre_c.vmsl").write_bytes(compute(b"kernel void pre_c() {}"))
        (mixed_cache / "pre_c.dmsl.metallib").write_bytes(library())
        (mixed_cache / "refused.vmsl").write_bytes(compute(None))
        (mixed_cache / "fail_c.vmsl").write_bytes(compute(b"#error bad"))
        (mixed_cache / "corrupt.vmsl").write_bytes(b"VMSL\x02\x00")
        mixed_arch_dir = mixed_cache / ("12" * 32)
        mixed_arch_dir.mkdir()
        stale_c_arch = mixed_arch_dir / "compute-pso-dmsl-v2-air-0.metallib"
        stale_c_arch.write_bytes(library())
        stamp(stale_c_arch, 1_000_000_000)
        fresh_f_arch = mixed_arch_dir / "render-pso-dps-air.metallib"
        fresh_f_arch.write_bytes(library())
        stamp(fresh_f_arch, time.time_ns() + 60_000_000_000)

        stats_keep = compile_cache(mixed_cache, 2, 5, keep_stale=True, compiler=counting_metal)
        v_keep = verify(mixed_cache, need_archives=False)
        check(
            stats_keep["missing_air"] == v_keep["missing_air"] == 1
            and stats_keep["stale_archives"] == v_keep["stale_archives"] == 1
            and stats_keep["invalidated_archives"] == 0,
            f"verify parity (keep_stale=True): stats={stats_keep} verify={v_keep}",
        )
        stats_drop = compile_cache(mixed_cache, 2, 5, keep_stale=False, compiler=counting_metal)
        v_drop = verify(mixed_cache, need_archives=False)
        check(
            stats_drop["missing_air"] == v_drop["missing_air"] == 1
            and stats_drop["stale_archives"] == v_drop["stale_archives"] == 0
            and stats_drop["invalidated_archives"] == 1
            and not stale_c_arch.exists()
            and fresh_f_arch.exists(),
            f"verify parity (keep_stale=False): stats={stats_drop} verify={v_drop}",
        )

        # (g) Single xcrun --find metal / --show-sdk-path / --show-sdk-version resolution +
        # direct metal invocation with SDKROOT (no -isysroot) + CLI CAS + lazy resolution +
        # compiler_id sensitivity + failed/empty --version CAS disable
        tc_tools = root / "tc_bin"
        tc_tools.mkdir()
        fake_sdk = root / "MacOSX.sdk"
        fake_sdk.mkdir()
        fake_sdk_alt = root / "MacOSX-alt.sdk"
        fake_sdk_alt.mkdir()
        xcrun_log = root / "xcrun.log"
        metal_log = root / "metal.log"
        fake_metal_bin = tc_tools / "metal"
        fake_metal_bin.write_text(
            f"#!{sys.executable} -B\n"
            "import hashlib, json, os, sys\n"
            "with open(os.environ['FAKE_METAL_LOG'], 'a') as f:\n"
            "    f.write(json.dumps({'argv': sys.argv[1:], 'sdkroot': os.environ.get('SDKROOT')}) + '\\n')\n"
            "if '--version' in sys.argv:\n"
            "    mode = os.environ.get('FAKE_METAL_VERSION_MODE', 'ok')\n"
            "    if mode == 'fail':\n"
            "        sys.exit(1)\n"
            "    if mode == 'empty':\n"
            "        sys.exit(0)\n"
            "    sys.stderr.write(os.environ.get('FAKE_METAL_VERSION', 'Apple metal version 32023.196 (metalfe-32023.196)') + '\\n')\n"
            "    sys.exit(0)\n"
            "out = sys.argv[sys.argv.index('-o') + 1]\n"
            "src = sys.stdin.buffer.read()\n"
            "digest = hashlib.sha256(src).digest()\n"
            "size = 88 + len(digest)\n"
            "data = bytearray(b'MTLB' + bytes(84) + digest)\n"
            "data[0x10:0x18] = size.to_bytes(8, 'little')\n"
            "open(out, 'wb').write(data)\n"
        )
        fake_metal_bin.chmod(0o755)
        fake_xcrun_bin = tc_tools / "xcrun"
        fake_xcrun_bin.write_text(
            f"#!{sys.executable} -B\n"
            "import json, os, sys\n"
            "with open(os.environ['FAKE_XCRUN_LOG'], 'a') as f:\n"
            "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if '--find' in sys.argv and 'metal' in sys.argv:\n"
            "    print(os.environ['FAKE_METAL_BIN'])\n"
            "    sys.exit(0)\n"
            "if '--show-sdk-path' in sys.argv:\n"
            "    print(os.environ['FAKE_SDK_PATH'])\n"
            "    sys.exit(0)\n"
            "if '--show-sdk-version' in sys.argv:\n"
            "    print(os.environ.get('FAKE_SDK_VERSION', '27.3'))\n"
            "    sys.exit(0)\n"
            "sys.exit(1)\n"
        )
        fake_xcrun_bin.chmod(0o755)

        tc_env = {
            **os.environ,
            "PATH": f"{tc_tools}{os.pathsep}{os.environ.get('PATH', '')}",
            "FAKE_METAL_BIN": str(fake_metal_bin),
            "FAKE_SDK_PATH": str(fake_sdk),
            "FAKE_SDK_VERSION": "27.3",
            "FAKE_XCRUN_LOG": str(xcrun_log),
            "FAKE_METAL_LOG": str(metal_log),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        tc_env.pop("VICTORY_METAL_AIR_CAS_DIR", None)
        tc_cas = root / "tc_cas"
        tc_seed1 = root / "tc_seed1"
        tc_seed1.mkdir()
        for name, raw in seed1_sources.items():
            (tc_seed1 / name).write_bytes(raw)
        run1 = subprocess.run(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--cache-dir", str(tc_seed1),
                "--air-cache-dir", str(tc_cas),
                "--jobs", "2", "--strict",
            ],
            capture_output=True, text=True, env=tc_env,
        )
        tc_stats1 = json.loads(run1.stdout) if run1.stdout.strip() else {}
        xcrun_calls = [json.loads(line) for line in xcrun_log.read_text().splitlines()] if xcrun_log.exists() else []
        metal_calls = [json.loads(line) for line in metal_log.read_text().splitlines()] if metal_log.exists() else []
        check(
            run1.returncode == 0
            and tc_stats1.get("compiled") == 3
            and tc_stats1.get("cas_misses") == 3
            and tc_stats1.get("cas_hits") == 0,
            f"cli toolchain+cas miss: rc={run1.returncode} stats={tc_stats1} err={run1.stderr}",
        )
        check(len(xcrun_calls) == 3, f"xcrun called 3 times (find + sdk-path + sdk-version): {xcrun_calls}")
        metal_version_calls = [entry for entry in metal_calls if "--version" in entry["argv"]]
        metal_compile_calls = [entry for entry in metal_calls if "--version" not in entry["argv"]]
        check(
            len(metal_version_calls) == 1 and metal_version_calls[0]["sdkroot"] == str(fake_sdk),
            f"metal --version passed SDKROOT: {metal_version_calls}",
        )
        check(len(metal_compile_calls) == 3, f"metal called directly 3 times: {metal_compile_calls}")
        check(
            all(
                entry["argv"][:4] == ["-std=metal3.2", "-w", "-x", "metal"]
                and "-isysroot" not in entry["argv"]
                and entry["sdkroot"] == str(fake_sdk)
                for entry in metal_compile_calls
            ),
            f"direct metal argv+SDKROOT format: {metal_compile_calls}",
        )

        # Lazy toolchain resolution: re-running on an already-compiled cache spawns 0 xcrun & 0 metal calls
        xcrun_log.unlink()
        metal_log.unlink()
        run_lazy = subprocess.run(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--cache-dir", str(tc_seed1),
                "--air-cache-dir", str(tc_cas),
                "--jobs", "2", "--strict",
            ],
            capture_output=True, text=True, env=tc_env,
        )
        lazy_stats = json.loads(run_lazy.stdout) if run_lazy.stdout.strip() else {}
        check(
            run_lazy.returncode == 0
            and lazy_stats.get("skipped") == 3
            and lazy_stats.get("compiled") == 0
            and not xcrun_log.exists()
            and not metal_log.exists(),
            f"lazy toolchain skip: rc={run_lazy.returncode} stats={lazy_stats} xcrun={xcrun_log.exists()} metal={metal_log.exists()}",
        )

        # Second fresh seed using VICTORY_METAL_AIR_CAS_DIR env var gets 100% CAS hits with 0 metal compiles
        tc_seed2 = root / "tc_seed2"
        tc_seed2.mkdir()
        for name, raw in seed1_sources.items():
            (tc_seed2 / name).write_bytes(raw)
        tc_env2 = {**tc_env, "VICTORY_METAL_AIR_CAS_DIR": str(tc_cas)}
        run2 = subprocess.run(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--cache-dir", str(tc_seed2),
                "--jobs", "2", "--strict",
            ],
            capture_output=True, text=True, env=tc_env2,
        )
        tc_stats2 = json.loads(run2.stdout) if run2.stdout.strip() else {}
        metal_calls2 = [json.loads(line) for line in metal_log.read_text().splitlines()] if metal_log.exists() else []
        metal_compile_calls2 = [entry for entry in metal_calls2 if "--version" not in entry["argv"]]
        check(
            run2.returncode == 0
            and tc_stats2.get("compiled") == 3
            and tc_stats2.get("cas_hits") == 3
            and tc_stats2.get("cas_misses") == 0
            and len(metal_compile_calls2) == 0,
            f"cli env CAS hit: rc={run2.returncode} stats={tc_stats2} metal_calls={metal_compile_calls2} err={run2.stderr}",
        )

        # (h) compiler_id sensitivity to version_text, metal_path, sdk_path, and sdk_version
        cid_base = compute_compiler_id("v1", METAL_COMPILE_FLAGS, metal_path="/m1", sdk_path="/s1", sdk_version="27.3")
        check(
            len({
                cid_base,
                compute_compiler_id("v2", METAL_COMPILE_FLAGS, metal_path="/m1", sdk_path="/s1", sdk_version="27.3"),
                compute_compiler_id("v1", METAL_COMPILE_FLAGS, metal_path="/m2", sdk_path="/s1", sdk_version="27.3"),
                compute_compiler_id("v1", METAL_COMPILE_FLAGS, metal_path="/m1", sdk_path="/s2", sdk_version="27.3"),
                compute_compiler_id("v1", METAL_COMPILE_FLAGS, metal_path="/m1", sdk_path="/s1", sdk_version="27.4"),
            }) == 5,
            "compute_compiler_id sensitive to version_text, metal_path, sdk_path, sdk_version",
        )
        for label, overrides in (
            ("version_text", {"FAKE_METAL_VERSION": "Apple metal version 32024.1 (metalfe-32024.1)"}),
            ("sdk_path", {"FAKE_SDK_PATH": str(fake_sdk_alt)}),
            ("sdk_version", {"FAKE_SDK_VERSION": "27.4"}),
        ):
            sens_seed = root / f"tc_sens_{label}"
            sens_seed.mkdir()
            for name, raw in seed1_sources.items():
                (sens_seed / name).write_bytes(raw)
            sens_env = {**tc_env2, **overrides}
            run_sens = subprocess.run(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--cache-dir", str(sens_seed),
                    "--jobs", "2", "--strict",
                ],
                capture_output=True, text=True, env=sens_env,
            )
            sens_stats = json.loads(run_sens.stdout) if run_sens.stdout.strip() else {}
            check(
                run_sens.returncode == 0
                and sens_stats.get("compiled") == 3
                and sens_stats.get("cas_hits") == 0
                and sens_stats.get("cas_misses") == 3,
                f"compiler_id sensitivity ({label}): rc={run_sens.returncode} stats={sens_stats} err={run_sens.stderr}",
            )

        # (i) Failed or empty `metal --version` disables CAS gracefully (compiler_id=None, cas_hits=0, still compiles)
        for mode in ("fail", "empty"):
            novers_cas = root / f"novers_cas_{mode}"
            novers_seed = root / f"novers_seed_{mode}"
            novers_seed.mkdir()
            for name, raw in seed1_sources.items():
                (novers_seed / name).write_bytes(raw)
            novers_env = {**tc_env, "FAKE_METAL_VERSION_MODE": mode}
            run_nv = subprocess.run(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--cache-dir", str(novers_seed),
                    "--air-cache-dir", str(novers_cas),
                    "--jobs", "2", "--strict",
                ],
                capture_output=True, text=True, env=novers_env,
            )
            nv_stats = json.loads(run_nv.stdout) if run_nv.stdout.strip() else {}
            check(
                run_nv.returncode == 0
                and nv_stats.get("compiled") == 3
                and nv_stats.get("failed") == 0
                and nv_stats.get("cas_hits") == 0
                and nv_stats.get("cas_misses") == 0
                and "disabling AIR CAS" in run_nv.stderr
                and not novers_cas.exists(),
                f"metal --version {mode} disables CAS: rc={run_nv.returncode} stats={nv_stats} err={run_nv.stderr}",
            )

        # (j) os.utime mutation kill: CAS entry at now-600s, archive at now-300s, CAS hit at now
        # MUST invalidate the archive (proving os.utime bumps materialized mtime to now)
        utime_seed = root / "utime_seed"
        utime_seed.mkdir()
        utime_src = b"kernel void utime_probe() {}"
        (utime_seed / "u0.vmsl").write_bytes(compute(utime_src))
        utime_cas = root / "utime_cas"
        compile_cache(
            utime_seed, 1, 5, keep_stale=False, compiler=counting_metal,
            air_cache_dir=utime_cas, compiler_id="cid-utime",
        )
        now_ns = time.time_ns()
        utime_cpath = cas_path_for(utime_cas, cas_key_for("cid-utime", utime_src))
        stamp(utime_cpath, now_ns - 600_000_000_000)

        utime_seed2 = root / "utime_seed2"
        utime_seed2.mkdir()
        (utime_seed2 / "u0.vmsl").write_bytes(compute(utime_src))
        utime_arch_dir = utime_seed2 / ("ab" * 32)
        utime_arch_dir.mkdir()
        utime_arch = utime_arch_dir / "compute-pso-dmsl-v2-air-0.metallib"
        utime_arch.write_bytes(library())
        stamp(utime_arch, now_ns - 300_000_000_000)
        stats_utime = compile_cache(
            utime_seed2, 1, 5, keep_stale=False, compiler=counting_metal,
            air_cache_dir=utime_cas, compiler_id="cid-utime",
        )
        check(
            stats_utime["cas_hits"] == 1
            and stats_utime["invalidated_archives"] == 1
            and not utime_arch.exists()
            and mtime(utime_seed2 / "u0.dmsl.metallib") > now_ns - 300_000_000_000,
            f"os.utime CAS hit invalidation: stats={stats_utime} exists={utime_arch.exists()}",
        )

        # (k) Read-only / non-directory CAS path fails _publish_to_cas gracefully while still
        # writing valid .dmsl.metallib to seed (compiled=2, failed=0, throttled single warning)
        bad_cas_file = root / "cas_is_a_file"
        bad_cas_file.write_bytes(b"not a directory")
        ro_seed = root / "ro_seed"
        ro_seed.mkdir()
        (ro_seed / "p0.vmsl").write_bytes(compute(b"kernel void p0() {}"))
        (ro_seed / "p1.vmsl").write_bytes(compute(b"kernel void p1() {}"))
        import io
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            stats_ro = compile_cache(
                ro_seed, 2, 5, keep_stale=False, compiler=counting_metal,
                air_cache_dir=bad_cas_file, compiler_id="cid-ro",
            )
        ro_warnings = [line for line in err_buf.getvalue().splitlines() if "failed to publish AIR to CAS" in line]
        check(
            stats_ro["compiled"] == 2
            and stats_ro["failed"] == 0
            and stats_ro["missing_air"] == 0
            and has_air_header(ro_seed / "p0.dmsl.metallib")
            and has_air_header(ro_seed / "p1.dmsl.metallib")
            and len(ro_warnings) == 1,
            f"unwritable CAS graceful degradation: stats={stats_ro} warnings={ro_warnings}",
        )

        # (l) Atomic CAS publish + post-clone has_air_header validation
        pub_src = root / "pub_src.metallib"
        pub_src.write_bytes(library())
        pub_cas_dir = root / "pub_cas"
        pub_cas_path = cas_path_for(pub_cas_dir, "aa" * 32)
        _publish_to_cas(pub_src, pub_cas_path)
        check(
            has_air_header(pub_cas_path)
            and pub_cas_path.read_bytes() == pub_src.read_bytes()
            and not list(pub_cas_dir.rglob(".tmp.*")),
            "atomic _publish_to_cas",
        )
        post_clone_out = root / "post_clone_out.dmsl.metallib"
        orig_clone = globals()["_clone_or_copy"]
        try:
            def corrupting_clone(_src: Path, dst: Path) -> None:
                dst.write_bytes(b"MTLB" + bytes(16))  # torn/corrupt copy after pre-check

            globals()["_clone_or_copy"] = corrupting_clone
            mat_ok = _materialize_from_cas(pub_cas_path, post_clone_out, "post_clone_out")
        finally:
            globals()["_clone_or_copy"] = orig_clone
        check(
            mat_ok is False
            and not post_clone_out.exists()
            and not list(root.glob(".post_clone_out.tmp.*")),
            f"post-clone has_air_header rejects torn copy: mat_ok={mat_ok} exists={post_clone_out.exists()}",
        )

        # (m) NamedTemporaryFile OSError is caught cleanly as failed=1 (no uncaught exception)
        ntf_cache = root / "ntf_cache"
        ntf_cache.mkdir()
        (ntf_cache / "t0.vmsl").write_bytes(compute(b"kernel void t0() {}"))
        orig_ntf = tempfile.NamedTemporaryFile
        try:
            def failing_ntf(*_args, **_kwargs):
                raise OSError(36, "File name too long")

            tempfile.NamedTemporaryFile = failing_ntf  # type: ignore[assignment]
            ntf_err = io.StringIO()
            with contextlib.redirect_stderr(ntf_err):
                stats_ntf = compile_cache(ntf_cache, 1, 5, keep_stale=False, compiler=counting_metal)
        finally:
            tempfile.NamedTemporaryFile = orig_ntf  # type: ignore[assignment]
        check(
            stats_ntf["failed"] == 1
            and stats_ntf["missing_air"] == 1
            and stats_ntf["compiled"] == 0
            and "File name too long" in ntf_err.getvalue(),
            f"NamedTemporaryFile OSError handled: stats={stats_ntf} err={ntf_err.getvalue()}",
        )

        # (n) verify() vs compile_cache() parity when refusal & invalid .vmsl have neighboring .dmsl.metallib
        ref_cache = root / "ref_parity"
        ref_cache.mkdir()
        (ref_cache / "valid.vmsl").write_bytes(compute(b"kernel void valid() {}"))
        (ref_cache / "valid.dmsl.metallib").write_bytes(library())
        (ref_cache / "refusal.vmsl").write_bytes(compute(None))
        (ref_cache / "refusal.dmsl.metallib").write_bytes(library())
        (ref_cache / "corrupt.vmsl").write_bytes(b"VMSL\x02\x00")
        (ref_cache / "corrupt.dmsl.metallib").write_bytes(library())
        t1 = now_ns - 300_000_000_000
        t2 = now_ns - 200_000_000_000
        t3 = now_ns - 100_000_000_000
        stamp(ref_cache / "valid.dmsl.metallib", t1)
        stamp(ref_cache / "refusal.dmsl.metallib", t3)
        stamp(ref_cache / "corrupt.dmsl.metallib", t3)
        ref_arch_dir = ref_cache / ("34" * 32)
        ref_arch_dir.mkdir()
        ref_arch = ref_arch_dir / "compute-pso-dmsl-v2-air-0.metallib"
        ref_arch.write_bytes(library())
        stamp(ref_arch, t2)
        ref_newest = newest_air_ns(ref_cache)
        ref_verify = verify(ref_cache, need_archives=False)
        ref_err = io.StringIO()
        with contextlib.redirect_stderr(ref_err):
            ref_stats = compile_cache(ref_cache, 2, 5, keep_stale=True, compiler=counting_metal)
        check(
            ref_newest.get(COMPUTE) == t1
            and ref_verify["stale_archives"] == 0
            and ref_stats["stale_archives"] == 0,
            f"refusal/invalid neighboring metallib parity: newest={ref_newest} verify={ref_verify} stats={ref_stats}",
        )

        # (o) VICTORY_METAL_AIR_CAS_DIR isolation during selftest()
        check("VICTORY_METAL_AIR_CAS_DIR" not in os.environ, "selftest isolates VICTORY_METAL_AIR_CAS_DIR")
        sentinel = str(root / "sentinel_cas")
        os.environ["VICTORY_METAL_AIR_CAS_DIR"] = sentinel
        try:
            with _isolated_cas_env():
                check("VICTORY_METAL_AIR_CAS_DIR" not in os.environ, "_isolated_cas_env hides env var")
            check(os.environ.get("VICTORY_METAL_AIR_CAS_DIR") == sentinel, "_isolated_cas_env restores env var")
        finally:
            os.environ.pop("VICTORY_METAL_AIR_CAS_DIR", None)

    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    print(json.dumps({"selftest": "fail" if failures else "pass", "failures": len(failures)}))
    return int(bool(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, help="the Metal cache folder (`<VICTORY_CACHE_DIR>/metal`)")
    default_cas = os.environ.get("VICTORY_METAL_AIR_CAS_DIR") or None
    parser.add_argument(
        "--air-cache-dir",
        type=Path,
        default=Path(default_cas) if default_cas else None,
        help="optional content-addressed cross-seed AIR cache directory (env: VICTORY_METAL_AIR_CAS_DIR)",
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--timeout-secs", type=int, default=180, help="timeout per Metal invocation")
    parser.add_argument("--strict", action="store_true", help="fail if any entry fails, still lacks a library, or a stale shard is kept")
    parser.add_argument("--keep-stale-archives", action="store_true", help="keep archive shards older than the libraries")
    parser.add_argument("--verify-only", action="store_true", help="compile nothing; exit 0 only when fully AIR-warmed")
    parser.add_argument("--selftest", action="store_true", help="test this script against a synthetic cache")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.cache_dir is None:
        parser.error("--cache-dir is required")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.timeout_secs < 1:
        parser.error("--timeout-secs must be positive")
    if not args.cache_dir.is_dir():
        parser.error(f"cache directory unavailable: {args.cache_dir}")
    if args.verify_only:
        report = verify(args.cache_dir)
        print(json.dumps(report))
        for reason in report["reasons"]:
            print(f"not verified: {reason}", file=sys.stderr)
        return int(not report["verified"])
    if shutil.which("xcrun") is None:
        parser.error("xcrun is required to compile Metal libraries")

    stats = compile_cache(
        args.cache_dir,
        args.jobs,
        args.timeout_secs,
        args.keep_stale_archives,
        air_cache_dir=args.air_cache_dir,
    )
    print(json.dumps(stats))
    return strict_exit(stats, args.strict)


def strict_exit(stats: dict, strict: bool) -> int:
    """The compile's exit status: under `--strict`, 1 when an entry failed, a source still has
    no library, or a stale shard is left (`--keep-stale-archives`), which a warm pass after the
    compile would never fill from the libraries."""
    return int(strict and (stats["failed"] > 0 or stats["missing_air"] > 0 or stats["stale_archives"] > 0))


if __name__ == "__main__":
    sys.exit(main())
