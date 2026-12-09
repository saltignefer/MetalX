#!/usr/bin/env python3
"""Compact Apple Silicon AGX GPU, swap, and MetalVI worker health check.

Replaces raw `ioreg -l -w0 -r -c AGXAccelerator` (~48 KB) with ~120 bytes of
parsed plist metrics and real pre-flight thresholds.
"""
import argparse
import json
import os
import pathlib
import plistlib
import re
import subprocess
import sys

LOCK_DIR = pathlib.Path(os.environ.get("METALVI_RUNTIME_DIR", str(pathlib.Path.home() / "metalvi-runtime"))) / ".gpu-worker.lock"
HOST_NOISE_PATTERN = r"cargo|rustc|xlate|lld|ld\.lld|ld64\.lld|lld-link|zig|rtharness"


def read_agx_stats() -> dict:
    proc = subprocess.run(
        ["ioreg", "-a", "-r", "-c", "AGXAccelerator"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return {"error": "ioreg_failed"}
    try:
        items = plistlib.loads(proc.stdout)
    except Exception as exc:
        return {"error": f"plist_parse_failed:{exc}"}

    perf = {}
    for item in items if isinstance(items, list) else [items]:
        if isinstance(item, dict) and isinstance(item.get("PerformanceStatistics"), dict):
            perf = item["PerformanceStatistics"]
            break

    in_use_b = int(perf.get("In use system memory", 0))
    alloc_b = int(perf.get("Alloc system memory", 0))
    return {
        "recoveryCount": int(perf.get("recoveryCount", 0)),
        "inUseBytes": in_use_b,
        "inUseGiB": round(in_use_b / (1024**3), 2),
        "allocGiB": round(alloc_b / (1024**3), 2),
        "deviceUtilPct": int(perf.get("Device Utilization %", 0)),
    }


def read_swap_mb() -> dict:
    proc = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True)
    text = proc.stdout.strip()
    def grab(key: str) -> float:
        m = re.search(rf"{key}\s*=\s*([0-9.]+)([MG])", text)
        if not m:
            return 0.0
        val = float(m.group(1))
        return round(val * 1024.0, 1) if m.group(2) == "G" else round(val, 1)
    return {"usedMiB": grab("used"), "totalMiB": grab("total")}


def read_wired_gib() -> float | None:
    try:
        proc = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    page_size = re.search(r"page size of ([1-9]\d*) bytes", proc.stdout)
    wired = re.search(r"^Pages wired down:\s*(\d+)\.", proc.stdout, re.M)
    if not page_size or not wired:
        return None
    return round(int(page_size[1]) * int(wired[1]) / 1024**3, 2)


def find_wedged_wine() -> list[tuple[str, str, str, str]]:
    proc = subprocess.run(["ps", "-axo", "pid=,etime=,stat=,comm="], capture_output=True, text=True)
    wedged = []
    for line in proc.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            pid, age, stat, command = parts
            if "E" in stat and "wine" in command.lower():
                wedged.append((pid, age, stat, command))
    return wedged


def find_host_noise() -> list[dict]:
    try:
        proc = subprocess.run(["/usr/bin/pgrep", "-lx", HOST_NOISE_PATTERN], capture_output=True, text=True)
    except OSError as error:
        return [{"pid": None, "name": f"pgrep failed: {error}"}]
    if proc.returncode == 1:
        return []
    if proc.returncode != 0:
        return [{"pid": None, "name": f"pgrep failed rc={proc.returncode}: {proc.stderr.strip()[-200:]}"}]
    found = []
    for line in proc.stdout.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            found.append({"pid": int(parts[0]), "name": parts[1].strip()})
    return found


def read_lock() -> dict:
    if not LOCK_DIR.is_dir():
        return {"held": False}
    pid = (LOCK_DIR / "pid").read_text().strip() if (LOCK_DIR / "pid").is_file() else ""
    worker = (LOCK_DIR / "worker").read_text().strip() if (LOCK_DIR / "worker").is_file() else ""
    return {"held": True, "pid": pid, "worker": worker}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", action="store_true", help="Single-line key=value format")
    ap.add_argument("--check", action="store_true", help="Exit 86 on unhealthy GPU/wine state")
    ap.add_argument("--max-recovery", type=int, default=0)
    ap.add_argument("--max-in-use-gib", type=float, default=22.0)
    ap.add_argument("--selftest", action="store_true", help="Run mocked health and output checks")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
        return 0

    agx = read_agx_stats()
    swap = read_swap_mb()
    wedged = find_wedged_wine()
    wedged_legacy = [f"{pid}:{stat}:{command}" for pid, _, stat, command in wedged]
    lock = read_lock()
    host_noise = find_host_noise()
    try:
        load1 = round(os.getloadavg()[0], 2)
    except OSError:
        load1 = None
    wired_gib = read_wired_gib()
    noise_procs = ",".join(sorted({
        item["name"] if item["pid"] is not None else "pgrep_error" for item in host_noise
    })) or "none"

    reasons = []
    if wedged:
        reasons.append(f"wedged_wine={','.join(wedged_legacy)}")
    if isinstance(agx.get("recoveryCount"), int) and agx["recoveryCount"] > args.max_recovery:
        reasons.append(f"recoveryCount={agx['recoveryCount']}>{args.max_recovery}")
    if isinstance(agx.get("inUseGiB"), (int, float)) and agx["inUseGiB"] > args.max_in_use_gib:
        reasons.append(f"inUseGiB={agx['inUseGiB']}>{args.max_in_use_gib}")

    payload = {
        "healthy": not reasons,
        "reasons": reasons,
        "agx": agx,
        "swap": swap,
        "wedgedWine": wedged_legacy,
        "gpuLock": lock,
        "hostNoise": host_noise,
        "wedgedWineDetails": [f"{pid}:{age}:{stat}:{command}" for pid, age, stat, command in wedged],
        "load1": load1,
        "wiredGiB": wired_gib,
        "noiseProcs": noise_procs,
    }

    if args.kv:
        print(
            f"healthy={int(payload['healthy'])} "
            f"recoveryCount={agx.get('recoveryCount', -1)} "
            f"inUseGiB={agx.get('inUseGiB', -1)} "
            f"allocGiB={agx.get('allocGiB', -1)} "
            f"gpuUtilPct={agx.get('deviceUtilPct', -1)} "
            f"swapUsedMiB={swap['usedMiB']} "
            f"wedgedWine={len(wedged)} "
            f"gpuLock={lock.get('worker') if lock['held'] else 'none'} "
            f"hostNoise={len(host_noise)} "
            f"wedgedPids={','.join(f'{pid}@{age}' for pid, age, _, _ in wedged) or 'none'} "
            f"load1={load1 if load1 is not None else 'na'} "
            f"wiredGiB={wired_gib if wired_gib is not None else 'na'} "
            f"noiseProcs={noise_procs}"
        )
    else:
        print(json.dumps(payload, separators=(",", ":")))

    if args.check and reasons:
        print(f"[gpu-status] UNHEALTHY: {'; '.join(reasons)}", file=sys.stderr)
        return 86
    return 0


def selftest() -> None:
    import ast
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    from unittest.mock import patch

    proof_source = (LOCK_DIR.parent / "run-seriesx-proof.py").read_text()
    proof_pattern = next(
        ast.literal_eval(node.value)
        for node in ast.parse(proof_source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "HOST_NOISE_PATTERN" for target in node.targets)
    )
    assert HOST_NOISE_PATTERN == proof_pattern
    assert re.fullmatch(HOST_NOISE_PATTERN, "rtharness")
    assert not re.fullmatch(HOST_NOISE_PATTERN, "rtharness-gui")
    assert not re.fullmatch(HOST_NOISE_PATTERN, "xrtharness")

    def run(argv, pgrep_rc=0, vm_stat_rc=0, page_size=16384, wedged=False):
        stdout, stderr = StringIO(), StringIO()
        fixtures = {
            "ioreg": (0, plistlib.dumps([{"PerformanceStatistics": {"recoveryCount": 0}}]), b""),
            "sysctl": (0, "total = 1024.00M used = 4.00M", ""),
            "ps": (0, "31 00:01 ?E wine64-preloader\n" if wedged else "", ""),
            "/usr/bin/pgrep": (pgrep_rc, "10 rustc\n11 rtharness\n12 rtharness\n", "pgrep: mock error"),
            "/usr/bin/vm_stat": (vm_stat_rc, f"Mach Virtual Memory Statistics: (page size of {page_size} bytes)\n"
                                 "Pages wired down: 32768.\n", ""),
        }

        def probe(command, **kwargs):
            if command[0] == "/usr/bin/pgrep":
                assert command[1:] == ["-lx", HOST_NOISE_PATTERN]
            return subprocess.CompletedProcess(command, *fixtures[command[0]])

        with (patch.object(subprocess, "run", side_effect=probe),
              patch.object(os, "getloadavg", return_value=(1.25, 2.0, 3.0)),
              patch(f"{__name__}.read_lock", return_value={"held": False}),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            rc = main(argv)
        return rc, stdout.getvalue().strip()

    rc, kv = run(["--check", "--kv"])
    assert rc == 0 and kv == (
        "healthy=1 recoveryCount=0 inUseGiB=0.0 allocGiB=0.0 gpuUtilPct=0 "
        "swapUsedMiB=4.0 wedgedWine=0 gpuLock=none hostNoise=3 wedgedPids=none "
        "load1=1.25 wiredGiB=0.5 noiseProcs=rtharness,rustc"
    ), (rc, kv)
    rc, output = run(["--check"], page_size=4096)
    payload = json.loads(output)
    assert rc == 0 and payload["healthy"] and payload["load1"] == 1.25
    assert payload["wiredGiB"] == 0.12 and payload["noiseProcs"] == "rtharness,rustc"
    assert payload["hostNoise"] == [
        {"pid": 10, "name": "rustc"}, {"pid": 11, "name": "rtharness"}, {"pid": 12, "name": "rtharness"}
    ]
    rc, kv = run(["--check", "--kv"], pgrep_rc=3, vm_stat_rc=1)
    assert rc == 0 and kv.endswith("load1=1.25 wiredGiB=na noiseProcs=pgrep_error"), (rc, kv)
    rc, output = run(["--check"], pgrep_rc=1, page_size=0, wedged=True)
    payload = json.loads(output)
    assert rc == 86 and not payload["healthy"] and payload["wedgedWine"] == ["31:?E:wine64-preloader"]
    assert payload["wiredGiB"] is None and payload["noiseProcs"] == "none"
    with patch.object(subprocess, "run", side_effect=FileNotFoundError("vm_stat")):
        assert read_wired_gib() is None
    print("gpu-status selftest passed")


if __name__ == "__main__":
    raise SystemExit(main())
