#!/usr/bin/env python3
"""Time and validate old vs direct D16S8 transfers on an idle local MetalVI GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=Path.home() / "metalvi-runtime")
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    source = scripts.parents[1] / "crates/victory-gpu/src/backend/metal_texture.rs"
    with tempfile.TemporaryDirectory(prefix="depth-transfer-bench-") as tmp:
        binary = Path(tmp) / "bench"
        subprocess.run(
            ["swiftc", "-O", scripts / "benchmarks/depth-transfer.swift", "-o", binary],
            check=True,
        )
        status = args.runtime / "bin/gpu-status"
        before = subprocess.check_output([status, "--kv"], text=True).strip()
        health = dict(part.split("=", 1) for part in before.split() if "=" in part)
        if health.get("healthy") != "1" or health.get("gpuLock") != "none":
            parser.exit(1, f"GPU unavailable: {before}\n")
        lock = args.runtime / ".gpu-worker.lock"
        try:
            lock.mkdir()
        except FileExistsError:
            parser.exit(1, "GPU worker acquired the lock. Retry after it finishes.\n")
        identity = lock.stat()
        try:
            (lock / "pid").write_text(f"{os.getpid()}\n")
            (lock / "worker").write_text("depth-transfer-benchmark\n")
            output = subprocess.check_output([binary, source], text=True, timeout=120)
            rows = [json.loads(line) for line in output.splitlines()]
            if len(rows) != 3:
                raise RuntimeError("incomplete transfer benchmark")
            after = subprocess.check_output(
                [status, "--kv", "--check", "--max-recovery", health["recoveryCount"]],
                text=True,
            ).strip()
        finally:
            if lock.exists() and os.path.samestat(lock.stat(), identity):
                for item in ["pid", "worker"]:
                    (lock / item).unlink(missing_ok=True)
                lock.rmdir()
    args.output.write_text(
        json.dumps(
            dict(
                preflight=before,
                postflight=after,
                round_trips_per_sample=4,
                trials_per_path=11,
                results=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    for r in rows:
        print(
            f"{r['width']}x{r['height']} | {r['legacy_median_ms']:.3f} -> {r['direct_median_ms']:.3f} ms per round trip | {r['speedup']:.2f}x"
        )


if __name__ == "__main__":
    main()
