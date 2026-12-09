#!/usr/bin/env python3
"""Compare CPU frame preparation at two Git revisions using the same fixtures.

Example: python3 scripts/macos/bench-frame-prep.py c7827665 914dd287 --output /tmp/frame-costs.json
Times are ns per fixture batch (queue rows: ns per packet). This does not run the game or use the GPU.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def compile_fixture(tmp, rev, jobs):
    src = tmp / rev
    src.mkdir()
    with subprocess.Popen(
        ["git", "-C", ROOT, "archive", rev], stdout=subprocess.PIPE
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(src, filter="data")
        if proc.wait():
            raise RuntimeError(f"git archive failed at {rev}")
    crate = src / "crates/victory-gpu/src"
    for module, name in [
        (crate / "backend/mod.rs", "frame"),
        (crate / "queue.rs", "queue"),
    ]:
        fixture = f"{name}_prep.rs"
        shutil.copyfile(HERE / "benchmarks" / fixture, module.parent / fixture)
        with module.open("a") as out:
            out.write(
                f'\n#[cfg(test)]\n#[path = "{fixture}"]\nmod isolated_cost_bench;\n'
            )
    planner = (crate / "backend/metal_submit_plan.rs").read_text()
    if "pub(super) fn fill_compute_pass_plan(" in planner:
        call = (
            "super::metal_submit_plan::fill_compute_pass_plan(g.iter().copied(), c, s);"
        )
    elif "pub(super) fn compute_pass_plan(" in planner:
        call = "*s=super::metal_submit_plan::compute_pass_plan(g,c);"
    else:
        raise ValueError(f"unsupported planner signature at {rev}")
    (crate / "backend/frame_bench_plan_adapter.rs").write_text(
        "fn plan(g:&[DispatchGrid], c:bool, s:&mut Vec<ComputeStep>) {" + call + "}\n"
    )
    env = dict(os.environ, METALVI_BENCH_REV=rev, CARGO_BUILD_JOBS=str(jobs))
    env.setdefault("CARGO_TARGET_DIR", str(tmp / "target"))
    cmd = [
        "cargo",
        "test",
        "--locked",
        "--release",
        "--lib",
        "-p",
        "victory-gpu",
        "--no-run",
        "--message-format=json",
    ]
    result = subprocess.run(cmd, cwd=src, env=env, capture_output=True, text=True)
    if result.returncode:
        messages = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line.startswith("{")
        ]
        detail = "\n".join(
            m["message"].get("rendered", "")
            for m in messages
            if m.get("reason") == "compiler-message"
            and m["message"]["level"] == "error"
        )
        raise RuntimeError(f"{rev}: {result.stderr}\n{detail}")
    for line in reversed(result.stdout.splitlines()):
        msg = json.loads(line)
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("executable")
            and msg["target"]["name"] == "victory_gpu"
        ):
            binary = tmp / f"bench-{rev}"
            shutil.copy2(msg["executable"], binary)
            return binary
    raise RuntimeError(f"missing test executable at {rev}")


def trial(binary, rev):
    result = subprocess.run(
        [
            binary,
            "isolated_cost_bench::",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    if f"REV {rev}" not in result.stdout or "2 passed" not in result.stdout:
        raise RuntimeError(f"fixture did not run on {rev}: {result.stdout}")
    values = {
        name: int(ns) / int(count)
        for name, ns, count, _ in re.findall(
            r"\bCOST ([\w-]+) (\d+) (\d+) (\d+)", result.stdout
        )
    }
    work = {
        name: (int(useful), int(steps))
        for name, useful, steps in re.findall(
            r"\bWORK ([\w-]+) (\d+) (\d+)", result.stdout
        )
    }
    if len(values) != 23 or len(work) != 6:
        raise RuntimeError(
            f"incomplete benchmark: {len(values)} timings, {len(work)} plans"
        )
    return values, work


def summarize(samples):
    return dict(
        median_ns=round(statistics.median(samples), 2),
        p95_ns=round(statistics.quantiles(samples, n=100, method="inclusive")[94], 2),
        min_ns=round(min(samples), 2),
        max_ns=round(max(samples), 2),
        raw_ns=samples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.trials < 3 or args.jobs < 1:
        parser.error("need at least three trials and one build job")
    revs = [
        git("rev-parse", "--verify", r + "^{commit}")
        for r in (args.base, args.candidate)
    ]
    if revs[0] == revs[1]:
        parser.error("use two distinct revisions")
    data = [{}, {}]
    with tempfile.TemporaryDirectory(prefix="metalvi-frame-bench-") as tmp:
        binaries = [compile_fixture(Path(tmp), rev, args.jobs) for rev in revs]
        plans = [trial(binary, rev)[1] for binary, rev in zip(binaries, revs)]
        if {k: v[0] for k, v in plans[0].items()} != {
            k: v[0] for k, v in plans[1].items()
        }:
            raise RuntimeError("different useful dispatch sequences")
        for i in range(args.trials):
            for side in [0, 1] if i % 2 == 0 else [1, 0]:
                times, _ = trial(binaries[side], revs[side])
                for key, value in times.items():
                    data[side].setdefault(key, []).append(value)
    rows = {}
    for key in sorted(data[0]):
        a, b = (summarize(d[key]) for d in data)
        rows[key] = dict(
            base=a, candidate=b, speedup=round(a["median_ns"] / b["median_ns"], 3)
        )
    result = dict(
        base=revs[0],
        candidate=revs[1],
        trials=args.trials,
        compiler=subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
        units="ns/fixture batch; queue ns/packet",
        plans=plans,
        cases=rows,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for k, v in rows.items():
        print(
            f"{k:32} {v['base']['median_ns']:11.1f} {v['candidate']['median_ns']:11.1f} {v['speedup']:6.2f}x"
        )


if __name__ == "__main__":
    main()
