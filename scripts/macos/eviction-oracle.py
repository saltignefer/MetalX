#!/usr/bin/env python3
"""Bound potential savings at each recorded texture eviction decision.

The input is JSONL with one complete candidate set and a bounded observation
horizon per sweep. The comparator must free at least as many bytes as the
renderer actually freed. A texture accessed again within the horizon costs its
size in this model. These are logical bytes, not upload time or DRAM traffic.
"""

import argparse
import json
import math
import re
import statistics
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory


def whole_minimum(pool, remaining, ceiling):
    """Small integer oracle; return None when the LP bounds are cheaper to use."""
    if remaining == 0:
        return 0
    sizes = [r["bytes"] for r in pool if r["reused"] and r["bytes"] <= ceiling]
    unit = math.gcd(*sizes)
    if not unit:
        raise ValueError("missing feasible whole-texture choice")
    limit = ceiling // unit
    if limit > 1_000_000 or limit * len(sizes) > 100_000_000:
        return None
    mask = (1 << (limit + 1)) - 1
    reachable = 1  # Bit k means a subset frees k units of returning textures.
    for size in sizes:
        reachable |= (reachable << (size // unit)) & mask
    first = (remaining + unit - 1) // unit
    above = reachable >> first
    if not above:
        raise ValueError("whole-texture bound is infeasible")
    return (first + (above & -above).bit_length() - 1) * unit


def analyze(sweep):
    rows = sweep["candidates"]
    if not isinstance(rows, list):
        raise TypeError("candidates must be a list")
    result = {"sweep": sweep["sweep"], "candidates": len(rows)}
    if (
        sweep.get("candidates_complete") is not True
        or sweep.get("horizon_complete") is not True
    ):
        return dict(result, status="incomplete_window")
    ids = set()
    actual = []
    allowed = []
    for row in rows:
        key, size = row["id"], row["bytes"]
        if (
            not isinstance(key, str)
            or not key
            or key in ids
            or type(size) is not int
            or size <= 0
        ):
            raise ValueError(
                "candidate requires unique instance ID and positive byte size"
            )
        ids.add(key)
        evicted, eligible, reused = (row[k] for k in ("evicted", "eligible", "reused"))
        if type(evicted) is not bool or any(
            v is not None and type(v) is not bool for v in [eligible, reused]
        ):
            raise ValueError("invalid candidate flags")
        if not evicted and eligible is False:
            continue
        if evicted and eligible is False:
            raise ValueError("an evicted candidate was recorded as ineligible")
        if evicted:
            actual.append(row)
        allowed.append(row)

    totals = {
        "matured_count": len(rows),
        "matured_bytes": sum(r["bytes"] for r in rows),
        "actual_evicted_count": len(actual),
        "actual_evicted_bytes": sum(r["bytes"] for r in actual),
    }
    if any(key in sweep and sweep[key] != value for key, value in totals.items()):
        return dict(result, status="candidate_totals_mismatch")
    uncertain = sum(r["reused"] is None for r in allowed)
    if not uncertain:
        return known_reuse(result, allowed)
    # For a fixed alternative, an uncertain victim's return can only increase
    # the advantage over the actual choice. A nonvictim's can only decrease it.
    # This monotonicity survives maximizing over all feasible alternatives.
    bounds = []
    for optimistic in (False, True):
        completion = [
            dict(r, reused=(r["evicted"] == optimistic)) if r["reused"] is None else r
            for r in allowed
        ]
        bounds.append(known_reuse(result, completion))
    return dict(
        result,
        status="partially_observed",
        unknown_reuse=uncertain,
        target_bytes=totals["actual_evicted_bytes"],
        observed_returning_bytes_bounds=[b["observed_returning_bytes"] for b in bounds],
        possible_byte_savings=[
            bounds[0]["possible_byte_savings"][0],
            bounds[1]["possible_byte_savings"][1],
        ],
    )


def known_reuse(result, allowed):
    actual = [row for row in allowed if row["evicted"]]
    target = sum(r["bytes"] for r in actual)
    actual_hot = [r for r in actual if r["reused"]]
    cost = sum(r["bytes"] for r in actual_hot)
    # Fractional covering LP: exhaust zero-cost bytes, then pay one for every
    # additional byte. Unknown eligibility enlarges the pool for the lower bound.
    cold = sum(r["bytes"] for r in allowed if not r["reused"])
    lower = max(0, target - cold)

    def cover(pool, remaining):
        paid = count = 0
        for size in sorted((r["bytes"] for r in pool if r["reused"]), reverse=True):
            if paid >= remaining:
                break
            paid += size
            count += 1
        if paid < remaining:
            raise ValueError("actual selections must cover the target")
        return paid, count

    _, count_lower = cover(allowed, lower)
    certain = [r for r in allowed if r["eligible"] is True or r["evicted"]]
    certain_cold = sum(r["bytes"] for r in certain if not r["reused"])
    whole_cost, whole_count = cover(certain, max(0, target - certain_cold))
    upper = min(cost, whole_cost)
    best_known = whole_minimum(certain, max(0, target - certain_cold), upper)
    if best_known is not None:
        upper = best_known
    best_optimistic = (
        whole_minimum(allowed, lower, upper)
        if len(certain) != len(allowed)
        else best_known
    )
    whole_lower = lower if best_optimistic is None else best_optimistic
    return dict(
        result,
        status="bounded",
        target_bytes=target,
        observed_returning_bytes=cost,
        observed_returning_textures=len(actual_hot),
        fractional_min_bytes=lower,
        feasible_whole_texture_bytes=upper,
        minimum_whole_texture_bytes_bounds=[whole_lower, upper],
        possible_byte_savings=[cost - upper, cost - whole_lower],
        minimum_return_count_bounds=[count_lower, min(whole_count, len(actual_hot))],
        unknown_eligibility=sum(
            r["eligible"] is None and not r["evicted"] for r in allowed
        ),
    )


def log_summary(path):
    """Archived runs without candidate data still give actual event totals."""
    logs = []
    commits = []
    keyed_returns = 0
    by_set = {}
    shard_commits = []
    for line_number, line in enumerate(path.open(errors="replace"), 1):
        if "evicted idle title textures under memory pressure" in line:
            values = {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)\b", line)}
            logs.append(values)
        if "Metal slow residency commit set=" in line:
            m = re.search(r"\bset=(\d+) changes=(\d+) commit_ms=(\d+)", line)
            if m:
                handle, changes, ms = map(int, m.groups())
                commits.append(ms)
                by_set.setdefault(handle, []).append((ms, changes))
                # Older captures lack the operation and occupancy. Never guess
                # them from the set handle, which only identifies one live set.
                detail = re.search(
                    r'\bop="?(\w+)"? shard=(\d+) shard_allocations=(\d+) '
                    r'removable=(true|false) shards=(\d+) unique_allocations=(\d+)', line
                )
                if detail:
                    op, shard, occupancy, removable, shards, unique = detail.groups()
                    shard_commits.append(dict(
                        line=line_number, set=handle, changes=changes, commit_ms=ms,
                        op=op, shard=int(shard), shard_allocations=int(occupancy),
                        removable=removable == "true", shards=int(shards),
                        unique_allocations=int(unique),
                    ))
        if "evicted texture came back fast; protected" in line:
            keyed_returns += 1
    last = logs[-1] if logs else {}
    return {
        "log": str(path),
        "status": "aggregates_only",
        "sweeps_with_evictions": len(logs),
        "last_cumulative_sweeps": last.get("sweeps"),
        "last_evicted_textures": last.get("total_evicted"),
        "last_evicted_mib_floor": last.get("total_evicted_mib"),
        "last_fast_backs": last.get("fast_backs"),
        "keyed_fast_return_lines": keyed_returns,
        "slow_residency_commits_logged": len(commits),
        "slow_commit_ms_sum": sum(commits),
        "slow_commit_ms_max": max(commits, default=None),
        "slow_commit_ms_median": statistics.median(commits) if commits else None,
        "slow_commit_shard_events": shard_commits,
        "by_metal_set_handle": {
            str(handle): {
                "logged_slow_commits": len(events),
                "total_ms": sum(ms for ms, _ in events),
                "peak_ms": max(ms for ms, _ in events),
                "single_change_events": sum(changes == 1 for _, changes in events),
            }
            for handle, events in by_set.items()
        },
        "oracle_available": False,
    }


def selftest():
    with TemporaryDirectory() as directory:
        log = Path(directory) / "run.log"
        log.write_text(
            'Metal slow residency commit set=7 changes=1 commit_ms=93\n'
            'Metal slow residency commit set=8 changes=2 commit_ms=101 op="remove" '
            'shard=1 shard_allocations=19 removable=true shards=2 unique_allocations=33\n'
        )
        captured = log_summary(log)
        assert captured["slow_residency_commits_logged"] == 2
        assert captured["slow_commit_shard_events"] == [dict(
            line=2, set=8, changes=2, commit_ms=101, op="remove", shard=1,
            shard_allocations=19, removable=True, shards=2, unique_allocations=33,
        )]
    rows = [
        {"id": str(i), "bytes": n, "reused": hot, "eligible": True, "evicted": taken}
        for i, (n, hot, taken) in enumerate(
            [(3, False, False), (4, True, False), (5, True, True), (3, True, False)]
        )
    ]
    for mask in range(1 << len(rows)):
        for i, row in enumerate(rows):
            row["evicted"] = bool(mask & (1 << i))
        data = {
            "sweep": 1,
            "horizon_complete": True,
            "candidates_complete": True,
            "candidates": rows,
        }
        for unknown in [False, True]:
            rows[1]["eligible"] = None if unknown else True
            result = analyze(data)
            for eligible in [False, True]:
                valid = [
                    r
                    for r in rows
                    if r["eligible"]
                    or r["evicted"]
                    or (r["eligible"] is None and eligible)
                ]
                options = [
                    s
                    for n in range(len(valid) + 1)
                    for s in combinations(valid, n)
                    if sum(r["bytes"] for r in s) >= result["target_bytes"]
                ]
                best = min(sum(r["bytes"] for r in s if r["reused"]) for s in options)
                count = min(sum(r["reused"] for r in s) for s in options)
                assert (
                    result["fractional_min_bytes"]
                    <= best
                    <= result["feasible_whole_texture_bytes"]
                )
                low_bytes, high_bytes = result["minimum_whole_texture_bytes_bounds"]
                assert low_bytes <= best <= high_bytes
                if not unknown:
                    assert low_bytes == high_bytes == best
                lo, hi = result["minimum_return_count_bounds"]
                assert lo <= count <= hi
                if not unknown:
                    assert lo == hi == count
    assert analyze(dict(data, horizon_complete=False))["status"] == "incomplete_window"
    assert (
        analyze(dict(data, actual_evicted_count=999))["status"]
        == "candidate_totals_mismatch"
    )
    rows[0]["evicted"], rows[1]["evicted"] = True, False
    rows[0]["reused"], rows[1]["reused"] = None, None
    partial = analyze(data)
    assert partial["status"] == "partially_observed"
    for a, b, eligible in product([False, True], repeat=3):
        filled = [dict(r) for r in rows]
        filled[0]["reused"], filled[1]["reused"], filled[1]["eligible"] = a, b, eligible
        exact = analyze(dict(data, candidates=filled))
        lo, hi = partial["possible_byte_savings"]
        assert (
            lo
            <= exact["possible_byte_savings"][0]
            <= exact["possible_byte_savings"][1]
            <= hi
        )
    print(
        "ok: bounds enclose exhaustive whole-texture optima, including unknown eligibility and incomplete observations"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=Path)
    mode.add_argument("--log", type=Path)
    mode.add_argument("--selftest", action="store_true")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.log:
        result = log_summary(a.log)
    else:
        with a.trace.open() as trace:
            result = [analyze(json.loads(l)) for l in trace if l.strip()]
    data = json.dumps(result, indent=2) + "\n"
    if a.output:
        a.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
