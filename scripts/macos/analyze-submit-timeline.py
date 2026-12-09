#!/usr/bin/env python3
"""Attribute time in observed Metal-submit iterations between consecutive native presents."""
import argparse
import bisect
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

KINDS = ("idle_poll", "packets", "present", "drain", "reclaim", "direct_release", "retire")


def timestamp(line):
    value = datetime.fromisoformat(line.split()[0])
    return int(value.timestamp()) * 10**9 + value.microsecond * 1000


def phases(origin, row):
    offset, lock, receive, handle, maintain, empty, kind = row
    if empty not in (0, 1) or kind not in range(len(KINDS)) or min(row) < 0:
        raise ValueError(f"invalid mailbox row: {row}")
    at = origin + offset
    for label, elapsed in (
        ("mailbox_lock", lock),
        ("empty_receive" if empty else "ready_receive", receive),
        (KINDS[kind], handle), ("maintenance", maintain),
    ):
        if elapsed:
            yield at, at + elapsed, label
        at += elapsed


def account(spans, ends, start, end):
    costs = Counter()
    index = bisect.bisect_right(ends, start)
    while index < len(spans):
        a, b, kind = spans[index]
        if a >= end:
            break
        costs[kind] += min(b, end) - max(a, start)
        index += 1
    costs["unobserved"] = end - start - sum(costs.values())
    return {key: round(val / 1e6, 6) for key, val in costs.items()}


def analyze(lines):
    native = {}
    guest = {}
    spans = []
    batches = []
    for line in lines:
        if "Metal submit timeline origin_ns=" in line:
            origin, rows = line.split("Metal submit timeline origin_ns=")[1].split(" rows=")
            for row in json.loads(rows):
                spans.extend(phases(int(origin), row))
            if spans:
                batches.append(round((timestamp(line) - spans[-1][1]) / 1e6, 3))
        elif "PresentX frame interval frame=" in line:
            guest[int(re.search(r"\bframe=(\d+)", line)[1])] = timestamp(line)
        elif "Metal native present frame=" in line and "ok=true" in line:
            frame, count = map(int, re.search(r"\bframe=(\d+) .*?frames_3d=(\d+)", line).groups())
            if count:
                native[frame] = count, timestamp(line)
    if not spans:
        raise ValueError("no observed mailbox iterations")
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("mailbox spans overlap or run backwards")
    ends = [b for _, b, _ in spans]
    rows = []
    for f, (ordinal, end) in native.items():
        if f - 1 not in native or f not in guest or native[f-1][0] + 1 != ordinal:
            continue
        start = native[f-1][1]
        cut = max(start, min(end, guest[f]))
        rows.append(dict(frame=f, ordinal=ordinal, interval_ms=(end-start)/1e6,
                         pre_presentx_ms=account(spans, ends, start, cut),
                         post_presentx_ms=account(spans, ends, cut, end)))
    return dict(frames=rows, spans=len(spans), batches=len(batches),
                log_clock_residual_ms=[min(batches), max(batches)] if batches else [])


def selftest():
    lines = [
        "2020-01-01T00:00:00.000000Z Metal native present frame=5 planes=2 frames_3d=1 ok=true",
        "2020-01-01T00:00:00.007000Z PresentX frame interval frame=6",
        "2020-01-01T00:00:00.020000Z Metal native present frame=6 planes=2 frames_3d=2 ok=true",
        "2020-01-01T00:00:00.021000Z Metal submit timeline origin_ns=1577836800000000000 rows="
        "[[1000000,1000000,8000000,2000000,1000000,1,1],[15000000,0,1000000,5000000,0,0,2]]",
    ]
    row = analyze(lines)["frames"][0]
    assert row["pre_presentx_ms"] == {"unobserved":1.0, "mailbox_lock":1.0, "empty_receive":5.0}
    assert row["post_presentx_ms"] == {"empty_receive":3.0,"packets":2.0,"maintenance":1.0,
                                     "ready_receive":1.0,"present":4.0,"unobserved":2.0}
    print("submit timeline selftest passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.log:
        with args.log.open(errors="replace") as source:
            print(json.dumps(analyze(source),indent=2))
    else:
        parser.error("provide the recorded run log or --selftest")
