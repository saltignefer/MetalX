#!/usr/bin/env python3
"""One-shot deterministic summary for a MetalVI worker run.

Usage:
  analyze-run.py <worker_dir_or_log_file> [--json]
"""
import argparse
import collections
import datetime
import json
import pathlib
import re
import statistics
import sys

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TITLE_DISPLAY_MODE_RE = re.compile(r"display mode reported to the title\b.*?\bwidth=(\d+)\b.*?\bheight=(\d+)\b")
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\s+")
CONSOLE_RE = re.compile(r"^console\s+(.+)$")
FIRST_BIND_RE = re.compile(r'first bind pipeline=\S+ frame=(\d+) stage="([a-z]+)" size=(\d+) hash=([0-9a-f]+)')
PRESENT_RE = re.compile(
    r"Metal native present frame=(\d+) planes=(\d+) draws=(\d+).*?meshes=(\d+) dispatches=(\d+).*?skipped=(\d+) passes=(\d+).*?graphics_psos=(\d+).*?metalfx_upscales=(\d+) framegen_presents=(\d+) ok=(true|false)"
)
GRAPHICS_PSO_US_RE = re.compile(r"\bgraphics_pso_us=(\d+)\b")
PROFILE_DRAWS_RE = re.compile(
    r"MetalFrameProfile frame=(\d+) frames=(\d+)\b.*?\bdraws=(\d+)\b.*?\bmesh_draws=(\d+)\b"
)
FRAME_RE = re.compile(r"\bframe=(\d+)")
T8_RE = re.compile(r'frame=(\d+).*?p50_ms="?([0-9.]+)"?.*?p95_ms="?([0-9.]+)"?')
GPU_ERROR_RE = re.compile(r"\bMTLCommandBufferErrorDomain Code=(\d+)")
SERIAL_RE = re.compile(r"\bserial=(\d+)")
ARCHIVE_ERROR_RE = re.compile(r"\bMTLBinaryArchiveDomain Code=\d+|Metal pipeline archive serialization failed")
ARCHIVE_STATS_RE = re.compile(
    r"Metal (compute|render) pipeline archive stats shard=(\d+)(?: stage=[\"']?([\w-]+)[\"']?)? "
    r'hits=(\d+) compiles=(\d+) saves=(\d+) lookup_us=(\d+) compile_us=(\d+)'
)
ARCHIVE_COUNTERS = ("hits", "compiles", "saves", "lookupUs", "compileUs")
COMPILE_FIELDS = {
    "queued": "queued", "in_flight": "inFlight", "completed": "completed",
    "cache_hits": "cacheHits", "failed": "failed", "queue_full_drops": "queueFullDrops",
    "dxil_us": "dxilUs", "msc_us": "mscUs", "pso_us": "psoUs", "archive_lookup_us": "archiveLookupUs",
}
COMPILE_STATS_RE = re.compile(r"\bMetal compile stats (?P<fields>\w+=.*)")
MESH_ARCHIVE_OPEN_RE = re.compile(
    r"\bMetal (?:render )?(?:pipeline )?archives? opened\b"
    r".*?\bpath=[\"']?(?:[^\r\n]*[/\\])?mesh-pso(?:-hints)?(?:-mtcap)?(?:-nfcmp)?(?:-dret)?(?:-dps)?(?:-pswf)?(?:-pscmp)?(?:-air)?(?:-\d+)?(?:\.g\d+)?\.metallib[\"']?\s+"
    r"loaded=(?:[1-9]\d*|true)\b"
)
HOST_SHADER_CACHE_RE = re.compile(r"shaders from the cache and translated so far hits=(\d+) misses=(\d+)")
TBDR_PLANE_RE = re.compile(r"\[vm-tbdr-plane\] frame=(\d+) unwritten_load_mb=([0-9.]+) unwritten_store_mb=([0-9.]+)")
SYNC_HEAP_RE = re.compile(r"synced pending descriptor heap slots\b.*?\belapsed_ms=(\d+) elapsed_us=(\d+)")
UPSCALE_SCALES_RE = re.compile(r"\bscales=(\d+)")
RECT_CACHE_RE = re.compile(
    r"Metal rectangle cache stats object_hits=(\d+) object_misses=(\d+) mesh_hits=(\d+) mesh_misses=(\d+) "
    r"pixel_hits=(\d+) pixel_misses=(\d+) msc_compile_geometry_calls=(\d+)"
)
RECT_COUNTERS = (
    "objectHits", "objectMisses", "meshHits", "meshMisses", "pixelHits", "pixelMisses", "mscCompileGeometryCalls",
)
AUX_LOG_PATTERNS = ("*capture*.log", "check-*.log", "build-*.log", "*-tests.log", "help*.log", "*-cleanup.log")
T8_WINDOW_FRAMES = 64
MIN_3D_DRAWS, MIN_3D_MESH_DRAWS = 500, 100


def is_3d_workload(frames: int, draws: int, meshes: int) -> bool:
    return frames > 0 and (draws >= MIN_3D_DRAWS * frames or meshes >= MIN_3D_MESH_DRAWS * frames)


def counter_delta(previous: int | None, current: int | None) -> int | None:
    if previous is None or current is None or current < previous:
        return None
    return current - previous


def parse_ts(line: str):
    m = TS_RE.match(line)
    if not m:
        return None
    raw = m.group(1).replace("Z", "+00:00")
    try:
        return datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None


def pick_log(target: pathlib.Path) -> tuple[pathlib.Path | None, pathlib.Path | None]:
    if target.is_file():
        return target, target.parent
    if target.is_dir():
        logs = [
            (path, path.stat())
            for path in target.glob("*.log")
            if path.is_file() and not any(path.match(pattern) for pattern in AUX_LOG_PATTERNS)
        ]
        run_logs = [(path, stat) for path, stat in logs if path.match("run*.log") and stat.st_size > 0]
        if run_logs:
            path, _ = max(run_logs, key=lambda log: (log[1].st_mtime_ns, log[1].st_size, log[0].name))
            return path, target
        if logs:
            path, _ = max(logs, key=lambda log: (log[1].st_size, log[1].st_mtime_ns, log[0].name))
            return path, target
        return None, target
    return None, None


def inspect_cache(worker_dir: pathlib.Path | None) -> dict:
    if not worker_dir or not (worker_dir / "cache").is_dir():
        return {}
    cache = worker_dir / "cache"
    vmsc = sum(1 for _ in cache.rglob("*.vmsc"))
    shards = [p for p in cache.rglob("*pso*.metallib") if p.is_file()]
    shard_sizes = [p.stat().st_size for p in shards]
    return {
        "vmscCount": vmsc,
        "archiveShards": len(shards),
        "computeArchiveShards": sum(p.name.startswith("compute-pso") for p in shards),
        "renderArchiveShards": sum(p.name.startswith(("render-pso", "mesh-pso")) for p in shards),
        "archiveTotalMiB": round(sum(shard_sizes) / (1024**2), 2),
        "minShardKiB": round(min(shard_sizes) / 1024, 1) if shard_sizes else 0.0,
        "maxShardKiB": round(max(shard_sizes) / 1024, 1) if shard_sizes else 0.0,
    }


def analyze(log_path: pathlib.Path, worker_dir: pathlib.Path | None) -> dict:
    first_ts = None
    last_ts = None
    console = None
    max_log_gap = None
    imports_ts = None
    story_ts = None
    first_mesh_ts = None
    first_mesh_frame = None
    first_upscale_ts = None
    first_upscale_frame = None
    first_3d = None
    max_frame = 0
    stage_binds = collections.Counter()
    mesh_hashes = set()
    last_present = None
    title_display_mode = None
    title_display_modes = set()
    present_samples = 0
    present_pso_deltas = []
    t8_windows = []
    translation_failures = 0
    archive_errors = 0
    archive_shard_stats = {}
    compile_stats = dict.fromkeys(COMPILE_FIELDS.values())
    compile_shutdown = mesh_archive_active = False
    gpu_errors = {}
    pso_compile_failures = 0
    graceful_shutdown = False
    drain_timeouts = 0
    ffx_dispatches = 0
    line_count = 0
    unhandled_exceptions = 0
    host_shader_cache = {"hits": None, "misses": None, "translated": 0}
    sync_heap = {"drains": 0, "totalUs": 0, "maxMs": 0}
    max_upscale_scales = 0
    rect_cache = {}
    tbdr_plane = []

    with log_path.open("r", encoding="utf8", errors="replace") as fh:
        for raw_line in fh:
            line = ANSI_RE.sub("", raw_line)
            line_count += 1
            if mode := TITLE_DISPLAY_MODE_RE.search(line):
                title_display_mode = f"{mode[1]}x{mode[2]}"
                title_display_modes.add(title_display_mode)
            if console is None and (banner := CONSOLE_RE.match(line.strip())):
                console = banner.group(1).strip()
            ts = parse_ts(line)
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                if last_ts is not None:
                    gap = (ts - last_ts).total_seconds()
                    if gap >= 0 and (max_log_gap is None or gap > max_log_gap[0]):
                        max_log_gap = (gap, last_ts, ts)
                last_ts = ts

            if imports_ts is None and "imports bound" in line:
                imports_ts = ts
            if story_ts is None and "story000.rpf" in line and "file opened" in line:
                story_ts = ts
            candidate = None
            if "MetalFX upscale encoded" in line:
                scales = UPSCALE_SCALES_RE.search(line)
                if scales:
                    max_upscale_scales = max(max_upscale_scales, int(scales.group(1)))
                if first_upscale_frame is None:
                    upscale = FRAME_RE.search(line)
                    if upscale:
                        first_upscale_frame = int(upscale.group(1))
                        first_upscale_ts = ts
                        candidate = (first_upscale_frame, ts, "metalfx_upscale")

            if plane := TBDR_PLANE_RE.search(line):
                tbdr_plane.append((float(plane.group(2)), float(plane.group(3))))

            if profile := PROFILE_DRAWS_RE.search(line):
                frame, frames, draws, meshes = map(int, profile.groups())
                if is_3d_workload(frames, draws, meshes):
                    candidate = (frame, ts, "frame_profile")

            m = FIRST_BIND_RE.search(line)
            if m:
                frame = int(m.group(1))
                stage = m.group(2)
                max_frame = max(max_frame, frame)
                stage_binds[stage] += 1
                if stage == "mesh":
                    mesh_hashes.add(m.group(4))
                    if first_mesh_ts is None:
                        first_mesh_ts = ts
                        first_mesh_frame = frame

            pm = PRESENT_RE.search(line)
            if pm:
                present_samples += 1
                frame = int(pm.group(1))
                max_frame = max(max_frame, frame)
                draws = int(pm.group(3))
                meshes = int(pm.group(4))
                ok = pm.group(11) == "true"
                if ok and last_present is not None and is_3d_workload(
                    frame - last_present["frame"], draws - last_present["draws"], meshes - last_present["meshes"]
                ):
                    candidate = (frame, ts, "native_present")
                pso_us = GRAPHICS_PSO_US_RE.search(line)
                present = {
                    "frame": frame,
                    "planes": int(pm.group(2)),
                    "draws": draws,
                    "meshes": meshes,
                    "dispatches": int(pm.group(5)),
                    "skipped": int(pm.group(6)),
                    "passes": int(pm.group(7)),
                    "graphicsPsos": int(pm.group(8)),
                    "graphicsPsoUs": int(pso_us[1]) if pso_us else None,
                    "metalfxUpscales": int(pm.group(9)),
                    "framegenPresents": int(pm.group(10)),
                    "ok": ok,
                }
                previous = last_present or {}
                if previous.get("frame", frame) >= frame:
                    previous = {}
                present_pso_deltas.append({
                    "previousFrame": previous.get("frame"),
                    "frame": frame,
                    "graphics_psos": present["graphicsPsos"],
                    "graphics_pso_us": present["graphicsPsoUs"],
                    "graphics_psos_delta": counter_delta(previous.get("graphicsPsos"), present["graphicsPsos"]),
                    "graphics_pso_us_delta": counter_delta(previous.get("graphicsPsoUs"), present["graphicsPsoUs"]),
                })
                last_present = present
            if candidate is not None and (first_3d is None or candidate[0] < first_3d[0]):
                first_3d = candidate

            tm = T8_RE.search(line)
            if tm:
                t8_windows.append((int(tm.group(1)), float(tm.group(2)), float(tm.group(3))))

            gpu_error = GPU_ERROR_RE.search(line)
            if gpu_error:
                code = f"Code={gpu_error.group(1)}"
                if code not in gpu_errors:
                    gpu_errors[code] = {
                        "count": 0,
                        "firstSerial": None,
                        "firstTimestamp": ts.isoformat().replace("+00:00", "Z") if ts else None,
                    }
                error = gpu_errors[code]
                error["count"] += 1
                if error["firstSerial"] is None:
                    serial = SERIAL_RE.search(line)
                    if serial:
                        error["firstSerial"] = int(serial.group(1))

            archive_stats = ARCHIVE_STATS_RE.search(line)
            if archive_stats:
                kind, shard, stage, *counters = archive_stats.groups()
                archive_shard_stats[kind, shard, stage] = tuple(map(int, counters))
                mesh_archive_active |= kind == "render" and stage in ("mesh", "mesh-air")
            if not mesh_archive_active and MESH_ARCHIVE_OPEN_RE.search(line):
                mesh_archive_active = True

            if compile_match := COMPILE_STATS_RE.search(line):
                shutdown = compile_match["fields"].rstrip().endswith("(shutdown)")
                if shutdown or not compile_shutdown:
                    fields = dict(re.findall(r"\b(\w+)=(\d+)\b", compile_match["fields"]))
                    compile_stats = {key: int(fields[raw]) if raw in fields else None
                                     for raw, key in COMPILE_FIELDS.items()}
                    compile_shutdown = shutdown

            low = line.lower()
            if "unhandled exception" in low:
                unhandled_exceptions += 1
            if "shader translated" in line:
                host_shader_cache["translated"] += 1
            shader_cache = HOST_SHADER_CACHE_RE.search(line)
            if shader_cache:
                host_shader_cache["hits"], host_shader_cache["misses"] = map(int, shader_cache.groups())
            heap = SYNC_HEAP_RE.search(line)
            if heap:
                elapsed_ms, elapsed_us = map(int, heap.groups())
                sync_heap["drains"] += 1
                sync_heap["totalUs"] += elapsed_us
                sync_heap["maxMs"] = max(sync_heap["maxMs"], elapsed_ms)
            rectangle = RECT_CACHE_RE.search(line)
            if rectangle:
                rect_cache = dict(zip(RECT_COUNTERS, map(int, rectangle.groups())))

            if "failed to translate" in low or "translation fail" in low or "shader does not translate" in low:
                translation_failures += 1
            if (
                ARCHIVE_ERROR_RE.search(line)
                or "archive save failed" in low
                or ("archive" in low and "error code" in low)
            ):
                archive_errors += 1
            if "Metal PSO compile failed" in line:
                pso_compile_failures += 1
            if "exit_after" in low or "graceful shutdown" in low or "shutdown timer" in low:
                graceful_shutdown = True
            if "drain timed out" in low or "drain timeout" in low:
                drain_timeouts += 1
            if "ffxdispatch" in low:
                ffx_dispatches += 1

    def delta_s(a, b):
        if a is None or b is None:
            return None
        return round((b - a).total_seconds(), 2)

    snapshots_png = snapshots_ppm = 0
    if worker_dir:
        snapshots_png = sum(1 for _ in (worker_dir / "snaps").glob("*.png"))
        snapshots_ppm = sum(1 for _ in (worker_dir / "snaps").glob("*.ppm"))

    archive_totals = {}
    for kind in ("compute", "render"):
        shard_counters = [counters for key, counters in archive_shard_stats.items() if key[0] == kind]
        archive_totals[kind] = {
            "shards": len(shard_counters),
            **{name: sum(counters[i] for counters in shard_counters) for i, name in enumerate(ARCHIVE_COUNTERS)},
        }

    pure_3d_windows = 0
    warnings = []
    first_3d_frame, first_3d_ts, first_3d_reason = first_3d or (None, None, None)
    if first_3d_frame is None:
        warnings.append("No full 3D T8 windows. No 3D frame was detected.")
    else:
        first_full_frame = first_3d_frame + T8_WINDOW_FRAMES
        pure_3d_windows = sum(frame >= first_full_frame for frame, _, _ in t8_windows)
        if not pure_3d_windows:
            warnings.append("No full 3D T8 windows after the first 3D frame.")

    gap_sec = gap_start = gap_end = None
    if max_log_gap is not None:
        gap, start, end = max_log_gap
        gap_sec = round(gap, 2)
        gap_start = start.isoformat().replace("+00:00", "Z")
        gap_end = end.isoformat().replace("+00:00", "Z")
        if gap >= 30.0:
            warnings.append(f"Log gap of {gap_sec:.2f}s between {gap_start} and {gap_end}.")

    return {
        "log": str(log_path),
        "lines": line_count,
        "durationSec": delta_s(first_ts, last_ts),
        "console": console,
        "title_display_mode": title_display_mode,
        "title_display_mode_count": len(title_display_modes),
        "maxLogGapSec": gap_sec,
        "maxLogGapStart": gap_start,
        "maxLogGapEnd": gap_end,
        "importsBoundSec": delta_s(first_ts, imports_ts),
        "storyRpfOpenSec": delta_s(first_ts, story_ts),
        "firstMeshBindSec": delta_s(first_ts, first_mesh_ts),
        "firstMeshFrame": first_mesh_frame,
        "maxFrame": max_frame,
        "stageFirstBinds": dict(stage_binds),
        "distinctMeshHashes": len(mesh_hashes),
        "presentSamples": present_samples,
        "lastPresent": last_present,
        "presentPsoDeltas": present_pso_deltas,
        "frameTimeMs": {
            "windows": len(t8_windows),
            "medianP50": round(statistics.median(p50 for _, p50, _ in t8_windows), 2) if t8_windows else None,
            "medianP95": round(statistics.median(p95 for _, _, p95 in t8_windows), 2) if t8_windows else None,
        },
        "threeDWindow": {
            "firstUpscaleSec": delta_s(first_ts, first_upscale_ts),
            "firstUpscaleFrame": first_upscale_frame,
            "postUpscaleSec": delta_s(first_upscale_ts, last_ts),
            "first3dFrame": first_3d_frame,
            "first3dSec": delta_s(first_ts, first_3d_ts),
            "post3dSec": delta_s(first_3d_ts, last_ts),
            "first3dReason": first_3d_reason,
            "pure3dT8Windows": pure_3d_windows,
        },
        "ffxDispatches": ffx_dispatches,
        "translationFailures": translation_failures,
        "archiveErrors": archive_errors,
        "archiveStats": archive_totals,
        "compileStats": {**compile_stats, "meshArchiveActive": mesh_archive_active},
        "gpuErrors": gpu_errors,
        "psoCompileFailures": pso_compile_failures,
        "gracefulShutdownSeen": graceful_shutdown,
        "drainTimeouts": drain_timeouts,
        "snapshotsPng": snapshots_png,
        "snapshotsPpm": snapshots_ppm,
        "snapshots": snapshots_png + snapshots_ppm,
        "warnings": warnings,
        "cache": inspect_cache(worker_dir),
        "unhandledExceptions": unhandled_exceptions,
        "hostShaderCache": host_shader_cache,
        "syncHeap": sync_heap,
        "maxUpscaleScales": max_upscale_scales,
        "rectCache": rect_cache,
        "tbdrPlaneCensus": plane_census_summary(tbdr_plane),
    }


def plane_census_summary(rows):
    """`[vm-tbdr-plane]` lines (VICTORY_METAL_TBDR_PLANE_CENSUS=1): per-present MB of planes
    draw passes load and store though no draw writes them. Rows: (load_mb, store_mb)."""
    if not rows:
        return None
    sums = sorted(load + store for load, store in rows)
    pick = lambda q: sums[min(len(sums) - 1, int(q * len(sums)))]
    return {
        "lines": len(rows),
        "unwrittenLoadMbP50": round(statistics.median(load for load, _ in rows), 1),
        "unwrittenStoreMbP50": round(statistics.median(store for _, store in rows), 1),
        "unwrittenMbP50": round(statistics.median(sums), 1),
        "unwrittenMbP90": round(pick(0.9), 1),
        "unwrittenMbMax": round(sums[-1], 1),
    }


def selftest() -> int:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        log = pathlib.Path(tmp) / "run.log"
        log.write_text("\n".join(
            f"Metal native present frame={frame} planes=1 draws=0 meshes=0 dispatches=0 skipped=0 passes=0 "
            f"graphics_psos={psos} graphics_pso_us={pso_us} metalfx_upscales=0 framegen_presents=0 ok=true"
            for frame, psos, pso_us in [(1, 3, 140), (8, 7, 990)]
        ) + "\n")
        report = analyze(log, None)
        assert report["presentPsoDeltas"] == [
            {"previousFrame": None, "frame": 1, "graphics_psos": 3, "graphics_pso_us": 140,
             "graphics_psos_delta": None, "graphics_pso_us_delta": None},
            {"previousFrame": 1, "frame": 8, "graphics_psos": 7, "graphics_pso_us": 990,
             "graphics_psos_delta": 4, "graphics_pso_us_delta": 850},
        ], report["presentPsoDeltas"]
        assert report["lastPresent"]["graphicsPsos"] == 7 and report["lastPresent"]["graphicsPsoUs"] == 990
        assert report["tbdrPlaneCensus"] is None
        log.write_text("".join(
            f"2026-12-08T10:00:0{i}.000Z INFO [vm-tbdr-plane] frame={i} unwritten_load_mb={load} unwritten_store_mb={store} passes=3\n"
            for i, (load, store) in enumerate([(10.0, 20.5), (100.0, 80.0), (0.0, 0.0)])))
        assert analyze(log, None)["tbdrPlaneCensus"] == {
            "lines": 3, "unwrittenLoadMbP50": 10.0, "unwrittenStoreMbP50": 20.5,
            "unwrittenMbP50": 30.5, "unwrittenMbP90": 180.0, "unwrittenMbMax": 180.0,
        }, analyze(log, None)["tbdrPlaneCensus"]
    print("analyze-run selftest passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", help="Worker directory or log file")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="Check present counter deltas on a synthetic CPU log")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.target is None:
        ap.error("target is required")

    log_path, worker_dir = pick_log(pathlib.Path(args.target))
    if not log_path:
        print(f"No log found at {args.target}", file=sys.stderr)
        return 1

    rep = analyze(log_path, worker_dir)
    mode_count = rep.pop("title_display_mode_count")
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0

    lp = rep["lastPresent"] or {}
    c = rep["cache"]
    ft = rep["frameTimeMs"]
    window = rep["threeDWindow"]
    profile = f", {rep['console']}" if rep["console"] is not None else ""
    print(f"RUN SUMMARY: {rep['log']} ({rep['lines']} lines, {rep['durationSec']}s{profile})")
    summary = {}
    if worker_dir is not None:
        try:
            summary = json.loads((worker_dir / "summary.json").read_text())
        except (OSError, ValueError):
            pass
    if not isinstance(summary, dict):
        summary = {}
    flags = summary.get("flags")
    framegen = flags.get("framegen") if isinstance(flags, dict) else None
    framegen_setting = "unknown" if framegen is None else ("on" if framegen else "off")
    print(f"  Window size: {summary.get('windowSize') or 'unknown'}")
    print(
        f"  DXGI display mode reported to the title: {rep['title_display_mode'] or 'unknown'} "
        f"({mode_count} distinct)  MetalFX upscales={lp.get('metalfxUpscales', 'unknown')} "
        f"FrameGen presents={lp.get('framegenPresents', 'unknown')} (setting: {framegen_setting})"
    )
    print(
        f"  timeline: imports={rep['importsBoundSec']}s  story000={rep['storyRpfOpenSec']}s  "
        f"first_mesh={rep['firstMeshBindSec']}s (frame={rep['firstMeshFrame']})  max_frame={rep['maxFrame']}"
    )
    print(
        f"  binds: {rep['stageFirstBinds']}  distinct_mesh={rep['distinctMeshHashes']}  "
        f"ffx_dispatches={rep['ffxDispatches']}  snaps={rep['snapshots']}"
    )
    if lp:
        print(
            f"  present({rep['presentSamples']}): frame={lp['frame']} draws={lp['draws']} meshes={lp['meshes']} "
            f"dispatches={lp['dispatches']} skipped={lp['skipped']} psos={lp['graphicsPsos']} "
            f"metalfx={lp['metalfxUpscales']} fg={lp['framegenPresents']} ok={lp['ok']}"
        )
        delta = rep["presentPsoDeltas"][-1]
        if delta["previousFrame"] is not None:
            print(f"  graphics PSO interval: previous_logged_frame={delta['previousFrame']} frame={delta['frame']} "
                  f"graphics_psos={delta['graphics_psos']} graphics_pso_us={delta['graphics_pso_us']} "
                  f"graphics_psos_delta={delta['graphics_psos_delta']} "
                  f"graphics_pso_us_delta={delta['graphics_pso_us_delta']} (worker time including archive waits)")
    if ft["windows"]:
        print(f"  frame_time({ft['windows']}w): median_p50={ft['medianP50']}ms  median_p95={ft['medianP95']}ms")
    if window["first3dFrame"] is not None:
        print(
            f"  3D window: first_3d={window['first3dSec']}s "
            f"(frame={window['first3dFrame']}, reason={window['first3dReason']})  "
            f"post_3d={window['post3dSec']}s  full_t8_windows={window['pure3dT8Windows']}"
        )
    print(
        f"  errors/exit: translate_fail={rep['translationFailures']}  archive_err={rep['archiveErrors']}  "
        f"pso_compile_fail={rep['psoCompileFailures']}  "
        f"graceful_exit={rep['gracefulShutdownSeen']}  drain_timeouts={rep['drainTimeouts']}"
    )
    for code, error in rep["gpuErrors"].items():
        print(
            f"  GPU error {code}: count={error['count']}  "
            f"first_serial={error['firstSerial']}  first_timestamp={error['firstTimestamp']}"
        )
    for kind, totals in rep["archiveStats"].items():
        if totals["shards"]:
            print(f"  {kind} archive stats: " + " ".join(f"{key}={value}" for key, value in totals.items()))
    compile_stats = rep["compileStats"]
    print(
        f"  compile stats: completed_worker_tasks={compile_stats['completed']} cache_hits={compile_stats['cacheHits']} "
        f"msc_us={compile_stats['mscUs']} (DXIL-to-Metal conversion time) pso_us={compile_stats['psoUs']} "
        f"dxil_us={compile_stats['dxilUs']} queue_full_drops={compile_stats['queueFullDrops']} "
        f"mesh_archive_active={compile_stats['meshArchiveActive']}"
    )
    if c:
        print(
            f"  cache: vmsc={c['vmscCount']}  shards={c['archiveShards']} "
            f"(compute={c['computeArchiveShards']} render={c['renderArchiveShards']}) "
            f"total={c['archiveTotalMiB']}MiB (min={c['minShardKiB']}KiB max={c['maxShardKiB']}KiB)"
        )
    print(f"  unhandled exceptions: {rep['unhandledExceptions']}")
    shader = rep["hostShaderCache"]
    print(f"  host shader cache: hits={shader['hits']} misses={shader['misses']} translated={shader['translated']}")
    heap = rep["syncHeap"]
    print(f"  sync heap (entire log): drains={heap['drains']} total_us={heap['totalUs']} max_ms={heap['maxMs']}")
    print(f"  MetalFX upscale scales (logged lower bound): {rep['maxUpscaleScales']}")
    rect = " ".join(f"{key}={value}" for key, value in rep["rectCache"].items())
    print(f"  rectangle cache: {rect or 'unavailable'}")
    if plane := rep["tbdrPlaneCensus"]:
        print(f"  tbdr plane census (MB per present, unwritten load+store): lines={plane['lines']} "
              f"p50={plane['unwrittenMbP50']} (load {plane['unwrittenLoadMbP50']} store {plane['unwrittenStoreMbP50']}) "
              f"p90={plane['unwrittenMbP90']} max={plane['unwrittenMbMax']}")
    for warning in rep["warnings"]:
        print(f"  WARN: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
