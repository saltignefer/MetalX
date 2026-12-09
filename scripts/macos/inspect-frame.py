#!/usr/bin/env python3
"""Join a recorded MetalVI event to nearby native presents and frame-scoped render evidence."""
import argparse
import ast
import bisect
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

FIELD = re.compile(r'(?<!\w)(\w+)=("(?:\\.|[^"\\])*"|Some\(.*?\)(?=\s|$)|\[[^\]]*\]|[^\s]+)')
FRAME = re.compile(r'\bframe=(\d+)\b')
CLOCK = re.compile(r'video_clock pts_zero_unix=([\d.]+) sample_span_s=([\d.]+)')


def fields(line):
    return {k: v.strip('"') for k, v in FIELD.findall(line)}


def recording_origin(worker):
    capture = worker / 'capture.log'
    if capture.exists():
        match = CLOCK.search(capture.read_text(errors='replace'))
        if match:
            return float(match[1]), 'recorder host-clock sample', float(match[2])
    path = worker / 'run-status.txt'
    if path.exists():
        value = next((l.split('=', 1)[1] for l in path.read_text().splitlines() if l.startswith('start_utc=')), None)
        if value:
            return datetime.fromisoformat(value).timestamp(), 'approximate from worker launch', None
    return None, 'unavailable', None


def video_sample(video, seconds):
    meta = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'frame=best_effort_timestamp_time:format=duration', '-of', 'json', str(video)
    ]))
    times = [float(f['best_effort_timestamp_time']) for f in meta['frames']]
    if not times or not times[0] <= seconds < float(meta['format']['duration']):
        raise ValueError('time falls outside the decoded video timeline')
    index = bisect.bisect_right(times, seconds) - 1
    return index, times[index]


def sample_pixels(path, index=None):
    filters = [] if index is None else [f"select=eq(n\\,{index})"]
    filters.extend(["scale=96:54", "crop=72:40:12:7"])
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path),
                                    "-vf", ",".join(filters), "-frames:v", "1", "-pix_fmt", "rgb24",
                                    "-f", "rawvideo", "-"])
    if len(data) != 72 * 40 * 3:
        raise ValueError(f"incomplete pixel sample: {path}")
    return data


def compare_pixels(video, snapshot):
    return {
        "region": "center 72x40 of both images scaled to 96x54",
        "video_median_rgb": [statistics.median(video[c::3]) for c in range(3)],
        "snapshot_median_rgb": [statistics.median(snapshot[c::3]) for c in range(3)],
        "mean_absolute_rgb_difference": round(sum(abs(a-b) for a,b in zip(video, snapshot)) / len(video), 3),
    }


def present_index(log):
    presents = []
    coverage = Counter(dict.fromkeys(("present_rows_with_3d_count", "cpu_setup_breakdown_rows",
                                      "depth_copy_byte_rows", "hardware_windows"), 0))
    for n, line in enumerate(log, 1):
        if 'Metal native present frame=' in line and ' ok=true' in line:
            f = fields(line)
            presents.append((datetime.fromisoformat(line.split()[0]).timestamp(), int(f['frame']), n))
            coverage['present_rows_with_3d_count'] += int('frames_3d' in f)
        if 'MetalFrameProfile frame=' in line:
            coverage['cpu_setup_breakdown_rows'] += int('submit_heap_use_ms=' in line)
            coverage['depth_copy_byte_rows'] += int('depth_to_native_blit_bytes=' in line)
        if '[vm-gpuprof] frame=' in line:
            coverage['hardware_windows'] += 1
    return sorted(presents), coverage


def movie_bindings(line):
    match = re.search(r'\bplanes=(\[.*?\])\s+slots=', line)
    if not match:
        return None
    try:
        planes = ast.literal_eval(match[1].replace('Some(', '(').replace('true', 'True').replace('false', 'False'))
        result = []
        for slot, view, backing in planes:
            row = dict(slot=slot, view_id=view)
            if backing is not None:
                obj, w, h, _, _, version, published_hash, guest = backing
                row.update(backing_id=obj, width=w, height=h, upload_version=version,
                           published_hash=published_hash, guest_hash=guest[0] if guest else None,
                           sampled_guest_bytes=guest[1] if guest else None)
            result.append(row)
        return result
    except (ValueError, TypeError, SyntaxError):
        return None  # Keep the original log row when a different build used a different tuple.


def snapshot(snaps, frame):
    """Present `frame`'s snapshot: `frame_<present>` (absolute schedule) or
    `frame3d_<frames_3d>_p<present>` (VICTORY_METAL_SNAP_3D_*)."""
    plain = snaps/f'frame_{frame:05}.ppm'
    return plain if plain.is_file() else next(iter(sorted(snaps.glob(f'frame3d_*_p{frame:05}.ppm'))), plain)


def related(root, frame, probe):
    dirs = [snapshot(root/'snaps', frame)]
    if probe:
        dirs.extend((probe / f'frame-{frame:05}').glob('*.png'))
    for trace in ('local-light', 'facade', 'intersection'):
        dirs.extend((root/'snaps'/trace).glob(f'frame-{frame:05}-pass-*.*'))
    return sorted(str(p) for p in dirs if p.is_file())


def inspect(worker, frame, at, probe, compare_snapshot=False):
    logs = sorted(worker.glob('run-*f.log'))
    if len(logs) != 1:
        raise ValueError(f'expected one gameplay log in {worker}, found {len(logs)}')
    path = logs[0]
    origin, clock, span = recording_origin(worker)
    with path.open(errors='replace') as log:
        presents, coverage = present_index(log)
    if frame is None and at is None:
        return dict(log=str(path), clock=clock, coverage=dict(coverage),
                    successful_native_present_rows=len(presents))
    pts = None
    near = []
    if at is not None:
        if origin is None or not presents:
            raise ValueError('time lookup needs a recording clock and logged native presents')
        sample_id, pts = video_sample(worker/'run-video.mp4', at)
        idx = bisect.bisect_right([t for t, _, _ in presents], origin + pts)
        near = presents[max(0, idx-1):min(idx+1, len(presents))]
        chosen = {f for _, f, _ in near}
    else:
        chosen = {frame}
        near = [entry for entry in presents if entry[1] == frame]
    rows = {f: [] for f in sorted(chosen)}
    with path.open(errors='replace') as log:
        collect_events(log, rows, chosen, probe)
    result = dict(log=str(path), video=str(worker/'run-video.mp4'), clock=clock,
                  clock_sample_span_s=span, requested_pts=at, decoded_sample_pts=pts,
                  coverage=dict(coverage), frames=[])
    video_pixels = None
    for key, records in rows.items():
        item = dict(frame=key, records=records, artifacts=related(worker, key, probe))
        item['has_probed_bindings'] = any(
            r.get('bindings') or (r['event'] == 'Metal sky probe' and 'view_id' in r['fields'])
            for r in records
        )
        if compare_snapshot:
            ppm = snapshot(worker/'snaps', key)
            item['snapshot_comparison'] = None
            if ppm.is_file():
                if video_pixels is None:
                    video_pixels = sample_pixels(worker/'run-video.mp4', sample_id)
                item['snapshot_comparison'] = compare_pixels(video_pixels, sample_pixels(ppm))
        result['frames'].append(item)
    result['nearby_successful_submits'] = [dict(frame=f, log_line=n, pts_est=round(t - origin, 6) if origin is not None else None) for t, f, n in near]
    result['time_lookup_semantics'] = 'Logged submission time brackets the capture sample. GPU/display latency and sparse presents can shift the visible frame. Validate with scene or image evidence.'
    if frame is not None and not rows[frame]:
        raise ValueError(f'no frame-scoped evidence for frame {frame}')
    return result


def collect_events(log, rows, chosen, probe):
    window = None
    for n, line in enumerate(log, 1):
        m = FRAME.search(line)
        key = int(m[1]) if m else None
        if '[vm-gpuprof] frame=' in line:
            window = key
        if '[vm-gpuprof-top]' in line:
            key = key if key is not None else window
        if key not in chosen:
            continue
        labels = ('Metal native present', 'MetalFrameProfile', '[vm-gpuprof]', '[vm-gpuprof-top]',
                  'first bind pipeline=', 'Metal dropped work', 'movie plane probe', 'Metal sky probe',
                  'Metal local-light', 'Metal snapshot saved')
        event = next((label for label in labels if label in line), None)
        if event is None:
            continue
        record = dict(event=event, line=n, utc=line.split()[0], fields=fields(line))
        if event == '[vm-gpuprof-top]':
            rank = re.search(r'#(\d+) (\w+):([0-9a-f]+)', line)
            if rank:
                record.update(rank=int(rank[1]), encoder=rank[2], shader=rank[3])
        if event == 'Metal sky probe' and 'Metal sky probe binding' in line:
            name = re.search(r'\bname=Some\("([a-z0-9_]+)"\)', line)
            if name and probe:
                thumbnail = probe / f'frame-{key:05}' / (name[1] + '.png')
                record['captured_image'] = str(thumbnail) if thumbnail.is_file() else None
                if record['captured_image']:
                    record['thumbnail_sha256'] = hashlib.sha256(thumbnail.read_bytes()).hexdigest()
        if event == 'movie plane probe':
            record['bindings'] = movie_bindings(line)
        if event == '[vm-gpuprof-top]':
            record['frame_source'] = 'rank row' if m else 'preceding window header (legacy)'
        rows[key].append(record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('worker', type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--coverage', action='store_true', help='check which measurements actually appeared in the log')
    group.add_argument('--frame', type=int, help='exact renderer frame ID')
    group.add_argument('--at', type=float, help='seconds on the MP4 timeline')
    p.add_argument('--probe-dir', type=Path, help='sky probe directory, default WORKER/sky-probe')
    p.add_argument('--compare-snapshot', action='store_true', help='compare the decoded sample with available bracketing internal PPM images')
    args = p.parse_args()
    if args.compare_snapshot and args.at is None:
        p.error('--compare-snapshot requires --at')
    if args.at is not None and (not math.isfinite(args.at) or args.at < 0):
        p.error('time must be finite and nonnegative')
    worker = args.worker.resolve()
    try:
        result = inspect(worker, args.frame, args.at, args.probe_dir or worker / 'sky-probe', args.compare_snapshot)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'inspect-frame: {exc}\n')
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == '__main__':
    main()
