#!/usr/bin/env python3
"""Summarize the MetalFrameProfile lines of a MetalVI run.

The lines come from a run with VICTORY_METAL_FRAME_PROFILE=1
(crates/victory-gpu/src/backend/metal_frame_profile.rs). Each line holds
totals over `frames` presents; this script divides by `frames`, so every
value below is per frame.

Usage:
  analyze_frame_profile.py <run.log | worker_dir>... [--min-frame N]
                           [--json PATH|-] [--markdown PATH] [--top N]
  analyze_frame_profile.py --selftest
"""
import argparse
import json
import math
import pathlib
import re
import sys

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LINE_RE = re.compile(r"MetalFrameProfile\s+(.*)$")
PAIR_RE = re.compile(r"([a-z_]+)=(-?[0-9]+(?:\.[0-9]+)?)")

# The CPU timeline of one frame, in the order the profiler prints it:
# wall = guest_between_submits + these stages + unaccounted.
STAGES = [
    "sync_heap_ms",
    "depth_sync_ms",
    "writeback_ms",
    "resolve_clear_ms",
    "encode_draw_ms",
    "encode_compute_ms",
    "encode_rt_ms",
    "encode_copy_ms",
    "pso_lookup_ms",
    "metalfx_ms",
    "commit_ms",
    "present_ms",
    "fence_wait_ms",
    "record_ms",
]
# Detail stages are already included in sync_heap_ms or present_ms.
DETAIL_STAGES = [
    "submit_setup_ms",
    "heap_drain_ms",
    "texture_for_ms",
    "upload_ms",
    "native_lock_wait_ms",
    "releasing_wait_ms",
    "drawable_wait_ms",
    "present_gpu_profile_ms",
]
SUBMIT_SETUP_STAGES = [
    "submit_texture_refresh_ms",
    "submit_heap_use_ms",
    "submit_reclaim_ms",
    "submit_heap_sync_ms",
    "submit_deferred_plan_ms",
    "submit_deferred_refresh_ms",
    "submit_guest_remap_ms",
    "submit_guest_rebind_ms",
    "submit_op_plan_ms",
    "submit_staging_ms",
    "submit_residency_ms",
]
# Inclusive detail for the deferred boundary, outside the exclusive CPU budget.
DEFERRED_TIMINGS = [
    "deferred_boundary_ms",
    "deferred_ordinary_ms",
    "deferred_twin_ms",
    "deferred_upload_finish_ms",
    "deferred_publish_ms",
]
# Exclusive laps inside the deferred boundary's slot misses (one thread),
# and the inclusive time of its buffer misses.
DEFERRED_SUBS = ["slot", "record", "encode", "window_resolve", "window_bind", "fast_window",
                 "bookkeeping", "entry_write", "publish"]
DEFERRED_SUB_TIMINGS = ["deferred_buffer_miss_ms"] + [f"deferred_sub_{k}_ms" for k in DEFERRED_SUBS] + [
    "deferred_vm_query_ms"]
TIMELINE = ["guest_between_submits_ms"] + STAGES
SUMMARY = ["wall_ms", "submit_total_ms"] + TIMELINE + DETAIL_STAGES + SUBMIT_SETUP_STAGES + DEFERRED_TIMINGS + DEFERRED_SUB_TIMINGS + [
    "submit_setup_other_ms",
    "sync_heap_other_ms",
    "present_other_ms",
    "unaccounted_ms",
    "gpu_exec_ms",
    "gpu_exec_max_ms",
    "gpu_span_ms",
    "gpu_queue_delay_ms",
    "encode_native_cpu_ms",
    "encode_native_wall_ms",
    "encode_cross_ms",
]
GUEST_SUBMIT_COUNTERS = ["guest_submit_draws", "guest_submit_mesh_draws"]
TEXTURE_RETRY_COUNTERS = ["texture_retry_queued", "texture_retry_filled", "texture_retry_dropped"]
# Submit-thread wakes and held-line sleeps (queue/submit_events.rs).
SUBMIT_EVENT_COUNTERS = [
    "submit_wake_push",
    "submit_wake_nudge",
    "submit_wake_completion",
    "submit_wake_deadline",
    "submit_wake_poll",
    "submit_wake_safety",
    "submit_wake_safety_moved",
    "submit_blocked_sleeps",
    "submit_blocked_us",
    "submit_block_value_recorded",
    "submit_block_value_recorded_us",
    "submit_block_value_unrecorded",
    "submit_block_value_unrecorded_us",
    "submit_block_write_timestamp",
    "submit_block_write_timestamp_us",
    "submit_block_write_value",
    "submit_block_write_value_us",
    "submit_block_copy",
    "submit_block_copy_us",
    "submit_block_fence",
    "submit_block_fence_us",
    "submit_pass_fence",
    "submit_pass_timestamp",
    "completion_wakes",
    "completion_wake_us",
    "submit_wake_latency_us",
    "host_values_deferred",
    "host_value_waits",
    "host_value_wait_us",
]
# Depth shadow write marks by reason (absent from logs before them).
DEPTH_MARK_COUNTERS = [
    "depth_marks_resolved",
    "depth_marks_fallback",
    "depth_marks_deferred",
    "depth_fallback_copies",
    "depth_fallback_bytes",
    "depth_uav_exits",
]
# Depth UAV planes made and dropped, and retired textures the reuse pool
# released for carrying them; at the end of the line (absent from logs before them).
DEPTH_UAV_PLANE_COUNTERS = ["depth_uav_planes_made", "depth_uav_planes_dropped", "depth_uav_reuse_blocked"]
# O1: metal-submit's submit_heaps_wait_us_other again by its own site and by
# the V3 intent window (each split sums to `other`), then the waits in the same
# splits; at the end of the line (absent from logs before them).
HEAPS_OTHER_SPLIT_COUNTERS = [
    f"submit_heaps_{kind}_other_{part}"
    for kind in ("wait_us", "waits")
    for part in ("record_heap", "view_tables", "half_twin", "memory_run", "refresh_slots", "retire_backing", "other",
                 "in_intent", "after_intent")
]
# Counters on the line only with their switch set (Counter::is_stale_slots,
# is_stage_fence, is_ordinary_view_same): absent from the default line.
LEVER_GATED_COUNTERS = [
    # VICTORY_METAL_STALE_SLOTS
    "stale_slots_named",
    "stale_slots_stale",
    "stale_slots_skipped",
    "stale_slots_shadow_mismatch",
    "stale_slots_cleared",
    "stale_slots_unscoped",
    "stale_slots_era_moves",
    "stale_slots_rev_caught",
    "stale_slots_catch_up",
    "stale_slots_bypass",
    # VICTORY_METAL_STAGE_FENCE_FRAGMENT
    "stage_fence_fenced_passes",
    "stage_fence_eligible",
    "stage_fence_narrowed",
    "stage_fence_refused_indirect",
    "stage_fence_refused_alias",
    "stage_fence_refused_merge",
    "stage_fence_refused_vertex_read",
    "stage_fence_mismatch",
    # VICTORY_METAL_ORDINARY_VIEW_SAME
    "ordinary_view_same_checked",
    "ordinary_view_same_hits",
    "ordinary_view_same_hits_rekey",
    "ordinary_view_same_pool_hits",
    "ordinary_view_same_hits_texture",
    "ordinary_view_same_hits_buffer",
    "ordinary_view_same_mismatch",
    "ordinary_view_same_miss_uncached",
    "ordinary_view_same_miss_entry",
    "ordinary_view_same_miss_view",
    "ordinary_view_same_miss_pool_excluded",
    "ordinary_view_same_miss_aliases_clean",
    "ordinary_view_same_miss_tex_epoch",
    "ordinary_view_same_miss_buf_memory",
    "ordinary_view_same_miss_buf_snapshot",
    "ordinary_view_same_miss_classify",
    "ordinary_view_same_after_pending",
]
# Concurrent title compute encoders (VICTORY_METAL_CONCURRENT_CS) and why
# multi-dispatch encoders stayed serial (absent from logs before them).
CONCURRENT_CS_COUNTERS = [
    "cs_multi_encoders",
    "cs_concurrent_encoders",
    "cs_concurrent_unbarriered",
    "ccs_hazard_dispatches",
    "ccs_hazard_concurrent",
    "ccs_hazard_barriers",
    "ccs_hazard_unknown",
    "cs_serial_not_only",
    "cs_serial_skipped",
    "cs_list_boundary_barriers",
    "particle_batch_elided",
]
# Indirect argument translation (victory_metal::indirect, VICTORY_METAL_INDIRECT_BATCH).
INDIRECT_COUNTERS = [
    "indirect_helpers",
    "indirect_calls",
    "indirect_records",
    "indirect_batched_runs",
    "indirect_batched_calls",
    "indirect_break_dispatch",
    "indirect_break_chunk",
    "indirect_break_table",
    "indirect_break_address",
    # VICTORY_METAL_INDIRECT_INTERVAL (shadow: what 1 would do).
    "indirect_interval_hoisted",
    "indirect_interval_sites",
    "indirect_interval_overlap",
    "indirect_interval_unknown",
    # VICTORY_METAL_INDIRECT_ACCESS_HOIST=1 (E12 Part B).
    "indirect_access_hoisted",
    # VICTORY_METAL_XLATE_ROLLING_SITES (saved_*: shadow, what 1 would save).
    "xlate_rolling_sites",
    "xlate_rolling_joined",
    "xlate_rolling_saved_sites",
    "xlate_rolling_saved_barriers",
    "xlate_passes",
    "xlate_barriers",
    "xlate_batches",
    "xlate_batch_calls",
    "xlate_would_merge",
    "xlate_split_boundary",
    "xlate_split_unknown",
    "xlate_split_writer",
    "xlate_shadow_conflicts",
]
# Native command buffer commits by reason, encoders per buffer and chain
# waits (t3/cb-joins: VICTORY_METAL_OPEN_CB_AGE_US, VICTORY_METAL_CB_EVENT_WAIT_ELIDE).
CB_JOIN_COUNTERS = [
    "cb_commits",
    "cb_commit_age",
    "cb_commit_full",
    "cb_commit_forced",
    "cb_commit_other",
    "cb_encoders",
    "cb_encoders_max",
    "cb_wait_boundary",
    "cb_wait_cpu_writes",
    "cb_wait_elided",
]
# Native pass encoding on the metal-encode thread (t3/encode-thread:
# VICTORY_METAL_ENCODE_THREAD); the depth is a maximum per window.
ENCODE_THREAD_COUNTERS = [
    "encode_thread_batches",
    "encode_thread_busy_us",
    "encode_thread_waits",
    "encode_thread_wait_us",
    "encode_thread_full_waits",
    "encode_thread_depth_max",
]
DEFERRED_MISS_COUNTERS = [
    "deferred_miss_invalid_destination",
    "deferred_miss_no_record",
    "deferred_miss_contended",
    "deferred_miss_denied",
    "deferred_miss_awaits_remap",
    "deferred_miss_unavailable",
    "deferred_miss_empty",
    "deferred_miss_buffer",
    "deferred_miss_typed_buffer",
    "deferred_miss_other",
]
DEFERRED_COUNTERS = [
    "deferred_batches",
    "deferred_destinations",
    "deferred_ordinary_hits",
    "deferred_ordinary_misses",
    "deferred_twin_hits",
    "deferred_twin_misses",
    "deferred_entry_writes",
    "deferred_publications",
] + DEFERRED_MISS_COUNTERS + ["deferred_buffer_misses"] + [f"deferred_sub_{k}_n" for k in DEFERRED_SUBS] + [
    "deferred_vm_queries", "deferred_fast_hits", "deferred_fast_fills", "deferred_fast_stale"]
SUBMIT_SCRATCH_COUNTERS = ["submit_scratch_fresh_buffers", "submit_scratch_reused_buffers", "submit_scratch_grown_buffers"]
PENDING_FAST_COUNTERS = [
    "hs_pend_fast_safe",
    "hs_pend_fast_fallback",
    "hs_pend_fast_mismatch",
    "hs_pend_tables_skipped",
]
PURE_PAGE_CACHE_COUNTERS = [
    "pure_pc_hits",
    "pure_pc_neg_hits",
    "pure_pc_fills",
    "pure_pc_mem_hits",
    "pure_pc_rest_reused",
    "pure_pc_mismatch",
    "pure_pc_raced",
    "pure_reg_reads",
    "pure_pc_reg_reads",
    "pure_epoch_scans",
    "pure_pc_epoch_scans",
]
VIEW_SAME_COUNTERS = [
    "view_same_hits",
    "view_same_key_hits",
    "view_same_misses",
    "view_same_mismatch",
    "vs_hits_static",
    "vs_hits_tex",
    "vs_hits_buf",
    "vs_hits_pool",
    "vs_hits_buf_alt_span",
    "vs_mismatch_static",
    "vs_mismatch_tex",
    "vs_mismatch_buf",
    "vs_mismatch_pool",
    "vs_miss_uncached",
    "vs_miss_entry",
    "vs_miss_view",
    "vs_miss_pool_excl",
    "vs_miss_aliases_clean",
    "vs_miss_tex_epoch",
    "vs_miss_buf_memory",
    "vs_miss_buf_snapshot",
    "vs_miss_classify",
    "vs_pages_alloc",
]
# VICTORY_METAL_PLAN_CENSUS=1 only: absent from lines with the census off.
PLAN_CENSUS_COUNTERS = ["plan_census_merge_ns", "plan_census_draws_ns", "plan_census_enclose_ns", "plan_census_barriers_ns", "plan_census_refs_ns", "plan_census_deferred_slots", "plan_census_deferred_groups", "plan_census_flush_open_ns", "plan_census_late_upgrades_ns", "plan_census_sampled_cpu_ns", "plan_census_view_heaps_ns", "plan_census_new_cb_ns", "plan_census_pool_ns", "plan_census_ring_lock_ns", "view_snapshot_rebuilds", "view_snapshot_prebuilt", "plan_census_clear_order_ns", "plan_census_defer_ns", "plan_census_hoist_ns", "plan_census_writer_gaps_ns", "plan_census_collect_ns"]
# VICTORY_METAL_DIRECT_PIN=sole name switches.
NAME_SWITCH_COUNTERS = ["cb_forced_name_switch", "name_switches", "name_switch_live", "name_switch_chained",
    "name_switch_waited", "name_switch_rebound", "name_switch_unbound"]
# Heaps-lock waits by site and holder, and holds by thread (M6 P0): absent
# from older logs.
HEAPS_ATTRIBUTION_COUNTERS = [
    "submit_heaps_wait_us_boundary",
    "submit_heaps_wait_us_sync_heap",
    "submit_heaps_wait_us_other",
    "submit_heaps_wait_max_us",
    "submit_heaps_wait_us_held_record_heap",
    "submit_heaps_wait_us_held_view_tables",
    "submit_heaps_wait_us_held_half_twin",
    "submit_heaps_wait_us_held_memory_run",
    "submit_heaps_wait_us_held_refresh_slots",
    "submit_heaps_wait_us_held_retire_backing",
    "submit_heaps_wait_us_held_refresh_ahead",
    "submit_heaps_wait_us_held_other",
    "title_heaps_hold_us",
    "title_heaps_holds",
    "title_heaps_hold_max_us",
    "title_heaps_hold_us_record_heap",
    "title_heaps_hold_us_view_tables",
    "title_heaps_hold_us_half_twin",
    "title_heaps_hold_us_memory_run",
    "title_heaps_hold_us_refresh_slots",
    "title_heaps_hold_us_retire_backing",
    "title_heaps_hold_us_other",
    "ahead_heaps_hold_us",
    "ahead_heaps_hold_max_us",
]
COUNTERS = [
    "draws",
    "rect_draws",
    "mesh_draws",
    "dispatches",
    "render_encoders",
    "compute_encoders",
    "blit_encoders",
    "cb_splits",
    "tex_allocs",
    "buf_allocs",
    "unix_calls",
    "gpu_cb_count",
    "framegen_presents",
    "staging_waits",
    "present_drains",
    "cpu_copy_drains",
    "vram_drains",
    "wrapped_evictions",
    "guest_wraps",
    "guest_wrap_bytes",
    "guest_rewraps",
    "guest_hole_fallback",
    "guest_submit_nulls",
    "guest_remap_defers",
    "guest_submit_kept",
    "guest_contended_fallback",
    "depth_to_native_copies",
    "depth_to_shadow_copies",
    "depth_to_native_blit_bytes",
    "depth_to_shadow_blit_bytes",
    "depth_stencil_blit_bytes",
    "depth_nonzero_mip_blit_bytes",
    "hs_evict_idle_us",
    "hs_evict_remapped_us",
    "hs_lock_us",
    "hs_pin_us",
    "hs_pending_us",
    "hs_pending_slots",
    "hs_aliases_us",
    "hs_evicted_us",
    "hs_drains_us",
    "hs_calls",
    "hs_heaps",
    "hs_recorded_us",
    "hs_recorded_textures",
    "hs_pending_held",
    "hs_pending_same",
    "hs_alias_cells",
    "hs_alias_same",
    "hs_provisional_cells",
    "hs_provisional_same",
    "hs_evicted_cells",
    "hs_evicted_same",
    "tex_stage_calls",
    "tex_stage_us",
    "tex_stage_unchanged",
    "tex_stage_hashed_kib",
    "tex_stage_hash_us",
    "tex_stage_hashed_kib_comparable",
    "hs_pend_invalidated",
    "hs_pend_invalidated_same",
    "hs_pend_other_key",
    "hs_pend_other_key_same",
    "hs_pend_global",
    "hs_pend_global_same",
    "hs_pend_scoped",
    "hs_pend_scoped_same",
    "hs_pend_fast_safe",
    "hs_pend_fast_fallback",
    "hs_pend_fast_mismatch",
    "hs_pend_tables_skipped",
    "guest_over_alias",
    "title_heaps_wait_us",
    "title_heaps_waits",
    "title_heaps_wait_us_record_heap",
    "title_heaps_wait_us_view_tables",
    "title_heaps_wait_us_half_twin",
    "title_heaps_wait_us_memory_run",
    "title_heaps_wait_us_refresh_slots",
    "title_heaps_wait_us_retire_backing",
    "title_heaps_wait_us_refresh_ahead",
    "title_heaps_wait_us_other",
    "submit_heaps_wait_us",
    "submit_heaps_waits",
    "submit_heaps_hold_us",
    "submit_heaps_holds",
    "submit_heaps_hold_us_boundary",
    "submit_heaps_hold_us_sync_heap",
    "submit_heaps_hold_us_other",
    *HEAPS_ATTRIBUTION_COUNTERS,
    "snapshot_hits",
    "snapshot_fallback",
    "hsu_carried",
    "hsu_skipped",
    "hsu_warmed",
    "hsu_compared",
    "hsu_mismatch",
    "hsu_entry_diff",
    "hsu_prepass_us",
    "remap_keep_kept",
    "remap_keep_expired",
    "remap_keep_checked",
    "remap_keep_hits",
    "remap_keep_whole",
    "remap_keep_bands_skipped",
    "remap_keep_skipped_kib",
    "remap_keep_bands_uploaded",
    "remap_keep_mismatch",
    "remap_keep_check_us",
    "remap_keep_saved_us",
    "remap_keep_parked_kib",
    "hs_epoch_moves",
    "hs_prov_tokens",
    "hs_prov_skip",
    "hs_prov_mismatch",
    "hs_prov_skip_null",
    "hs_prov_staged",
    "pend_stamp_published",
    "pend_stamp_refused_global",
    "pend_stamp_refused_unfit",
    "pend_stamp_shadow_holds",
    "pend_stamp_mismatch_texture",
    "pend_stamp_mismatch_static",
    "pend_stamp_mismatch_range",
    "pend_stamp_mismatch_pool",
    "pend_stamp_refresh_holds",
    "pend_stamp_refresh_mismatch",
    "pend_stamp_refused_pure",
    "pend_stamp_pure_holds",
    "pend_stamp_pure_mismatch",
    "hs_pend_pure",
    "hs_pend_pure_same",
    "indirect_mesh_records",
    "indirect_mesh_groups",
    "indirect_dispatch_groups",
    "indirect_draw_records",
    "indirect_draw_instances",
    "cw_attach_timestamp",
    "cw_attach_timestamp_bytes",
    "cw_attach_host_value",
    "cw_attach_host_value_bytes",
    "cw_attach_value",
    "cw_attach_value_bytes",
    "cw_attach_copy",
    "cw_attach_copy_bytes",
    "cw_target_host",
    "cw_target_direct",
    "cw_target_alias",
    "cw_target_guest",
    "cw_target_remappable",
    "cw_wait_host_only",
    "cw_wait_reachable",
    "cb_forced_memory_wait",
    "cb_forced_held_write",
    "cb_forced_held_copy",
    "cb_forced_held_signal",
    "cb_forced_settle",
    "cb_forced_present",
    "cb_forced_wait_serial",
    "cb_forced_retire",
    "cb_forced_title_release",
    "cb_forced_reclaim",
    "cb_forced_other",
    "cb_forced_line_needed",
    "cb_forced_line_needless",
    "cb_forced_value_needless",
    "cb_forced_value_unblocked",
    "cb_forced_value_blocked_recorded",
    "cb_forced_value_blocked_unrecorded",
    "cb_forced_value_cleared_after",
    "cb_forced_value_cleared_before",
    "cb_wait_boundary_gpu",
    "order_signal_recovered",
    "chain_probe_checked",
    "chain_probe_bad",
    "order_unproven",
    "fewer_cuts_value",
] + DEPTH_MARK_COUNTERS + DEPTH_UAV_PLANE_COUNTERS + HEAPS_OTHER_SPLIT_COUNTERS + LEVER_GATED_COUNTERS + CONCURRENT_CS_COUNTERS + GUEST_SUBMIT_COUNTERS + TEXTURE_RETRY_COUNTERS + SUBMIT_EVENT_COUNTERS + INDIRECT_COUNTERS + CB_JOIN_COUNTERS + ENCODE_THREAD_COUNTERS + DEFERRED_COUNTERS + SUBMIT_SCRATCH_COUNTERS + PENDING_FAST_COUNTERS + PURE_PAGE_CACHE_COUNTERS + VIEW_SAME_COUNTERS + NAME_SWITCH_COUNTERS + PLAN_CENSUS_COUNTERS + [
    "rt_xlate_would_merge",
    "rt_xlate_batched",
    "rt_xlate_saved_passes",
    "indirect_dispatch_records",
    "indirect_dispatch_empty",
    "rt_resolve_records",
    "rt_resolve_empty",
    "rt_resolve_groups",
    "rt_resolve_clamped",
    "rt_blas_bad_refs",
    "rt_gpu_bad_tris",
    "rt_gpu_bad_geoms",
]
OPTIONAL_FIELDS = set(DEPTH_MARK_COUNTERS + DEPTH_UAV_PLANE_COUNTERS + HEAPS_OTHER_SPLIT_COUNTERS + LEVER_GATED_COUNTERS + CONCURRENT_CS_COUNTERS + GUEST_SUBMIT_COUNTERS + TEXTURE_RETRY_COUNTERS + SUBMIT_EVENT_COUNTERS + INDIRECT_COUNTERS + CB_JOIN_COUNTERS + ENCODE_THREAD_COUNTERS + DEFERRED_TIMINGS + DEFERRED_SUB_TIMINGS + DEFERRED_COUNTERS + SUBMIT_SCRATCH_COUNTERS + PENDING_FAST_COUNTERS + PURE_PAGE_CACHE_COUNTERS + VIEW_SAME_COUNTERS + NAME_SWITCH_COUNTERS + PLAN_CENSUS_COUNTERS
                      + HEAPS_ATTRIBUTION_COUNTERS + [
    "rt_xlate_would_merge",
    "rt_xlate_batched",
    "rt_xlate_saved_passes",
    "indirect_dispatch_records",
    "indirect_dispatch_empty",
    "rt_resolve_records",
    "rt_resolve_empty",
    "rt_resolve_groups",
    "rt_resolve_clamped",
    "rt_blas_bad_refs",
    "rt_gpu_bad_tris",
    "rt_gpu_bad_geoms",
])
# Values that are not totals over the window, so not divided by `frames`.
NOT_SUMMED = {"frame", "frames", "gpu_stats", "gpu_exec_max_ms", "cb_encoders_max", "encode_thread_depth_max",
              "submit_heaps_wait_max_us", "title_heaps_hold_max_us", "ahead_heaps_hold_max_us",
              "indirect_inst_max", "indirect_verts_inst_max"}
CAUSES = ["tex_allocs", "cb_splits", "pso_lookup_ms", "writeback_ms", "blit_encoders", "encode_copy_ms"]


def parse_line(line):
    """One profile line as a dict of per-frame values, or None."""
    m = LINE_RE.search(ANSI_RE.sub("", line))
    if not m:
        return None
    raw = {k: float(v) for k, v in PAIR_RE.findall(m.group(1))}
    if "frame" not in raw or "wall_ms" not in raw:
        return None
    frames = max(raw.get("frames", 1.0), 1.0)
    row = {k: (v if k in NOT_SUMMED else v / frames) for k, v in raw.items()}
    row["frame"] = int(raw["frame"])
    row["frames"] = int(frames)
    if "submit_setup_ms" in row:
        row.setdefault("submit_setup_other_ms", row["submit_setup_ms"])
    return row


def parse_lines(lines):
    return [row for row in map(parse_line, lines) if row]


def log_files(target):
    path = pathlib.Path(target)
    if path.is_dir():
        return sorted(path.glob("run-*.log")) or sorted(path.glob("*.log"))
    return [path]


def percentile(values, q):
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


# A field's unit, from its suffix, in milliseconds (the frame's unit).
UNIT_MS = {"_ns": 1e-6, "_us": 1e-3}


def stats(values, wall_mean, key=""):
    mean = sum(values) / len(values) if values else 0.0
    to_ms = next((scale for suffix, scale in UNIT_MS.items() if key.endswith(suffix)), 1.0)
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else 0.0,
        "mean": mean,
        "pct_of_frame": 100.0 * mean * to_ms / wall_mean if wall_mean else 0.0,
    }


def classify(summary):
    """CPU-bound vs GPU-bound from the per-frame means."""
    wall = summary["wall_ms"]["mean"]
    if not wall:
        return {"verdict": "unknown", "reason": "no frame time"}
    gpu_exec = summary["gpu_exec_ms"]["mean"]
    gpu_span = summary["gpu_span_ms"]["mean"]
    gpu_exec_share = gpu_exec / wall
    gpu_span_share = gpu_span / wall
    legacy_span = gpu_exec == 0 and not summary["has_gpu_exec"] and gpu_span > 0
    gpu_share = gpu_span_share if legacy_span else gpu_exec_share
    wait = summary["fence_wait_ms"]["mean"]
    backend = summary["submit_total_ms"]["mean"] - wait
    guest = summary["guest_between_submits_ms"]["mean"]
    shares = {
        "gpu": gpu_share,
        "gpu_exec": gpu_exec_share,
        "gpu_span": gpu_span_share,
        "gpu_util_in_span": gpu_exec / gpu_span if gpu_span else 0.0,
        "cpu_backend": backend / wall,
        "cpu_guest": guest / wall,
        "fence_wait": wait / wall,
    }
    if not summary["has_gpu_stats"]:
        verdict, reason = "unknown", "no GPU stats in the log (victorymetal without the frame profile)"
    elif gpu_share >= 0.85 or (shares["fence_wait"] >= 0.25 and gpu_share >= 0.6):
        verdict, reason = "GPU-bound", "the GPU is busy for most of the frame"
    elif shares["cpu_backend"] >= 0.4 and shares["cpu_backend"] >= shares["cpu_guest"]:
        verdict, reason = "CPU-bound (Metal backend)", "encoding and sync in submit dominate"
    elif shares["cpu_guest"] >= 0.4:
        verdict, reason = "CPU-bound (guest)", "the title spends most of the frame outside Metal submits"
    else:
        verdict, reason = "mixed", "no single side holds 40% of the frame"
    if legacy_span and summary["has_gpu_stats"]:
        reason += " (GPU share estimated from span because execution time is missing)"
    return {"verdict": verdict, "reason": reason, "shares": {k: round(v, 4) for k, v in shares.items()}}


def bottlenecks(summary, top):
    ranked = sorted(TIMELINE, key=lambda k: summary[k]["mean"], reverse=True)
    out = []
    for key in ranked[:top]:
        mean = summary[key]["mean"]
        if mean <= 0:
            break
        out.append({"bucket": key, "mean_ms": mean, "saved_if_halved_ms": mean / 2,
                    "pct_of_frame": summary[key]["pct_of_frame"]})
    return out


def anomalies(rows, summary, factor=2.0):
    """Frames whose wall time exceeds `factor` x p50, with the buckets that grew.
    Growth in unaccounted_ms points at work outside every bucket."""
    p50_wall = summary["wall_ms"]["p50"]
    if not p50_wall:
        return []
    out = []
    for row in rows:
        if row["wall_ms"] <= factor * p50_wall:
            continue
        excess = sorted(
            ((k, row.get(k, 0.0) - summary[k]["p50"]) for k in TIMELINE + ["unaccounted_ms"]),
            key=lambda item: item[1], reverse=True,
        )
        out.append({
            "frame": row["frame"],
            "wall_ms": row["wall_ms"],
            "x_p50": row["wall_ms"] / p50_wall,
            "grew": [{"bucket": k, "excess_ms": round(v, 3)} for k, v in excess[:3] if v > 0],
            "causes": {k: row.get(k, 0.0) for k in CAUSES},
            "cause_p50": {k: summary[k]["p50"] for k in CAUSES},
        })
    return out


def analyze(rows, min_frame=0, top=5):
    rows = [row for row in rows if row["frame"] >= min_frame]
    if not rows:
        return {"frames": 0}
    walls = [row["wall_ms"] for row in rows]
    wall_mean = sum(walls) / len(walls)
    summary = {}
    for key in SUMMARY + COUNTERS:
        # An optional field's share is of the frames that emitted it.
        emitting = [row for row in rows if key not in OPTIONAL_FIELDS or key in row]
        if emitting:
            emitting_wall = sum(row["wall_ms"] for row in emitting) / len(emitting)
            summary[key] = stats([row.get(key, 0.0) for row in emitting], emitting_wall, key)
    summary["has_gpu_stats"] = any(row.get("gpu_stats", 0) for row in rows)
    summary["has_gpu_exec"] = any("gpu_exec_ms" in row for row in rows)
    background = sorted({k for row in rows for k in row if k.startswith("bg_")})
    for key in background:
        summary[key] = stats([row.get(key, 0.0) for row in rows], wall_mean, key)
    return {
        "frames": len(rows),
        "first_frame": rows[0]["frame"],
        "last_frame": rows[-1]["frame"],
        "summary": summary,
        "background": background,
        "classification": classify(summary),
        "bottlenecks": bottlenecks(summary, top),
        "anomalies": anomalies(rows, summary),
    }


def markdown(result):
    if not result["frames"]:
        return "No MetalFrameProfile lines found (run with VICTORY_METAL_FRAME_PROFILE=1).\n"
    s = result["summary"]
    c = result["classification"]
    out = [
        f"# Metal frame profile: {result['frames']} samples, frames {result['first_frame']}..{result['last_frame']}",
        "",
        f"**{c['verdict']}**: {c['reason']}.",
    ]
    if "shares" in c:
        shares = c["shares"]
        out.append("Shares of frame time: " + ", ".join(
            f"{k} {100 * v:.1f}%" for k, v in shares.items() if k != "gpu_util_in_span") + ".")
        if s["has_gpu_exec"] and s["gpu_span_ms"]["mean"]:
            out.append(f"GPU execution as a share of GPU span: {100 * shares['gpu_util_in_span']:.1f}%.")
    out += ["", "| bucket | p50 ms | p95 ms | max ms | mean ms | % frame |", "|---|---:|---:|---:|---:|---:|"]
    for key in SUMMARY + result["background"]:
        if key not in s:
            continue
        v = s[key]
        out.append(f"| {key} | {v['p50']:.3f} | {v['p95']:.3f} | {v['max']:.3f} | {v['mean']:.3f} | {v['pct_of_frame']:.1f} |")
    out += ["", "| counter | p50 | p95 | max | mean |", "|---|---:|---:|---:|---:|"]
    for key in COUNTERS:
        if key not in s:
            continue
        v = s[key]
        out.append(f"| {key} | {v['p50']:.1f} | {v['p95']:.1f} | {v['max']:.0f} | {v['mean']:.1f} |")
    out += ["", "## Top bottlenecks (ms/frame saved if halved)", ""]
    for rank, b in enumerate(result["bottlenecks"], 1):
        out.append(f"{rank}. `{b['bucket']}`: {b['mean_ms']:.3f} ms ({b['pct_of_frame']:.1f}%), "
                   f"halving saves {b['saved_if_halved_ms']:.3f} ms")
    out += ["", f"## Spikes over 2x p50 wall ({s['wall_ms']['p50']:.3f} ms): {len(result['anomalies'])}", ""]
    for a in result["anomalies"][:20]:
        grew = ", ".join(f"{g['bucket']} +{g['excess_ms']:.3f}" for g in a["grew"]) or "none"
        causes = ", ".join(f"{k}={a['causes'][k]:g} (p50 {a['cause_p50'][k]:g})" for k in CAUSES)
        out.append(f"- frame {a['frame']}: {a['wall_ms']:.3f} ms ({a['x_p50']:.1f}x). Grew: {grew}. {causes}")
    if len(result["anomalies"]) > 20:
        out.append(f"- ... {len(result['anomalies']) - 20} more in the JSON export")
    return "\n".join(out) + "\n"


def synthetic_line(frame, frames=1, ansi=False, **values):
    keys = ["wall_ms", "guest_between_submits_ms", "submit_total_ms"] + STAGES + DETAIL_STAGES + SUBMIT_SETUP_STAGES + DEFERRED_TIMINGS + DEFERRED_SUB_TIMINGS + [
        "submit_setup_other_ms",
        "sync_heap_other_ms", "present_other_ms", "unaccounted_ms", "gpu_exec_ms", "gpu_exec_max_ms", "gpu_span_ms", "gpu_queue_delay_ms",
        "encode_native_cpu_ms", "encode_native_wall_ms", "encode_cross_ms"]
    base = {k: 0.0 for k in keys}
    base.update({k: 0 for k in COUNTERS})
    base["gpu_stats"] = 1
    base.update(values)
    base["submit_total_ms"] = sum(base[k] for k in STAGES)
    base["unaccounted_ms"] = base["wall_ms"] - base["guest_between_submits_ms"] - base["submit_total_ms"]
    body = " ".join(f"{k}={v:.3f}" if k.endswith("_ms") else f"{k}={int(v)}" for k, v in base.items())
    prefix = "\x1b[2m2026-11-27T21:22:30.128030Z\x1b[0m \x1b[32m INFO\x1b[0m victory_gpu::backend: " if ansi else ""
    return f"{prefix}MetalFrameProfile frame={frame} frames={frames} {body}"


def selftest_rust_schema():
    path = pathlib.Path(__file__).resolve().parents[2] / "crates/victory-gpu/src/backend/metal_frame_profile.rs"
    if not path.exists():
        print(f"selftest: Rust schema check skipped ({path} absent)")
        return
    source = path.read_text(encoding="utf-8")
    keys = {}
    for name in ("Stage", "Counter"):
        impl = re.search(rf"^impl {name} \{{\n(.*?)^\}}", source, re.M | re.S)
        assert impl, f"missing Rust impl {name}"
        method = re.search(r"^    fn key\([^\n]*\)[^\n]*\{\n(.*?)^    \}", impl[1], re.M | re.S)
        assert method, f"missing Rust {name}::key()"
        keys[name] = set(re.findall(r'=>\s*"([^"\n]+)"', method[1]))
        assert keys[name], f"no Rust {name}::key() literals parsed"
    stages = {f"{key}_ms" for key in keys["Stage"]}
    expected_stages = set(STAGES + DETAIL_STAGES + SUBMIT_SETUP_STAGES)
    assert stages == expected_stages, f"Rust/Python stage mismatch: {stages ^ expected_stages}"
    missing_counters = keys["Counter"] - set(COUNTERS)
    assert not missing_counters, f"missing Rust counters in Python: {missing_counters}"
    deferred_keys = set(re.findall(r'"(deferred_[a-z_]+)"', source))
    deferred_keys.update(re.findall(r"\b(deferred_[a-z_]+)=", source.split("#[cfg(test)]\nmod tests")[0]))
    expected = {k.removesuffix("_ms") for k in DEFERRED_TIMINGS + DEFERRED_SUB_TIMINGS} | set(DEFERRED_COUNTERS)
    # Sampling metadata is emitted alongside the deferred counters, outside Counter::key().
    expected |= {"deferred_buffer_misses_timed", "deferred_sub_slots", "deferred_sub_slots_timed", "deferred_sub_sample"}
    assert deferred_keys == expected, f"Rust/Python deferred mismatch: {deferred_keys ^ expected}"


def selftest():
    selftest_rust_schema()
    lines = ["unrelated line", "Metal native present frame=1 planes=2"]
    for frame in range(1, 21):
        lines.append(synthetic_line(
            frame, ansi=frame % 2 == 0, wall_ms=100.0, guest_between_submits_ms=20.0, encode_draw_ms=50.0,
            sync_heap_ms=10.0, commit_ms=5.0, present_ms=5.0, fence_wait_ms=10.0, gpu_span_ms=40.0, gpu_exec_ms=45.0,
            draws=1000, tex_allocs=1, unix_calls=5000,
        ))
    # A spike with texture allocation, PSO compiles, and blits.
    lines.append(synthetic_line(
        21, wall_ms=400.0, guest_between_submits_ms=20.0, encode_draw_ms=50.0, sync_heap_ms=188.0,
        pso_lookup_ms=105.0, commit_ms=10.0, present_ms=5.0, fence_wait_ms=10.0, gpu_span_ms=40.0, tex_allocs=300, cb_splits=2,
        blit_encoders=320, encode_copy_ms=12.0,
    ))
    # Two frames in one window: halved on parse.
    lines.append(synthetic_line(
        23, frames=2, wall_ms=200.0, guest_between_submits_ms=40.0, encode_draw_ms=100.0, sync_heap_ms=20.0,
        commit_ms=10.0, present_ms=10.0, fence_wait_ms=20.0, gpu_span_ms=80.0, draws=2000,
        deferred_boundary_ms=17.000, deferred_ordinary_ms=12.000, deferred_twin_ms=2.500,
        deferred_upload_finish_ms=2.000, deferred_publish_ms=0.500,
        deferred_batches=6, deferred_destinations=20, deferred_ordinary_hits=8,
        deferred_ordinary_misses=6, deferred_twin_hits=2, deferred_twin_misses=4,
        deferred_miss_buffer=6, deferred_miss_typed_buffer=2, deferred_miss_contended=2,
        deferred_entry_writes=6, deferred_publications=8,
    ))
    rows = parse_lines(lines)
    assert len(rows) == 22, len(rows)
    assert rows[1]["frame"] == 2 and rows[1]["encode_draw_ms"] == 50.0, rows[1]
    assert rows[-1]["wall_ms"] == 100.0 and rows[-1]["draws"] == 1000 and rows[-1]["frames"] == 2, rows[-1]
    assert all(abs(row["unaccounted_ms"]) < 1e-9 for row in rows), rows
    deferred = rows[-1]
    misses = deferred["deferred_ordinary_misses"] + deferred["deferred_twin_misses"]
    hits = deferred["deferred_ordinary_hits"] + deferred["deferred_twin_hits"]
    assert deferred["deferred_boundary_ms"] == sum(deferred[k] for k in DEFERRED_TIMINGS[1:]) == 8.5, deferred
    assert deferred["deferred_destinations"] == hits + misses == 10, deferred
    assert misses == sum(deferred[k] for k in DEFERRED_MISS_COUNTERS) == 5, deferred
    assert deferred["deferred_entry_writes"] == 3 and deferred["deferred_publications"] == 4, deferred

    # The exact line metal_frame_profile.rs's formatting test expects.
    rust = parse_line(
        "MetalFrameProfile frame=77 frames=1 wall_ms=16.667 guest_between_submits_ms=10.000 "
        "submit_total_ms=6.000 sync_heap_ms=1.500 depth_sync_ms=0.000 writeback_ms=0.000 "
        "resolve_clear_ms=0.000 encode_draw_ms=4.250 encode_compute_ms=0.000 encode_rt_ms=0.000 encode_copy_ms=0.000 "
        "pso_lookup_ms=0.000 metalfx_ms=0.000 commit_ms=0.000 present_ms=0.250 fence_wait_ms=0.000 "
        "record_ms=0.000 submit_setup_ms=0.000 heap_drain_ms=0.000 texture_for_ms=0.000 upload_ms=0.000 "
        "native_lock_wait_ms=0.000 releasing_wait_ms=0.000 drawable_wait_ms=0.000 "
        "submit_texture_refresh_ms=0.000 submit_heap_use_ms=0.000 submit_reclaim_ms=0.000 submit_heap_sync_ms=0.000 "
        "submit_deferred_plan_ms=0.000 submit_deferred_refresh_ms=0.000 submit_guest_remap_ms=0.000 "
        "submit_guest_rebind_ms=0.000 submit_op_plan_ms=0.000 submit_staging_ms=0.000 submit_residency_ms=0.000 "
        "present_gpu_profile_ms=0.000 "
        "submit_setup_other_ms=0.000 "
        "sync_heap_other_ms=1.500 present_other_ms=0.250 "
        "unaccounted_ms=0.667 draws=120 rect_draws=3 mesh_draws=0 dispatches=0 cb_splits=0 "
        "framegen_presents=0 staging_waits=0 present_drains=0 cpu_copy_drains=0 vram_drains=0 "
        "wrapped_evictions=0 guest_wraps=0 guest_wrap_bytes=0 guest_rewraps=0 guest_hole_fallback=0 guest_submit_nulls=0 guest_remap_defers=0 guest_submit_kept=0 guest_contended_fallback=0 "
        "depth_to_native_copies=2 depth_to_shadow_copies=0 depth_to_native_blit_bytes=32768 depth_to_shadow_blit_bytes=0 "
        "depth_stencil_blit_bytes=0 depth_nonzero_mip_blit_bytes=8192 "
        "depth_marks_resolved=0 depth_marks_fallback=40 depth_marks_deferred=9 "
        "depth_fallback_copies=1 depth_fallback_bytes=16384 depth_uav_exits=0 "
        "cs_multi_encoders=7 cs_concurrent_encoders=5 cs_concurrent_unbarriered=12 "
        "ccs_hazard_dispatches=16 ccs_hazard_concurrent=7 ccs_hazard_barriers=4 ccs_hazard_unknown=3 "
        "cs_serial_not_only=0 cs_serial_skipped=2 cs_list_boundary_barriers=3 "
        "guest_submit_draws=125 guest_submit_mesh_draws=11 "
        "texture_retry_queued=0 texture_retry_filled=0 texture_retry_dropped=0 "
        "submit_wake_push=0 submit_wake_nudge=0 submit_wake_completion=0 submit_wake_deadline=0 "
        "submit_wake_poll=0 submit_wake_safety=0 submit_wake_safety_moved=0 "
        "submit_blocked_sleeps=0 submit_blocked_us=0 submit_block_value_recorded=0 "
        "submit_block_value_recorded_us=0 submit_block_value_unrecorded=0 "
        "submit_block_value_unrecorded_us=0 submit_block_write_timestamp=0 "
        "submit_block_write_timestamp_us=0 submit_block_write_value=0 "
        "submit_block_write_value_us=0 submit_block_copy=0 submit_block_copy_us=0 "
        "submit_block_fence=0 submit_block_fence_us=0 submit_pass_fence=0 submit_pass_timestamp=0 "
        "completion_wakes=0 completion_wake_us=0 submit_wake_latency_us=0 "
        "host_values_deferred=0 host_value_waits=0 host_value_wait_us=0 "
        "indirect_helpers=0 indirect_calls=0 indirect_records=0 indirect_batched_runs=0 "
        "indirect_batched_calls=0 indirect_break_dispatch=0 indirect_break_chunk=0 "
        "indirect_break_table=0 indirect_break_address=0 "
        "indirect_interval_hoisted=0 indirect_interval_sites=0 indirect_interval_overlap=0 "
        "indirect_interval_unknown=0 indirect_access_hoisted=0 "
        "xlate_rolling_sites=0 xlate_rolling_joined=0 xlate_rolling_saved_sites=0 xlate_rolling_saved_barriers=0 "
        "xlate_passes=0 xlate_barriers=0 xlate_batches=0 xlate_batch_calls=0 xlate_would_merge=0 "
        "xlate_split_boundary=0 xlate_split_unknown=0 xlate_split_writer=0 xlate_shadow_conflicts=0 "
        "cb_commits=0 cb_commit_age=0 cb_commit_full=0 cb_commit_forced=0 cb_commit_other=0 "
        "cb_encoders=0 cb_encoders_max=0 cb_wait_boundary=0 cb_wait_cpu_writes=0 cb_wait_elided=0 "
        "encode_thread_batches=0 encode_thread_busy_us=0 encode_thread_waits=0 encode_thread_wait_us=0 "
        "encode_thread_full_waits=0 encode_thread_depth_max=0 "
        "deferred_boundary_ms=0.000 deferred_ordinary_ms=0.000 deferred_twin_ms=0.000 "
        "deferred_upload_finish_ms=0.000 deferred_publish_ms=0.000 "
        "deferred_batches=0 deferred_destinations=0 deferred_ordinary_hits=0 deferred_ordinary_misses=0 "
        "deferred_twin_hits=0 deferred_twin_misses=0 deferred_entry_writes=0 deferred_publications=0 "
        "deferred_miss_invalid_destination=0 deferred_miss_no_record=0 deferred_miss_contended=0 "
        "deferred_miss_denied=0 deferred_miss_awaits_remap=0 deferred_miss_unavailable=0 "
        "deferred_miss_empty=0 deferred_miss_buffer=0 deferred_miss_typed_buffer=0 deferred_miss_other=0 "
        "deferred_buffer_miss_ms=0.000 deferred_buffer_misses=0 deferred_buffer_misses_timed=0 "
        "deferred_sub_slot_ms=0.000 deferred_sub_slot_n=0 "
        "deferred_sub_record_ms=0.000 deferred_sub_record_n=0 "
        "deferred_sub_encode_ms=0.000 deferred_sub_encode_n=0 "
        "deferred_sub_window_resolve_ms=0.000 deferred_sub_window_resolve_n=0 "
        "deferred_sub_window_bind_ms=0.000 deferred_sub_window_bind_n=0 "
        "deferred_sub_fast_window_ms=0.000 deferred_sub_fast_window_n=0 "
        "deferred_sub_bookkeeping_ms=0.000 deferred_sub_bookkeeping_n=0 "
        "deferred_sub_entry_write_ms=0.000 deferred_sub_entry_write_n=0 "
        "deferred_sub_publish_ms=0.000 deferred_sub_publish_n=0 "
        "deferred_sub_slots=0 deferred_sub_slots_timed=0 deferred_sub_sample=16 "
        "deferred_vm_queries=0 deferred_vm_query_ms=0.000 deferred_fast_hits=0 deferred_fast_fills=0 deferred_fast_stale=0 "
        "render_encoders=7 compute_encoders=0 blit_encoders=0 tex_allocs=2 "
        "buf_allocs=0 unix_calls=1234 gpu_stats=1 gpu_cb_count=4 gpu_committed_cbs=5 gpu_failed_cbs=0 "
        "gpu_exec_ms=9.000 gpu_exec_max_ms=6.000 gpu_span_ms=12.000 gpu_queue_delay_ms=0.300 "
        "encode_native_cpu_ms=1.250 encode_native_wall_ms=1.500 encode_cross_ms=2.000 "
        "hs_evict_idle_us=0 hs_evict_remapped_us=0 hs_lock_us=0 hs_pin_us=0 hs_pending_us=0 "
        "hs_pending_slots=0 hs_aliases_us=0 hs_evicted_us=0 hs_drains_us=0 hs_calls=0 hs_heaps=0 "
        "hs_recorded_us=0 hs_recorded_textures=0 hs_pending_held=0 hs_pending_same=0 hs_alias_cells=0 "
        "hs_alias_same=0 hs_provisional_cells=0 hs_provisional_same=0 hs_evicted_cells=0 hs_evicted_same=0 "
        "tex_stage_calls=0 tex_stage_us=0 tex_stage_unchanged=0 tex_stage_hashed_kib=0 tex_stage_hash_us=0 "
        "tex_stage_hashed_kib_comparable=0 hs_pend_invalidated=0 "
        "hs_pend_invalidated_same=0 hs_pend_other_key=0 hs_pend_other_key_same=0 hs_pend_global=0 "
        "hs_pend_global_same=0 hs_pend_scoped=0 hs_pend_scoped_same=0 hs_epoch_moves=0 hs_prov_tokens=0 "
        "hs_prov_skip=0 hs_prov_mismatch=0 hs_prov_skip_null=0 hs_prov_staged=0 pend_stamp_published=0 pend_stamp_refused_global=0 "
        "pend_stamp_refused_unfit=0 pend_stamp_shadow_holds=0 pend_stamp_mismatch_texture=0 "
        "pend_stamp_mismatch_static=0 pend_stamp_mismatch_range=0 pend_stamp_mismatch_pool=0 "
        "pend_stamp_refresh_holds=0 pend_stamp_refresh_mismatch=0 pend_stamp_refused_pure=0 "
        "pend_stamp_pure_holds=0 pend_stamp_pure_mismatch=0 hs_pend_pure=0 hs_pend_pure_same=0 "
        "indirect_mesh_records=0 indirect_mesh_groups=0 indirect_dispatch_groups=0 indirect_draw_records=0 "
        "indirect_draw_instances=0 cw_attach_timestamp=0 cw_attach_timestamp_bytes=0 cw_attach_host_value=0 "
        "cw_attach_host_value_bytes=0 cw_attach_value=0 cw_attach_value_bytes=0 cw_attach_copy=0 "
        "cw_attach_copy_bytes=0 cw_target_host=0 cw_target_direct=0 cw_target_alias=0 cw_target_guest=0 "
        "cw_target_remappable=0 cw_wait_host_only=0 cw_wait_reachable=0 cb_forced_memory_wait=0 "
        "cb_forced_held_write=0 cb_forced_held_copy=0 cb_forced_held_signal=0 cb_forced_settle=0 "
        "cb_forced_present=0 cb_forced_wait_serial=0 cb_forced_retire=0 cb_forced_title_release=0 "
        "cb_forced_reclaim=0 cb_forced_other=0 cb_forced_line_needed=0 cb_forced_line_needless=0 "
        "cb_forced_value_needless=0 cb_forced_value_unblocked=0 cb_forced_value_blocked_recorded=0 "
        "cb_forced_value_blocked_unrecorded=0 cb_forced_value_cleared_after=0 "
        "cb_forced_value_cleared_before=0 cb_wait_boundary_gpu=0 order_signal_recovered=0 "
        "chain_probe_checked=0 chain_probe_bad=0 order_unproven=0 fewer_cuts_value=0 "
        "submit_scratch_fresh_buffers=0 submit_scratch_reused_buffers=0 submit_scratch_grown_buffers=0 "
        "hs_pend_fast_safe=0 hs_pend_fast_fallback=0 hs_pend_fast_mismatch=0 hs_pend_tables_skipped=0 "
        "pure_pc_hits=0 pure_pc_neg_hits=0 pure_pc_fills=0 pure_pc_mem_hits=0 pure_pc_rest_reused=0 "
        "pure_pc_mismatch=0 pure_pc_raced=0 pure_reg_reads=0 pure_pc_reg_reads=0 "
        "pure_epoch_scans=0 pure_pc_epoch_scans=0 "
        "view_same_hits=0 view_same_key_hits=0 view_same_misses=0 view_same_mismatch=0 "
        "vs_hits_static=0 vs_hits_tex=0 vs_hits_buf=0 vs_hits_pool=0 vs_hits_buf_alt_span=0 "
        "vs_mismatch_static=0 vs_mismatch_tex=0 vs_mismatch_buf=0 vs_mismatch_pool=0 "
        "vs_miss_uncached=0 vs_miss_entry=0 vs_miss_view=0 vs_miss_pool_excl=0 "
        "vs_miss_aliases_clean=0 vs_miss_tex_epoch=0 vs_miss_buf_memory=0 vs_miss_buf_snapshot=0 "
        "vs_miss_classify=0 vs_pages_alloc=0 "
        "guest_over_alias=0 "
        "title_heaps_wait_us=0 title_heaps_waits=0 title_heaps_wait_us_record_heap=0 "
        "title_heaps_wait_us_view_tables=0 title_heaps_wait_us_half_twin=0 title_heaps_wait_us_memory_run=0 "
        "title_heaps_wait_us_refresh_slots=0 title_heaps_wait_us_retire_backing=0 "
        "title_heaps_wait_us_refresh_ahead=0 title_heaps_wait_us_other=0 "
        "submit_heaps_wait_us=0 submit_heaps_waits=0 submit_heaps_hold_us=0 submit_heaps_holds=0 "
        "submit_heaps_hold_us_boundary=0 submit_heaps_hold_us_sync_heap=0 submit_heaps_hold_us_other=0 "
        "submit_heaps_wait_us_boundary=0 submit_heaps_wait_us_sync_heap=0 submit_heaps_wait_us_other=0 "
        "submit_heaps_wait_max_us=0 submit_heaps_wait_us_held_record_heap=0 submit_heaps_wait_us_held_view_tables=0 "
        "submit_heaps_wait_us_held_half_twin=0 submit_heaps_wait_us_held_memory_run=0 submit_heaps_wait_us_held_refresh_slots=0 "
        "submit_heaps_wait_us_held_retire_backing=0 submit_heaps_wait_us_held_refresh_ahead=0 submit_heaps_wait_us_held_other=0 "
        "title_heaps_hold_us=0 title_heaps_holds=0 title_heaps_hold_max_us=0 title_heaps_hold_us_record_heap=0 "
        "title_heaps_hold_us_view_tables=0 title_heaps_hold_us_half_twin=0 title_heaps_hold_us_memory_run=0 "
        "title_heaps_hold_us_refresh_slots=0 title_heaps_hold_us_retire_backing=0 title_heaps_hold_us_other=0 "
        "ahead_heaps_hold_us=0 ahead_heaps_hold_max_us=0 "
        "snapshot_hits=0 snapshot_fallback=0 "
        "hsu_carried=0 hsu_skipped=0 hsu_warmed=0 hsu_compared=0 hsu_mismatch=0 hsu_entry_diff=0 hsu_prepass_us=0 "
        "remap_keep_kept=0 remap_keep_expired=0 remap_keep_checked=0 remap_keep_hits=0 remap_keep_whole=0 "
        "remap_keep_bands_skipped=0 remap_keep_skipped_kib=0 remap_keep_bands_uploaded=0 remap_keep_mismatch=0 "
        "remap_keep_check_us=0 remap_keep_saved_us=0 remap_keep_parked_kib=0 "
        "cb_forced_name_switch=0 name_switches=0 name_switch_live=0 name_switch_chained=0 "
        "name_switch_waited=0 name_switch_rebound=0 name_switch_unbound=0 "
        "plan_census_merge_ns=0 plan_census_draws_ns=0 plan_census_enclose_ns=0 plan_census_barriers_ns=0 plan_census_refs_ns=0 plan_census_deferred_slots=0 plan_census_deferred_groups=0 plan_census_flush_open_ns=0 plan_census_late_upgrades_ns=0 plan_census_sampled_cpu_ns=0 plan_census_view_heaps_ns=0 plan_census_new_cb_ns=0 plan_census_pool_ns=0 plan_census_ring_lock_ns=0 view_snapshot_rebuilds=0 view_snapshot_prebuilt=0 plan_census_clear_order_ns=0 plan_census_defer_ns=0 plan_census_hoist_ns=0 plan_census_writer_gaps_ns=0 plan_census_collect_ns=0 "
        "rt_xlate_would_merge=0 rt_xlate_batched=0 rt_xlate_saved_passes=0 "
        "indirect_dispatch_records=0 indirect_dispatch_empty=0 rt_resolve_records=0 rt_resolve_empty=0 "
        "particle_batch_elided=0 "
        "bg_writeback_ms=2.000 record_max_thread_ms=0.000 depth_uav_planes_made=0 depth_uav_planes_dropped=0 depth_uav_reuse_blocked=0 "
        "submit_heaps_wait_us_other_record_heap=0 submit_heaps_wait_us_other_view_tables=0 submit_heaps_wait_us_other_half_twin=0 submit_heaps_wait_us_other_memory_run=0 submit_heaps_wait_us_other_refresh_slots=0 submit_heaps_wait_us_other_retire_backing=0 submit_heaps_wait_us_other_other=0 submit_heaps_wait_us_other_in_intent=0 submit_heaps_wait_us_other_after_intent=0 submit_heaps_waits_other_record_heap=0 submit_heaps_waits_other_view_tables=0 submit_heaps_waits_other_half_twin=0 submit_heaps_waits_other_memory_run=0 submit_heaps_waits_other_refresh_slots=0 submit_heaps_waits_other_retire_backing=0 submit_heaps_waits_other_other=0 submit_heaps_waits_other_in_intent=0 submit_heaps_waits_other_after_intent=0"
    )
    # The mirrored Rust line has every switch unset.
    default_line = set(SUMMARY + COUNTERS) - set(LEVER_GATED_COUNTERS)
    assert default_line <= set(rust), default_line - set(rust)
    assert rust["frame"] == 77 and rust["unix_calls"] == 1234 and rust["bg_writeback_ms"] == 2.0, rust
    assert rust["depth_to_native_blit_bytes"] == 32768 and rust["depth_nonzero_mip_blit_bytes"] == 8192, rust
    assert rust["guest_submit_draws"] == 125 and rust["guest_submit_mesh_draws"] == 11, rust
    assert set(CB_JOIN_COUNTERS + ENCODE_THREAD_COUNTERS) <= set(rust), set(CB_JOIN_COUNTERS + ENCODE_THREAD_COUNTERS) - set(rust)
    maxed = parse_line("MetalFrameProfile frame=9 frames=2 wall_ms=20.000 cb_encoders=40 cb_encoders_max=30 "
                       "encode_thread_batches=8 encode_thread_depth_max=4")
    assert maxed["cb_encoders"] == 20 and maxed["cb_encoders_max"] == 30, maxed
    assert maxed["encode_thread_batches"] == 4 and maxed["encode_thread_depth_max"] == 4, maxed
    timeline = rust["guest_between_submits_ms"] + sum(rust[k] for k in STAGES) + rust["unaccounted_ms"]
    assert abs(timeline - rust["wall_ms"]) < 1e-9, rust
    legacy = parse_line("MetalFrameProfile frame=42 frames=2 wall_ms=20.000 submit_setup_ms=10.000")
    assert legacy["submit_setup_other_ms"] == 5.0, legacy
    legacy_summary = analyze([legacy])["summary"]
    assert not OPTIONAL_FIELDS.intersection(legacy_summary), legacy_summary
    assert legacy_summary["indirect_dispatch_groups"]["mean"] == 0.0, legacy_summary
    # Legacy rows without the heaps attribution columns, mixed with new
    # rows: the means are over the rows that carry them, not diluted by 0.
    assert set(HEAPS_ATTRIBUTION_COUNTERS) <= OPTIONAL_FIELDS
    new_heaps = parse_line("MetalFrameProfile frame=43 frames=1 wall_ms=20.000 "
                           "submit_heaps_wait_us_boundary=300 ahead_heaps_hold_max_us=900 title_heaps_holds=6")
    mixed = analyze([legacy, new_heaps, legacy])["summary"]
    assert mixed["submit_heaps_wait_us_boundary"]["mean"] == 300.0, mixed["submit_heaps_wait_us_boundary"]
    assert mixed["ahead_heaps_hold_max_us"]["mean"] == 900.0, mixed["ahead_heaps_hold_max_us"]
    assert mixed["title_heaps_holds"]["mean"] == 6.0, mixed["title_heaps_holds"]
    assert not set(HEAPS_ATTRIBUTION_COUNTERS).intersection(analyze([legacy])["summary"])

    # W12-134b: ns and us fields are a share of a frame in ms.
    assert stats([1_000_000], 20.0, "plan_census_merge_ns")["pct_of_frame"] == 5.0
    assert stats([1_000], 20.0, "hs_lock_us")["pct_of_frame"] == 5.0
    assert stats([1.0], 20.0, "encode_draw_ms")["pct_of_frame"] == 5.0
    # The census fields are only on lines with VICTORY_METAL_PLAN_CENSUS=1:
    # their means are over those lines, and a run without it shows none.
    assert set(PLAN_CENSUS_COUNTERS) <= OPTIONAL_FIELDS
    census_on = parse_line("MetalFrameProfile frame=50 frames=1 wall_ms=20.000 "
                           "plan_census_merge_ns=1000000 plan_census_flush_open_ns=400000 view_snapshot_rebuilds=2")
    census_off = parse_line("MetalFrameProfile frame=51 frames=1 wall_ms=20.000 draws=3")
    census = analyze([census_off, census_on, census_off])["summary"]
    assert census["plan_census_merge_ns"]["mean"] == 1_000_000.0, census["plan_census_merge_ns"]
    assert census["plan_census_merge_ns"]["pct_of_frame"] == 5.0, census["plan_census_merge_ns"]
    assert census["view_snapshot_rebuilds"]["mean"] == 2.0, census["view_snapshot_rebuilds"]
    assert not set(PLAN_CENSUS_COUNTERS).intersection(analyze([census_off, census_off])["summary"])
    # Mixed log: 1 ms of census on a 10 ms frame stays 10% beside a 90 ms census-off frame.
    mixed_on = parse_line("MetalFrameProfile frame=60 frames=1 wall_ms=10.000 plan_census_merge_ns=1000000")
    mixed_off = parse_line("MetalFrameProfile frame=61 frames=1 wall_ms=90.000 draws=3")
    mixed = analyze([mixed_on, mixed_off])["summary"]
    assert mixed["wall_ms"]["mean"] == 50.0, mixed["wall_ms"]
    assert abs(mixed["plan_census_merge_ns"]["pct_of_frame"] - 10.0) < 1e-9, mixed["plan_census_merge_ns"]

    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([], 50) == 0.0

    result = analyze(rows)
    s = result["summary"]
    assert result["frames"] == 22
    assert s["wall_ms"]["p50"] == 100.0, s["wall_ms"]
    assert s["wall_ms"]["max"] == 400.0
    assert abs(s["wall_ms"]["mean"] - (21 * 100 + 400) / 22) < 1e-9
    assert abs(s["encode_draw_ms"]["pct_of_frame"] - 100 * 50 / s["wall_ms"]["mean"]) < 1e-9
    assert result["classification"]["verdict"] == "CPU-bound (Metal backend)", result["classification"]

    top = [b["bucket"] for b in result["bottlenecks"]]
    assert top[:2] == ["encode_draw_ms", "guest_between_submits_ms"], top
    assert result["bottlenecks"][0]["saved_if_halved_ms"] == 25.0
    assert len(result["bottlenecks"]) == 5

    spikes = result["anomalies"]
    assert [a["frame"] for a in spikes] == [21], spikes
    assert spikes[0]["grew"][0]["bucket"] == "sync_heap_ms", spikes[0]
    assert spikes[0]["grew"][1]["bucket"] == "pso_lookup_ms", spikes[0]
    assert spikes[0]["causes"]["tex_allocs"] == 300 and spikes[0]["causes"]["cb_splits"] == 2
    assert spikes[0]["causes"]["blit_encoders"] == 320 and spikes[0]["causes"]["encode_copy_ms"] == 12.0

    gpu = analyze(parse_lines([synthetic_line(
        f, wall_ms=50.0, guest_between_submits_ms=5.0, encode_draw_ms=5.0, fence_wait_ms=40.0,
        gpu_exec_ms=45.0, gpu_span_ms=48.0)
        for f in range(1, 5)]))
    assert gpu["classification"]["verdict"] == "GPU-bound", gpu["classification"]
    assert gpu["classification"]["shares"]["gpu"] == 0.9
    dripped_line = synthetic_line(
        17328, wall_ms=2800, guest_between_submits_ms=900, encode_draw_ms=2130,
        fence_wait_ms=170, gpu_exec_ms=590, gpu_span_ms=2500,
    )
    dripped = analyze(parse_lines([dripped_line]))["classification"]
    assert dripped["verdict"] == "CPU-bound (Metal backend)", dripped
    assert dripped["shares"]["gpu"] == dripped["shares"]["gpu_exec"] == 0.2107, dripped
    assert dripped["shares"]["gpu_span"] == 0.8929 and dripped["shares"]["gpu_util_in_span"] == 0.236, dripped
    zero = analyze(parse_lines([dripped_line.replace("gpu_exec_ms=590.000", "gpu_exec_ms=0.000")]))["classification"]
    assert zero["verdict"] == "CPU-bound (Metal backend)" and zero["shares"]["gpu"] == 0.0, zero
    legacy = analyze(parse_lines([dripped_line.replace("gpu_exec_ms=590.000 ", "")]))["classification"]
    assert legacy["verdict"] == "GPU-bound" and legacy["shares"]["gpu"] == 0.8929, legacy
    assert "estimated from span" in legacy["reason"], legacy
    guest = analyze(parse_lines([synthetic_line(
        f, wall_ms=50.0, guest_between_submits_ms=40.0, encode_draw_ms=5.0, gpu_span_ms=5.0) for f in range(1, 5)]))
    assert guest["classification"]["verdict"] == "CPU-bound (guest)", guest["classification"]
    no_gpu = analyze(parse_lines([synthetic_line(1, wall_ms=10.0, guest_between_submits_ms=10.0, gpu_stats=0)]))
    assert no_gpu["classification"]["verdict"] == "unknown"
    assert no_gpu["classification"]["shares"]["gpu_util_in_span"] == 0.0

    assert analyze(rows, min_frame=21)["frames"] == 2
    assert analyze([])["frames"] == 0
    text = markdown(result)
    assert "| encode_draw_ms | 50.000 |" in text, text
    assert "frame 21: 400.000 ms (4.0x)" in text, text
    assert "No MetalFrameProfile lines" in markdown(analyze([]))
    json.dumps(result)
    print("selftest ok: 22 samples parsed; stats, classification, bottlenecks, spikes and reports checked")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="run logs or worker directories")
    parser.add_argument("--min-frame", type=int, default=0, help="skip samples before this frame (warm-up)")
    parser.add_argument("--top", type=int, default=5, help="bottlenecks to rank")
    parser.add_argument("--json", metavar="PATH", help="write the full analysis as JSON ('-' for stdout)")
    parser.add_argument("--markdown", metavar="PATH", help="write the Markdown summary to PATH")
    parser.add_argument("--selftest", action="store_true", help="run the built-in checks and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if not args.paths:
        parser.error("give at least one run log or worker directory")
    rows = []
    for target in args.paths:
        for log in log_files(target):
            with open(log, encoding="utf-8", errors="replace") as handle:
                rows += parse_lines(handle)
    result = analyze(rows, args.min_frame, args.top)
    text = markdown(result)
    if args.markdown:
        pathlib.Path(args.markdown).write_text(text)
    if args.json == "-":
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        if args.json:
            pathlib.Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
        sys.stdout.write(text)
    return 0 if result["frames"] else 1


if __name__ == "__main__":
    sys.exit(main())
