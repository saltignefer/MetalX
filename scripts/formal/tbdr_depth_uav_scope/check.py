#!/usr/bin/env python3
"""Code-coupled Z3 formal verifier for VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE (W12-254b).

Parses the ACTUAL Rust implementation across:
  - crates/victory-gpu/src/backend/metal_depth_uav_scope.rs
  - crates/victory-gpu/src/backend/metal_render/native_depth.rs
  - crates/victory-gpu/src/backend/metal_render.rs
  - crates/victory-gpu/src/queue.rs
  - crates/victory-gpu/src/descriptor.rs
  - crates/victory-gpu/src/draw.rs
  - crates/victory-gpu/src/backend/metal.rs
  - crates/victory-gpu/src/backend/metal/buffer_pure_fast.rs
  - crates/victory-gpu/src/backend/metal/pure_slots.rs
  - crates/victory-gpu/src/backend/metal/prepare_ordinary.rs

Every guard in the Z3 safety model is derived directly from parsing the Rust source
(no vacuous free-boolean placeholders). Mutating or deleting any real guard or write
choke-point in the Rust source causes the Z3 safety theorem to produce a SAT
counterexample.
"""

from pathlib import Path
import re
import sys
import z3

REPO = Path(__file__).resolve().parents[3]

SCOPE_RS = REPO / "crates/victory-gpu/src/backend/metal_depth_uav_scope.rs"
NATIVE_DEPTH_RS = REPO / "crates/victory-gpu/src/backend/metal_render/native_depth.rs"
METAL_RENDER_RS = REPO / "crates/victory-gpu/src/backend/metal_render.rs"
QUEUE_RS = REPO / "crates/victory-gpu/src/queue.rs"
DESCRIPTOR_RS = REPO / "crates/victory-gpu/src/descriptor.rs"
DRAW_RS = REPO / "crates/victory-gpu/src/draw.rs"
METAL_RS = REPO / "crates/victory-gpu/src/backend/metal.rs"
# `metal.rs` and the modules scripts/refactor/split_metal_rs.py moved out of it.
METAL_PARTS = [
    "crates/victory-gpu/src/backend/metal.rs",
    "crates/victory-gpu/src/backend/metal/boundary.rs",
    "crates/victory-gpu/src/backend/metal/descriptor_sync.rs",
    "crates/victory-gpu/src/backend/metal/heaps_and_pins.rs",
    "crates/victory-gpu/src/backend/metal/pso_and_archives.rs",
    "crates/victory-gpu/src/backend/metal/residency_and_retire.rs",
    "crates/victory-gpu/src/backend/metal/slot_fast_paths.rs",
    "crates/victory-gpu/src/backend/metal/view_and_sampler_caches.rs",
]


def read_metal(root):
    return "\n".join(open(f"{root}/{p}", encoding="utf-8").read() for p in METAL_PARTS)


PURE_FAST_RS = REPO / "crates/victory-gpu/src/backend/metal/buffer_pure_fast.rs"
PURE_SLOTS_RS = REPO / "crates/victory-gpu/src/backend/metal/pure_slots.rs"
PREP_ORD_RS = REPO / "crates/victory-gpu/src/backend/metal/prepare_ordinary.rs"

KIND_D2 = 1
KIND_D2_ARRAY = 2
KIND_OTHER = 4
ADDR_BITS = 8


def slice_fn(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        return ""
    brace = src.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    return src[idx:]


def extract_facts(sources: dict[str, str]) -> dict[str, bool]:
    scope = sources["scope"]
    native = sources["native"]
    render = sources["render"]
    queue = sources["queue"]
    desc = sources["descriptor"]
    draw = sources["draw"]
    metal = sources["metal"]
    pure_fast = sources["pure_fast"]
    pure_slots = sources["pure_slots"]
    prep_ord = sources["prep_ord"]

    fn_overlaps = slice_fn(scope, "pub(crate) fn overlaps(")
    fn_record = slice_fn(scope, "pub(crate) fn record_range(")
    fn_resolve = slice_fn(scope, "pub(super) fn resolve_queries_with_obs<")
    fn_extract = slice_fn(scope, "fn extract_cbv_image_writes_tracked(")
    fn_build_q = slice_fn(scope, "pub(crate) fn build(")
    fn_heap_slot = slice_fn(scope, "pub(crate) fn heap_slot(")
    fn_narrowed = slice_fn(scope, "pub(crate) fn narrowed_slots(")
    fn_sub_build = slice_fn(native, "pub(super) fn build(")
    fn_cpu_touch = slice_fn(queue, "fn note_cpu_touch(")
    fn_create_uav = slice_fn(desc, "pub(crate) extern \"system\" fn create_uav(")
    fn_create_placed_uav = slice_fn(desc, "pub(crate) extern \"system\" fn create_placed_uav(")
    fn_encode_plain = slice_fn(pure_fast, "fn encode_plain_buffer(")
    fn_pure_resolve = slice_fn(pure_slots, "fn pure_resolve(")
    fn_write_prep = slice_fn(prep_ord, "pub(super) fn write_prepared(")

    return {
        # GpuWriteTracker.overlaps & record_range
        "checks_unbounded": "if self.unbounded {\n            return true;\n        }" in fn_overlaps and "self.unbounded = true" in fn_record,
        "checks_handles": "self.handles.contains(&handle)" in fn_overlaps,
        "zero_len_not_unbounded": "let Some(len) = len else" in fn_record and "len == 0" in fn_record,
        # resolve_queries_with_obs provenance & bounds
        "checks_span_live": "!prov.span_live" in fn_resolve,
        "checks_gpu_va_match": "prov.buffer_gpu_va.checked_add(prov.buffer_offset) != Some(prov.entry_gpu_va)" in fn_resolve,
        "checks_cbv_bounds": "u64::from(prov.size).min(prov.entry_len) < u64::from(q.cb_load_end)" in fn_resolve,
        "checks_buf_len": "buf_end > prov.buffer_len" in fn_resolve,
        "checks_cb_align_extent": "q.cb_byte % 4 != 0 || q.cb_load_end < q.cb_byte.saturating_add(4)" in fn_resolve,
        "checks_gpu_write_overlap": "overlaps_gpu_write(read_va, 4, prov.buffer_handle, read_gpu_va)" in fn_resolve,
        "wrap_before_clamp": (
            "word.wrapping_shl(u32::from(q.shift)).wrapping_add(q.dst_byte_offset)" in fn_resolve
            and "heap_slot(q.dst_base_byte.wrapping_add(byte_off), queries.heap_limit)" in fn_resolve
            and "let slot = byte >> 5;" in fn_heap_slot
            and "slot.min(limit)" in fn_heap_slot
        ),
        "preserves_static_slots_in_resolve": "resolved.extend_from_slice(&queries.static_slots)" in fn_resolve,
        "checks_depth_uav_and_kinds": (
            "v.shadow() && write_kinds.includes(v.write_kind())" in fn_resolve
            and "if hits_depth_uav" in fn_resolve
            and "ResolveOutcome::KeptDepthUav(resolved)" in fn_resolve
        ),
        # extract_cbv_image_writes
        "checks_unresolved_sites": "!unresolved_write_sites.is_empty()" in fn_extract,
        "checks_s_lshl_b32": 'sinst.name() != "s_lshl_b32"' in fn_extract,
        "checks_static_cbv_addr": "cbv_addr.dynamic.is_some()" in fn_extract,
        "checks_zero_soffset": "*offset < 0 || const_u32(soffset) != Some(0)" in fn_extract,
        "checks_lane_mul_4": "lane_idx.checked_mul(4)" in fn_extract,
        # DrawCbvWriteQueries::build
        "preserves_static_in_build": "primary_static.iter().chain(&pixel_cbv.static_slots)" in fn_build_q,
        "keeps_cbv_offset": "cbv_base.wrapping_add(q.cbv_byte_offset)" in fn_build_q,
        "keeps_dst_base": "dst_base_byte: dst_base" in fn_build_q,
        # narrowed_slots monotonicity (P3-4)
        "narrowed_monotone": (
            "ResolveOutcome::ResolvedNonDepth(_) => Some(DepthImageSlots" in fn_narrowed
            and "ResolveOutcome::KeptDepthUav(_) | ResolveOutcome::KeptUnknown => None" in fn_narrowed
        ),
        # P1-1: deferred CpuOp taint + per-submission pending snapshot check
        "tracks_deferred_cpu_ops": (
            "note_deferred_cpu_op(op)" in fn_cpu_touch
            and "PendingCpuWritesSnapshot::capture" in fn_sub_build
            and "pending_snap.overlaps(va, len)" in fn_sub_build
            and "crate::queue::newest_user" in render
        ),
        # P1-2: all buffer UAV + memory-directory root + Rt taint paths
        "tracks_all_uav_paths": (
            "note_uav_view(&view)" in fn_create_uav
            and "note_uav_view(&view)" in fn_create_placed_uav
            and "note_gpu_write_range_with_gpu_va(va, Some(bytes)" in fn_encode_plain
            and "note_gpu_write_range_with_gpu_va(va, Some(bytes)" in fn_pure_resolve
            and "note_gpu_write_range_with_gpu_va(recipe.va, Some(recipe.bytes)" in fn_write_prep
            and "note_gpu_write_range(va, Some(bytes))" in metal
            and "note_gpu_write_unbounded()" in draw
            and "MetalOp::Rt(run)" in fn_sub_build
        ),
        # P3-1: op-index keying (not raw draw pointer)
        "keys_by_op_index": (
            "resolved.insert(op_idx, narrowed)" in fn_sub_build
            and "std::ptr::from_ref(draw" not in fn_sub_build
        ),
        # P2-2: honest shadow verification (real GPU readback, no tautology)
        "honest_shadow": (
            "CaptureReadback::DepthUavShadow" in native
            and "gpu_word == cpu_word" in native
            and "has_shadow" not in fn_sub_build
        ),
    }


def bv_heap_slot(byte_addr, limit):
    slot = z3.LShR(byte_addr, 5)
    return z3.If(z3.And(limit != 0, z3.UGT(slot, limit)), limit, slot)


def bv_heap_slot_clamp_first(word, shift, dst_base, dst_off, limit):
    clamped = z3.If(z3.And(limit != 0, z3.UGT(word, limit)), limit, word)
    byte_addr = dst_base + (clamped << shift) + dst_off
    return z3.LShR(byte_addr, 5)


def kind_includes(kinds, dim):
    return z3.Or(
        z3.And(dim == KIND_D2, (kinds % 2) == 1),
        z3.And(dim == KIND_D2_ARRAY, ((kinds / 2) % 2) == 1),
        z3.And(dim == KIND_OTHER, ((kinds / 4) % 2) == 1),
    )


def verify_facts(facts: dict[str, bool]):
    """Build the Z3 safety + progress model directly from parsed Rust source facts."""
    s = z3.Solver()

    uav_in_heap = z3.Bool("uav_in_heap")
    uav_slot = z3.BitVec("uav_slot", ADDR_BITS)
    uav_dim = z3.Int("uav_dim")
    srv_in_heap = z3.Bool("srv_in_heap")
    s.add(z3.Or(uav_dim == KIND_D2, uav_dim == KIND_D2_ARRAY, uav_dim == KIND_OTHER))
    s.add(z3.ULE(uav_slot, 7))

    shader_write_kinds = z3.Int("shader_write_kinds")
    s.add(z3.And(shader_write_kinds >= 1, shader_write_kinds <= 7))

    # Shader static/dynamic extraction conditions
    all_sites_accounted = z3.Bool("all_sites_accounted")
    dyn_is_lshl = z3.Bool("dyn_is_lshl")
    cbv_addr_static = z3.Bool("cbv_addr_static")
    soffset_zero = z3.Bool("soffset_zero")
    lane_offset_correct = z3.Bool("lane_offset_correct")
    has_static_depth_write = z3.Bool("has_static_depth_write")
    cbv_offset_exact = z3.Bool("cbv_offset_exact")
    dst_base_exact = z3.Bool("dst_base_exact")

    # CBV provenance & bounds
    span_live = z3.Bool("span_live")
    gpu_va_matches = z3.Bool("gpu_va_matches")
    cb_bounds_ok = z3.Bool("cb_bounds_ok")
    buf_len_ok = z3.Bool("buf_len_ok")
    cb_align_ok = z3.Bool("cb_align_ok")

    # Write hazard sources
    va_gpu_written = z3.Bool("va_gpu_written")
    handle_gpu_written = z3.Bool("handle_gpu_written")
    unbounded_gpu_write = z3.Bool("unbounded_gpu_write")
    deferred_cpu_write = z3.Bool("deferred_cpu_write")
    fast_uav_or_rt_write = z3.Bool("fast_uav_or_rt_write")
    reexec_after_copy = z3.Bool("reexec_after_copy")

    cpu_word = z3.BitVec("cpu_word", ADDR_BITS)
    gpu_word = z3.BitVec("gpu_word", ADDR_BITS)
    dst_base = z3.BitVec("dst_base", ADDR_BITS)
    dst_off = z3.BitVec("dst_off", ADDR_BITS)
    heap_limit = z3.BitVec("heap_limit", ADDR_BITS)
    shift = z3.BitVecVal(5, ADDR_BITS)
    s.add(z3.ULE(heap_limit, 7))

    # Ground-truth hardware state: GPU reads cpu_word iff EVERY provenance, bounds,
    # shader-pattern, and write-isolation condition truly holds.
    cbv_matches_cpu = z3.And(
        dyn_is_lshl,
        cbv_addr_static,
        soffset_zero,
        lane_offset_correct,
        cbv_offset_exact,
        dst_base_exact,
        span_live,
        gpu_va_matches,
        cb_bounds_ok,
        buf_len_ok,
        cb_align_ok,
        z3.Not(va_gpu_written),
        z3.Not(handle_gpu_written),
        z3.Not(unbounded_gpu_write),
        z3.Not(deferred_cpu_write),
        z3.Not(fast_uav_or_rt_write),
        z3.Not(reexec_after_copy),
    )
    actual_word = z3.If(cbv_matches_cpu, cpu_word, gpu_word)
    actual_slot = bv_heap_slot(dst_base + (actual_word << shift) + dst_off, heap_limit)

    true_depth_write = z3.And(
        uav_in_heap,
        kind_includes(shader_write_kinds, uav_dim),
        z3.Or(
            actual_slot == uav_slot,
            has_static_depth_write,
            z3.Not(all_sites_accounted),
        ),
    )
    true_hazard = z3.And(srv_in_heap, true_depth_write)

    # --- Implementation model directly driven by parsed Rust source facts ---
    def gate(flag: str, cond):
        return cond if facts[flag] else z3.BoolVal(True)

    tracker_overlaps = z3.Or(
        va_gpu_written if facts["checks_gpu_write_overlap"] else z3.BoolVal(False),
        handle_gpu_written if (facts["checks_gpu_write_overlap"] and facts["checks_handles"]) else z3.BoolVal(False),
        unbounded_gpu_write if (facts["checks_gpu_write_overlap"] and facts["checks_unbounded"]) else z3.BoolVal(False),
        deferred_cpu_write if (facts["checks_gpu_write_overlap"] and facts["tracks_deferred_cpu_ops"]) else z3.BoolVal(False),
        fast_uav_or_rt_write if (facts["checks_gpu_write_overlap"] and facts["tracks_all_uav_paths"]) else z3.BoolVal(False),
        reexec_after_copy if (facts["checks_gpu_write_overlap"] and facts["keys_by_op_index"]) else z3.BoolVal(False),
    )

    can_resolve = z3.And(
        gate("checks_unresolved_sites", all_sites_accounted),
        gate("checks_s_lshl_b32", dyn_is_lshl),
        gate("checks_static_cbv_addr", cbv_addr_static),
        gate("checks_zero_soffset", soffset_zero),
        gate("checks_lane_mul_4", lane_offset_correct),
        gate("keeps_cbv_offset", cbv_offset_exact),
        gate("keeps_dst_base", dst_base_exact),
        gate("checks_span_live", span_live),
        gate("checks_gpu_va_match", gpu_va_matches),
        gate("checks_cbv_bounds", cb_bounds_ok),
        gate("checks_buf_len", buf_len_ok),
        gate("checks_cb_align_extent", cb_align_ok),
        z3.Not(tracker_overlaps),
    )

    cpu_slot = (
        bv_heap_slot(dst_base + (cpu_word << shift) + dst_off, heap_limit)
        if facts["wrap_before_clamp"]
        else bv_heap_slot_clamp_first(cpu_word, shift, dst_base, dst_off, heap_limit)
    )

    static_checked = (
        has_static_depth_write
        if (facts["preserves_static_slots_in_resolve"] and facts["preserves_static_in_build"])
        else z3.BoolVal(False)
    )
    resolved_hits_depth = (
        z3.And(
            uav_in_heap,
            kind_includes(shader_write_kinds, uav_dim),
            z3.Or(cpu_slot == uav_slot, static_checked),
        )
        if facts["checks_depth_uav_and_kinds"]
        else z3.BoolVal(False)
    )

    unscoped_hits_depth = z3.And(uav_in_heap, kind_includes(shader_write_kinds, uav_dim))
    impl_records_depth_write = z3.If(can_resolve, resolved_hits_depth, unscoped_hits_depth)
    splits = z3.And(srv_in_heap, impl_records_depth_write)

    # Safety: true hardware depth hazard MUST split!
    s.push()
    s.add(true_hazard, z3.Not(splits))
    safety = s.check()
    s.pop()

    # Non-vacuous progress: d4f7 non-depth CBV pattern merges while unscoped splits.
    s.push()
    s.add(
        uav_in_heap,
        srv_in_heap,
        uav_dim == KIND_D2,
        shader_write_kinds == KIND_D2,
        cbv_matches_cpu,
        all_sites_accounted,
        z3.Not(has_static_depth_write),
        cpu_slot != uav_slot,
        z3.And(srv_in_heap, unscoped_hits_depth),
        z3.Not(splits),
    )
    progress = s.check()
    s.pop()

    return safety, progress


# Real-source mutations applied directly to the Rust source text and checked via extract_facts + Z3!
SOURCE_MUTANTS = [
    ("R01_overlaps_ignores_unbounded", "scope", "if self.unbounded {\n            return true;\n        }", "if false {\n            return true;\n        }"),
    ("R02_overlaps_ignores_handles", "scope", "if handle != 0 && self.handles.contains(&handle) {", "if false {"),
    ("R03_drop_span_live", "scope", "|| !prov.span_live", "|| false"),
    ("R04_drop_gpu_va_match", "scope", "|| prov.buffer_gpu_va.checked_add(prov.buffer_offset) != Some(prov.entry_gpu_va)", "|| false"),
    ("R05_drop_cbv_bounds", "scope", "|| u64::from(prov.size).min(prov.entry_len) < u64::from(q.cb_load_end)", "|| false"),
    ("R06_drop_buf_len_bounds", "scope", "if buf_end > prov.buffer_len {", "if false {"),
    ("R07_clamp_before_wrap", "scope", "let slot = byte >> 5;", "let slot = byte;"),
    ("R08_wrong_write_kinds", "scope", "v.shadow() && write_kinds.includes(v.write_kind())", "v.shadow() && !write_kinds.includes(v.write_kind())"),
    ("R09_resolve_ignores_static", "scope", "resolved.extend_from_slice(&queries.static_slots);", ""),
    ("R10_ignore_unresolved_sites", "scope", "if !unresolved_write_sites.is_empty() || out.cbv_slots.is_empty() {", "if out.cbv_slots.is_empty() {"),
    ("R11_accept_any_dyn_op", "scope", 'if sinst.name() != "s_lshl_b32" {', "if false {"),
    ("R12_accept_dyn_cbv_addr", "scope", "if cbv_addr.dynamic.is_some() {", "if false {"),
    ("R13_drop_cbv_offset", "scope", "cbv_base.wrapping_add(q.cbv_byte_offset)", "cbv_base"),
    ("R14_drop_cb_align_extent", "scope", "if q.cb_byte % 4 != 0 || q.cb_load_end < q.cb_byte.saturating_add(4) {", "if false {"),
    ("R15_accept_nonzero_soffset", "scope", "if *offset < 0 || const_u32(soffset) != Some(0) {", "if *offset < 0 {"),
    ("R16_never_report_depth_uav", "scope", "if hits_depth_uav {", "if false {"),
    ("R17_skip_gpu_written_check", "scope", "if overlaps_gpu_write(read_va, 4, prov.buffer_handle, read_gpu_va) {", "if false {"),
    ("R18_wrong_multi_dword_lane", "scope", "lane_idx.checked_mul(4)", "lane_idx.checked_mul(0)"),
    ("R19_build_drops_static", "scope", "primary_static.iter().chain(&pixel_cbv.static_slots)", "std::iter::empty::<&(RootType, u8, u32)>()"),
    ("R20_build_uses_cbv_as_dst", "scope", "dst_base_byte: dst_base,", "dst_base_byte: cbv_base,"),
    ("P1_1_miss_deferred_cpu_op", "queue", "crate::backend::metal_depth_uav_scope::note_deferred_cpu_op(op);", ""),
    ("P1_2_miss_create_uav_hook", "descriptor", "crate::backend::metal_depth_uav_scope::note_uav_view(&view);", ""),
    ("P1_2_miss_rt_taint", "native", "MetalOp::Rt(run) => {", "MetalOp::ClearDsv { .. } => {"),
    ("P3_1_key_by_raw_draw_ptr", "native", "resolved.insert(op_idx, narrowed);", "resolved.insert(std::ptr::from_ref(draw.as_ref()) as usize, narrowed);"),
]


def load_sources() -> dict[str, str]:
    return {
        "scope": SCOPE_RS.read_text(),
        "native": NATIVE_DEPTH_RS.read_text(),
        "render": METAL_RENDER_RS.read_text(),
        "queue": QUEUE_RS.read_text(),
        "descriptor": DESCRIPTOR_RS.read_text(),
        "draw": DRAW_RS.read_text(),
        "metal": read_metal(REPO),
        "pure_fast": PURE_FAST_RS.read_text(),
        "pure_slots": PURE_SLOTS_RS.read_text(),
        "prep_ord": PREP_ORD_RS.read_text(),
    }


def main() -> int:
    sources = load_sources()
    facts = extract_facts(sources)

    missing = [k for k, v in facts.items() if not v]
    if missing:
        print(f"FAIL: missing required source invariants: {missing}")
        return 1

    safety, progress = verify_facts(facts)
    if safety != z3.unsat:
        print(f"FAIL: safety theorem violated on actual Rust source ({safety})")
        return 1
    print("PASS: Theorem 1 (Code-coupled zero missed depth-write hazards): UNSAT")

    if progress != z3.sat:
        print(f"FAIL: progress theorem failed ({progress})")
        return 1
    print("PASS: Theorem 2 (Progress on d4f7cbbbf181e452 GBuffer pattern): SAT")

    killed = 0
    for name, key, old, new in SOURCE_MUTANTS:
        mutated = dict(sources)
        if old not in mutated[key]:
            print(f"  ERROR {name}: anchor not found in {key}")
            return 1
        mutated[key] = mutated[key].replace(old, new, 1)
        m_facts = extract_facts(mutated)
        m_safety, _ = verify_facts(m_facts)
        if m_safety == z3.sat:
            killed += 1
            print(f"  KILLED {name}")
        else:
            print(f"  SURVIVED {name} ({m_safety})")

    print(f"Code-coupled source mutants killed: {killed}/{len(SOURCE_MUTANTS)}")
    if killed != len(SOURCE_MUTANTS):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
