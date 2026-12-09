#!/usr/bin/env python3
"""W12-258 / W12-258b: Z3 formal verification + real-source coupling + scratch-dir
mutation harness for VICTORY_METAL_COMPUTE_ENCODE_V3.

Proved (each negation UNSAT):
  P1 FLAT_MEMO_PROVENANCE    FlatTable / OrdinalMemo provenance-epoch soundness,
                             collision-free linear probing, and drain key reset.
  P2 LOCKFREE_UAV_EQUIV      resolve_uav_entries_lockfree matches locked
                             record_slot_uavs (pool_keys=false, index < count)
                             on warm hits and falls back on Miss/Torn/pool mismatch.
  P3 LOCKFREE_INDIRECT_EQUIV resolve_indirect_heap_binding_lockfree matches
                             compute_indirect_writes_with (pool_keys=false,
                             index < count, full 3-field DescriptorEntry::NULL vs
                             texture, 64-bit ranges, u32::MAX cap fallback).
  P4 PUSH_FROM_BLOOM_SOUND   Bloom<2> negative-filter soundness + Dedup mode
                             priority (explicit HAZARD_WAVE_FAST=0 overrides V3;
                             unset + V3=shadow -> HazardFast::Shadow).
  P5 REACHED_INLINE_128      Reached::new (REACHED_INLINE=128 + is_sorted fast
                             path) matches linear multiplicity count.

Real-source mutations ALWAYS run in a scratch copy under `/work/tmp/w12-258-mutants`
and NEVER modify files inside the repository tree.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from z3 import (
    And,
    BitVec,
    BitVecVal,
    Bool,
    BoolVal,
    Function,
    If,
    Int,
    IntSort,
    Not,
    Or,
    Solver,
    UGE,
    ULE,
    ULT,
    unsat,
)

REPO = Path(__file__).resolve().parents[3]
SCRATCH_ROOT = Path("/work/tmp/w12-258-mutants")


def prove(name: str, formula) -> None:
    s = Solver()
    s.add(Not(formula))
    res = s.check()
    if res != unsat:
        print(f"FAIL {name}: counterexample:\n{s.model()}", file=sys.stderr)
        sys.exit(1)
    print(f"OK   {name} (UNSAT)")


def prove_flat_memo_provenance() -> None:
    # Two distinct non-zero pointer keys k1 != k2 colliding to the same hash bucket.
    # Model a 4-slot open-addressed table with linear probing, provenance epoch, and drain.
    k1, k2 = BitVec("k1", 64), BitVec("k2", 64)
    e1, e2, e_cur = BitVec("e1", 64), BitVec("e2", 64), BitVec("e_cur", 64)
    v1, v2 = BitVec("v1", 64), BitVec("v2", 64)
    h = BitVec("h", 2)

    idx1 = h
    idx2 = h + BitVecVal(1, 2)

    def lookup(key, epoch, drained):
        # After drain(), slot.0 is reset to 0 so lookup sees empty slots.
        hit1 = And(Not(drained), k1 != 0, k1 == key)
        hit2 = And(Not(drained), Not(hit1), k2 != 0, k2 == key)
        val = If(
            hit1,
            If(e1 == epoch, v1, BitVecVal(0, 64)),
            If(hit2, If(e2 == epoch, v2, BitVecVal(0, 64)), BitVecVal(0, 64)),
        )
        found = If(hit1, e1 == epoch, If(hit2, e2 == epoch, BoolVal(False)))
        return found, val

    pre = And(k1 != 0, k2 != 0, k1 != k2)
    f1, r1 = lookup(k1, e_cur, BoolVal(False))
    f2, r2 = lookup(k2, e_cur, BoolVal(False))
    d1, _ = lookup(k1, e1, BoolVal(True))
    d2, _ = lookup(k2, e2, BoolVal(True))

    prop = If(
        pre,
        And(
            f1 == (e_cur == e1),
            If(f1, r1 == v1, True),
            f2 == (e_cur == e2),
            If(f2, r2 == v2, True),
            Not(d1),
            Not(d2),
            idx1 != idx2,
        ),
        True,
    )
    prove("P1_FLAT_MEMO_PROVENANCE", prop)


def prove_lockfree_uav_equiv() -> None:
    # Independently model locked `probe_locked(pool_keys=false)` vs V3 `SlotFact`
    # (populated with `live_slot_key_with_source(..., pool_keys=true)` + `S_POOL_KEY`).
    index, count, slots = Int("index"), Int("count"), Int("slots")
    # cell_state: 0 = Hit, 1 = Miss, 2 = Torn
    cell_state = Int("cell_state")
    gpu_va = BitVec("gpu_va", 64)
    gpu_pool_live, gpu_pool_fact = Bool("gpu_pool_live"), Bool("gpu_pool_fact")
    has_tex, has_gpu, has_pool, has_guest = (
        Bool("has_tex"),
        Bool("has_gpu"),
        Bool("has_pool"),
        Bool("has_guest"),
    )
    is_uav = Bool("is_uav")

    # Heap invariant (metal_ccs_hazards::live_slot_key): pure_write writes pool_ranges only,
    # and every other writer clears pool_ranges, so pool_ranges and guest_slots are disjoint.
    heap_inv = And(
        index >= 0,
        count >= 0,
        count <= slots,
        cell_state >= 0,
        cell_state <= 2,
        Not(And(has_pool, has_guest)),
    )

    # Locked reference (`probe_locked_with(..., pool_keys=false)`):
    ref_in_bounds = index < count
    ref_has_key = If(
        gpu_va == 0,
        has_tex,
        Or(has_gpu, And(gpu_pool_live, has_guest)),
    )
    ref_emits = And(ref_in_bounds, ref_has_key, is_uav)

    # SlotFact cell population (`live_slot_key_with_source(..., pool_keys=true)` under gpu_pool_fact):
    fact_has_key = If(
        gpu_va == 0,
        has_tex,
        Or(has_gpu, And(gpu_pool_fact, Or(has_pool, has_guest))),
    )
    fact_is_pool_key = And(gpu_va != 0, Not(has_gpu), gpu_pool_fact, has_pool)

    # V3 lock-free reader (`read_table_slot_lockfree` checks `index < count`):
    lf_in_bounds = index < count
    lf_fallback = And(
        lf_in_bounds,
        Or(cell_state != 0, gpu_pool_fact != gpu_pool_live),
    )
    lf_effective_key = And(fact_has_key, Not(fact_is_pool_key))
    lf_emits = And(lf_in_bounds, Not(lf_fallback), lf_effective_key, is_uav)

    prop = If(And(heap_inv, Not(lf_fallback)), lf_emits == ref_emits, True)
    prove("P2_LOCKFREE_UAV_EQUIV", prop)


def prove_lockfree_indirect_equiv() -> None:
    # Independently model locked `compute_indirect_writes_with` (`probe_locked(pool_keys=false)`,
    # full 3-field `DescriptorEntry::NULL`, `index < count`) vs V3 `resolve_indirect_heap_binding_lockfree`.
    index, count, slots = Int("index"), Int("count"), Int("slots")
    cell_state = Int("cell_state")  # 0=Hit, 1=Miss, 2=Torn
    gpu_va = BitVec("gpu_va", 64)
    tex_view_id = BitVec("tex_view_id", 64)
    meta = BitVec("meta", 64)
    gpu_pool_live, gpu_pool_fact = Bool("gpu_pool_live"), Bool("gpu_pool_fact")
    has_tex, has_gpu, has_pool, has_guest = (
        Bool("has_tex"),
        Bool("has_gpu"),
        Bool("has_pool"),
        Bool("has_guest"),
    )
    has_view = Bool("has_view")
    has_counter = Bool("has_counter")
    title_kind = Int("title_kind")  # 0=Null, 1=Range, 2=Unknown
    title_va = BitVec("title_va", 64)
    title_bytes = BitVec("title_bytes", 64)

    u32_max = BitVecVal(0xFFFF_FFFF, 64)
    gpu_len = meta & u32_max

    def gpu_range_valid(va, length):
        return And(va != 0, length != 0, ULE(va, BitVecVal(0xFFFF_FFFF_FFFF_FFFF, 64) - length))

    heap_inv = And(
        index >= 0,
        count >= 0,
        count <= slots,
        cell_state >= 0,
        cell_state <= 2,
        title_kind >= 0,
        title_kind <= 2,
        Not(And(has_pool, has_guest)),
    )

    # Locked reference (0=None/abort, 1=Continue/NULL, 2=Push)
    ref_in_bounds = index < count
    ref_is_null = And(gpu_va == 0, tex_view_id == 0, meta == 0)
    ref_has_key = If(
        gpu_va == 0,
        has_tex,
        Or(has_gpu, And(gpu_pool_live, has_guest)),
    )
    ref_out = If(
        Not(ref_in_bounds),
        0,
        If(
            ref_is_null,
            1,
            If(
                Or(Not(ref_has_key), Not(has_view), has_counter, title_kind != 1),
                0,
                If(
                    And(
                        gpu_range_valid(gpu_va, gpu_len),
                        gpu_range_valid(title_va, title_bytes),
                        UGE(title_bytes, gpu_len),
                    ),
                    2,
                    0,
                ),
            ),
        ),
    )

    # SlotFact cell population (with S_POOL_KEY and S_NULL_ENTRY bits):
    fact_is_null = And(gpu_va == 0, tex_view_id == 0, meta == 0)
    fact_has_key = If(
        gpu_va == 0,
        has_tex,
        Or(has_gpu, And(gpu_pool_fact, Or(has_pool, has_guest))),
    )
    fact_is_pool_key = And(gpu_va != 0, Not(has_gpu), gpu_pool_fact, has_pool)

    # V3 lock-free path:
    lf_in_bounds = index < count
    lf_effective_key = And(fact_has_key, Not(fact_is_pool_key))
    lf_fallback = And(
        lf_in_bounds,
        Or(
            cell_state != 0,
            gpu_pool_fact != gpu_pool_live,
            And(
                Not(fact_is_null),
                lf_effective_key,
                has_view,
                Not(has_counter),
                title_kind == 1,
                UGE(title_bytes, u32_max),
            ),
        ),
    )
    lf_out = If(
        Not(lf_in_bounds),
        0,
        If(
            fact_is_null,
            1,
            If(
                Or(Not(lf_effective_key), Not(has_view), has_counter, title_kind != 1),
                0,
                If(
                    And(
                        gpu_range_valid(gpu_va, gpu_len),
                        gpu_range_valid(title_va, title_bytes),
                        UGE(title_bytes, gpu_len),
                    ),
                    2,
                    0,
                ),
            ),
        ),
    )

    prop = If(And(heap_inv, Not(lf_fallback)), lf_out == ref_out, True)
    prove("P3_LOCKFREE_INDIRECT_EQUIV", prop)


def prove_push_from_bloom_sound() -> None:
    # 1. Bloom negative-filter soundness: uninterpreted hash h(key) -> bit.
    h = Function("bloom_bit", IntSort(), IntSort())
    a, b = Int("a"), Int("b")
    bloom_may_hold_b = h(b) == h(a)
    bloom_prop = If(Not(bloom_may_hold_b), b != a, True)

    # 2. Dedup::resolve_mode priority:
    #    hf_set=True & hf_mode=0 (explicit Off) -> resolved=0 regardless of v3_mode.
    #    hf_set=False & v3_mode=1 (Shadow) -> resolved=2 (HazardFast::Shadow), never 1 (On).
    hf_set = Bool("hf_set")
    hf_mode = Int("hf_mode")  # 0=Off, 1=On, 2=Shadow, 3=V2, 4=ShadowV2
    v3_mode = Int("v3_mode")  # 0=Off, 1=Shadow, 2=On
    resolved = If(hf_set, hf_mode, If(v3_mode == 2, 1, If(v3_mode == 1, 2, 0)))
    mode_prop = If(
        And(hf_mode >= 0, hf_mode <= 4, v3_mode >= 0, v3_mode <= 2),
        And(
            If(And(hf_set, hf_mode == 0), resolved == 0, True),
            If(And(Not(hf_set), v3_mode == 1), resolved == 2, True),
            If(And(Not(hf_set), v3_mode == 2), resolved == 1, True),
            If(And(Not(hf_set), v3_mode == 0), resolved == 0, True),
        ),
        True,
    )
    prove("P4_PUSH_FROM_BLOOM_SOUND", And(bloom_prop, mode_prop))


def prove_reached_inline_128() -> None:
    a = [BitVec(f"a{i}", 32) for i in range(4)]
    q = BitVec("q", 32)
    is_sorted = And(ULE(a[0], a[1]), ULE(a[1], a[2]), ULE(a[2], a[3]))
    linear = sum(If(ai == q, 1, 0) for ai in a)
    lo = If(ULT(a[0], q), If(ULT(a[1], q), If(ULT(a[2], q), If(ULT(a[3], q), 4, 3), 2), 1), 0)
    hi = If(ULE(a[0], q), If(ULE(a[1], q), If(ULE(a[2], q), If(ULE(a[3], q), 4, 3), 2), 1), 0)
    prove("P5_REACHED_INLINE_128", If(is_sorted, (hi - lo) == linear, True))


def check_real_source(root: Path) -> None:
    """Coupled checks against the real Rust source files."""
    checks = [
        (
            "crates/victory-gpu/src/backend/mod.rs",
            [
                "pub(crate) mod metal_compute_encode_v3;",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
            [
                "VICTORY_METAL_COMPUTE_ENCODE_V3",
                "interval_lockfree_hits=",
                "interval_fallbacks=",
                "indirect_lockfree_hits=",
                "memo_hits=",
                "mismatches=",
                "if fact.gpu_pool != gpu_pool",
                "if !fact.is_pool_key",
                "if fact.is_null_entry",
                "let key = if fact.is_pool_key { None } else { fact.key };",
                "if index >= table.count",
                "TitleRange::Range(_, bytes) if bytes >= u32::MAX as u64",
                "if vf.counter.is_some()",
                "if title.end - title.start < gpu.end - gpu.start",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_render/fast_plan_core.rs",
            [
                "Flat(FlatTable<T>)",
                "struct OrdinalMemo<T>",
                "slot.1 == epoch",
                "self.occupied.len() * 2 >= self.slots.len()",
                "self.occupied.clear();",
                "pub(crate) fn is_kept(&self) -> bool",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_lockfree_facts.rs",
            [
                "const S_POOL_KEY: u32 = 1 << 3;",
                "const S_NULL_ENTRY: u32 = 1 << 4;",
                "const R_UAV: u32 = 1 << 8;",
                "pub(crate) const REACHED_INLINE: usize = 128;",
                "if !sorted.as_slice().is_sorted()",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_ccs_lockfree.rs",
            [
                "metal_compute_encode_v3::cached_by_buffer",
                "let track_resolved = !cmd.deferred_slots.is_empty()",
                "lf::Inline::<u32, 128>::new()",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_ccs_hazards.rs",
            [
                "pub(super) fn live_slot_key_with_source",
                "pub(super) is_uav: bool,",
                "shader.cached_root_layout()",
                "metal_compute_encode_v3::mismatch",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_render/hazard_fast.rs",
            [
                "pub(crate) fn parse_explicit",
                "pub(crate) fn resolve_mode",
                "metal_compute_encode_v3::mode()",
            ],
        ),
        (
            "crates/victory-gpu/src/pipeline.rs",
            [
                "pub(crate) fn cached_root_layout(&self)",
            ],
        ),
        (
            "crates/victory-gpu/src/backend/metal_render.rs",
            [
                "self.record_slot_uavs_v3(",
                "self.compute_indirect_writes_v3(",
                "metal_compute_encode_v3::encoder()",
                "AccessMemo::flat",
            ],
        ),
        (
            "crates/victory-metal/src/pass.rs",
            [
                "pub(crate) unsafe fn push_pass_direct",
                "pub(crate) fn alloc_uninit_slice",
                "VICTORY_METAL_COMPUTE_ENCODE_V3",
            ],
        ),
        (
            "launcher/macos/src/runtime.rs",
            [
                '"VICTORY_METAL_COMPUTE_ENCODE_V3"',
            ],
        ),
    ]
    for rel, needles in checks:
        text = (root / rel).read_text(encoding="utf-8")
        for needle in needles:
            if needle not in text:
                print(f"FAIL source coupling: {rel} missing {needle!r}", file=sys.stderr)
                sys.exit(1)

    rt = (root / "launcher/macos/src/runtime.rs").read_text(encoding="utf-8")
    for array_name in ("CALLER_LEVERS", "RUNTIME_ONLY_LEVERS"):
        m = re.search(rf"const {array_name}: &\[&str\] = &\[(.*?)\];", rt, re.S)
        if not m:
            print(f"FAIL source coupling: could not parse {array_name}", file=sys.stderr)
            sys.exit(1)
        items = re.findall(r'"(VICTORY_[^"]+)"', m.group(1))
        if len(set(items)) != len(items):
            print(
                f"FAIL {array_name}: actual={len(items)} unique={len(set(items))}",
                file=sys.stderr,
            )
            sys.exit(1)
        if "VICTORY_METAL_COMPUTE_ENCODE_V3" not in items:
            print(f"FAIL {array_name}: missing VICTORY_METAL_COMPUTE_ENCODE_V3", file=sys.stderr)
            sys.exit(1)
    print("OK   REAL_SOURCE_COUPLING (all 11 files + launcher lever tables verified)")


# Every mutant modifies PRODUCTION code (never a test body) inside the scratch copy.
# Suite: "gpu" -> victory-gpu unit tests, "metal" -> victory-metal unit tests.
MUTANTS = [
    (
        "M01_parse_default_on",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "_ => Mode::Off,",
        "_ => Mode::On,",
        "gpu",
    ),
    (
        "M02_uav_skip_gpu_pool_check",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if fact.gpu_pool != gpu_pool {\n                return Err(());\n            }",
        "if false && fact.gpu_pool != gpu_pool {\n                return Err(());\n            }",
        "gpu",
    ),
    (
        "M03_uav_ignore_is_uav",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "&& vf.is_uav",
        "&& true",
        "gpu",
    ),
    (
        "M04_indirect_skip_counter_check",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if vf.counter.is_some() {\n        return Ok(None);\n    }",
        "if false && vf.counter.is_some() {\n        return Ok(None);\n    }",
        "gpu",
    ),
    (
        "M05_indirect_skip_u32_max_fallback",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "TitleRange::Range(_, bytes) if bytes >= u32::MAX as u64 => {",
        "TitleRange::Range(_, bytes) if false && bytes >= u32::MAX as u64 => {",
        "gpu",
    ),
    (
        "M06_indirect_skip_len_check",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if title.end - title.start < gpu.end - gpu.start {",
        "if false && title.end - title.start < gpu.end - gpu.start {",
        "gpu",
    ),
    (
        "M07_flat_memo_ignore_epoch_on_get",
        "crates/victory-gpu/src/backend/metal_render/fast_plan_core.rs",
        "return (slot.1 == epoch).then_some(slot.2.as_ref()).flatten();",
        "return slot.2.as_ref();",
        "gpu",
    ),
    (
        "M08_ordinal_memo_ignore_epoch_on_get",
        "crates/victory-gpu/src/backend/metal_render/fast_plan_core.rs",
        "(*stamped == epoch).then_some(value.as_ref()).flatten()",
        "value.as_ref()",
        "gpu",
    ),
    (
        "M09_record_cell_drop_uav_bit",
        "crates/victory-gpu/src/backend/metal_lockfree_facts.rs",
        "let uav_bit = if is_uav { R_UAV } else { 0 };",
        "let uav_bit = 0;",
        "gpu",
    ),
    (
        "M10_reached_inline_back_to_64",
        "crates/victory-gpu/src/backend/metal_lockfree_facts.rs",
        "pub(crate) const REACHED_INLINE: usize = 128;",
        "pub(crate) const REACHED_INLINE: usize = 64;",
        "gpu",
    ),
    (
        "M11_bloom_skip_insert_bit",
        "crates/victory-gpu/src/backend/metal_ccs_hazards.rs",
        "self.dedup.insert(bit);\n            self.accesses.push(access);",
        "self.dedup.len += 1;\n            self.accesses.push(access);",
        "gpu",
    ),
    (
        "M12_pass_direct_skip_link_chain",
        "crates/victory-metal/src/pass.rs",
        "link_chain(unsafe { core::slice::from_raw_parts_mut(ptr, count) }) as u64",
        "ptr as u64",
        "metal",
    ),
    (
        "R01_indirect_no_key_skip",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "let Some(key) = key else {\n        return Ok(None);\n    };",
        "let Some(key) = key else {\n        return Ok(Some(None));\n    };",
        "gpu",
    ),
    (
        "R02_indirect_dead_record_skip",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "let Some(vf) = read_record(key) else {\n        return Ok(None);\n    };",
        "let Some(vf) = read_record(key) else {\n        return Ok(Some(None));\n    };",
        "gpu",
    ),
    (
        "R03_indirect_drop_size_mask",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "let Some(gpu) = GpuRange::new(fact.gpu_va, fact.metadata & 0xffff_ffff) else {",
        "let Some(gpu) = GpuRange::new(fact.gpu_va, fact.metadata) else {",
        "gpu",
    ),
    (
        "R11_cached_by_buffer_ignore_handle",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "&& cached_handle == buffer_handle",
        "&& true",
        "gpu",
    ),
    (
        "R12_encoder_scope_drop_leaks_cache",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if self.active {\n            ENCODER_ACTIVE.with(|a| a.set(false));",
        "if false && self.active {\n            ENCODER_ACTIVE.with(|a| a.set(false));",
        "gpu",
    ),
    (
        "R13_indirect_invalid_gpu_range_skip",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "let Some(gpu) = GpuRange::new(fact.gpu_va, fact.metadata & 0xffff_ffff) else {\n        return Ok(None);\n    };",
        "let Some(gpu) = GpuRange::new(fact.gpu_va, fact.metadata & 0xffff_ffff) else {\n        return Ok(Some(None));\n    };",
        "gpu",
    ),
    (
        "R16_v3_shadow_dedup_maps_to_on",
        "crates/victory-gpu/src/backend/metal_render/hazard_fast.rs",
        "crate::backend::metal_compute_encode_v3::Mode::Shadow => HazardFast::Shadow,",
        "crate::backend::metal_compute_encode_v3::Mode::Shadow => HazardFast::On,",
        "gpu",
    ),
    (
        "R18_flat_drain_leaves_key",
        "crates/victory-gpu/src/backend/metal_render/fast_plan_core.rs",
        "let slot = &mut self.slots[idx as usize];\n            slot.0 = 0;",
        "let slot = &mut self.slots[idx as usize];\n            let _ = slot.0;",
        "gpu",
    ),
    (
        "P1_1_uav_ignore_pool_key_bit",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if !fact.is_pool_key\n                    && let Some(key) = fact.key",
        "if true\n                    && let Some(key) = fact.key",
        "gpu",
    ),
    (
        "P1_1_indirect_ignore_pool_key_bit",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "let key = if fact.is_pool_key { None } else { fact.key };",
        "let key = fact.key;",
        "gpu",
    ),
    (
        "P2_1_read_table_slot_uses_slots_not_count",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if index >= table.count {\n        return Ok(None);\n    }",
        "if index >= table.slots {\n        return Ok(None);\n    }",
        "gpu",
    ),
    (
        "P3_indirect_null_checks_va_meta_only",
        "crates/victory-gpu/src/backend/metal_compute_encode_v3.rs",
        "if fact.is_null_entry {\n        return Ok(Some(None));\n    }",
        "if fact.gpu_va == 0 && fact.metadata == 0 {\n        return Ok(Some(None));\n    }",
        "gpu",
    ),
    (
        "P3_hazard_fast_explicit_off_ignored",
        "crates/victory-gpu/src/backend/metal_render/hazard_fast.rs",
        "Some(explicit) => explicit,",
        "Some(explicit) if explicit != HazardFast::Off => explicit,",
        "gpu",
    ),
]


def prepare_scratch() -> tuple[Path, Path]:
    """Copy the workspace (excluding target/.git) into `/work/tmp/w12-258-mutants/src`."""
    src = SCRATCH_ROOT / "src"
    target = SCRATCH_ROOT / "target"
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        subprocess.run(
            [
                "rsync",
                "-a",
                "--delete",
                "--exclude=target",
                "--exclude=.git",
                f"{REPO}/",
                f"{src}/",
            ],
            check=True,
        )
    else:
        if src.exists():
            shutil.rmtree(src)
        shutil.copytree(REPO, src, ignore=shutil.ignore_patterns("target", ".git"))
    return src, target


def run_mutations() -> None:
    src, target = prepare_scratch()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CARGO_TARGET_DIR=str(target))
    killed = 0
    print(f"Running {len(MUTANTS)} real-source mutants in scratch {src} (repo untouched)...")
    for name, rel, old, new, suite in MUTANTS:
        path = src / rel
        orig = path.read_text(encoding="utf-8")
        if orig.count(old) != 1:
            print(
                f"FAIL mutant {name}: expected 1 match in {rel}, found {orig.count(old)}",
                file=sys.stderr,
            )
            sys.exit(1)
        mutated = orig.replace(old, new, 1)
        try:
            path.write_text(mutated, encoding="utf-8")
            if suite == "metal":
                cmd = [
                    "cargo",
                    "test",
                    "--locked",
                    "-p",
                    "victory-metal",
                    "--lib",
                    "push_pass_direct",
                ]
            else:
                cmd = [
                    "cargo",
                    "test",
                    "--locked",
                    "-p",
                    "victory-gpu",
                    "--lib",
                    "metal_compute_encode_v3",
                ]
            r = subprocess.run(cmd, cwd=src, env=env, capture_output=True)
            is_killed = r.returncode != 0
            status = "KILLED (cargo-test)" if is_killed else "SURVIVED"
            print(f"  {name:44s} -> {status}")
            if not is_killed:
                sys.exit(1)
            killed += 1
        finally:
            path.write_text(orig, encoding="utf-8")
    print(f"OK   MUTANTS {killed}/{len(MUTANTS)} killed (100%) in scratch {src}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutate", action="store_true", help="Run scratch-dir real-source mutants (default)")
    ap.add_argument("--no-mutate", action="store_true", help="Skip scratch-dir mutation run")
    args = ap.parse_args()

    prove_flat_memo_provenance()
    prove_lockfree_uav_equiv()
    prove_lockfree_indirect_equiv()
    prove_push_from_bloom_sound()
    prove_reached_inline_128()
    check_real_source(REPO)
    if not args.no_mutate:
        run_mutations()


if __name__ == "__main__":
    main()
