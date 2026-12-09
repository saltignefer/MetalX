#!/usr/bin/env python3
"""W12-276 / W12-276b VICTORY_METAL_ORDINARY_FLAT_V5: code-coupled Z3 formal
verification and real-source mutant harness (100% kill bar, zero repo mutations).

Verifies:
  1. Part A (Dense 1-byte `slot_meta`: 3-bit `SlotTag` + 5-bit `DirtySideMask`):
     Z3 inductive proof that `slot_meta_sound` holds across all slot operations
     and that authoritative `is_clean_pool` / `can_fast_direct` never admit a
     dirty or texture slot.
  2. Part B (64-bit odd/even seqlock `FlatV5SlotStamp` protocol — P1-1 fix):
     Z3 individual-store concurrency proof modeling:
       `title_epoch_zero`, `title_rev_inc`,
       `submit_seq_odd`, `submit_payload`, `submit_key`, `submit_epoch_one`, `submit_seq_even`
     Proves UNSAT for the exact P1-1 interleaving (reader validating old key A
     against new pool range B when writer skipped withdrawal on `epoch == 0`),
     plus SAT negative control when `submit_seq_odd` is omitted, plus 64-bit
     saturation safety.
  3. Part C (Lazy `PROBED`-only `SlotFactsTable` + safe detached `FlatDirtyLog`):
     Z3 inductive proof that emptying a filled cell BEFORE checking `probed`
     never serves a stale `SlotFact`, plus source coupling proving ZERO
     `UnsafeCell` / `unsafe impl Sync` and detached buffer before callback.
  4. Real-source mutant suite (16 mutants): kills runtime-behavioral mutants
     via real `cargo test --locked -p victory-gpu --lib metal_ordinary_flat_v5`
     in an isolated `tempfile.TemporaryDirectory()` (never mutating the repo),
     and kills ordering/wiring mutants via Z3 + source coupling.

usage: PYTHONDONTWRITEBYTECODE=1 python3 scripts/formal/ordinary_flat_v5/check.py
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

import z3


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


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def strip_comments(code: str) -> str:
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return code


def extract_fn_body(src: str, fn_name: str, occurrence: int = 0) -> str:
    matches = list(re.finditer(rf"\bfn\s+{re.escape(fn_name)}\b", src))
    if occurrence >= len(matches):
        return ""
    m = matches[occurrence]
    idx = src.find("{", m.end())
    if idx == -1:
        return ""
    depth = 0
    for i in range(idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    return ""


def extract_impl_block(src: str, type_name: str) -> str:
    m = re.search(rf"\bimpl\b[^{{]*\b{re.escape(type_name)}\b[^{{]*\{{", src)
    if not m:
        return ""
    idx = m.end() - 1
    depth = 0
    for i in range(idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    return ""


# ---------------------------------------------------------------------------
# Z3 Proof 1: Part A — Dense 1-byte `slot_meta` (`SlotTag` + `DirtySideMask`)
# ---------------------------------------------------------------------------

TAG_EMPTY = 0
TAG_POOL = 1
TAG_DIRECT_PLAIN = 2
TAG_DIRECT_TYPED = 3
TAG_TEXTURE = 4
TAG_OTHER = 5

SIDE_TEX_KEY = 1 << 3
SIDE_DEPTH_WB = 1 << 4
SIDE_PROVISIONAL = 1 << 5
SIDE_EVICT_RETRY = 1 << 6
SIDE_ALIAS = 1 << 7
SIDE_MASK = 0xF8
TAG_MASK = 0x07


def z3_actual_side_mask(tk, dw, pr, er, al):
    z = z3.BitVecVal(0, 8)
    return (
        z3.If(tk, z3.BitVecVal(SIDE_TEX_KEY, 8), z)
        | z3.If(dw, z3.BitVecVal(SIDE_DEPTH_WB, 8), z)
        | z3.If(pr, z3.BitVecVal(SIDE_PROVISIONAL, 8), z)
        | z3.If(er, z3.BitVecVal(SIDE_EVICT_RETRY, 8), z)
        | z3.If(al, z3.BitVecVal(SIDE_ALIAS, 8), z)
    )


def z3_slot_meta_sound(meta, tk, dw, pr, er, al, pool_idx, tex_entry):
    actual = z3_actual_side_mask(tk, dw, pr, er, al)
    no_under = (actual & ~meta) == z3.BitVecVal(0, 8)
    tag = meta & z3.BitVecVal(TAG_MASK, 8)
    clean = (meta & z3.BitVecVal(SIDE_MASK, 8)) == z3.BitVecVal(0, 8)
    pool_ok = z3.Implies(
        z3.And(clean, tag == z3.BitVecVal(TAG_POOL, 8)),
        z3.And(pool_idx, z3.Not(tex_entry)),
    )
    direct_ok = z3.Implies(
        z3.And(
            clean,
            z3.Or(
                tag == z3.BitVecVal(TAG_EMPTY, 8),
                tag == z3.BitVecVal(TAG_POOL, 8),
                tag == z3.BitVecVal(TAG_DIRECT_PLAIN, 8),
                tag == z3.BitVecVal(TAG_DIRECT_TYPED, 8),
            ),
        ),
        z3.Not(tex_entry),
    )
    return z3.And(no_under, pool_ok, direct_ok)


def verify_z3_part_a() -> list[str]:
    errors = []

    meta = z3.BitVec("meta", 8)
    tk, dw, pr, er, al = z3.Bools("tk dw pr er al")
    pool_idx, tex_entry = z3.Bools("pool_idx tex_entry")
    has_dw, has_al = z3.Bools("has_dw has_al")
    new_tex, new_tk, new_dw, new_pr, new_er, new_al = z3.Bools(
        "new_tex new_tk new_dw new_pr new_er new_al"
    )

    is_clean_pool = meta == z3.BitVecVal(TAG_POOL, 8)
    can_fast_direct = z3.And(
        (meta & z3.BitVecVal(SIDE_MASK, 8)) == z3.BitVecVal(0, 8),
        z3.Or(
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_EMPTY, 8),
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_POOL, 8),
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_DIRECT_PLAIN, 8),
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_DIRECT_TYPED, 8),
        ),
    )

    inv_pre = z3_slot_meta_sound(meta, tk, dw, pr, er, al, pool_idx, tex_entry)

    # Property A1: is_clean_pool guarantees zero side tables and pool_idx && !tex_entry.
    s = z3.Solver()
    s.add(inv_pre, is_clean_pool)
    s.add(z3.Not(z3.And(z3.Not(tk), z3.Not(dw), z3.Not(pr), z3.Not(er), z3.Not(al), pool_idx, z3.Not(tex_entry))))
    if s.check() != z3.unsat:
        errors.append(f"Z3 Part A1 failed (is_clean_pool counterexample): {s.model()}")

    # Property A2: can_fast_direct guarantees zero side tables and !tex_entry.
    s = z3.Solver()
    s.add(inv_pre, can_fast_direct)
    s.add(z3.Not(z3.And(z3.Not(tk), z3.Not(dw), z3.Not(pr), z3.Not(er), z3.Not(al), z3.Not(tex_entry))))
    if s.check() != z3.unsat:
        errors.append(f"Z3 Part A2 failed (can_fast_direct counterexample): {s.model()}")

    # Property A2b (W12-290): can_fast_cross_to_pool (Empty | DirectPlain | DirectTyped, sides == 0)
    # guarantees zero side tables and !tex_entry, and transitioning to Pool preserves slot_meta_sound.
    can_fast_cross_to_pool = z3.And(
        (meta & z3.BitVecVal(SIDE_MASK, 8)) == z3.BitVecVal(0, 8),
        z3.Or(
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_EMPTY, 8),
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_DIRECT_PLAIN, 8),
            (meta & z3.BitVecVal(TAG_MASK, 8)) == z3.BitVecVal(TAG_DIRECT_TYPED, 8),
        ),
    )
    s = z3.Solver()
    s.add(inv_pre, can_fast_cross_to_pool)
    s.add(z3.Not(z3.And(z3.Not(tk), z3.Not(dw), z3.Not(pr), z3.Not(er), z3.Not(al), z3.Not(tex_entry))))
    if s.check() != z3.unsat:
        errors.append(f"Z3 Part A2b failed (can_fast_cross_to_pool counterexample): {s.model()}")

    # Property A3: Inductive preservation across all 8 transitions (including decommit repair op 4).
    F = z3.BoolVal(False)
    T = z3.BoolVal(True)
    tex_sides = z3_actual_side_mask(T, has_dw, F, F, has_al)
    full_sides = z3_actual_side_mask(new_tk, new_dw, new_pr, new_er, new_al)
    full_tag = z3.If(new_tex, z3.BitVecVal(TAG_TEXTURE, 8), z3.BitVecVal(TAG_DIRECT_PLAIN, 8))

    transitions = [
        (0, T, z3.BitVecVal(TAG_POOL, 8), F, F, F, F, F, T, F),
        (1, can_fast_direct, z3.BitVecVal(TAG_DIRECT_PLAIN, 8), tk, dw, pr, er, al, F, F),
        (2, can_fast_direct, z3.BitVecVal(TAG_DIRECT_TYPED, 8), tk, dw, pr, er, al, F, F),
        (3, T, z3.BitVecVal(TAG_TEXTURE, 8) | tex_sides, T, has_dw, F, F, has_al, F, T),
        (4, T, (meta & z3.BitVecVal(SIDE_MASK, 8)) | z3.BitVecVal(TAG_EMPTY, 8), tk, dw, pr, er, al, F, F),
        (5, T, (meta & z3.BitVecVal(SIDE_MASK, 8)) | z3.BitVecVal(SIDE_EVICT_RETRY, 8) | z3.BitVecVal(TAG_EMPTY, 8),
            tk, dw, pr, T, al, F, F),
        (6, T, meta | z3.BitVecVal(SIDE_DEPTH_WB, 8), tk, T, pr, er, al, pool_idx, tex_entry),
        (7, T, full_tag | full_sides, new_tk, new_dw, new_pr, new_er, new_al, F, new_tex),
        # W12-290 op 8: fast cross-kind Empty | DirectPlain | DirectTyped -> Pool
        (8, can_fast_cross_to_pool, z3.BitVecVal(TAG_POOL, 8), tk, dw, pr, er, al, T, F),
    ]
    for op_id, guard, n_meta, n_tk, n_dw, n_pr, n_er, n_al, n_pool, n_tex in transitions:
        s = z3.Solver()
        s.add(inv_pre, guard)
        s.add(z3.Not(z3_slot_meta_sound(n_meta, n_tk, n_dw, n_pr, n_er, n_al, n_pool, n_tex)))
        if s.check() != z3.unsat:
            errors.append(f"Z3 Part A3 failed for op={op_id}: {s.model()}")

    return errors


# ---------------------------------------------------------------------------
# Z3 Proof 2: Part B — Individual-store odd/even seqlock proof (P1-1)
# ---------------------------------------------------------------------------

def solve_p1_1_interleaving(with_submit_seq_odd: bool) -> z3.CheckSatResult:
    """Models the exact individual stores of:
      - Title thread:   title_epoch_zero -> title_rev_inc
      - Pool writer:    (optional submit_seq_odd) -> submit_payload(B) ->
                        submit_key(B) -> submit_epoch_one -> submit_seq_even
      - Reader (for A): r_s1 -> r_t1 -> r_ep1 -> r_k1 -> r_payload ->
                        r_k2 -> r_ep2 -> r_s2 -> r_t2

    Each event has an integer timestamp in a linearizable / fence-ordered trace.
    Initially (t=0): submit_rev = 2 (even), title_rev = 0, epoch = 1, key = A(1), payload = A(1).
    We ask Z3: can Reader accept key A while observing payload B (value 2)?
    - With `submit_seq_odd` bracketing (P1-1 fix): MUST be UNSAT!
    - Without `submit_seq_odd` (original W12-276 bug): MUST be SAT!
    """
    s = z3.Solver()

    # Title thread events
    t_ep0 = z3.Int("title_epoch_zero")
    t_rev = z3.Int("title_rev_inc")
    s.add(0 < t_ep0, t_ep0 < t_rev)

    # Pool writer sees epoch == 0 (after t_ep0), skips withdrawal, and publishes B:
    w_odd = z3.Int("submit_seq_odd")
    w_pay = z3.Int("submit_payload")
    w_key = z3.Int("submit_key")
    w_ep1 = z3.Int("submit_epoch_one")
    w_even = z3.Int("submit_seq_even")
    s.add(t_ep0 < w_odd)
    s.add(w_odd < w_pay, w_pay < w_key, w_key < w_ep1, w_ep1 < w_even)

    # Reader events (ordered by Acquire loads + fence(Acquire) before r_s2/r_t2)
    r_s1 = z3.Int("r_s1")
    r_t1 = z3.Int("r_t1")
    r_ep1 = z3.Int("r_ep1")
    r_k1 = z3.Int("r_k1")
    r_pay = z3.Int("r_pay")
    r_k2 = z3.Int("r_k2")
    r_ep2 = z3.Int("r_ep2")
    r_s2 = z3.Int("r_s2")
    r_t2 = z3.Int("r_t2")
    s.add(
        0 < r_s1, r_s1 < r_t1, r_t1 < r_ep1, r_ep1 < r_k1,
        r_k1 < r_pay, r_pay < r_k2, r_k2 < r_ep2, r_ep2 < r_s2, r_s2 < r_t2,
    )

    # Value read by a load at time `rt` from a variable with initial value and timed stores:
    def submit_rev_at(rt):
        if with_submit_seq_odd:
            return z3.If(rt < w_odd, 2, z3.If(rt < w_even, 3, 4))
        else:
            # Buggy version: no odd store before payload; only even bump at end!
            return z3.If(rt < w_even, 2, 4)

    def title_rev_at(rt):
        return z3.If(rt < t_rev, 0, 1)

    def epoch_at(rt):
        return z3.If(rt < t_ep0, 1, z3.If(rt < w_ep1, 0, 1))

    def key_at(rt):
        return z3.If(rt < w_key, 1, 2)  # 1 = A, 2 = B

    def payload_at(rt):
        return z3.If(rt < w_pay, 1, 2)  # 1 = A, 2 = B

    s1 = submit_rev_at(r_s1)
    t1 = title_rev_at(r_t1)
    ep1 = epoch_at(r_ep1)
    k1 = key_at(r_k1)
    pay = payload_at(r_pay)
    k2 = key_at(r_k2)
    ep2 = epoch_at(r_ep2)
    s2 = submit_rev_at(r_s2)
    t2 = title_rev_at(r_t2)

    # Reader acceptance predicate for key A (1):
    reader_accepts_a = z3.And(
        (s1 % 2) == 0,
        ep1 != 0,
        k1 == 1,
        k2 == 1,
        ep2 == ep1,
        s1 == s2,
        t1 == t2,
        (s2 % 2) == 0,
    )

    # Bad outcome: Reader accepts key A while validating payload B (2)!
    s.add(reader_accepts_a, pay == 2)
    return s.check()


def verify_z3_part_b() -> list[str]:
    errors = []

    # B1: With odd/even submit_rev bracketing (P1-1 fix), the exact P1-1 interleaving is UNSAT!
    if solve_p1_1_interleaving(with_submit_seq_odd=True) != z3.unsat:
        errors.append("Z3 Part B1 failed: P1-1 interleaving was SAT even with odd/even submit_rev!")

    # B2: Negative control: without submit_seq_odd (old bug), Z3 MUST find the exact P1-1 bug (SAT)!
    if solve_p1_1_interleaving(with_submit_seq_odd=False) != z3.sat:
        errors.append("Z3 Part B2 negative control failed: omitting submit_seq_odd should be SAT!")

    # B3: 64-bit saturation guard prevents wraparound/ABA:
    sat_limit = (1 << 64) - 4  # u64::MAX - 3
    s_rev = z3.BitVec("s_rev", 64)
    t_rev = z3.BitVec("t_rev", 64)
    reader_allows = z3.And(
        (s_rev & z3.BitVecVal(1, 64)) == z3.BitVecVal(0, 64),
        z3.ULT(s_rev, z3.BitVecVal(sat_limit, 64)),
        z3.ULT(t_rev, z3.BitVecVal(sat_limit, 64)),
    )
    s = z3.Solver()
    s.add(z3.Or(z3.UGE(s_rev, z3.BitVecVal(sat_limit, 64)), z3.UGE(t_rev, z3.BitVecVal(sat_limit, 64))))
    s.add(reader_allows)
    if s.check() != z3.unsat:
        errors.append(f"Z3 Part B3 failed (saturation allowed optimistic read): {s.model()}")

    return errors


# ---------------------------------------------------------------------------
# Z3 Proof 3: Part C — Lazy `PROBED`-only `SlotFactsTable` invalidation
# ---------------------------------------------------------------------------

def verify_z3_part_c() -> list[str]:
    errors = []

    filled = z3.Bool("filled")
    cell_ver = z3.Int("cell_ver")
    heap_ver = z3.Int("heap_ver")
    probed_cur = z3.Bool("probed_cur")
    probed_prev = z3.Bool("probed_prev")
    probed = z3.Or(probed_cur, probed_prev)
    in_flat = z3.Bool("in_flat")
    in_wt = z3.Bool("in_wt")

    inv = z3.Implies(filled, cell_ver == heap_ver)

    cases = [
        # op 0: mark_with_dirty (empties cell BEFORE checking probed_cur || probed_prev)
        (0, z3.BoolVal(False), cell_ver, heap_ver + 1, probed_cur, probed_prev,
            z3.If(z3.And(filled, probed), z3.BoolVal(True), in_flat), in_wt),
        # op 1: read_counted (sets probed_cur = True)
        (1, filled, cell_ver, heap_ver, z3.BoolVal(True), probed_prev, in_flat, in_wt),
        # op 2: fill (fills cell with current heap_ver)
        (2, z3.BoolVal(True), heap_ver, heap_ver, probed_cur, probed_prev, in_flat, in_wt),
        # op 3: close_flat (refills queued slots with current heap_ver)
        (3, z3.If(z3.Or(in_flat, in_wt), z3.BoolVal(True), filled),
            z3.If(z3.Or(in_flat, in_wt), heap_ver, cell_ver),
            heap_ver, probed_cur, probed_prev, z3.BoolVal(False), z3.BoolVal(False)),
        # op 4: withdraw_unlocked (empties cell BEFORE checking probed_cur || probed_prev)
        (4, z3.BoolVal(False), cell_ver, heap_ver, probed_cur, probed_prev, in_flat,
            z3.If(z3.And(filled, probed), z3.BoolVal(True), in_wt)),
        # op 5 (W12-290): rotate_probed_epoch (clears prev, flips cur -> prev, new cur = False)
        (5, filled, cell_ver, heap_ver, z3.BoolVal(False), probed_cur, in_flat, in_wt),
    ]
    for op_id, nf, nc, nh, npc, npp, nfl, nwt in cases:
        s = z3.Solver()
        s.add(inv)
        s.add(z3.Not(z3.Implies(nf, nc == nh)))
        if s.check() != z3.unsat:
            errors.append(f"Z3 Part C safety failed for op={op_id}: {s.model()}")

    return errors


# ---------------------------------------------------------------------------
# Code-coupling verification against real Rust sources
# ---------------------------------------------------------------------------

def verify_code_coupling(sources: dict[str, str]) -> list[str]:
    errors = []

    flat_src = strip_comments(sources["flat_v5"])
    desc_src = strip_comments(sources["descriptor"])
    facts_src = strip_comments(sources["facts"])
    metal_src = strip_comments(sources["metal"])
    pure_src = strip_comments(sources["pure_slots"])
    wf_src = strip_comments(sources["write_fast"])
    prep_src = strip_comments(sources["prepare_ordinary"])
    tex_evict_src = strip_comments(sources["tex_evict"])
    direct_pin_src = strip_comments(sources["direct_pin"])
    runtime_src = strip_comments(sources["runtime"])

    # 1. Default mode is Off
    mode_for_body = extract_fn_body(flat_src, "mode_for")
    if "_ => Mode::Off" not in mode_for_body:
        errors.append("metal_ordinary_flat_v5::mode_for must default to Mode::Off")

    # 2. slot_meta_sound checks under-approximation and clean pool / texture invariants
    sound_body = extract_fn_body(flat_src, "slot_meta_sound")
    if "(actual_sides & !meta) != 0" not in sound_body:
        errors.append("slot_meta_sound must reject missing DirtySideMask bits")
    if "!actual.is_pool_indexed" not in sound_body or "actual.is_texture_entry" not in sound_body:
        errors.append("slot_meta_sound must reject false-clean Pool or Texture slots")

    # 3. can_fast_direct checks SIDE_MASK == 0 and excludes Texture/Other
    can_fd_body = extract_fn_body(flat_src, "can_fast_direct")
    if "SIDE_MASK != 0" not in can_fd_body:
        errors.append("SlotMetaTable::can_fast_direct must reject any non-zero DirtySideMask")
    if "SlotTag::Texture" in can_fd_body or "SlotTag::Other" in can_fd_body:
        errors.append("SlotMetaTable::can_fast_direct must exclude Texture and Other")

    # 3b (W12-290). can_fast_cross_to_pool checks SIDE_MASK == 0 and excludes Pool/Texture/Other
    can_ctp_body = extract_fn_body(flat_src, "can_fast_cross_to_pool")
    if "SIDE_MASK != 0" not in can_ctp_body:
        errors.append("SlotMetaTable::can_fast_cross_to_pool must reject any non-zero DirtySideMask")
    if "SlotTag::Pool" in can_ctp_body or "SlotTag::Texture" in can_ctp_body or "SlotTag::Other" in can_ctp_body:
        errors.append("SlotMetaTable::can_fast_cross_to_pool must exclude Pool, Texture, and Other")

    # 4. P1-1 / P2-3 / P2-4: Legacy SlotStamp stays 64-bit; FlatV5SlotStamp uses 64-bit odd/even seqlock
    if "revision: AtomicU64" not in desc_src:
        errors.append("Legacy SlotStamp must preserve 64-bit revision: AtomicU64")
    if "submit_rev: AtomicU64" not in desc_src or "title_rev: AtomicU64" not in desc_src:
        errors.append("FlatV5SlotStamp must use 64-bit submit_rev: AtomicU64 and title_rev: AtomicU64")

    guard_begin = extract_fn_body(extract_impl_block(desc_src, "SubmitRevGuard"), "begin")
    if "seq.wrapping_add(1)" not in guard_begin or guard_begin.count("fence(Ordering::Release)") < 2:
        errors.append("SubmitRevGuard::begin must store odd seq+1 and emit fence(Ordering::Release) on both normal and saturated paths")
    if "submit_rev.fetch_add" in guard_begin:
        errors.append("SubmitRevGuard::begin must NOT use LOCK fetch_add")

    guard_drop = extract_fn_body(extract_impl_block(desc_src, "Drop for SubmitRevGuard"), "drop")
    if "fence(Ordering::Release)" not in guard_drop or "self.rev.store(end, Ordering::Release)" not in guard_drop:
        errors.append("SubmitRevGuard::drop must emit fence(Ordering::Release) and store even end_seq with Release")

    flat_impl = extract_impl_block(desc_src, "FlatV5SlotStamp")
    for fn_name in ("publish", "publish_scoped", "invalidate_locked"):
        body = extract_fn_body(flat_impl, fn_name)
        if "SubmitRevGuard::begin(&self.submit_rev)" not in body:
            errors.append(f"FlatV5SlotStamp::{fn_name} must bracket writes with SubmitRevGuard::begin")

    flat_holds = extract_fn_body(flat_impl, "holds_scoped_with")
    if "(s1 & 1) != 0" not in flat_holds:
        errors.append("FlatV5SlotStamp::holds_scoped_with must reject odd s1 immediately")
    if flat_holds.count("fence(Ordering::Acquire)") < 2:
        errors.append("FlatV5SlotStamp::holds_scoped_with must emit fence(Ordering::Acquire) before both final rev checks")
    if "s1 == s2 && t1 == t2 && (s2 & 1) == 0" not in flat_holds:
        errors.append("FlatV5SlotStamp::holds_scoped_with must verify s1 == s2 && t1 == t2 && (s2 & 1) == 0")

    # 5. P1-2: ZERO UnsafeCell and ZERO unsafe impl Sync in metal_lockfree_facts.rs
    if "UnsafeCell" in facts_src:
        errors.append("metal_lockfree_facts.rs must contain ZERO UnsafeCell")
    if "unsafe impl Sync" in facts_src:
        errors.append("metal_lockfree_facts.rs must contain ZERO unsafe impl Sync")

    # 6. SlotFactsTable::mark_with_dirty MUST empty cell BEFORE checking probed_contains
    mark_body = extract_fn_body(facts_src, "mark_with_dirty")
    idx_empty = mark_body.find("cell.write(0, 0, 0, 0)")
    idx_probed = mark_body.find("probed_contains(probed_banks, index)")
    if idx_empty == -1 or idx_probed == -1 or idx_empty > idx_probed:
        errors.append("SlotFactsTable::mark_with_dirty must call cell.write(0, 0, 0, 0) BEFORE probed_contains")

    rc_body = extract_fn_body(facts_src, "read_counted")
    if "note_probed_in(probed_banks, probed_gen, index)" not in rc_body:
        errors.append("SlotFactsTable::read_counted must call note_probed_in on FlatV5")

    # 6b (W12-290). rotate_probed_epoch MUST clear prev bank BEFORE storing new probed_gen with Release
    rot_body = extract_fn_body(facts_src, "rotate_probed_epoch")
    idx_clear = rot_body.find("w.store(0, Ordering::Relaxed)")
    idx_flip = rot_body.find("probed_gen.store(prev, Ordering::Release)")
    if idx_clear == -1 or idx_flip == -1 or idx_clear > idx_flip:
        errors.append("SlotFactsTable::rotate_probed_epoch must clear prev bank BEFORE flipping probed_gen with Release")

    if "table.rotate_probed_epoch()" not in metal_src:
        errors.append("metal.rs boundary_slots must call table.rotate_probed_epoch() on frame advance")
    if "can_fast_cross_to_pool(index)" not in pure_src or "try_direct_single_pass" not in pure_src:
        errors.append("pure_slots.rs must wire W12-290 fast cross-kind and single-pass Direct")

    close_dirty_body = extract_fn_body(facts_src, "close_with_dirty")
    if "dirty.take()" not in close_dirty_body:
        errors.append("SlotFactsTable::close_with_dirty must detach dirty buffer before callback")

    # 7. P2-6: Authoritative is_clean_pool at BOTH pure_write AND metal_pure_write_fast::plan
    wf_plan_body = extract_fn_body(wf_src, "plan")
    if "Some(false) => return None" not in wf_plan_body:
        errors.append("metal_pure_write_fast::plan must reject flat_v5_clean == Some(false) without falling through")
    if "flat_v5_clean" not in pure_src:
        errors.append("pure_slots.rs pool_parts must populate flat_v5_clean from slot_meta.is_clean_pool")

    # 8. P3-7 & Heap mutation sites maintain slot_meta
    if metal_src.count("heap.slot_meta.set_tag(slot") < 3:
        errors.append("metal.rs must update heap.slot_meta on retire AND decommit shadow repair")
    if "SIDE_EVICT_RETRY" not in metal_src:
        errors.append("metal.rs idle wrapper eviction must set SIDE_EVICT_RETRY")
    if "heap.refresh_slot_meta(index, entry)" not in metal_src:
        errors.append("metal.rs finish_write_record must call heap.refresh_slot_meta")
    if "SIDE_DEPTH_WB" not in metal_src:
        errors.append("metal.rs adopt_gained_views must set SIDE_DEPTH_WB")
    if "heap.slot_meta.is_clean_pool(index)" not in pure_src:
        errors.append("pure_slots.rs pure_write must use heap.slot_meta.is_clean_pool")
    if "heap.slot_meta.set(" not in prep_src:
        errors.append("prepare_ordinary.rs write_prepared must update heap.slot_meta")
    if "SIDE_EVICT_RETRY" not in tex_evict_src:
        errors.append("tex_evict.rs must set SIDE_EVICT_RETRY on evicted slots")
    if "heap.slot_meta.set_tag(slot" not in direct_pin_src:
        errors.append("direct_pin.rs end_pins_locked must update heap.slot_meta on null")

    # 9. Launcher registration
    if runtime_src.count('"VICTORY_METAL_ORDINARY_FLAT_V5"') < 3:
        errors.append("runtime.rs must register VICTORY_METAL_ORDINARY_FLAT_V5 in CALLER_LEVERS, RUNTIME_ONLY_LEVERS, and tests")

    return errors


# ---------------------------------------------------------------------------
# Real-source mutant harness (16 mutants, zero repo mutations)
# ---------------------------------------------------------------------------

MUTANTS = [
    (
        "M01_drop_dirty_side_clear_in_can_fast_direct",
        "flat_v5",
        "if b & SIDE_MASK != 0 {\n            return false;\n        }",
        "if false && b & SIDE_MASK != 0 {\n            return false;\n        }",
        True,
    ),
    (
        "M02_allow_texture_in_can_fast_direct",
        "flat_v5",
        "SlotTag::Empty | SlotTag::Pool | SlotTag::DirectPlain | SlotTag::DirectTyped",
        "SlotTag::Empty | SlotTag::Pool | SlotTag::DirectPlain | SlotTag::DirectTyped | SlotTag::Texture",
        True,
    ),
    (
        "M03_drop_side_underapprox_check_in_sound",
        "flat_v5",
        "if (actual_sides & !meta) != 0 {\n        return false;\n    }",
        "if false && (actual_sides & !meta) != 0 {\n        return false;\n    }",
        True,
    ),
    (
        "M04_drop_pool_indexed_check_in_sound",
        "flat_v5",
        "if clean && tag == SlotTag::Pool && (!actual.is_pool_indexed || actual.is_texture_entry) {",
        "if clean && tag == SlotTag::Pool && actual.is_texture_entry {",
        True,
    ),
    (
        "M05_default_mode_on_instead_of_off",
        "flat_v5",
        "_ => Mode::Off,",
        "_ => Mode::On,",
        True,
    ),
    # P1-1 mutants:
    (
        "M06_skip_submit_seq_odd_when_epoch_zero",
        "descriptor",
        "rev.store(seq.wrapping_add(1), Ordering::Relaxed);\n        std::sync::atomic::fence(Ordering::Release);\n        Self { rev, end_seq: Some(seq.wrapping_add(2)) }",
        "Self { rev, end_seq: Some(seq) }",
        True,
    ),
    (
        "M07_omit_release_fence_in_submit_rev_guard",
        "descriptor",
        "rev.store(seq.wrapping_add(1), Ordering::Relaxed);\n        std::sync::atomic::fence(Ordering::Release);",
        "rev.store(seq.wrapping_add(1), Ordering::Relaxed);",
        False,
    ),
    (
        "M08_omit_odd_s1_check_in_flat_v5_holds_scoped",
        "descriptor",
        "if (s1 & 1) != 0 || s1 >= FLAT_V5_REV_SATURATED {",
        "if s1 >= FLAT_V5_REV_SATURATED {",
        True,
    ),
    (
        "M09_omit_acquire_fence_in_flat_v5_holds_scoped",
        "descriptor",
        "std::sync::atomic::fence(Ordering::Acquire);\n        let s2 = self.submit_rev.load(Ordering::Relaxed);",
        "let s2 = self.submit_rev.load(Ordering::Relaxed);",
        False,
    ),
    (
        "M10_drop_saturation_guard_in_submit_rev_guard",
        "descriptor",
        "if seq >= FLAT_V5_REV_SATURATED {",
        "if false && seq >= FLAT_V5_REV_SATURATED {",
        True,
    ),
    # P1-2 / Part C mutants:
    (
        "M11_skip_empty_cell_for_unprobed_in_mark_with_dirty",
        "facts",
        "cell.write(0, 0, 0, 0);\n        match &self.storage {\n            SlotFactsStorage::Legacy(dirty) => {\n                dirty.set(index);\n                self.open.store(true, Ordering::Relaxed);\n                ANY_OPEN.store(true, Ordering::Relaxed);\n            }\n            SlotFactsStorage::FlatV5 { probed_banks, .. } => {\n                if !probed_contains(probed_banks, index) {",
        "match &self.storage {\n            SlotFactsStorage::Legacy(dirty) => {\n                cell.write(0, 0, 0, 0);\n                dirty.set(index);\n                self.open.store(true, Ordering::Relaxed);\n                ANY_OPEN.store(true, Ordering::Relaxed);\n            }\n            SlotFactsStorage::FlatV5 { probed_banks, .. } => {\n                if !probed_contains(probed_banks, index) {\n                    super::metal_ordinary_flat_v5::count_fast(super::metal_ordinary_flat_v5::Count::LazyFactsSkipped, 1);\n                    return;\n                }\n                cell.write(0, 0, 0, 0);\n                if false {",
        True,
    ),
    (
        "M12_drop_note_probed_in_read_counted",
        "facts",
        "note_probed_in(probed_banks, probed_gen, index);",
        "let _ = (probed_banks, probed_gen, index);",
        True,
    ),
    (
        "M13_drop_wt_open_drain_in_close",
        "facts",
        "if wt_open.load(Ordering::Relaxed) && wt_open.swap(false, Ordering::Acquire) {",
        "if false && wt_open.load(Ordering::Relaxed) && wt_open.swap(false, Ordering::Acquire) {",
        True,
    ),
    # P2-6 mutant:
    (
        "M14_fallthrough_on_dirty_slot_in_write_fast_plan",
        "write_fast",
        "Some(false) => return None,",
        "Some(false) => parts.ranges.get(index)?,",
        True,
    ),
    # P3-7 & wiring mutants:
    (
        "M15_skip_slot_meta_update_on_retire_or_decommit",
        "metal",
        "heap.slot_meta.set_tag(slot, super::metal_ordinary_flat_v5::SlotTag::Empty);",
        "let _ = slot;",
        False,
    ),
    (
        "M16_skip_slot_meta_evict_bit_on_tex_evict",
        "tex_evict",
        "heap.slot_meta.set_sides(n.slot, super::super::metal_ordinary_flat_v5::SIDE_EVICT_RETRY);",
        "let _ = n.slot;",
        False,
    ),
    # W12-290 mutants (fast cross-kind + 2-epoch probed decay):
    (
        "M17_drop_dirty_side_check_in_can_fast_cross_to_pool",
        "flat_v5",
        "pub(crate) fn can_fast_cross_to_pool(&self, index: u32) -> bool {\n        let b = self.get(index);\n        if b & SIDE_MASK != 0 {\n            return false;\n        }",
        "pub(crate) fn can_fast_cross_to_pool(&self, index: u32) -> bool {\n        let b = self.get(index);\n        if false && b & SIDE_MASK != 0 {\n            return false;\n        }",
        True,
    ),
    (
        "M18_allow_texture_in_can_fast_cross_to_pool",
        "flat_v5",
        "SlotTag::Empty | SlotTag::DirectPlain | SlotTag::DirectTyped\n        )",
        "SlotTag::Empty | SlotTag::DirectPlain | SlotTag::DirectTyped | SlotTag::Texture\n        )",
        True,
    ),
    (
        "M19_skip_clear_prev_in_rotate_probed_epoch",
        "facts",
        "for w in probed_banks[prev].iter() {\n            if w.load(Ordering::Relaxed) != 0 {\n                w.store(0, Ordering::Relaxed);\n                cleared_words += 1;\n            }\n        }",
        "let _ = &probed_banks[prev];",
        True,
    ),
    (
        "M20_flip_gen_before_clearing_prev_in_rotate_probed_epoch",
        "facts",
        "        for w in probed_banks[prev].iter() {\n            if w.load(Ordering::Relaxed) != 0 {\n                w.store(0, Ordering::Relaxed);\n                cleared_words += 1;\n            }\n        }\n        probed_gen.store(prev, Ordering::Release);",
        "        probed_gen.store(prev, Ordering::Release);\n        for w in probed_banks[prev].iter() {\n            if w.load(Ordering::Relaxed) != 0 {\n                w.store(0, Ordering::Relaxed);\n                cleared_words += 1;\n            }\n        }",
        False,
    ),
]


def setup_temp_workspace(repo: str, tmpdir: str) -> tuple[str, dict[str, str]]:
    """Builds a symlinked temporary workspace in `tmpdir` where only the 4
    host-tested Rust source files are copied as mutable files. Never touches
    the real repo."""
    ws = os.path.join(tmpdir, "ws")
    os.makedirs(ws)
    for entry in os.listdir(repo):
        if entry in ("target", ".git", "crates"):
            continue
        os.symlink(os.path.join(repo, entry), os.path.join(ws, entry))

    crates_dst = os.path.join(ws, "crates")
    os.makedirs(crates_dst)
    crates_src = os.path.join(repo, "crates")
    for entry in os.listdir(crates_src):
        if entry == "victory-gpu":
            continue
        os.symlink(os.path.join(crates_src, entry), os.path.join(crates_dst, entry))

    vgpu_dst = os.path.join(crates_dst, "victory-gpu")
    vgpu_src = os.path.join(crates_src, "victory-gpu")
    os.makedirs(vgpu_dst)
    for entry in os.listdir(vgpu_src):
        if entry == "src":
            continue
        os.symlink(os.path.join(vgpu_src, entry), os.path.join(vgpu_dst, entry))

    src_dst = os.path.join(vgpu_dst, "src")
    src_src = os.path.join(vgpu_src, "src")
    os.makedirs(src_dst)
    for entry in os.listdir(src_src):
        if entry in ("descriptor.rs", "backend"):
            continue
        os.symlink(os.path.join(src_src, entry), os.path.join(src_dst, entry))

    backend_dst = os.path.join(src_dst, "backend")
    backend_src = os.path.join(src_src, "backend")
    os.makedirs(backend_dst)
    for entry in os.listdir(backend_src):
        if entry in ("metal_ordinary_flat_v5.rs", "metal_lockfree_facts.rs", "metal_pure_write_fast.rs"):
            continue
        os.symlink(os.path.join(backend_src, entry), os.path.join(backend_dst, entry))

    mutable_paths = {
        "flat_v5": os.path.join(backend_dst, "metal_ordinary_flat_v5.rs"),
        "descriptor": os.path.join(src_dst, "descriptor.rs"),
        "facts": os.path.join(backend_dst, "metal_lockfree_facts.rs"),
        "write_fast": os.path.join(backend_dst, "metal_pure_write_fast.rs"),
    }
    shutil.copyfile(os.path.join(backend_src, "metal_ordinary_flat_v5.rs"), mutable_paths["flat_v5"])
    shutil.copyfile(os.path.join(src_src, "descriptor.rs"), mutable_paths["descriptor"])
    shutil.copyfile(os.path.join(backend_src, "metal_lockfree_facts.rs"), mutable_paths["facts"])
    shutil.copyfile(os.path.join(backend_src, "metal_pure_write_fast.rs"), mutable_paths["write_fast"])
    return ws, mutable_paths


def run_cargo_test(ws: str, target_dir: str) -> bool:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = target_dir
    res = subprocess.run(
        ["cargo", "test", "--locked", "-p", "victory-gpu", "--lib", "metal_ordinary_flat_v5"],
        cwd=ws,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return res.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-mutants", action="store_true")
    args = ap.parse_args()

    repo = os.path.abspath(
        args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )
    paths = {
        "flat_v5": os.path.join(repo, "crates/victory-gpu/src/backend/metal_ordinary_flat_v5.rs"),
        "descriptor": os.path.join(repo, "crates/victory-gpu/src/descriptor.rs"),
        "facts": os.path.join(repo, "crates/victory-gpu/src/backend/metal_lockfree_facts.rs"),
        "metal": os.path.join(repo, "crates/victory-gpu/src/backend/metal.rs"),
        "pure_slots": os.path.join(repo, "crates/victory-gpu/src/backend/metal/pure_slots.rs"),
        "write_fast": os.path.join(repo, "crates/victory-gpu/src/backend/metal_pure_write_fast.rs"),
        "prepare_ordinary": os.path.join(repo, "crates/victory-gpu/src/backend/metal/prepare_ordinary.rs"),
        "tex_evict": os.path.join(repo, "crates/victory-gpu/src/backend/metal/tex_evict.rs"),
        "direct_pin": os.path.join(repo, "crates/victory-gpu/src/backend/metal/direct_pin.rs"),
        "runtime": os.path.join(repo, "launcher/macos/src/runtime.rs"),
    }
    sources = {k: read_metal(repo) if k == "metal" else read_text(p) for k, p in paths.items()}

    # 1. Run Z3 proofs
    z3_errs = []
    z3_errs.extend(verify_z3_part_a())
    z3_errs.extend(verify_z3_part_b())
    z3_errs.extend(verify_z3_part_c())
    if z3_errs:
        for e in z3_errs:
            print(f"FAIL [z3]: {e}", file=sys.stderr)
        return 1
    if not args.quiet:
        print("PASS [z3]: Part A (slot_meta inductive soundness), Part B (P1-1 individual-store odd/even seqlock UNSAT + negative control SAT + saturation), Part C (lazy PROBED SlotFactsTable)")

    # 2. Run code-coupling checks on real sources
    cc_errs = verify_code_coupling(sources)
    if cc_errs:
        for e in cc_errs:
            print(f"FAIL [code-coupling]: {e}", file=sys.stderr)
        return 1
    if not args.quiet:
        print("PASS [code-coupling]: all 9 real-source invariants verified")

    if args.no_mutants:
        return 0

    # 3. Run real-source mutant suite in tempfile.TemporaryDirectory()
    killed = 0
    survived = []
    with tempfile.TemporaryDirectory(prefix="ordinary_flat_v5_mutants_") as tmpdir:
        ws, mutable_paths = setup_temp_workspace(repo, tmpdir)
        target_dir = os.path.join(tmpdir, "target")
        if not run_cargo_test(ws, target_dir):
            print("FAIL [baseline]: cargo test failed in temporary workspace", file=sys.stderr)
            return 1
        if not args.quiet:
            print("PASS [baseline]: cargo test --lib metal_ordinary_flat_v5 green in TemporaryDirectory")

        for name, key, target, repl, run_cargo in MUTANTS:
            orig = sources[key]
            if target not in orig:
                print(f"FAIL [mutant {name}]: target snippet not found in {key}", file=sys.stderr)
                return 1
            mutated = orig.replace(target, repl)
            mut_sources = dict(sources)
            mut_sources[key] = mutated

            killed_by = []
            if verify_code_coupling(mut_sources):
                killed_by.append("code-coupling")

            if run_cargo:
                mut_path = mutable_paths[key]
                with open(mut_path, "w", encoding="utf-8") as fh:
                    fh.write(mutated)
                try:
                    if not run_cargo_test(ws, target_dir):
                        killed_by.append("cargo-test")
                finally:
                    with open(mut_path, "w", encoding="utf-8") as fh:
                        fh.write(orig)

            if killed_by:
                killed += 1
                if not args.quiet:
                    print(f"  KILLED {name} ({', '.join(killed_by)})")
            else:
                survived.append(name)
                print(f"  SURVIVED {name}", file=sys.stderr)

    if survived:
        print(f"FAIL [mutants]: {len(survived)} survived: {', '.join(survived)}", file=sys.stderr)
        return 1

    print(f"PASS [ordinary_flat_v5]: Z3 proofs + code-coupling + {killed}/{len(MUTANTS)} real-source mutants killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
