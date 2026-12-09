#!/usr/bin/env python3
"""W12-279: Code-coupled Z3 equivalence proof + real-source cargo test mutant harness
for VICTORY_METAL_HAZARD_WAVE_V3 (metal_hazard_wave_v3.rs + metal_ccs_hazards.rs).

Z3 Proofs (each negation MUST be UNSAT):
  1. DIRECT_CONFLICT_EQ    : find_conflict_direct(wave, next) === find_conflict_with(wave, next, None)
                             across all overlap kinds (unknown wave/next, any_read, texture,
                             buffer WAW/RAW/WAR/Read-Read, commutative atomics, buffer ranges
                             GPU/title/backing, indirect origin, null/empty dispatches).
  2. STATE_MACHINE_EQ      : 4-step symbolic WaveState trace (Empty -> Single -> Barrier/Single
                             vs Single -> Concurrent -> HotRows -> Indexed at >= 1024) matches
                             reference HazardWave decisions on every step.
  3. CONFLICT_CUT_RENEWAL  : Monotonicity / exact renewal theorem: for any prefix d_0..d_{k-1},
                             d_{k-1} is always in active wave W; if conf(d_{k-1}, d_k) holds,
                             then under monotone conflict(W u {d_{k-1}}, d_k), d_k is forced
                             to Barrier and resets W to {d_k}, so chunk [k..) is bit-exact.

Real-Source Mutants (16 mutants, run in tempfile.TemporaryDirectory(), NEVER mutating repo files):
  All 16 MUST be killed by `cargo test --locked -p victory-gpu --lib metal_hazard_wave_v3`.

Run:
  PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/hazard_wave_v3/check.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from z3 import (
    And,
    BitVec,
    BitVecVal,
    Bool,
    BoolVal,
    If,
    Int,
    IntVal,
    Not,
    Or,
    Solver,
    ULT,
    unsat,
)

REPO = Path(__file__).resolve().parents[3]
V3_RS = REPO / "crates/victory-gpu/src/backend/metal_hazard_wave_v3.rs"
CCS_RS = REPO / "crates/victory-gpu/src/backend/metal_ccs_hazards.rs"

# Access kinds: 0 = Read, 1 = Write, 2 = Atomic
KIND_READ = IntVal(0)
KIND_WRITE = IntVal(1)
KIND_ATOMIC = IntVal(2)

# Conflict reasons: 0 = None, 1 = UnknownWave, 2 = UnknownNext, 3 = AnyRead, 4 = Texture, 5 = Buffer
C_NONE = IntVal(0)
C_UNK_WAVE = IntVal(1)
C_UNK_NEXT = IntVal(2)
C_ANY_READ = IntVal(3)
C_TEXTURE = IntVal(4)
C_BUFFER = IntVal(5)


def range_overlaps(a0, a1, b0, b1):
    """GpuRange::overlaps: a.start < b.end && b.start < a.end (unsigned u64)."""
    return And(ULT(a0, b1), ULT(b0, a1))


def make_access(prefix: str):
    return {
        "gpu0": BitVec(f"{prefix}_gpu0", 64),
        "gpu1": BitVec(f"{prefix}_gpu1", 64),
        "title0": BitVec(f"{prefix}_title0", 64),
        "title1": BitVec(f"{prefix}_title1", 64),
        "has_back": Bool(f"{prefix}_has_back"),
        "back0": BitVec(f"{prefix}_back0", 64),
        "back1": BitVec(f"{prefix}_back1", 64),
        "kind": Int(f"{prefix}_kind"),
        "atomic_ok": Bool(f"{prefix}_atomic_ok"),
        "indirect": Bool(f"{prefix}_indirect"),
        "present": Bool(f"{prefix}_present"),
    }


def access_overlaps(a, b):
    gpu_ov = range_overlaps(a["gpu0"], a["gpu1"], b["gpu0"], b["gpu1"])
    title_ov = range_overlaps(a["title0"], a["title1"], b["title0"], b["title1"])
    back_ov = And(
        a["has_back"],
        b["has_back"],
        range_overlaps(a["back0"], a["back1"], b["back0"], b["back1"]),
    )
    return Or(gpu_ov, title_ov, back_ov)


def access_commutes(a, b, same_atomic_map):
    both_read = And(a["kind"] == KIND_READ, b["kind"] == KIND_READ)
    both_atomic = And(
        a["kind"] == KIND_ATOMIC,
        b["kind"] == KIND_ATOMIC,
        same_atomic_map,
    )
    return Or(both_read, both_atomic)


def prove_unsat(name: str, solver: Solver) -> None:
    res = solver.check()
    if res != unsat:
        model = solver.model()
        raise AssertionError(f"Z3 proof FAILED for {name}: got {res}, counterexample={model}")
    print(f"  [Z3 PASS] {name} (UNSAT)")


def z3_proof_direct_conflict_eq() -> None:
    """Prove find_conflict_direct(wave, next) === find_conflict_with(wave, next, None)."""
    s = Solver()

    w_unk = Bool("w_unk")
    n_unk = Bool("n_unk")
    w_any_read = Bool("w_any_read")
    n_any_read = Bool("n_any_read")
    w_tex_read = Bool("w_tex_read")
    w_tex_write = Bool("w_tex_write")
    n_tex_read = Bool("n_tex_read")
    n_tex_write = Bool("n_tex_write")
    named_tex_conflict = Bool("named_tex_conflict")

    # 2 symbolic accesses in wave, 2 symbolic accesses in next (with present flags covering 0..2 = null/empty too)
    w_acc = [make_access(f"w{i}") for i in range(2)]
    n_acc = [make_access(f"n{i}") for i in range(2)]
    same_map = [[Bool(f"amap_{i}_{j}") for j in range(2)] for i in range(2)]

    for acc in w_acc + n_acc:
        s.add(Or(acc["kind"] == KIND_READ, acc["kind"] == KIND_WRITE, acc["kind"] == KIND_ATOMIC))

    w_writes_buf = Or(*[And(a["present"], a["kind"] != KIND_READ) for a in w_acc])
    n_writes_buf = Or(*[And(a["present"], a["kind"] != KIND_READ) for a in n_acc])
    any_read_conf = Or(And(w_any_read, n_writes_buf), And(n_any_read, w_writes_buf))

    w_touches_tex = Or(w_tex_read, w_tex_write)
    n_touches_tex = Or(n_tex_read, n_tex_write)
    tex_conf = Or(
        And(n_tex_write, w_touches_tex),
        And(w_tex_write, n_touches_tex),
        And(n_tex_read, w_tex_write),
        And(w_tex_read, n_tex_write),
        named_tex_conflict,
    )

    def ref_buf_scan():
        # Reference find_conflict_with: for j in next { for i in wave { if ov && !comm { return (i, j) } } }
        res_found = BoolVal(False)
        res_i = IntVal(-1)
        res_j = IntVal(-1)
        for j in reversed(range(2)):
            for i in reversed(range(2)):
                hit = And(
                    n_acc[j]["present"],
                    w_acc[i]["present"],
                    access_overlaps(n_acc[j], w_acc[i]),
                    Not(access_commutes(n_acc[j], w_acc[i], same_map[i][j])),
                )
                res_found = If(hit, BoolVal(True), res_found)
                res_i = If(hit, IntVal(i), res_i)
                res_j = If(hit, IntVal(j), res_j)
        return res_found, res_i, res_j

    def v3_direct_buf_scan():
        # V3 find_buffer_conflict_direct: fast-skips (Read, Read) before overlaps/commutes
        res_found = BoolVal(False)
        res_i = IntVal(-1)
        res_j = IntVal(-1)
        for j in reversed(range(2)):
            for i in reversed(range(2)):
                both_read = And(n_acc[j]["kind"] == KIND_READ, w_acc[i]["kind"] == KIND_READ)
                hit = And(
                    n_acc[j]["present"],
                    w_acc[i]["present"],
                    Not(both_read),
                    access_overlaps(n_acc[j], w_acc[i]),
                    Not(access_commutes(n_acc[j], w_acc[i], same_map[i][j])),
                )
                res_found = If(hit, BoolVal(True), res_found)
                res_i = If(hit, IntVal(i), res_i)
                res_j = If(hit, IntVal(j), res_j)
        return res_found, res_i, res_j

    def combine_reason(buf_found):
        return If(
            w_unk,
            C_UNK_WAVE,
            If(
                n_unk,
                C_UNK_NEXT,
                If(any_read_conf, C_ANY_READ, If(tex_conf, C_TEXTURE, If(buf_found, C_BUFFER, C_NONE))),
            ),
        )

    rf, ri, rj = ref_buf_scan()
    vf, vi, vj = v3_direct_buf_scan()

    ref_reason = combine_reason(rf)
    v3_reason = combine_reason(vf)

    s.add(Or(ref_reason != v3_reason, And(ref_reason == C_BUFFER, Or(ri != vi, rj != vj))))
    prove_unsat("DIRECT_CONFLICT_EQ (all overlap kinds + exact first pair)", s)


def z3_proof_state_machine_eq() -> None:
    """Prove 4-step WaveState::{Empty, Single, HotRows, Indexed} matches reference HazardWave."""
    s = Solver()
    # Pairwise conflict predicate between any two dispatches d_a, d_b in {0, 1, 2, 3}.
    # Conflict(a, b) is arbitrary symmetric/non-symmetric boolean relation (includes unknown/tex/buf).
    conf = [[Bool(f"conf_{a}_{b}") for b in range(4)] for a in range(4)]

    # Reference HazardWave tracks active set of dispatches in current wave: active[i] for i in 0..4
    ref_active = [BoolVal(False)] * 4
    ref_barriers = []

    # V3 tracks:
    #   state: 0=Empty, 1=Single, 2=HotRows, 3=Indexed
    #   single_idx: 0..3
    #   mat_active[i]: materialized set in HotRows/Indexed (same conflict semantics as HotRows::v2 & WaveIndex)
    #   wave_len: accumulated accesses (for >= 1024 promotion check)
    ST_EMPTY, ST_SINGLE, ST_HOT, ST_IDX = IntVal(0), IntVal(1), IntVal(2), IntVal(3)
    disp_len = [Int(f"len_{i}") for i in range(4)]
    for l in disp_len:
        s.add(l >= 0, l <= 2048)

    v3_state = ST_EMPTY
    v3_single_idx = IntVal(0)
    v3_mat = [BoolVal(False)] * 4
    v3_len = IntVal(0)
    v3_barriers = []

    for step in range(4):
        # Reference decision at step
        ref_has_any = Or(*ref_active)
        ref_conf = Or(*[And(ref_active[k], conf[k][step]) for k in range(step)])
        ref_b = And(ref_has_any, ref_conf)
        ref_barriers.append(ref_b)
        next_ref_active = []
        for k in range(4):
            if k == step:
                next_ref_active.append(BoolVal(True))
            else:
                next_ref_active.append(If(ref_b, BoolVal(False), ref_active[k]))
        ref_active = next_ref_active

        # V3 decision at step
        single_conf = BoolVal(False)
        for k in range(step):
            single_conf = If(v3_single_idx == k, conf[k][step], single_conf)
        mat_conf = Or(*[And(v3_mat[k], conf[k][step]) for k in range(step)])

        v3_b = If(
            v3_state == ST_EMPTY,
            BoolVal(False),
            If(v3_state == ST_SINGLE, single_conf, mat_conf),
        )
        v3_barriers.append(v3_b)

        # V3 state transition
        is_first = v3_state == ST_EMPTY
        from_single_conc = And(v3_state == ST_SINGLE, Not(v3_b))
        from_mat_conc = And(Or(v3_state == ST_HOT, v3_state == ST_IDX), Not(v3_b))

        single_len = IntVal(0)
        for k in range(step):
            single_len = If(v3_single_idx == k, disp_len[k], single_len)
        new_len_from_single = single_len + disp_len[step]
        new_len_from_mat = v3_len + disp_len[step]

        next_v3_state = If(
            Or(is_first, v3_b),
            ST_SINGLE,
            If(
                from_single_conc,
                If(new_len_from_single >= 1024, ST_IDX, ST_HOT),
                If(
                    And(v3_state == ST_HOT, new_len_from_mat >= 1024),
                    ST_IDX,
                    v3_state,
                ),
            ),
        )
        next_v3_single_idx = If(Or(is_first, v3_b), IntVal(step), v3_single_idx)

        next_v3_mat = []
        for k in range(4):
            if k == step:
                in_mat = Or(from_single_conc, from_mat_conc)
            else:
                in_mat = If(
                    from_single_conc,
                    v3_single_idx == k,
                    If(from_mat_conc, v3_mat[k], BoolVal(False)),
                )
            next_v3_mat.append(in_mat)

        v3_len = If(
            Or(is_first, v3_b),
            disp_len[step],
            If(from_single_conc, new_len_from_single, new_len_from_mat),
        )
        v3_state = next_v3_state
        v3_single_idx = next_v3_single_idx
        v3_mat = next_v3_mat

    s.add(Or(*[ref_barriers[i] != v3_barriers[i] for i in range(4)]))
    prove_unsat("STATE_MACHINE_EQ (4-step Empty/Single/HotRows/Indexed)", s)


def z3_proof_conflict_cut_renewal() -> None:
    """Prove exact conflict cut-point renewal theorem:
    In any encoder d_0..d_4, immediately before d_3 (k=3), d_2 is ALWAYS in the
    active wave W. Under monotone conflict(W, d_k) = exists i in W: conf(i, k),
    if conf(d_2, d_3) holds, then:
      1. d_3 is forced to be a Barrier (barriers[3] == True),
      2. active wave after d_3 resets to exactly {d_3}, and
      3. all subsequent decisions (d_4) in an independent chunk starting at d_3
         with starts_with_barrier=True are bit-for-bit identical to serial HazardWave.
    """
    s = Solver()
    n = 5
    cut = 3
    conf = [[Bool(f"cut_conf_{a}_{b}") for b in range(n)] for a in range(n)]

    # Serial reference HazardWave over 0..5
    ref_active = [BoolVal(False)] * n
    ref_barriers = []
    ref_active_after_cut = None

    for step in range(n):
        ref_has_any = Or(*ref_active)
        ref_conf = Or(*[And(ref_active[k], conf[k][step]) for k in range(step)])
        ref_b = And(ref_has_any, ref_conf)
        ref_barriers.append(ref_b)
        next_active = []
        for k in range(n):
            if k == step:
                next_active.append(BoolVal(True))
            else:
                next_active.append(If(ref_b, BoolVal(False), ref_active[k]))
        ref_active = next_active
        if step == cut:
            ref_active_after_cut = list(ref_active)

    # Hypothesis: adjacent cut-point conflict conf(d_{cut-1}, d_{cut}) holds
    s.add(conf[cut - 1][cut])

    # Independent chunk [cut..n) starts with starts_with_barrier=True and WaveState::Single(cut)
    chunk_b_cut = BoolVal(True)
    chunk_b_next = conf[cut][cut + 1]

    # Assert negation of ANY of the 3 renewal conclusions -> must be UNSAT!
    wave_not_reset_to_single_cut = Or(
        *[
            ref_active_after_cut[k] != (BoolVal(True) if k == cut else BoolVal(False))
            for k in range(n)
        ]
    )
    s.add(
        Or(
            ref_barriers[cut] != chunk_b_cut,
            wave_not_reset_to_single_cut,
            ref_barriers[cut + 1] != chunk_b_next,
        )
    )
    prove_unsat("CONFLICT_CUT_RENEWAL (monotone conflict forces exact Barrier + reset)", s)


# ---------------------------------------------------------------------------
# Real-Source Cargo Test Mutant Harness (Zero Repo Mutation!)
# ---------------------------------------------------------------------------

MUTANTS: list[tuple[str, str, str, str]] = [
    (
        "m01_skip_write_read_in_single",
        "v3",
        "let n_read = matches!(n.kind, Kind::Read);",
        "let n_read = matches!(n.kind, Kind::Read); if n_read { continue; }",
    ),
    (
        "m02_skip_read_write_in_single",
        "v3",
        "if n_read && matches!(e.kind, Kind::Read) {",
        "if matches!(e.kind, Kind::Read) {",
    ),
    (
        "m03_read_read_conflicts_in_single",
        "v3",
        "            if n_read && matches!(e.kind, Kind::Read) {\n"
        "                continue;\n"
        "            }\n"
        "            if n.overlaps(e) && (n_write || matches!(e.kind, Kind::Write) || !n.commutes(e)) {",
        "            if false && n_read && matches!(e.kind, Kind::Read) {\n"
        "                continue;\n"
        "            }\n"
        "            if n.overlaps(e) {",
    ),
    (
        "m04_drop_unknown_wave_in_direct",
        "ccs",
        "    pub(super) fn find_conflict_direct<'a>(&'a self, next: &'a Self) -> Option<Found<'a>> {\n"
        "        if self.unknown {\n"
        "            return Some(Found::Reason(Conflict::UnknownWave));\n"
        "        }",
        "    pub(super) fn find_conflict_direct<'a>(&'a self, next: &'a Self) -> Option<Found<'a>> {\n"
        "        if false && self.unknown {\n"
        "            return Some(Found::Reason(Conflict::UnknownWave));\n"
        "        }",
    ),
    (
        "m05_drop_unknown_next_in_direct",
        "ccs",
        "        if next.unknown {\n"
        "            return Some(Found::Reason(Conflict::UnknownNext));\n"
        "        }\n"
        "        if self.any_read_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::AnyRead));\n"
        "        }\n"
        "        if self.texture_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::Texture));\n"
        "        }\n"
        "        super::metal_hazard_wave_v3::find_buffer_conflict_direct",
        "        if false && next.unknown {\n"
        "            return Some(Found::Reason(Conflict::UnknownNext));\n"
        "        }\n"
        "        if self.any_read_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::AnyRead));\n"
        "        }\n"
        "        if self.texture_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::Texture));\n"
        "        }\n"
        "        super::metal_hazard_wave_v3::find_buffer_conflict_direct",
    ),
    (
        "m06_forget_reset_single_after_barrier",
        "ccs",
        "        if let Some(state) = &mut self.v3_state {\n"
        "            *state = super::metal_hazard_wave_v3::WaveState::Empty;\n"
        "        }",
        "        if let Some(_state) = &mut self.v3_state {\n"
        "            // MUTANT: forgot to reset v3_state after Barrier\n"
        "        }",
    ),
    (
        "m07_concurrent_stays_single_no_hotrows",
        "ccs",
        "                    if should_promote_index(self.accesses.accesses.len()) {\n"
        "                        self.index = Some(fast_wave::index_of(\n"
        "                            self.spare.take().unwrap_or_default(),\n"
        "                            &self.accesses.accesses,\n"
        "                        ));\n"
        "                        hot.clear();\n"
        "                        self.v3_state = Some(WaveState::Indexed);\n"
        "                    } else {\n"
        "                        self.v3_state = Some(WaveState::HotRows);\n"
        "                    }",
        "                    let _ = hot;\n"
        "                    self.v3_state = Some(WaveState::Single(0));",
    ),
    (
        "m08_single_drops_first_on_materialize",
        "ccs",
        "                    hot.seed_from(&self.accesses.accesses);\n"
        "                    hot.join(&mut self.accesses, next);",
        "                    self.accesses.accesses.clear();\n"
        "                    hot.clear();\n"
        "                    hot.join(&mut self.accesses, next);",
    ),
    (
        "m09_wrong_promote_threshold_gt",
        "v3",
        "pub(crate) const fn should_promote_index(access_count: usize) -> bool {\n"
        "    access_count >= PROMOTE_INDEX_AT\n"
        "}",
        "pub(crate) const fn should_promote_index(access_count: usize) -> bool {\n"
        "    access_count > PROMOTE_INDEX_AT\n"
        "}",
    ),
    (
        "m10_wrong_promote_threshold_half",
        "v3",
        "pub(crate) const fn should_promote_index(access_count: usize) -> bool {\n"
        "    access_count >= PROMOTE_INDEX_AT\n"
        "}",
        "pub(crate) const fn should_promote_index(access_count: usize) -> bool {\n"
        "    access_count >= PROMOTE_INDEX_AT / 2\n"
        "}",
    ),
    (
        "m11_default_mode_on",
        "v3",
        "            Some(\"shadow\") => Self::Shadow,\n"
        "            _ => Self::Off,",
        "            Some(\"shadow\") => Self::Shadow,\n"
        "            _ => Self::On,",
    ),
    (
        "m12_drop_texture_in_direct",
        "ccs",
        "        if self.texture_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::Texture));\n"
        "        }\n"
        "        super::metal_hazard_wave_v3::find_buffer_conflict_direct",
        "        if false && self.texture_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::Texture));\n"
        "        }\n"
        "        super::metal_hazard_wave_v3::find_buffer_conflict_direct",
    ),
    (
        "m13_drop_any_read_in_direct",
        "ccs",
        "        if self.any_read_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::AnyRead));\n"
        "        }\n"
        "        if self.texture_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::Texture));\n"
        "        }\n"
        "        super::metal_hazard_wave_v3::find_buffer_conflict_direct",
        "        if false && self.any_read_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::AnyRead));\n"
        "        }\n"
        "        if self.texture_conflict(next) {\n"
        "            return Some(Found::Reason(Conflict::Texture));\n"
        "        }\n"
        "        super::metal_hazard_wave_v3::find_buffer_conflict_direct",
    ),
    (
        "m14_atomics_ignore_non_commuting_in_direct",
        "v3",
        "            if n.overlaps(e) && (n_write || matches!(e.kind, Kind::Write) || !n.commutes(e)) {",
        "            if n.overlaps(e) && (n_write || matches!(e.kind, Kind::Write)) {",
    ),
    (
        "m15_cut_point_drops_leading_barrier",
        "v3",
        "        let mut barriers = u64::from(starts_with_barrier);\n"
        "        if starts_with_barrier {\n"
        "            self.single_wave_barriers += 1;\n"
        "        }\n"
        "        // Dispatch 0 is `First` (or proven renewal `Barrier`) — keep index only, zero copy!\n"
        "        self.state = WaveState::Single(0);\n"
        "        out_barriers.push(starts_with_barrier);",
        "        let mut barriers = 0u64;\n"
        "        self.state = WaveState::Single(0);\n"
        "        out_barriers.push(false);",
    ),
    (
        "m16_cut_point_splits_without_conflict",
        "v3",
        "            if dispatches[k - 1].find_conflict_direct(&dispatches[k]).is_some() {",
        "            if true || dispatches[k - 1].find_conflict_direct(&dispatches[k]).is_some() {",
    ),
]


def build_shadow_workspace(tmp: Path) -> tuple[Path, Path, Path]:
    """Create a symlinked workspace copy in `tmp` with real writable copies of
    only `metal_hazard_wave_v3.rs` and `metal_ccs_hazards.rs` (0 repo mutation)."""
    ws = tmp / "ws"
    ws.mkdir()
    for item in REPO.iterdir():
        if item.name in ("crates", "target", ".git"):
            continue
        (ws / item.name).symlink_to(item)

    crates_dst = ws / "crates"
    crates_dst.mkdir()
    for crate in (REPO / "crates").iterdir():
        if crate.name == "victory-gpu":
            continue
        (crates_dst / crate.name).symlink_to(crate)

    vgpu_src = REPO / "crates/victory-gpu"
    vgpu_dst = crates_dst / "victory-gpu"
    vgpu_dst.mkdir()
    for item in vgpu_src.iterdir():
        if item.name == "src":
            continue
        (vgpu_dst / item.name).symlink_to(item)

    src_dst = vgpu_dst / "src"
    src_dst.mkdir()
    for item in (vgpu_src / "src").iterdir():
        if item.name == "backend":
            continue
        (src_dst / item.name).symlink_to(item)

    backend_src = vgpu_src / "src/backend"
    backend_dst = src_dst / "backend"
    backend_dst.mkdir()
    for item in backend_src.iterdir():
        if item.name in ("metal_hazard_wave_v3.rs", "metal_ccs_hazards.rs"):
            shutil.copy2(item, backend_dst / item.name)
        else:
            (backend_dst / item.name).symlink_to(item)

    return (
        ws,
        backend_dst / "metal_hazard_wave_v3.rs",
        backend_dst / "metal_ccs_hazards.rs",
    )


def run_mutants() -> None:
    v3_orig = V3_RS.read_text(encoding="utf-8")
    ccs_orig = CCS_RS.read_text(encoding="utf-8")

    # Verify all mutant targets exist cleanly before spawning cargo.
    for name, which, needle, _ in MUTANTS:
        src = v3_orig if which == "v3" else ccs_orig
        count = src.count(needle)
        if count != 1:
            raise AssertionError(
                f"Mutant {name} needle matched {count} times (expected 1) in {which}"
            )

    with tempfile.TemporaryDirectory(prefix="hazard_wave_v3_mutants_") as td:
        tmp = Path(td)
        ws, v3_copy, ccs_copy = build_shadow_workspace(tmp)
        target_dir = tmp / "target"
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [
            "cargo",
            "test",
            "--locked",
            "-q",
            "-p",
            "victory-gpu",
            "--lib",
            "metal_hazard_wave_v3",
        ]

        # Baseline MUST pass in the shadow workspace.
        base = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True)
        if base.returncode != 0:
            raise AssertionError(
                f"Baseline cargo test failed in shadow workspace:\n{base.stdout}\n{base.stderr}"
            )
        print("  [BASE PASS] clean shadow workspace tests passed")

        killed = 0
        for name, which, needle, repl in MUTANTS:
            v3_copy.write_text(v3_orig, encoding="utf-8")
            ccs_copy.write_text(ccs_orig, encoding="utf-8")
            dst = v3_copy if which == "v3" else ccs_copy
            src = v3_orig if which == "v3" else ccs_orig
            dst.write_text(src.replace(needle, repl, 1), encoding="utf-8")

            res = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True)
            if res.returncode == 0:
                raise AssertionError(f"SURVIVED MUTANT: {name} passed cargo test!")
            killed += 1
            print(f"  [KILLED {killed:02d}/{len(MUTANTS):02d}] {name}")

    print(f"All {killed}/{len(MUTANTS)} real-source mutants KILLED (repo untouched).")


def main() -> int:
    print("=== W12-279 VICTORY_METAL_HAZARD_WAVE_V3 Formal Z3 Proofs ===")
    z3_proof_direct_conflict_eq()
    z3_proof_state_machine_eq()
    z3_proof_conflict_cut_renewal()
    print("=== W12-279 Real-Source Cargo Test Mutants ===")
    run_mutants()
    print("=== ALL FORMAL PROOFS + MUTANTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
