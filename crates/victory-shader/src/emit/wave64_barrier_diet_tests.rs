//! Unit tests for `VICTORY_SHADER_WAVE64_BARRIER_DIET` (W12-264).

use crate::fxhash::FxHashSet;

use super::{Mode, deviates_only_idle, no_live_out_scalars, parse, plan, with_mode};
use crate::emit::bitcode::{Attr, Module, Term};
use crate::emit::wave64_tests::{emit_on_wave32, native};
use crate::{ir, structure};

const S_BARRIER: u32 = 0xBF8A_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;
const S_CBRANCH_VCCNZ: u32 = 0xBF87_0000;
const S_CBRANCH_EXECZ: u32 = 0xBF88_0000;
const S_BRANCH: u32 = 0xBF82_0000;

/// Helper: build IR + wide-structured CFG for a 64-thread wave64 compute shader.
fn build_wide(words: &[u32]) -> (crate::native::NativeProgram, ir::Program, structure::Structured, FxHashSet<usize>) {
    let nat = native(words);
    let p = ir::build(&nat.code, nat.wave64, nat.vgprs).expect("ir::build");
    let st0 = structure::structure(&p).expect("structure");
    let wide: FxHashSet<usize> = st0
        .wave_any
        .iter()
        .enumerate()
        .filter_map(|(b, k)| k.is_some().then_some(b))
        .collect();
    let st = structure::structure_wide_with_limit(&p, &wide, st0.limited).expect("structure_wide");
    (nat, p, st, wide)
}

/// Counts `dx.op.barrier` calls in a lowered `HostShader` by checking `region_sync::last_barriers`
/// during `emit_on_wave32`.
fn emit_and_count_barriers(words: &[u32], m: Mode) -> (crate::emit::HostShader, u32) {
    let nat = native(words);
    let p = ir::build(&nat.code, nat.wave64, nat.vgprs).expect("ir::build");
    with_mode(m, || {
        let hs = emit_on_wave32(&nat, &p).expect("emit_on_wave32");
        let b = if m.any() {
            crate::emit::bitcode::region_sync::last_barriers()
        } else {
            // Re-count via census if needed; when off, use `with_mode(sync)` comparison separately.
            0
        };
        (hs, b)
    })
}

fn s_mov_b64_exec_from_s(s: u32) -> u32 {
    0xBEFE_0400 | s
}

fn s_mov_b64_s_from_exec(s: u32) -> u32 {
    0xBE80_047E | (s << 16)
}

fn s_and_saveexec_vcc(s: u32) -> u32 {
    0xBE80_246A | (s << 16)
}

fn sop2(op: u32, dst: u32, src1: u32, src0: u32) -> u32 {
    0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
}

fn v_mbcnt_lo(vdst: u32, mask_op: u32, acc_op: u32) -> [u32; 2] {
    [(0xD4 << 24) | (0x365 << 16) | vdst, (acc_op << 9) | mask_op]
}

fn v_mbcnt_hi(vdst: u32, mask_op: u32, vsrc: u32) -> [u32; 2] {
    [(0xD4 << 24) | (0x366 << 16) | vdst, ((256 + vsrc) << 9) | mask_op]
}

fn v_readfirstlane(sdst: u32, vsrc: u32) -> u32 {
    (0x3F << 25) | (sdst << 17) | (0x02 << 9) | (256 + vsrc)
}

fn v_readlane(sdst: u32, vsrc: u32, lane_const: u32) -> [u32; 2] {
    [(0xD4 << 24) | (0x360 << 16) | sdst, (lane_const << 9) | (256 + vsrc)]
}

fn v_cmpx_eq_u32_s_v(s: u32, v: u32) -> u32 {
    (0x3E << 25) | (0xD2 << 17) | (v << 9) | s
}

#[test]
fn parses_barrier_diet_modes() {
    assert_eq!(parse(None), Mode { sync: false, atomic: false });
    assert_eq!(parse(Some("")), Mode { sync: false, atomic: false });
    assert_eq!(parse(Some("0")), Mode { sync: false, atomic: false });
    assert_eq!(parse(Some("off")), Mode { sync: false, atomic: false });
    assert_eq!(parse(Some("false")), Mode { sync: false, atomic: false });
    assert_eq!(parse(Some("1")), Mode { sync: true, atomic: true });
    assert_eq!(parse(Some("on")), Mode { sync: true, atomic: true });
    assert_eq!(parse(Some("all")), Mode { sync: true, atomic: true });
    assert_eq!(parse(Some("SYNC")), Mode { sync: true, atomic: false });
    assert_eq!(parse(Some("atomic")), Mode { sync: false, atomic: true });
    assert_eq!(parse(Some("sync, atomic")), Mode { sync: true, atomic: true });
    assert_eq!(parse(Some("0")).key(), None);
    assert_eq!(parse(Some("1")).key(), Some("1"));
    assert_eq!(parse(Some("sync")).key(), Some("sync"));
    assert_eq!(parse(Some("atomic")).key(), Some("atomic"));
}

#[test]
fn mode_override_roundtrip() {
    with_mode(Mode::default(), || {
        assert_eq!(super::key(), None);
    });
    with_mode(Mode { sync: true, atomic: false }, || {
        assert_eq!(super::key(), Some("sync"));
    });
    with_mode(Mode { sync: false, atomic: true }, || {
        assert_eq!(super::key(), Some("atomic"));
    });
    with_mode(Mode { sync: true, atomic: true }, || {
        assert_eq!(super::key(), Some("1"));
    });
}

#[test]
fn dxil_region_and_loop_barrier_checks() {
    let make = |with_barrier: bool, with_ret: bool, is_loop: bool, multi_hop: bool| {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(void, vec![i32t, i32t]);
        let bfn = m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let entry = m.new_block();
        let mid = m.new_block();
        let body = m.new_block();
        let join = m.new_block();
        let cond = m.bool(true);
        if is_loop {
            m.terminate(entry, Term::Br(mid));
            let target = if multi_hop { body } else { mid };
            if with_barrier {
                let op = m.i32(80);
                let mode = m.i32(1);
                m.call(target, bfn, vec![op, mode]);
            }
            if multi_hop {
                m.terminate(mid, Term::Br(body));
                if with_ret {
                    m.terminate(body, Term::Ret);
                } else {
                    m.terminate(body, Term::CondBr(cond, mid, join));
                }
            } else if with_ret {
                m.terminate(mid, Term::Ret);
            } else {
                m.terminate(mid, Term::CondBr(cond, mid, join));
            }
            m.terminate(join, Term::Ret);
        } else {
            m.terminate(entry, Term::CondBr(cond, mid, join));
            let target = if multi_hop { body } else { mid };
            if with_barrier {
                let op = m.i32(80);
                let mode = m.i32(1);
                m.call(target, bfn, vec![op, mode]);
            }
            if multi_hop {
                m.terminate(mid, Term::Br(body));
                if with_ret {
                    m.terminate(body, Term::Ret);
                } else {
                    m.terminate(body, Term::Br(join));
                }
            } else if with_ret {
                m.terminate(mid, Term::Ret);
            } else {
                m.terminate(mid, Term::Br(join));
            }
            m.terminate(join, Term::Ret);
        }
        (m, entry, mid, join)
    };

    for multi_hop in [false, true] {
        let (m, entry, _, join) = make(false, false, false, multi_hop);
        assert!(m.reconverges_without_barrier(entry, join));
        let (m, entry, _, join) = make(true, false, false, multi_hop);
        assert!(!m.reconverges_without_barrier(entry, join));
        let (m, entry, _, join) = make(false, true, false, multi_hop);
        assert!(!m.reconverges_without_barrier(entry, join));

        let (m, _, header, exit) = make(false, false, true, multi_hop);
        assert!(m.loop_without_barrier(header, exit));
        let (m, _, header, exit) = make(true, false, true, multi_hop);
        assert!(!m.loop_without_barrier(header, exit));
        let (m, _, header, exit) = make(false, true, true, multi_hop);
        assert!(!m.loop_without_barrier(header, exit));
    }
}

#[test]
fn a1_uniform_first_lane_soundness_and_rejections() {
    // 1. Pure scalar write under `s_cbranch_execz` (enclosing an `s_barrier` so the branch stays
    //    wave-wide rather than per-half) -> ADMITTED by Part A-1.
    let pure_scalar = [
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // s_and_saveexec_b64 s[12:13], vcc
        S_CBRANCH_EXECZ | 6,    // skip if exec == 0 (so inside, exec != 0)
        0x7E02_0200,            // v_mov_b32 v1, s0 (guarded, scalar-only -> raw_x uniform!)
        v_readfirstlane(6, 1),  // v_readfirstlane_b32 s6, v1
        0x7E04_0206,            // v_mov_b32 v2, s6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (2 << 8), // buffer_store_dword v2, off, s[8:11], 0
        S_BARRIER,
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&pure_scalar);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert_eq!(dp.uniform_first_lanes.len(), 1, "pure scalar v_readfirstlane must be admitted");

    // 2. Without `s_cbranch_execz`, EXEC may be 0 -> REJECTED (kills R09).
    let maybe_empty_exec = [
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // s_and_saveexec_b64 s[12:13], vcc (no execz branch!)
        0x7E02_0200,            // v_mov_b32 v1, s0
        v_readfirstlane(6, 1),  // v_readfirstlane_b32 s6, v1
        0x7E04_0206,            // v_mov_b32 v2, s6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (2 << 8),
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&maybe_empty_exec);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.uniform_first_lanes.is_empty(), "must reject when EXEC may be 0");

    // 3. Guarded 2-step VGPR chain (`6871d6e4` P0-1a shape): second op reads lane-guarded VGPR
    //    so inactive lanes compute from stale data -> MUST BE REJECTED!
    //    (`S_BARRIER` keeps the enclosing branch wave-wide so `everywhere` is the sole guard.)
    let guarded_chain = [
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // s_and_saveexec_b64 s[12:13], vcc
        S_CBRANCH_EXECZ | 7,    // skip if exec == 0
        0x7E02_0200,            // v_mov_b32 v1, s0 (guarded)
        0x4A02_0281,            // v_add_nc_u32 v1, 1, v1 (guarded, reads guarded v1!)
        v_readfirstlane(6, 1),  // v_readfirstlane_b32 s6, v1
        0x7E04_0206,            // v_mov_b32 v2, s6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (2 << 8),
        S_BARRIER,
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&guarded_chain);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.uniform_first_lanes.is_empty(), "P0-1a: must reject chain reading guarded VGPR");

    // 4. Per-half join VGPR phi (`ae0deeaf` P0-1b shape): `v1` is written inside a `host_wide`
    //    forward skip and merged at `join`, then read by `v_readfirstlane_b32` under `exec != 0`.
    //    Without the P0-1b mutual-consistency re-check (M14), both `host_wide` and
    //    `uniform_first_lanes` would be admitted simultaneously!
    let per_half_join = [
        0x7E02_0280,            // v_mov_b32 v1, 0 (unguarded)
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // s_and_saveexec_b64 s[12:13], vcc
        S_CBRANCH_EXECZ | 1,    // forward skip -> admitted as host_wide!
        0x7E02_0200,            // v_mov_b32 v1, s0 (inside per-half region!)
        // join: v1 is a phi of (0, s0), exec is still e1!
        S_CBRANCH_EXECZ | 5,    // guard so v_readfirstlane knows e1 != 0 (+ S_BARRIER keeps wave-wide)
        v_readfirstlane(6, 1),  // v_readfirstlane_b32 s6, v1
        0x7E04_0206,            // v_mov_b32 v2, s6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (2 << 8),
        S_BARRIER,
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&per_half_join);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(
        dp.host_wide.is_empty() || dp.uniform_first_lanes.is_empty(),
        "P0-1b: cannot admit both host_wide branch and uniform_first_lane on its join VGPR phi"
    );
    assert!(dp.uniform_first_lanes.is_empty(), "P0-1b: join VGPR phi must not be uniform_first_lane");
}

#[test]
fn a2_forward_branch_guards_and_closure() {
    // 1. Clean forward skip -> admitted and lowers with fewer barriers.
    let clean_fwd = [
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // s_and_saveexec_b64 s[12:13], vcc
        S_CBRANCH_EXECZ | 3,    // skip if exec == 0
        0x7E02_0200,            // v_mov_b32 v1, s0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (1 << 8),
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&clean_fwd);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert_eq!(dp.host_wide.len(), 1);
    assert_eq!(dp.forward_joins.len(), 1);
    let (_, diet_barriers) = emit_and_count_barriers(&clean_fwd, Mode { sync: true, atomic: false });
    assert_eq!(diet_barriers, 0, "clean forward skip should lower with 0 barriers");

    // 2. Live-out scalar written inside forward region -> REJECTED (kills R10).
    let live_out_scalar = [
        0xBE86_0380,            // s_mov_b32 s6, 0
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12),
        S_CBRANCH_EXECZ | 1,
        0x8006_8100,            // s_add_u32 s6, s0, 1 (live-out scalar!)
        s_mov_b64_exec_from_s(12),
        0x7E02_0206,            // v_mov_b32 v1, s6 (reads s6 outside region!)
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (1 << 8),
    ];
    let (_, p, st, wide) = build_wide(&live_out_scalar);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.host_wide.is_empty(), "live-out scalar must reject host_wide");

    // 3. `s_cbranch_vccnz` where active lanes can deviate -> REJECTED (kills R03).
    let non_idle_vccnz = [
        0x7D88_0000,         // v_cmp_gt_u32 vcc, s0, v0
        S_CBRANCH_VCCNZ | 1, // taken if ANY lane has vcc; active lanes can have !vcc!
        0x7E02_0200,         // v_mov_b32 v1, s0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | (1 << 8),
    ];
    let (_, p, st, wide) = build_wide(&non_idle_vccnz);
    let b = *wide.iter().next().expect("wide branch");
    let structure::LaneExit::Branch { when, .. } = st.exits[b] else { panic!("branch") };
    let exec = super::exec_out(&p, b).unwrap();
    let e = st.masks[&exec];
    assert!(!deviates_only_idle(&st.bools, when, true, e), "active lanes can deviate on vccnz");
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.host_wide.is_empty(), "non-idle vccnz must reject host_wide");

    // 4. Nested wave-wide branch where inner is `s_cbranch_vccnz` (rejected by `deviates_only_idle`,
    //    NO barrier or scalar escape) inside a clean outer `s_cbranch_execz` -> outer passes
    //    `check_local_branch` on its own, so ONLY fixed-point closure drops outer (kills R05/M05!).
    let nested_non_idle = [
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // outer saveexec
        S_CBRANCH_EXECZ | 4,    // outer branch (clean on its own!)
        0x7D88_0001,            // v_cmp_gt_u32 vcc, s1, v0
        S_CBRANCH_VCCNZ | 1,    // inner branch -> rejected by deviates_only_idle!
        0x7E02_0200,            // v_mov_b32 v1, s0
        S_BRANCH,
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&nested_non_idle);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.host_wide.is_empty(), "closure must drop outer branch enclosing non-admitted wide branch");

    // 5. Forward region widening EXEC via `s_or_b64 exec, exec, s[12:13]` -> REJECTED (kills R04).
    let widen_exec = [
        0x7D88_0000,                  // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12),       // s[12:13] = old_exec (wider than new exec!)
        S_CBRANCH_EXECZ | 2,          // skip if exec == 0
        sop2(0x11, 126, 12, 126),     // s_or_b64 exec, exec, s[12:13] (widens exec outside bound!)
        0x7E02_0200,                  // v_mov_b32 v1, s0
        s_mov_b64_exec_from_s(12),
    ];
    let (_, p, st, wide) = build_wide(&widen_exec);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.host_wide.is_empty(), "EXEC widening via s_or_b64 must be rejected");
}

#[test]
fn a2_local_loop_guards_and_dedicated_budget() {
    // Clean local loop:
    //   s[14:15] = exec; s[2:3] = exec
    //   header: v_mov_b32 v1, s0; v_cmpx_eq_u32 exec, s0, v0; s_andn2_b64 s[2:3], s[2:3], exec;
    //           s_cbranch_scc1 trampoline
    //   exit:   s_mov_b64 exec, s[14:15]; s_endpgm
    //   tramp:  s_mov_b64 exec, s[2:3]; s_branch header
    let make_loop = |extra_in_body: Option<&[u32]>, bad_back_exec: bool| {
        let mut w = vec![
            s_mov_b64_s_from_exec(14), // s[14:15] = exec
            s_mov_b64_s_from_exec(2),  // s[2:3] = exec
        ];
        let header_idx = w.len();
        w.push(0x7E02_0200); // v_mov_b32 v1, s0
        if let Some(ex) = extra_in_body {
            w.extend_from_slice(ex);
        }
        w.push(v_cmpx_eq_u32_s_v(0, 0)); // v_cmpx_eq_u32 exec, s0, v0
        w.push(sop2(0x15, 2, 126, 2));   // s_andn2_b64 s[2:3], s[2:3], exec (sets scc = s[2:3] != 0)
        let latch_br_idx = w.len();
        w.push(S_CBRANCH_SCC1 | 2); // jump to trampoline (skips exit: 2 words)
        // exit:
        w.push(s_mov_b64_exec_from_s(14));
        w.push(S_BRANCH | 2); // jump past trampoline to s_endpgm
        // trampoline:
        assert_eq!(w.len(), latch_br_idx + 3);
        if bad_back_exec {
            w.push(0xBEFE_04C1); // s_mov_b64 exec, -1 (NOT bounded by s[2:3]!)
        } else {
            w.push(s_mov_b64_exec_from_s(2)); // s_mov_b64 exec, s[2:3] (bounded!)
        }
        let back_delta = (header_idx as isize - (w.len() as isize + 1)) as i16 as u16;
        w.push(S_BRANCH | u32::from(back_delta));
        w
    };

    // 1. Clean local loop -> ADMITTED, populates `loop_exits` and `local_loop_headers`.
    let clean_loop = make_loop(None, false);
    let (_, p, st, wide) = build_wide(&clean_loop);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert_eq!(dp.loop_exits.len(), 1, "clean local loop must be admitted");
    assert!(!dp.local_loop_headers.is_empty(), "local_loop_headers must contain loop blocks");

    // 2. Local loop with cross-lane op (`v_readlane_b32`) inside body -> REJECTED (kills R13).
    let cross_lane = v_readlane(6, 1, 128);
    let loop_cross = make_loop(Some(&cross_lane), false);
    let (_, p, st, wide) = build_wide(&loop_cross);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.loop_exits.is_empty(), "cross-lane op in loop must be rejected");

    // 3. Local loop whose back-edge EXEC is `-1` (unbounded) -> REJECTED (kills R11).
    let loop_bad_back = make_loop(None, true);
    let (_, p, st, wide) = build_wide(&loop_bad_back);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.loop_exits.is_empty(), "unbounded back-edge EXEC must be rejected");

    // 4. Local loop whose body widens EXEC (`s_or_b64 exec, exec, s[14:15]`) -> REJECTED (P2-1).
    let loop_widen = make_loop(Some(&[sop2(0x11, 126, 14, 126)]), false);
    let (_, p, st, wide) = build_wide(&loop_widen);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.loop_exits.is_empty(), "P2-1: loop body widening EXEC must be rejected");

    // 4b. Local loop whose header narrows EXEC to `back_exec` (`exec & vcc`) then restores
    //     `exec_in(header)` (`s[14:15]`) before `s_cbranch_vccnz header` -> REJECTED (M16).
    let mut restore_in_hdr = vec![s_mov_b64_s_from_exec(14)];
    let rh_hdr = restore_in_hdr.len();
    restore_in_hdr.push(0x7D88_0000);               // v_cmp_gt_u32 vcc, s0, v0
    restore_in_hdr.push(sop2(0x0F, 126, 106, 126)); // s_and_b64 exec, exec, vcc (`back_exec ⊆ vcc`)
    restore_in_hdr.push(0x7E02_0200);               // v_mov_b32 v1, s0
    restore_in_hdr.push(s_mov_b64_exec_from_s(14)); // restores `exec_in(header)` > `back_exec`!
    let rh_delta = (rh_hdr as isize - (restore_in_hdr.len() as isize + 1)) as i16 as u16;
    restore_in_hdr.push(S_CBRANCH_VCCNZ | u32::from(rh_delta));
    let (_, p, st, wide) = build_wide(&restore_in_hdr);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(
        dp.loop_exits.is_empty(),
        "M16: loop restoring exec_in(header) wider than back_exec must be rejected"
    );

    // 5. P1-1: Outer barrier loop enclosing an inner per-half local loop -> lowering allocates
    //    TWO separate budget allocas (outer uses `back_edge_budget`, inner uses `local_budget`).
    let mut nested = vec![
        0xBE8A_0380, // s_mov_b32 s10, 0 (outer counter)
    ];
    let outer_hdr = nested.len();
    nested.push(S_BARRIER); // outer loop has a group barrier!
    nested.push(s_mov_b64_s_from_exec(14));
    nested.push(s_mov_b64_s_from_exec(2));
    let inner_hdr = nested.len();
    nested.push(0x7E02_0200);             // v_mov_b32 v1, s0
    nested.push(v_cmpx_eq_u32_s_v(0, 0)); // v_cmpx_eq_u32 exec, s0, v0
    nested.push(sop2(0x15, 2, 126, 2));   // s_andn2_b64 s[2:3], s[2:3], exec
    nested.push(S_CBRANCH_SCC1 | 2);      // -> inner trampoline
    nested.push(s_mov_b64_exec_from_s(14));
    nested.push(S_BRANCH | 2);            // -> after inner trampoline
    nested.push(s_mov_b64_exec_from_s(2));
    let inner_delta = (inner_hdr as isize - (nested.len() as isize + 1)) as i16 as u16;
    nested.push(S_BRANCH | u32::from(inner_delta));
    // outer latch:
    nested.push(0x800A_810A); // s_add_u32 s10, s10, 1
    nested.push(0xBF04_000A); // s_cmp_lt_u32 s10, s0
    let outer_delta = (outer_hdr as isize - (nested.len() as isize + 1)) as i16 as u16;
    nested.push(S_CBRANCH_SCC1 | u32::from(outer_delta));

    let (nat, p, st, wide) = build_wide(&nested);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert_eq!(dp.loop_exits.len(), 1, "inner local loop inside outer barrier loop must be admitted");
    let res = crate::resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &nat).unwrap();
    let mut diet_st = st.clone();
    diet_st.host_wide.extend(&dp.host_wide);
    let prev_wave = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = with_mode(Mode { sync: true, atomic: false }, || {
        crate::emit::lower::with_barrier_diet_plan(dp.clone(), || {
            crate::emit::lower::lower_scheduled(&crate::emit::lower::Parts {
                native: &nat,
                p: &p,
                st: &diet_st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        })
    });
    crate::emit::lower::TEST_HOST_WAVE.set(prev_wave);
    let lowered = lowered.expect("nested barrier loop + local loop must lower cleanly");
    let i32_allocas = lowered.module.entry_alloca_count();
    assert!(
        i32_allocas >= 2,
        "P1-1: must allocate dedicated local_budget separate from outer back_edge_budget (got {i32_allocas})"
    );
}

#[test]
fn b_commuting_atomics_integer_and_rejections() {
    // Helper to build a Part-B commuting atomic shader:
    //   WAVE_OR_V7_TO_S7 -> s_ff1_i32_b64 s6, exec -> v_mbcnt_lo + v_mbcnt_hi -> v_cmpx_eq_u32
    //   -> s_cbranch_execz join -> v_mov_b32 v2, s7 -> buffer_atomic_or v2, off, s[8:11], 0
    //   -> join: s_mov_b64 exec, s[14:15]
    let build_atomic = |bad_mbcnt_mask: bool, vgpr_escapes: bool, glc: bool| {
        let mut w = vec![
            0x7E0E_0200, // v_mov_b32 v7, s0
            s_mov_b64_s_from_exec(14),
        ];
        w.extend_from_slice(&crate::emit::wave::WAVE_OR_V7_TO_S7);
        w.push(0xBE86_147E); // s_ff1_i32_b64 s6, exec
        let mask_op = if bad_mbcnt_mask { 128 } else { 193 }; // 128 = 0 (bad), 193 = -1 (good)
        w.extend_from_slice(&v_mbcnt_lo(2, mask_op, 128));
        w.extend_from_slice(&v_mbcnt_hi(3, mask_op, 2));
        w.push(v_cmpx_eq_u32_s_v(6, 3)); // v_cmpx_eq_u32 exec, s6, v3
        w.push(S_CBRANCH_EXECZ | 3);     // skip atomic block (3 words)
        w.push(0x7E04_0207);             // v_mov_b32 v2, s7
        let glc_bit = if glc { 0x4000 } else { 0 };
        w.push((0x38 << 26) | (0x3A << 18) | glc_bit); // buffer_atomic_or v2, off, s[8:11], 0
        w.push((0x80 << 24) | (2 << 16) | (2 << 8));
        // join:
        w.push(s_mov_b64_exec_from_s(14));
        if vgpr_escapes {
            // Read v2 written inside the atomic region outside the region!
            w.push((0x38 << 26) | (0x1C << 18)); // buffer_store_dword v2, off, s[8:11], 0
            w.push((0x80 << 24) | (2 << 16) | (2 << 8));
        }
        w
    };

    // 1. Clean integer commuting atomic (`WaveOp::Or` -> `buffer_atomic_or`) -> ADMITTED!
    let good = build_atomic(false, false, false);
    let (nat, p, st, wide) = build_wide(&good);
    let dp = with_mode(Mode { sync: false, atomic: true }, || plan(&p, &st, &wide, 64, true));
    assert_eq!(dp.local_reductions.len(), 1, "integer WaveOp::Or reduction must be admitted");
    assert_eq!(dp.local_firsts.len(), 1, "s_ff1_i32_b64 must be admitted");
    assert_eq!(dp.host_wide.len(), 1, "atomic branch must be admitted");

    // Verify lowered DXIL for `diet_local_ff1`: checks `+32` for upper half (kills R08) and
    // `empty ? -1 : lane` (kills R12)!
    let res = crate::resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &nat).unwrap();
    let mut diet_st = st.clone();
    diet_st.host_wide.extend(&dp.host_wide);
    let prev_wave = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = with_mode(Mode { sync: false, atomic: true }, || {
        crate::emit::lower::with_barrier_diet_plan(dp.clone(), || {
            crate::emit::lower::lower_scheduled(&crate::emit::lower::Parts {
                native: &nat,
                p: &p,
                st: &diet_st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        })
    });
    crate::emit::lower::TEST_HOST_WAVE.set(prev_wave);
    let lowered = lowered.expect("Part B integer commuting atomic must lower cleanly");
    let plain_lowered = {
        let prev = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
        let r = with_mode(Mode::default(), || {
            crate::emit::lower::lower_scheduled(&crate::emit::lower::Parts {
                native: &nat,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        });
        crate::emit::lower::TEST_HOST_WAVE.set(prev);
        r.expect("plain lowering")
    };
    assert!(
        lowered.module.barrier_count() < plain_lowered.module.barrier_count(),
        "Part B must reduce barriers ({} vs plain {})",
        lowered.module.barrier_count(),
        plain_lowered.module.barrier_count(),
    );
    // Verify `select(upper, 32, 0)` and `select(eq(ballot, 0), -1, lane)` directly in DXIL:
    let (found_upper_offset, found_empty_neg1) = lowered.module.has_local_ff1_selects();
    assert!(found_upper_offset, "R08: upper half offset select(upper, 32, 0) must be present");
    assert!(found_empty_neg1, "R12: empty-half guard select(ballot == 0, -1, lane) must be present");

    // 2. Bad `v_mbcnt` mask (0 instead of -1) -> REJECTED (P3-1).
    let bad_mask = build_atomic(true, false, false);
    let (_, p, st, wide) = build_wide(&bad_mask);
    let dp = with_mode(Mode { sync: false, atomic: true }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.local_reductions.is_empty(), "P3-1: non--1 v_mbcnt mask must be rejected");

    // 3. VGPR written in atomic region escapes outside -> REJECTED (P3-2).
    let esc = build_atomic(false, true, false);
    let (_, p, st, wide) = build_wide(&esc);
    let dp = with_mode(Mode { sync: false, atomic: true }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.local_reductions.is_empty(), "P3-2: escaping region VGPR write must be rejected");

    // 4. `glc` (return-value-used) atomic -> REJECTED.
    let with_glc = build_atomic(false, false, true);
    let (_, p, st, wide) = build_wide(&with_glc);
    let dp = with_mode(Mode { sync: false, atomic: true }, || plan(&p, &st, &wide, 64, true));
    assert!(dp.local_reductions.is_empty(), "glc atomic must be rejected");

    // 5. Float-to-int `WaveOp::MinF` -> `buffer_atomic_smin` -> REJECTED (P1-2 NaN soundness).
    assert_eq!(super::matching_int_atomic(crate::emit::wave::Op::MinF), None);
    assert_eq!(super::matching_int_atomic(crate::emit::wave::Op::MaxF), None);
    assert_eq!(super::matching_int_atomic(crate::emit::wave::Op::MinI), Some("buffer_atomic_smin"));
    assert_eq!(super::matching_int_atomic(crate::emit::wave::Op::Or), Some("buffer_atomic_or"));
}

#[test]
fn check_barrier_diet_rejects_barrier_in_forced_forward_join() {
    // Force a `DietPlan` claiming a forward skip with an `s_barrier` inside is `host_wide`:
    // post-lowering `check_barrier_diet()` MUST fail and report the branch in `take_failed_branches()`
    // (kills R06!).
    let words = [
        0x7D88_0000,            // v_cmp_gt_u32 vcc, s0, v0
        s_and_saveexec_vcc(12), // s_and_saveexec_b64 s[12:13], vcc
        S_CBRANCH_EXECZ | 1,    // skip if exec == 0
        S_BARRIER,              // barrier inside!
        s_mov_b64_exec_from_s(12),
    ];
    let (nat, p, st, wide) = build_wide(&words);
    let b = *wide.iter().next().expect("wide branch");
    let pdom = super::post_dominators(&p);
    let join = pdom[b].expect("join");
    let mut forced = super::DietPlan::default();
    forced.host_wide.insert(b);
    forced.forward_joins.push((b, join));
    let res = crate::resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &nat).unwrap();
    let mut diet_st = st.clone();
    diet_st.host_wide.insert(b);
    let prev_wave = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
    let _ = crate::emit::lower::take_barrier_diet_failed();
    let out = with_mode(Mode { sync: true, atomic: false }, || {
        crate::emit::lower::with_barrier_diet_plan(forced, || {
            crate::emit::lower::lower_scheduled(&crate::emit::lower::Parts {
                native: &nat,
                p: &p,
                st: &diet_st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        })
    });
    crate::emit::lower::TEST_HOST_WAVE.set(prev_wave);
    assert!(out.is_err(), "R06: check_barrier_diet must reject barrier in forced host_wide branch");
    let failed = crate::emit::lower::take_barrier_diet_failed();
    assert!(failed.contains(&b), "R06: failed branch must be reported by take_barrier_diet_failed");
}

#[test]
fn a2_pruned_loop_returns_to_shared_back_edge_budget() {
    // P1: Shader with TWO loops:
    //   Loop 1: clean per-half local loop (admitted -> uses `local_budget`).
    //   Loop 2: loop with `s_barrier` inside (forced into initial DietPlan so `check_barrier_diet`
    //           rejects Loop 2's latch, `prune_failed_barrier_diet` prunes it, and re-lowering
    //           MUST put Loop 2 back on the outer shared `back_edge_budget`, NOT `local_budget`!).
    let mut w = vec![
        s_mov_b64_s_from_exec(14), // s[14:15] = exec
        s_mov_b64_s_from_exec(2),  // s[2:3] = exec
    ];
    // Loop 1 (clean local loop):
    let l1_hdr = w.len();
    w.push(0x7E02_0200);             // v_mov_b32 v1, s0
    w.push(v_cmpx_eq_u32_s_v(0, 0)); // v_cmpx_eq_u32 exec, s0, v0
    w.push(sop2(0x15, 2, 126, 2));   // s_andn2_b64 s[2:3], s[2:3], exec
    w.push(S_CBRANCH_SCC1 | 2);      // -> l1_tramp
    w.push(s_mov_b64_exec_from_s(14));
    w.push(S_BRANCH | 2);            // -> after l1_tramp
    w.push(s_mov_b64_exec_from_s(2));
    let l1_delta = (l1_hdr as isize - (w.len() as isize + 1)) as i16 as u16;
    w.push(S_BRANCH | u32::from(l1_delta));

    // Loop 2 (contains `s_barrier` -> rejected by `check_barrier_diet` -> falls back to exchange):
    w.push(s_mov_b64_s_from_exec(4)); // s[4:5] = exec
    let l2_hdr = w.len();
    w.push(S_BARRIER);
    w.push(0x7E04_0200);             // v_mov_b32 v2, s0
    w.push(v_cmpx_eq_u32_s_v(0, 0)); // v_cmpx_eq_u32 exec, s0, v0
    w.push(sop2(0x15, 4, 126, 4));   // s_andn2_b64 s[4:5], s[4:5], exec
    w.push(S_CBRANCH_SCC1 | 2);      // -> l2_tramp
    w.push(s_mov_b64_exec_from_s(14));
    w.push(S_BRANCH | 2);            // -> after l2_tramp
    w.push(s_mov_b64_exec_from_s(4));
    let l2_delta = (l2_hdr as isize - (w.len() as isize + 1)) as i16 as u16;
    w.push(S_BRANCH | u32::from(l2_delta));

    let (nat, p, st, wide) = build_wide(&w);
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert_eq!(dp.loop_exits.len(), 1, "only clean Loop 1 should be admitted by plan()");
    let (l1_header, l1_latch, _) = dp.loop_exits[0];

    // Identify Loop 2's header, latch, exit from the IR and force Loop 2 into `forced_plan`
    // (simulating an IR-admitted loop that DXIL lowering later rejects in `check_barrier_diet`).
    let l2_latch = *wide.iter().find(|&&b| b != l1_latch).expect("Loop 2 latch");
    let dom = super::dominators(&p);
    let ir::Exit::Branch { taken, not_taken } = p.blocks[l2_latch].exit else {
        panic!("Loop 2 latch must be a branch");
    };
    let find_hdr = |t: usize| -> Option<usize> {
        if super::bit_in(&dom[l2_latch], t) {
            return Some(t);
        }
        if p.blocks[t].preds == [l2_latch]
            && let ir::Exit::Jump(h) = p.blocks[t].exit
            && super::bit_in(&dom[l2_latch], h)
        {
            return Some(h);
        }
        None
    };
    let (l2_header, l2_exit) = if let Some(h) = find_hdr(taken) {
        (h, not_taken)
    } else {
        (find_hdr(not_taken).expect("Loop 2 header"), taken)
    };

    let mut forced = dp.clone();
    forced.host_wide.insert(l2_latch);
    forced.loop_exits.push((l2_header, l2_latch, l2_exit));
    forced.rebuild_local_loop_headers(&p);
    assert!(forced.local_loop_headers.contains(&l1_header));
    assert!(forced.local_loop_headers.contains(&l2_header));

    let res = crate::resource::track(&p, &nat.layout, nat.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &nat).unwrap();

    // Pass 1: lowering with forced Loop 2 MUST fail `check_barrier_diet` and report `l2_latch`.
    let mut diet_st = st.clone();
    diet_st.host_wide.extend(&forced.host_wide);
    let prev_wave = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
    let _ = crate::emit::lower::take_barrier_diet_failed();
    let first = with_mode(Mode { sync: true, atomic: false }, || {
        crate::emit::lower::with_barrier_diet_plan(forced.clone(), || {
            crate::emit::lower::lower_scheduled(&crate::emit::lower::Parts {
                native: &nat,
                p: &p,
                st: &diet_st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        })
    });
    assert!(first.is_err(), "Loop 2 with s_barrier must fail check_barrier_diet");
    let failed = crate::emit::lower::take_barrier_diet_failed();
    assert!(failed.contains(&l2_latch) && !failed.contains(&l1_latch));

    // Prune via the real `mod.rs` retry helper: Loop 2's header MUST leave `local_loop_headers`.
    assert!(
        crate::emit::prune_failed_barrier_diet(&mut forced, &p, &failed),
        "pruning Loop 2 must keep Loop 1 alive"
    );
    assert!(
        forced.local_loop_headers.contains(&l1_header),
        "accepted Loop 1 header must remain in local_loop_headers"
    );
    assert!(
        !forced.local_loop_headers.contains(&l2_header),
        "P1: rejected Loop 2 header must NOT remain in local_loop_headers"
    );

    // Pass 2: re-lower with pruned plan and verify Loop 1 uses `local_budget` while rejected
    // Loop 2 uses the outer shared `back_edge_budget` (1 back-edge store to each alloca!).
    let mut retry_st = st.clone();
    retry_st.host_wide.extend(&forced.host_wide);
    let second = with_mode(Mode { sync: true, atomic: false }, || {
        crate::emit::lower::with_barrier_diet_plan(forced.clone(), || {
            crate::emit::lower::lower_scheduled(&crate::emit::lower::Parts {
                native: &nat,
                p: &p,
                st: &retry_st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        })
    });
    crate::emit::lower::TEST_HOST_WAVE.set(prev_wave);
    let lowered = second.expect("pruned plan with Loop 1 local + Loop 2 exchanged must lower");
    let stores = lowered.module.budget_alloca_non_entry_stores();
    assert_eq!(
        stores,
        vec![1, 1],
        "P1: rejected Loop 2 must use outer shared back_edge_budget (1 store) and accepted Loop 1 must use local_budget (1 store), got {stores:?}"
    );
}

#[test]
fn a2_local_loop_rejects_reentering_lane_from_outer_mask() {
    // P2: Loop that rebuilds `s[2:3]` from outer saved mask `s[14:15]` via
    // `s_andn2_b64 s[2:3], s[14:15], vcc` instead of monotonically shrinking `exec_in(header)`:
    // a lane that exited on iteration k can re-enter on iteration k+1 when `vcc` flips,
    // so per-half early exit is UNSOUND and MUST be rejected!
    let mut w = vec![
        s_mov_b64_s_from_exec(14), // s[14:15] = outer exec (outside loop!)
    ];
    let header_idx = w.len();
    w.push(0x7E02_0200);               // v_mov_b32 v1, s0
    w.push(0x7D88_0000);               // v_cmp_gt_u32 vcc, s0, v0
    w.push(sop2(0x15, 2, 106, 14));    // s_andn2_b64 s[2:3], s[14:15], vcc (rebuilds from outer s[14:15]!)
    w.push(S_CBRANCH_SCC1 | 2);        // -> trampoline
    // exit:
    w.push(s_mov_b64_exec_from_s(14));
    w.push(S_BRANCH | 2);              // -> end
    // trampoline:
    w.push(s_mov_b64_exec_from_s(2));  // back_exec = s[2:3] (bounded by scc, NOT ⊆ exec_in(header)!)
    let back_delta = (header_idx as isize - (w.len() as isize + 1)) as i16 as u16;
    w.push(S_BRANCH | u32::from(back_delta));

    let (_, p, st, wide) = build_wide(&w);
    assert!(!wide.is_empty(), "re-entering loop must have a wave-wide latch");
    let dp = with_mode(Mode { sync: true, atomic: false }, || plan(&p, &st, &wide, 64, true));
    assert!(
        dp.loop_exits.is_empty() && dp.host_wide.is_empty(),
        "P2: loop rebuilding back-edge EXEC from outer s[14:15] must be rejected (got loop_exits={:?})",
        dp.loop_exits
    );
}

/// The fixed point over every block that `no_live_out_scalars` ran before it
/// followed the values to their users through an index.
fn no_live_out_scalars_by_scan(p: &ir::Program, region: &[usize]) -> Result<(), &'static str> {
    let inside: FxHashSet<usize> = region.iter().copied().collect();
    let is_exec = |r: ir::Reg| matches!(r, ir::Reg::S(n) if n == ir::EXEC || n == ir::EXEC + 1);
    let scalar = |r: ir::Reg| !matches!(r, ir::Reg::V(_)) && !is_exec(r);
    let mut tainted: FxHashSet<ir::Value> = FxHashSet::default();
    for &r in region {
        let block = &p.blocks[r];
        tainted.extend(block.phis.iter().filter(|phi| scalar(phi.reg)).map(|phi| phi.value));
        for i in &block.insts {
            tainted.extend(i.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
        }
    }
    loop {
        let mut grew = false;
        for (r, block) in p.blocks.iter().enumerate() {
            if inside.contains(&r) {
                continue;
            }
            for phi in &block.phis {
                if scalar(phi.reg)
                    && !tainted.contains(&phi.value)
                    && phi.args.iter().any(|a| tainted.contains(a))
                {
                    tainted.insert(phi.value);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    for (r, block) in p.blocks.iter().enumerate() {
        if inside.contains(&r) {
            continue;
        }
        if block.insts.iter().any(|i| i.reads.iter().any(|(_, v)| tainted.contains(v))) {
            return Err("a scalar of the region read past it");
        }
        let joins = |phi: &ir::Phi| phi.args.iter().any(|a| tainted.contains(a));
        if block.phis.iter().any(|phi| is_exec(phi.reg) && joins(phi)) {
            return Err("a scalar of the region joined into EXEC");
        }
    }
    Ok(())
}

#[test]
fn no_live_out_scalars_through_the_user_index_matches_the_scan() {
    let mut words = vec![
        sop2(0, 4, 5, 6),
        v_readfirstlane(7, 1),
        s_and_saveexec_vcc(8),
        s_mov_b64_s_from_exec(10),
    ];
    words.extend(v_mbcnt_lo(2, 4, 128));
    words.push(S_BARRIER);
    words.push(0xBF81_0000); // s_endpgm
    let templates: Vec<ir::Inst> =
        ir::random::decode(&words, true).blocks.into_iter().flat_map(|b| b.insts).collect();
    let mut rng = ir::random::Rng::new(0xd1e7);
    let mut seen = [0usize; 3];
    for _ in 0..4000 {
        let values = 4 + rng.below(28) as u32;
        let p = ir::random::program(&mut rng, &templates, true, 8, values);
        let users = ir::Users::new(&p);
        for _ in 0..4 {
            let region: Vec<usize> = (0..p.blocks.len()).filter(|_| rng.below(3) == 0).collect();
            let want = no_live_out_scalars_by_scan(&p, &region);
            let got = no_live_out_scalars(&p, &users, &region);
            assert_eq!(got, want, "region {region:?} of {p:#?}");
            seen[match want {
                Ok(()) => 0,
                Err(e) if e.contains("read") => 1,
                Err(_) => 2,
            }] += 1;
        }
    }
    // (every answer occurs often enough to compare)
    assert!(seen.iter().all(|&n| n > 200), "ok, read past, joined into EXEC: {seen:?}");
}

