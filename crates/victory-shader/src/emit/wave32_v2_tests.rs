//! `VICTORY_SHADER_WAVE32_PROVEN_V2` (W12-183): the descriptor waterfalls
//! [`exact_loop::descriptor_waterfalls`] admits and the ones it refuses, and the groups of several
//! console waves [`super::multi_wave::admits`] splits like one, with the scalar branches that keep
//! it from doing so (`scripts/formal/wave32_proven_v2/check.py` proves both patterns exact and
//! kills the same mutants).

use super::exact_loop;
use super::wave64_tests::{emit_on_wave32, native};
use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use crate::{ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

const fn v(n: u32) -> u32 {
    256 + n
}
const fn k(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}
fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
}
fn sopc(op: u32, src0: u32, src1: u32) -> u32 {
    0xBF00_0000 | op << 16 | src1 << 8 | src0
}
fn sopp(op: u32, words_ahead: i32) -> u32 {
    0xBF80_0000 | op << 16 | (words_ahead as u32 & 0xFFFF)
}
fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}
fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}
fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}
/// `ds_write_b32 v[addr], v[data]` / `ds_read_b32 v[dst], v[addr]`.
fn ds_write(addr: u32, data: u32) -> [u32; 2] {
    [0xD800_0000 | 13 << 18, data << 8 | addr]
}
fn ds_read(dst: u32, addr: u32) -> [u32; 2] {
    [0xD800_0000 | 54 << 18, dst << 24 | addr]
}
const S_ADD_U32: u32 = 0;
const S_MOV_B32: u32 = 3;
const S_MOV_B64: u32 = 4;
const S_AND_SAVEEXEC: u32 = 36;
const S_CMP_LT_U32: u32 = 10;
const SCC1: u32 = 5;
const VCCNZ: u32 = 7;
const EXECZ: u32 = 8;
const EXECNZ: u32 = 9;
const S_CSELECT_B64: u32 = 11;
const S_AND_B64: u32 = 15;
const S_ANDN2_B64: u32 = 21;
const V_READFIRSTLANE: u32 = 2;
const V_MOV: u32 = 1;
const V_ADD: u32 = 0x25;
const CMP_GT_U32: u32 = 0xC4;
const VCC: u32 = 106;
const EXEC: u32 = 126;

// --- descriptor waterfalls -------------------------------------------------------------------

fn waterfalls(words: &[u32]) -> Vec<bool> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let table = |user_data| RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot: 0 };
    let res = resource::track(&p, &[table(0), table(1)], HwStage::Cs, Some(&st)).unwrap();
    // (the resource proof still takes the waterfall: the refusals below are D2's and D3's)
    assert!(!res.waterfall.reads.is_empty(), "the resource proof takes the waterfall");
    exact_loop::descriptor_waterfalls(&p, &res)
}

/// The waterfall `resource` proves (`v_cmpx_eq` narrowing, the retry folded or not), with
/// `insert` placed before the word `at` (or before `s_endpgm`).
fn waterfall_with(folded: bool, insert: &[u32], at: Option<u32>) -> Vec<u32> {
    let mut words = resource::tests::cmpx_waterfall(true, folded);
    let pos = match at {
        Some(word) => words.iter().position(|&w| w == word).expect("the word"),
        None => words.iter().rposition(|&w| w == S_ENDPGM).expect("s_endpgm"),
    };
    // (branches over the insertion point, back or forward, move by its length; a 64-bit
    // instruction's second word never looks like one of these)
    let n = insert.len() as i32;
    for (j, w) in words.iter_mut().enumerate() {
        if *w >> 23 != 0xBF80_0000 >> 23 || !(2..=9).contains(&(*w >> 16 & 0x7F)) {
            continue;
        }
        let (j, simm) = (j as i32, i32::from(*w as u16 as i16));
        let target = j + 1 + simm;
        let pos = pos as i32;
        let moved = if j < pos && pos < target + 1 && target >= pos {
            simm + n
        } else if target < pos && pos <= j {
            simm - n
        } else {
            simm
        };
        *w = *w & 0xFFFF_0000 | (moved as u32 & 0xFFFF);
    }
    words.splice(pos..pos, insert.iter().copied());
    words
}

#[test]
fn the_console_compilers_descriptor_waterfall_is_admitted() {
    for folded in [false, true] {
        let blocks = waterfalls(&waterfall_with(folded, &[], None));
        assert_eq!(blocks.iter().filter(|&&b| b).count(), 1, "folded {folded}");
    }
}

/// D2: vector work before the compare narrows EXEC runs once for every round a lane waits.
#[test]
fn a_waterfall_counting_its_rounds_per_lane_is_refused() {
    const FIRST_CMPX: u32 = 0x7DE4_080C;
    for folded in [false, true] {
        let words = waterfall_with(folded, &[vop2(V_ADD, 20, k(1), 20)], Some(FIRST_CMPX));
        assert!(!waterfalls(&words).contains(&true), "folded {folded}");
    }
}

/// D3: the last index's descriptor (`s12`) read after the loop tells the halves apart.
#[test]
fn a_waterfall_whose_descriptor_is_read_after_it_is_refused() {
    for folded in [false, true] {
        let words = waterfall_with(folded, &[vop1(V_MOV, 21, 12)], None);
        assert!(!waterfalls(&words).contains(&true), "folded {folded}");
    }
}

/// D2: a cross-lane read in the waterfall's body.
#[test]
fn a_waterfall_with_a_first_lane_read_in_its_body_is_refused() {
    const SAMPLE: u32 = 0xF09C_0F08;
    let words = waterfall_with(true, &[vop1(V_READFIRSTLANE, 30, v(0))], Some(SAMPLE));
    assert!(!waterfalls(&words).contains(&true));
}

/// D2: EXEC widened to every lane left between the narrow and the drop, a vector add counting
/// the rounds a lane waits there.
#[test]
fn a_waterfall_writing_exec_between_its_narrow_and_drop_is_refused() {
    const SAMPLE: u32 = 0xF09C_0F08;
    for folded in [false, true] {
        let insert = [
            sop1(S_MOV_B64, 26, EXEC), // s[26:27] = the lanes served
            sop1(S_MOV_B64, EXEC, 22), // EXEC = every lane left (s[22:23])
            vop2(V_ADD, 20, k(1), 20), // counts the rounds a lane waits
            sop1(S_MOV_B64, EXEC, 26), // EXEC = the lanes served again
        ];
        let words = waterfall_with(folded, &insert, Some(SAMPLE));
        assert!(!waterfalls(&words).contains(&true), "folded {folded}");
    }
}

/// D2: a scalar round counter read by a vector instruction in the served window.
#[test]
fn a_waterfall_whose_body_reads_a_round_counter_is_refused() {
    const SAMPLE: u32 = 0xF09C_0F08;
    for folded in [false, true] {
        let insert = [sop2(S_ADD_U32, 24, 24, k(1)), vop1(V_MOV, 20, 24)];
        let words = waterfall_with(folded, &insert, Some(SAMPLE));
        assert!(!waterfalls(&words).contains(&true), "folded {folded}");
        // (the counter itself, unread, is D3's: refused for leaving the block or not)
    }
}

// --- several console waves -------------------------------------------------------------------

/// A group of `threads` console wave64 threads with 512 bytes of LDS and 5 user SGPRs, the group
/// ID x in s5 and the thread-group info in s6.
fn group(body: &[u32], threads: u32) -> NativeProgram {
    let mut n = native(body);
    n.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7 | 1 << 10 | 1 << 15, threads: [threads, 1, 1] });
    n
}

/// `s20 = 0; do { lds[v0] = v0; s20++; } while (s20 < bound);` after `pre`, then a barrier and
/// `v1 = lds[v0]`.
fn counted(pre: &[u32], bound: u32) -> Vec<u32> {
    let mut w = pre.to_vec();
    w.push(sop1(S_MOV_B32, 20, k(0)));
    let top = w.len();
    w.extend(ds_write(0, 0));
    w.push(sop2(S_ADD_U32, 20, 20, k(1)));
    w.push(sopc(S_CMP_LT_U32, 20, bound));
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(sopp(SCC1, back));
    w.extend([S_WAITCNT_LGKM, S_BARRIER]);
    w.extend(ds_read(1, 0));
    w.push(S_WAITCNT_LGKM);
    w
}

fn admitted(native: &NativeProgram) -> bool {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let StageIo::Cs(cs) = native.io else { unreachable!() };
    let all = super::lower::all_lane_blocks(&st).expect("no indirect exit");
    super::multi_wave::admits(&p, &st, &cs, exact_loop::Memory { native, res: &res }, &all)
}

#[test]
fn a_loop_counted_by_a_user_sgpr_is_alike_in_every_console_wave() {
    assert!(admitted(&group(&counted(&[], 0), 128)));
    assert!(admitted(&group(&counted(&[], 0), 256)));
    // (one console wave is the split it already has; a partial wave is not one of 64)
    assert!(!admitted(&group(&counted(&[], 0), 64)));
    assert!(!admitted(&group(&counted(&[], 0), 96)));
}

/// The mutants of model U: a bound the console waves may differ in.
#[test]
fn a_loop_counted_by_a_scalar_the_waves_differ_in_is_refused() {
    // WaveReadLaneFirst of the thread ID
    let first = counted(&[vop1(V_READFIRSTLANE, 21, v(0))], 21);
    assert!(!admitted(&group(&first, 128)));
    // the thread-group info SGPR (the wave's ID in the group)
    assert!(!admitted(&group(&counted(&[], 6), 128)));
    // set under a lane branch: only a wave some lane of which takes it
    let guarded = [
        sop1(S_MOV_B32, 21, k(0)),
        vopc(CMP_GT_U32, k(16), 0),
        sop1(S_AND_SAVEEXEC, 30, VCC),
        sopp(EXECZ, 1),
        sop1(S_MOV_B32, 21, k(1)),
        sop1(S_MOV_B64, EXEC, 30),
    ];
    assert!(!admitted(&group(&counted(&guarded, 21), 128)));
}

/// End to end: with the switch (and the program in its selection) a group of two console waves
/// with LDS takes the direct wave32 split; with it off the translation is as before.
#[test]
fn the_v2_switch_splits_a_group_of_two_console_waves_with_lds() {
    let native = group(&counted(&[], 0), 128);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
    let unset_wave = super::last_wave();
    let off = exact_loop::with_v2(false, || exact_loop::with_on(true, || emit_on_wave32(&native, &p))).map(|s| s.dxil).ok();
    assert_eq!(off, unset, "off: as before the switch");
    let on = exact_loop::with_v2(true, || exact_loop::with_on(true, || emit_on_wave32(&native, &p))).expect("the split");
    assert_eq!(super::last_wave(), Some(32), "a direct wave32 split (was {unset_wave:?})");
    assert_ne!(Some(on.dxil), unset);
    // not selected: unchanged
    let unselected = exact_loop::with_v2(true, || exact_loop::with_on(false, || emit_on_wave32(&native, &p))).map(|s| s.dxil).ok();
    assert_eq!(unselected, unset);
}

/// `v1 = 0; do { lds[v0] = v0; v1++; } while (v0 > v1)` on VCC per lane, a barrier, a read.
fn lane_loop_vcc() -> Vec<u32> {
    let mut w = vec![vop1(V_MOV, 1, k(0))];
    let top = w.len();
    w.extend(ds_write(0, 0));
    w.push(vop2(V_ADD, 1, k(1), 1));
    w.push(vopc(CMP_GT_U32, v(0), 1));
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(sopp(VCCNZ, back));
    w.extend([S_WAITCNT_LGKM, S_BARRIER]);
    w.extend(ds_read(2, 0));
    w.push(S_WAITCNT_LGKM);
    w
}

/// The compiler's shape: EXEC narrowed to the lanes still looping, restored after.
fn lane_loop_exec() -> Vec<u32> {
    let mut w = vec![sop1(S_MOV_B64, 30, EXEC), vop1(V_MOV, 1, k(0))];
    let top = w.len();
    w.extend(ds_write(0, 0));
    w.push(vop2(V_ADD, 1, k(1), 1));
    w.push(vopc(CMP_GT_U32, v(0), 1));
    w.push(sop2(S_AND_B64, EXEC, EXEC, VCC));
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(sopp(EXECNZ, back));
    w.push(sop1(S_MOV_B64, EXEC, 30));
    w.extend([S_WAITCNT_LGKM, S_BARRIER]);
    w.extend(ds_read(2, 0));
    w.push(S_WAITCNT_LGKM);
    w
}

/// A per-lane loop counting its rounds in s21 (no LDS), then `counted(.., bound = s21)`.
fn lane_loop_scalar(exec: bool) -> Vec<u32> {
    let mut w = vec![sop1(S_MOV_B32, 21, k(0)), vop1(V_MOV, 1, k(0))];
    if exec {
        w.insert(0, sop1(S_MOV_B64, 30, EXEC));
    }
    let top = w.len();
    w.push(vop2(V_ADD, 1, k(1), 1));
    w.push(sop2(S_ADD_U32, 21, 21, k(1)));
    w.push(vopc(CMP_GT_U32, v(0), 1));
    if exec {
        w.push(sop2(S_AND_B64, EXEC, EXEC, VCC));
    }
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(sopp(if exec { EXECNZ } else { VCCNZ }, back));
    if exec {
        w.push(sop1(S_MOV_B64, EXEC, 30));
    }
    counted(&w, 21)
}

/// A per-lane loop of several blocks: the LDS write under a lane branch in the body, the latch
/// a block of its own (the meetings around that region fall in the loop).
fn lane_loop_body_write() -> Vec<u32> {
    let mut w = vec![sop1(S_MOV_B64, 30, EXEC), vop1(V_MOV, 1, k(0))];
    let top = w.len();
    w.push(vop2(V_ADD, 1, k(1), 1));
    w.push(vopc(CMP_GT_U32, k(8), 0));
    w.push(sop1(S_AND_SAVEEXEC, 32, VCC));
    w.push(sopp(EXECZ, 2));
    w.extend(ds_write(0, 0));
    w.push(sop1(S_MOV_B64, EXEC, 32));
    w.push(vopc(CMP_GT_U32, v(0), 1));
    w.push(sop2(S_AND_B64, EXEC, EXEC, VCC));
    let back = top as i32 - (w.len() as i32 + 1);
    w.push(sopp(EXECNZ, back));
    w.push(sop1(S_MOV_B64, EXEC, 30));
    w.extend([S_WAITCNT_LGKM, S_BARRIER]);
    w.extend(ds_read(2, 0));
    w.push(S_WAITCNT_LGKM);
    w
}

/// A loop a lane branch leaves runs as many rounds as each console wave's last lane needs: an
/// LDS access, a barrier or a meeting in it, or a scalar counting its rounds, is refused.
#[test]
fn a_loop_left_per_lane_with_lds_or_a_round_count_is_refused() {
    assert!(!admitted(&group(&lane_loop_vcc(), 128)));
    assert!(!admitted(&group(&lane_loop_exec(), 128)));
    assert!(!admitted(&group(&lane_loop_body_write(), 128)));
    for exec in [false, true] {
        assert!(!admitted(&group(&lane_loop_scalar(exec), 128)), "exec {exec}");
    }
}

/// `if (cond(sN)) lds[v0] = v0;` as the console compiler writes a scalar condition:
/// `s_cselect_b64 s[64:65], exec, 0` on SCC, `s_andn2_b64 vcc, exec, s[64:65]`,
/// `s_cbranch_vccnz` over the write. Then a barrier and a read.
fn scalar_if(sgpr: u32) -> Vec<u32> {
    let mut w = vec![
        sopc(S_CMP_LT_U32, sgpr, k(1)),
        sop2(S_CSELECT_B64, 64, EXEC, k(0)),
        sop2(S_ANDN2_B64, VCC, EXEC, 64),
        sopp(VCCNZ, 2),
    ];
    w.extend(ds_write(0, 0));
    w.extend([S_WAITCNT_LGKM, S_BARRIER]);
    w.extend(ds_read(1, 0));
    w.push(S_WAITCNT_LGKM);
    w
}

/// A branch on an EXEC select of SCC is a scalar branch: its SCC must be alike.
#[test]
fn a_scalar_branch_through_an_exec_select_needs_an_alike_scc() {
    // s0: a user SGPR (alike)
    assert!(admitted(&group(&scalar_if(0), 128)));
    // s6: the thread-group info SGPR (differs between console waves)
    assert!(!admitted(&group(&scalar_if(6), 128)));
    // s21 set under a lane branch
    let mut w = vec![
        sop1(S_MOV_B32, 21, k(0)),
        vopc(CMP_GT_U32, k(16), 0),
        sop1(S_AND_SAVEEXEC, 30, VCC),
        sopp(EXECZ, 1),
        sop1(S_MOV_B32, 21, k(1)),
        sop1(S_MOV_B64, EXEC, 30),
    ];
    w.extend(scalar_if(21));
    assert!(!admitted(&group(&w, 128)));
}
