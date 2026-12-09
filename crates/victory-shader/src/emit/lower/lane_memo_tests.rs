//! What a lowering's [`super::LaneFacts`] keeps on first ask (lane regions, all-lane
//! blocks, lane-constant masks) and what [`crate::structure::Bools::meet`] remembers
//! across calls are the answers made anew; and a [`Structured`] changed or cloned after a
//! lowering asked has its facts made anew.

use crate::emit::wave::WAVE_OR_V7_TO_S7;
use crate::emit::wave64_tests::native;
use crate::ir;
use crate::structure::{self, Bool, LaneExit, Meets, Structured};

use super::LaneFacts;
use super::lane_facts::lane_regions;

/// [`LaneFacts::all_lane_blocks`] as it was made before facts were kept: per block, in no
/// lane branch's region.
fn all_lane_blocks_anew(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// The forms lowering builds of `body`: per lane, loops wave-wide, loops per host wave.
fn forms(body: &[u32]) -> Vec<Structured> {
    let native = native(body);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let loops = super::loop_branches(&p, &st);
    vec![
        structure::structure_wide(&p, &loops).unwrap(),
        structure::structure_wide_host(&p, &st.wide, &loops, st.limited).unwrap(),
        st,
    ]
}

fn programs() -> Vec<Vec<u32>> {
    let mut reduce = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    reduce.extend_from_slice(&WAVE_OR_V7_TO_S7);
    reduce.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let looped = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBF87_FFFE, // s_cbranch_vccnz back to the compare
    ];
    let mut both = looped.clone();
    both.extend_from_slice(&reduce);
    vec![reduce, looped, both]
}

#[test]
fn lane_facts_kept_on_first_ask_are_the_ones_made_anew() {
    let mut regions = 0;
    for body in programs() {
        for st in forms(&body) {
            let anew = lane_regions(&st);
            regions += anew.as_ref().map_or(0, Vec::len);
            let facts = LaneFacts::new(&st);
            for _ in 0..2 {
                assert_eq!(facts.regions().map(|r| r.to_vec()), anew);
                assert_eq!(super::all_lane_blocks(&st), all_lane_blocks_anew(&st));
                assert_eq!(facts.all_lane_blocks().map(|a| a.to_vec()), all_lane_blocks_anew(&st));
                assert_eq!(facts.constant_masks(), super::lane_constant_masks(&st));
            }
        }
    }
    assert!(regions > 0, "no per-lane branch among the programs");
}

#[test]
fn meet_remembering_across_calls_answers_as_a_fresh_search() {
    for body in programs() {
        for st in forms(&body) {
            let whens = st.exits.iter().filter_map(|e| match *e {
                LaneExit::Branch { when, .. } => Some(when),
                _ => None,
            });
            let mut conds: Vec<Bool> = st.reach.clone();
            conds.extend(st.guards.iter().flatten().flatten().copied());
            conds.extend(whens);
            conds.extend(st.masks.values().copied());
            conds.extend([Bool::FALSE, Bool::TRUE]);
            for &a in &conds {
                for &b in &conds {
                    for (ha, hb) in [(true, true), (true, false), (false, true), (false, false)] {
                        let q = [(a, ha), (b, hb)];
                        let fresh = st.bools.meet_seen(&q, &mut Meets::default());
                        assert_eq!(st.bools.meet(&q), fresh, "{q:?}");
                        assert_eq!(st.bools.meet(&[q[1], q[0], q[1]]), fresh, "{q:?}");
                    }
                }
            }
        }
    }
}

/// Emits `body` over the per-lane form `st` (the result does not matter: lowering asked for
/// the lane facts of `st` on the way).
fn emit_over(body: &[u32], p: &ir::Program, st: &Structured) {
    let native = native(body);
    let Ok(res) = crate::resource::track(p, &native.layout, native.stage, Some(st)) else { return };
    let Ok(io) = crate::io::raise(p, &native) else { return };
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).unwrap();
    let _ = crate::emit::emit(&c, &native, p, st, &io, &res);
}

#[test]
fn a_latch_made_host_wide_after_a_lowering_leaves_the_all_lane_blocks() {
    let programs = programs();
    let body = &programs[1];
    let native = native(body);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let loops = super::loop_branches(&p, &st);
    assert_eq!(loops.len(), 1);
    let latch = *loops.iter().next().unwrap();
    // The whole wave leaves the loop together: every lane runs the latch.
    let mut together = structure::structure_wide(&p, &loops).unwrap();
    assert!(together.wide.contains(&latch) && !together.host_wide.contains(&latch));
    assert!(LaneFacts::new(&together).all_lane_blocks().unwrap()[latch]);
    emit_over(body, &p, &together);
    assert!(super::all_lane_blocks(&together).unwrap()[latch]);

    // Each host wave leaves it on its own: the latch is no longer every lane's (no group
    // barrier may go there), in the changed Structured and in a clone of it.
    let mut clone = together.clone();
    together.host_wide.insert(latch);
    clone.host_wide.insert(latch);
    for st in [&together, &clone] {
        assert!(!super::all_lane_blocks(st).unwrap()[latch]);
        assert!(!LaneFacts::new(st).all_lane_blocks().unwrap()[latch]);
        assert_eq!(super::all_lane_blocks(st), all_lane_blocks_anew(st));
    }
    emit_over(body, &p, &clone);
    assert!(!super::all_lane_blocks(&clone).unwrap()[latch]);
}
