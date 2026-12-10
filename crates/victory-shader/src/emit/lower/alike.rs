//! Three more shapes of VGPR values the same in every lane that holds them, for
//! [`super::lane_uniform`]. A console wave64 program whose every first-lane read
//! (`v_readfirstlane`) reads such a value runs each 32-lane host half of a console wave on its
//! own: no exchange between the halves, no barriers in its branches.
//!
//! On for the programs `VICTORY_SHADER_LIGHTATLAS_W32` names ([`selected`]): `all`, or DXBC
//! digests separated by commas. Unset or empty, [`super::lane_uniform`] is unchanged.
//! - Whole-wave selects ([`More::whole_select`]).
//! - Loads from alike addresses ([`More::load`]).
//! - Joins of uniform branches ([`More::uniform_join`]).

use crate::fxhash::{FxHashMap, FxHashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

thread_local! {
    /// See [`with_more_alike`].
    static MORE_ALIKE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with [`More`]'s shapes counted by [`super::lane_uniform`] when `on`.
pub(in crate::emit) fn with_more_alike<R>(on: bool, f: impl FnOnce() -> R) -> R {
    if on {
        super::with_wave_mode(&MORE_ALIKE, f)
    } else {
        f()
    }
}

/// Whether `VICTORY_SHADER_LIGHTATLAS_W32` selects the program of this DXBC digest.
pub(in crate::emit) fn selected(digest: &[u8; 16]) -> bool {
    static CHOICE: std::sync::OnceLock<Choice> = std::sync::OnceLock::new();
    CHOICE
        .get_or_init(|| {
            // On by default (`all`); `0` or empty turns it off, a digest list narrows it.
            std::env::var("VICTORY_SHADER_LIGHTATLAS_W32").map_or(Choice::All, |v| Choice::parse(&v))
        })
        .selects(digest)
}

/// The value of `VICTORY_SHADER_LIGHTATLAS_W32`.
#[derive(Debug, PartialEq, Eq)]
enum Choice {
    All,
    Digests(Vec<[u8; 16]>),
}

impl Choice {
    fn parse(value: &str) -> Choice {
        if matches!(value.trim(), "all" | "1") {
            Choice::All
        } else {
            Choice::Digests(super::super::parse_paired_digests(value))
        }
    }

    fn selects(&self, digest: &[u8; 16]) -> bool {
        match self {
            Choice::All => true,
            Choice::Digests(list) => list.binary_search(digest).is_ok(),
        }
    }
}

/// What the three shapes need to know about a program.
pub(super) struct More {
    /// Masks set by `s_cselect_b64 m, exec, 0` (or `0, exec`) in a block the wave runs at
    /// most once, by the mask's low dword: the lane's EXEC bit at the select.
    selects: FxHashMap<Value, Bool>,
    /// The program stores to memory or does an atomic on it (buffer, flat or image).
    writes: bool,
    /// Each block's immediate dominator ([`crate::ir::idoms`]).
    idom: Vec<usize>,
}

impl More {
    /// `None` unless [`with_more_alike`] turned the shapes on.
    pub(super) fn new(p: &Program, st: &Structured) -> Option<More> {
        if !MORE_ALIKE.get() {
            return None;
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            index[b] = n;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &index);
        let mut selects = FxHashMap::default();
        let mut writes = false;
        for (b, block) in p.blocks.iter().enumerate() {
            for inst in &block.insts {
                let name = inst.name();
                writes |= matches!(
                    inst.fields,
                    Fields::Buffer { .. }
                        | Fields::Flat { .. }
                        | Fields::Image { .. }
                        | Fields::Smem { .. }
                ) && (name.contains("store") || name.contains("atomic"));
                if let Some((mask, exec)) = whole_select(st, inst)
                    && !on_cycle(p, b)
                {
                    selects.insert(mask, exec);
                }
            }
        }
        Some(More {
            selects,
            writes,
            idom,
        })
    }

    /// Whether the mask `mask`, read in block `b`, has the same bit in every lane that
    /// reaches `b`. `s_cselect_b64 m, exec, 0` gives each lane SCC (one value for the
    /// console wave) where its EXEC bit is set and 0 elsewhere. A lane that reaches `b`
    /// with its EXEC bit set at the select has SCC: the select ran once (its block is on
    /// no cycle), and the EXEC bit is a function of values that do not change after it.
    pub(super) fn whole_select(&self, st: &Structured, b: usize, mask: Value) -> bool {
        self.selects
            .get(&mask)
            .is_some_and(|&exec| !st.bools.meet(&[(st.reach[b], true), (exec, false)]))
    }

    /// Whether `inst`, run by every lane that reaches it, loads the same value in every
    /// lane: an address from values the same in every lane, read where the memory does not
    /// change while the program runs. On the console every lane loads at once; split in two
    /// host waves, the halves load at different times, so the equality holds in both halves
    /// only for memory nothing writes in between:
    /// - A sample with an explicit level (`image_sample_l*`, `image_sample_lz*`) reads a
    ///   texture through a sampler, which only a read-only view gives; the dispatch writes
    ///   no texture it samples.
    /// - A buffer load counts only in a program with no store and no atomic (buffer, flat,
    ///   image).
    ///
    /// Loads that keep part of their destination (`d16`, `tfe`, `lwe`) or write LDS do not
    /// count. The old destination a load also reads is only kept in lanes that do not run it.
    pub(super) fn load(&self, inst: &Inst, same: &FxHashSet<Value>) -> bool {
        let name = inst.name();
        let addr = match &inst.fields {
            Fields::Image {
                addr,
                sampler: Some(_),
                d16: false,
                tfe: false,
                lwe: false,
                ..
            } if name.starts_with("image_sample_l") => addr.as_slice(),
            Fields::Buffer {
                addr,
                offen,
                idxen,
                lds: false,
                tfe: false,
                ..
            } if !self.writes && name.starts_with("buffer_load_") && !name.contains("d16") => {
                if *offen || *idxen {
                    std::slice::from_ref(addr)
                } else {
                    &[]
                }
            }
            _ => return false,
        };
        addr.iter().all(|op| match *op {
            Operand::Vector { reg, dwords } => (0..dwords).all(|i| {
                reg.checked_add(i)
                    .and_then(|r| inst.read(Reg::V(r)))
                    .is_some_and(|v| same.contains(&v))
            }),
            _ => true,
        })
    }

    /// Whether every lane reaching block `j` came by the same predecessor: every branch from
    /// `j`'s immediate dominator to `j` sends all lanes one way (a jump, or a condition on
    /// scalars and values the same in every lane), and no path back from `j` to its
    /// dominator goes through `j`. A phi of values the same in every lane is then one too.
    pub(super) fn uniform_join(
        &self,
        p: &Program,
        st: &Structured,
        same: &FxHashSet<Value>,
        j: usize,
    ) -> bool {
        let dom = self.idom[j];
        if p.blocks[j].phis.is_empty()
            || dom == usize::MAX
            || dom == j
            || !uniform_exit(st, same, dom)
        {
            return false;
        }
        let mut seen = vec![false; p.blocks.len()];
        let mut work = p.blocks[j].preds.clone();
        while let Some(q) = work.pop() {
            if q == dom || std::mem::replace(&mut seen[q], true) {
                continue;
            }
            if q == j || !uniform_exit(st, same, q) {
                return false;
            }
            work.extend_from_slice(&p.blocks[q].preds);
        }
        true
    }
}

/// The mask (low dword) and the EXEC bit there of `s_cselect_b64 m, exec, 0`, `0, exec` or
/// `exec, exec`.
fn whole_select(st: &Structured, inst: &Inst) -> Option<(Value, Bool)> {
    let Fields::Sop {
        dst: Some(Operand::Scalar { code, .. }),
        src,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let exec = |o: &Operand| matches!(*o, Operand::Scalar { code, .. } if code == EXEC);
    if inst.name() != "s_cselect_b64"
        || !src.iter().any(exec)
        || !src.iter().all(|o| exec(o) || *o == Operand::Const(128))
    {
        return None;
    }
    let bit = st.masks.get(&inst.read(Reg::S(EXEC))?).copied()?;
    Some((inst.write(Reg::S(*code))?, bit))
}

/// Whether block `b` can run again after it ran.
fn on_cycle(p: &Program, b: usize) -> bool {
    let mut seen = vec![false; p.blocks.len()];
    let mut work = p.blocks[b].exit.successors();
    while let Some(s) = work.pop() {
        if s == b {
            return true;
        }
        if !std::mem::replace(&mut seen[s], true) {
            work.extend(p.blocks[s].exit.successors());
        }
    }
    false
}

fn uniform_exit(st: &Structured, same: &FxHashSet<Value>, b: usize) -> bool {
    match st.exits[b] {
        LaneExit::Jump(_) => true,
        LaneExit::Branch { when, .. } => st.bools.support(when).iter().all(|a| match a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => same.contains(v),
            _ => false,
        }),
        LaneExit::End | LaneExit::Indirect => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    const V2_IS_11: u32 = 0x7E04_028B; // v_mov_b32 v2, 11
    const LANE_TEST: u32 = 0x7D84_0080; // v_cmp_eq_u32 vcc, 0, v0
    const ALIKE_TEST: u32 = 0x7D84_0480; // v_cmp_eq_u32 vcc, 0, v2
    const SCALAR_TEST: u32 = 0xBF06_8008; // s_cmp_eq_u32 s8, 0
    const SAVE_EXEC: u32 = 0xBE86_246A; // s_and_saveexec_b64 s[6:7], vcc
    const RESTORE_EXEC: u32 = 0x88FE_067E; // s_or_b64 exec, exec, s[6:7]
    const SELECT_EXEC: u32 = 0x8584_807E; // s_cselect_b64 s[4:5], exec, 0
    const SELECT_BY_MASK: [u32; 2] = [0xD501_0001, 0x0012_0480]; // v_cndmask_b32 v1, 0, v2, s[4:5]
    const LOAD: [u32; 2] = [0xE030_2000, 0x8000_0102]; // buffer_load_dword v1, v2, s[0:3], 0 idxen
    const LOAD_BY_LANE: [u32; 2] = [0xE030_2000, 0x8000_0100]; // buffer_load_dword v1, v0, ...
    const BUFFER_STORE: [u32; 2] = [0xE070_2000, 0x8000_0302]; // buffer_store_dword v3, v2, ...
    const IMAGE_STORE: [u32; 2] = [0xF020_0F08, 0x0000_0804]; // image_store v[8:11], v[4:5], s[0:7] 2D
    const SAMPLE: [u32; 2] = [0xF09C_0F08, 0x0040_0804]; // image_sample_lz v[8:11], v[4:5], s[0:7], s[8:11] 2D

    fn program(words: &[u32]) -> Program {
        let code: Vec<u8> = words
            .iter()
            .chain(&[S_ENDPGM])
            .flat_map(|w| w.to_le_bytes())
            .collect();
        crate::ir::build(&code, true, 16).unwrap()
    }

    /// Whether the value the first `name` writes to `v{reg}` is the same in every lane, with
    /// the shapes on (`more`) or off. No block counts as one every lane runs, so joins count
    /// only by [`More::uniform_join`].
    fn alike(words: &[u32], name: &str, reg: u8, more: bool) -> bool {
        let p = program(words);
        let st = crate::structure::structure(&p).unwrap();
        let value = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.name() == name)
            .unwrap_or_else(|| panic!("no {name}"))
            .write(Reg::V(reg))
            .unwrap();
        let all = vec![p.blocks.len() == 1; p.blocks.len()];
        with_more_alike(more, || super::super::lane_uniform(&p, &st, &all)).contains(&value)
    }

    /// Whether the (only) phi of `v{reg}` is the same in every lane, as [`alike`].
    fn joined(words: &[u32], reg: u8, more: bool) -> bool {
        let p = program(words);
        let st = crate::structure::structure(&p).unwrap();
        let phi = p
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .find(|phi| phi.reg == Reg::V(reg))
            .expect("a phi");
        let all = vec![false; p.blocks.len()];
        with_more_alike(more, || super::super::lane_uniform(&p, &st, &all)).contains(&phi.value)
    }

    /// `if (v0 == 0) { s_cselect_b64 s[4:5], exec, 0 (on s8 == 0); [select] } [select]`: the
    /// lanes in the branch all have SCC; past the branch the others have 0.
    fn select_in_branch(inside: bool) -> Vec<u32> {
        let mut w = vec![V2_IS_11, LANE_TEST, SAVE_EXEC];
        let body: &[u32] = if inside {
            &[
                SCALAR_TEST,
                SELECT_EXEC,
                SELECT_BY_MASK[0],
                SELECT_BY_MASK[1],
            ]
        } else {
            &[SCALAR_TEST, SELECT_EXEC]
        };
        w.push(0xBF88_0000 | body.len() as u32); // s_cbranch_execz past the body
        w.extend_from_slice(body);
        w.push(RESTORE_EXEC);
        if !inside {
            w.extend_from_slice(&SELECT_BY_MASK);
        }
        w
    }

    #[test]
    fn a_whole_wave_select_is_alike_where_every_lane_ran_it() {
        let words = select_in_branch(true);
        assert!(alike(&words, "v_cndmask_b32", 1, true));
        assert!(!alike(&words, "v_cndmask_b32", 1, false));
    }

    #[test]
    fn a_whole_wave_select_is_not_alike_past_lanes_that_skipped_it() {
        assert!(!alike(&select_in_branch(false), "v_cndmask_b32", 1, true));
    }

    #[test]
    fn a_whole_wave_select_in_a_loop_does_not_count() {
        // do { s_cselect_b64 s[4:5], exec, 0 (on s8 == 0); lanes with v0 != 0 leave } while
        // a lane is left: past the loop, only the lanes that left last have SCC
        let mut w = vec![V2_IS_11, 0xBE86_047E]; // s_mov_b64 s[6:7], exec
        w.extend_from_slice(&[SCALAR_TEST, SELECT_EXEC, 0x7DA4_0080]); // v_cmpx_eq_u32 exec, 0, v0
        w.extend_from_slice(&[0xBF89_FFFC, 0xBEFE_0406]); // s_cbranch_execnz to the head; s_mov_b64 exec, s[6:7]
        w.extend_from_slice(&SELECT_BY_MASK);
        let selects = |words: &[u32]| {
            let p = program(words);
            let st = crate::structure::structure(&p).unwrap();
            with_more_alike(true, || More::new(&p, &st))
                .unwrap()
                .selects
                .len()
        };
        assert_eq!(selects(&w), 0);
        assert_eq!(selects(&select_in_branch(true)), 1);
    }

    #[test]
    fn a_load_from_an_alike_address_is_alike_in_a_program_that_writes_no_memory() {
        let words = [V2_IS_11, LOAD[0], LOAD[1]];
        assert!(alike(&words, "buffer_load_dword", 1, true));
        assert!(!alike(&words, "buffer_load_dword", 1, false));
        assert!(!alike(
            &[V2_IS_11, LOAD_BY_LANE[0], LOAD_BY_LANE[1]],
            "buffer_load_dword",
            1,
            true
        ));
    }

    #[test]
    fn a_buffer_load_is_not_alike_in_a_program_that_stores() {
        for store in [BUFFER_STORE, IMAGE_STORE] {
            let words = [V2_IS_11, LOAD[0], LOAD[1], store[0], store[1]];
            assert!(!alike(&words, "buffer_load_dword", 1, true), "{store:08x?}");
        }
    }

    #[test]
    fn a_sample_from_an_alike_address_is_alike_beside_an_image_store() {
        // v4, v5 = 11: the coordinates
        let words = [
            0x7E08_028B,
            0x7E0A_028B,
            SAMPLE[0],
            SAMPLE[1],
            IMAGE_STORE[0],
            IMAGE_STORE[1],
        ];
        assert!(alike(&words, "image_sample_lz", 8, true));
        assert!(!alike(&words, "image_sample_lz", 8, false));
        let by_lane = [0x7E08_0300, 0x7E0A_028B, SAMPLE[0], SAMPLE[1]]; // v4 = v0
        assert!(!alike(&by_lane, "image_sample_lz", 8, true));
    }

    /// `if (test) v1 = 11; else v1 = 12;` then a read of v1, after `test` (`vcc` for a
    /// vector compare) and its branch.
    fn diamond(test: u32, branch: u32) -> Vec<u32> {
        vec![
            test,
            branch | 2,  // to the else
            0x7E02_028B, // v_mov_b32 v1, 11
            0xBF82_0001, // s_branch to the join
            0x7E02_028C, // else: v_mov_b32 v1, 12
            0x7E06_0301, // join: v_mov_b32 v3, v1
        ]
    }

    #[test]
    fn a_join_of_a_scalar_branch_is_alike() {
        let words = diamond(SCALAR_TEST, 0xBF85_0000); // s_cbranch_scc1
        assert!(joined(&words, 1, true));
        assert!(!joined(&words, 1, false));
    }

    #[test]
    fn a_join_of_a_branch_on_an_alike_compare_is_alike() {
        let mut words = vec![V2_IS_11];
        words.extend(diamond(ALIKE_TEST, 0xBF87_0000)); // s_cbranch_vccnz
        assert!(joined(&words, 1, true));
    }

    #[test]
    fn a_join_of_a_lane_branch_is_not_alike() {
        let words = diamond(LANE_TEST, 0xBF87_0000); // s_cbranch_vccnz
        assert!(!joined(&words, 1, true));
    }

    #[test]
    fn a_join_with_a_lane_branch_inside_is_not_alike() {
        // if (s8 == 0) { v1 = 11 } else { if (v0 == 0) v1 = 12; else v1 = 13; } v3 = v1
        let words = [
            SCALAR_TEST,
            0xBF85_0002, // s_cbranch_scc1 to the else
            0x7E02_028B, // v_mov_b32 v1, 11
            0xBF82_0005, // s_branch to the join
            LANE_TEST,   // else
            0xBF87_0002, // s_cbranch_vccnz to the inner else
            0x7E02_028C, // v_mov_b32 v1, 12
            0xBF82_0001, // s_branch to the join
            0x7E02_028D, // inner else: v_mov_b32 v1, 13
            0x7E06_0301, // join: v_mov_b32 v3, v1
        ];
        assert!(!joined(&words, 1, true));
    }

    #[test]
    fn the_switch_reads_all_or_digests() {
        let a = [0xAB; 16];
        let b = [0xCD; 16];
        let hex = |d: &[u8; 16]| d.iter().map(|x| format!("{x:02x}")).collect::<String>();
        assert!(Choice::parse(" all ").selects(&a));
        assert!(!Choice::parse("").selects(&a));
        assert!(!Choice::parse("all,").selects(&a));
        let list = Choice::parse(&format!("{}, {}", hex(&b), "00".repeat(16)));
        assert!(list.selects(&b) && !list.selects(&a) && !list.selects(&[0; 16]));
    }

    #[test]
    fn the_shapes_are_off_outside_the_switch() {
        let p = program(&[V2_IS_11, LOAD[0], LOAD[1]]);
        let st = crate::structure::structure(&p).unwrap();
        assert!(More::new(&p, &st).is_none());
        assert!(with_more_alike(true, || More::new(&p, &st)).is_some());
        assert!(More::new(&p, &st).is_none());
    }
}
