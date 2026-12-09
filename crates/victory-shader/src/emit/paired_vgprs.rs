//! `VICTORY_WAVE64_PAIRED_VGPR_CAP`: a register budget for preferring the paired form of a
//! split console wave64 program (`super::emit_paired`), from the console program's live
//! VGPRs instead of its declared count.
//!
//! The paired form keeps every lane-dependent console value twice per host lane (lanes t and
//! t + 32), so its register demand is about twice the console's live VGPRs. The rules
//! `VICTORY_WAVE64_PAIRED_COST` adds (`super::paired_fits`, `super::paired_pays`) double the
//! *declared* count, which is the console's allocation (its highest register, rounded up),
//! and the digest lists pair first whatever the registers. With the cap set, a preference for
//! the paired form (a digest list, the LDS preference, the §S2 rule) needs twice the live
//! estimate plus [`HEADROOM`] to fit the cap, and those rules read the live estimate.
//!
//! Only preferences: the paired form tried last, as the final exact form before the
//! approximate ones, stays: spilling registers is slower, an approximate form is wrong.

use crate::gfx10::Fields;
use crate::ir::{self, Reg};
use crate::native::{NativeProgram, StageIo};
use crate::structure::Structured;

/// What the paired form leaves of the cap for the translation's own values (thread numbers,
/// addresses, the halves' masks): `super::PAIRED_GPRS` below `super::HOST_GPRS`.
pub const HEADROOM: u32 = 16;

/// The cap `1` (or `on`) means: the host's registers per thread (AGX: r0-r127).
pub const DEFAULT_CAP: u32 = 128;

/// The cap in host registers per thread, or `None` (unset, empty, `0` or not understood:
/// the rules as before). Part of the shader cache key.
pub fn cap() -> Option<u32> {
    #[cfg(test)]
    if let Some(cap) = TEST_CAP.get() {
        return cap;
    }
    static CAP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| parse(&std::env::var("VICTORY_WAVE64_PAIRED_VGPR_CAP").unwrap_or_default()))
}

/// See [`cap`]: `1`/`on` the default cap, a number of registers from [`HEADROOM`] to 256.
pub fn parse(value: &str) -> Option<u32> {
    match value.trim() {
        "1" | "on" => Some(DEFAULT_CAP),
        v => v.parse().ok().filter(|n| (HEADROOM..=256).contains(n)),
    }
}

/// Whether the paired form of a program with `live` console VGPRs fits `cap`.
pub fn under_cap(cap: u32, live: u16) -> bool {
    2 * u32::from(live) + HEADROOM <= cap
}

type Set = [u64; 4];

fn insert(set: &mut Set, v: u8) {
    set[usize::from(v / 64)] |= 1 << (v % 64);
}

fn count(set: &Set, defined: &Set) -> u32 {
    set.iter()
        .zip(defined)
        .map(|(s, d)| (s & d).count_ones())
        .sum()
}

fn union(a: &mut Set, b: &Set) {
    for (x, y) in a.iter_mut().zip(b) {
        *x |= y;
    }
}

fn vgpr(r: &Reg) -> Option<u8> {
    match *r {
        Reg::V(v) => Some(v),
        _ => None,
    }
}

/// Whether the result of a VALU opcode is 16 bits: GFX10 writes it into one half of the
/// destination and keeps the other (`emit/lower.rs` `low_half`). The first type in the name
/// is the result's (`v_cvt_f16_f32`, `v_mad_u32_u16`); packed results are whole.
fn half_result(name: &str) -> bool {
    if name.starts_with("v_pk_") || name.starts_with("v_cvt_pk") {
        return false;
    }
    name.split('_')
        .skip(1)
        .find(|t| {
            t.len() >= 2
                && b"fiub".contains(&t.as_bytes()[0])
                && t[1..].bytes().all(|c| c.is_ascii_digit())
        })
        .is_some_and(|t| matches!(&t[1..], "16" | "8"))
}

/// Whether `inst` writes every dword of its VGPR destinations whole in each lane that runs
/// it, so the old values are not read: not an accumulator (`v_fmac*`, `v_mac*`, `v_dot*c`),
/// a lane write, an M0-relative or swapped destination, a 16-bit half, an SDWA preserve, an
/// `op_sel` high half, DPP or `v_permlane*` with FI and BOUND_CTRL clear (lanes whose source
/// lane is off keep their value, with or without an EXEC guard: `emit/lower.rs`), a d16 load
/// or an atomic. Anything not listed as whole keeps the old values.
fn whole_destination(inst: &ir::Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            !(name.contains("mac")
                || name.starts_with("v_permlane") && v.opsel & 3 == 0
                || name.starts_with("v_fma_mix") && name != "v_fma_mix_f32"
                || name.starts_with("v_dot") && name.contains("c_")
                || name.contains("writelane")
                || name.contains("rel")
                || name.contains("swap")
                || half_result(name)
                || v.opsel >> 3 & 1 != 0
                || v.dpp.is_some()
                || v.sdwa.is_some_and(|s| s.dst_sel < 6 && s.dst_unused == 2))
        }
        Fields::Vintrp { .. } => matches!(name, "v_interp_p1_f32" | "v_interp_mov_f32"),
        Fields::Ds { .. } | Fields::Buffer { .. } | Fields::Flat { .. } => {
            !name.contains("d16") && !name.contains("atomic")
        }
        Fields::Image { d16, .. } => !d16 && !name.contains("atomic"),
        _ => false,
    }
}

/// One instruction's VGPRs: those it reads (the old values it keeps among them) and writes.
struct Step {
    reads: Vec<u8>,
    writes: Vec<u8>,
    /// The writes replace the old values ([`whole_destination`], in every lane that keeps
    /// running: no guard).
    kills: bool,
}

/// Runs `step` on every block, then again on the `next` blocks of each block it changed,
/// until nothing changes: the block summaries' dataflow (as `ir::liveness`, by worklist).
fn solve(next: &[Vec<usize>], mut step: impl FnMut(usize) -> bool) {
    let mut work: Vec<usize> = (0..next.len()).collect();
    let mut queued = vec![true; next.len()];
    while let Some(b) = work.pop() {
        queued[b] = false;
        if step(b) {
            for &q in &next[b] {
                if !std::mem::replace(&mut queued[q], true) {
                    work.push(q);
                }
            }
        }
    }
}

/// The most VGPR dwords of `p` live at once: at each instruction, those live after it and
/// those it writes. A write's implicit read of its destination's old value is left out only
/// where the write is proven whole: no lane outside EXEC keeps the old value (`st` has no
/// guard on it, so the lowering reads none, `emit/lower.rs` `write_placed`) and the
/// destination is replaced whole ([`whole_destination`]). Registers no path has set yet
/// (neither `initialized` on entry, see [`initialized`], nor written) are not counted: an
/// old value of theirs is undefined. So this is the program's demand, not its allocation.
/// At most `p.vgprs`.
pub fn live(p: &ir::Program, st: &Structured, initialized: &[u8]) -> u16 {
    let n = p.blocks.len();
    let mut steps: Vec<Vec<Step>> = Vec::with_capacity(n);
    for (b, block) in p.blocks.iter().enumerate() {
        let mut out = Vec::with_capacity(block.insts.len());
        for (i, inst) in block.insts.iter().enumerate() {
            let mut reads: Vec<u8> = ir::operand_reads(p, inst).iter().filter_map(vgpr).collect();
            let writes: Vec<u8> = inst.writes.iter().filter_map(|(r, _)| vgpr(r)).collect();
            let whole = whole_destination(inst);
            let guarded = st
                .guards
                .get(b)
                .and_then(|g| g.get(i))
                .is_none_or(Option::is_some);
            let kills = whole && !guarded;
            if !kills {
                reads.extend(&writes);
            }
            out.push(Step {
                reads,
                writes,
                kills,
            });
        }
        steps.push(out);
    }
    let mut entry = [0; 4];
    for &r in initialized {
        insert(&mut entry, r);
    }
    let succs: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let mut preds = vec![Vec::new(); n];
    for (b, s) in succs.iter().enumerate() {
        for &s in s {
            preds[s].push(b);
        }
    }
    // Per block: the registers read before it kills them, those it kills, those it writes.
    let (mut uses, mut kills, mut writes) = (vec![[0; 4]; n], vec![[0; 4]; n], vec![[0; 4]; n]);
    for (b, block) in steps.iter().enumerate() {
        for step in block {
            for &r in &step.reads {
                if kills[b][usize::from(r / 64)] >> (r % 64) & 1 == 0 {
                    insert(&mut uses[b], r);
                }
            }
            for &w in &step.writes {
                insert(&mut writes[b], w);
                if step.kills {
                    insert(&mut kills[b], w);
                }
            }
        }
    }
    let live_out = |live_in: &[Set], b: usize| {
        let mut out = [0; 4];
        for &s in &succs[b] {
            union(&mut out, &live_in[s]);
        }
        out
    };
    // Backwards over the CFG from the block summaries.
    let mut live_in = vec![[0; 4]; n];
    solve(&preds, |b| {
        let out = live_out(&live_in, b);
        let inn: Set = std::array::from_fn(|w| uses[b][w] | out[w] & !kills[b][w]);
        inn != std::mem::replace(&mut live_in[b], inn)
    });
    // Forwards: the registers some path has set (those initialized on entry, then writes).
    let set_in = |set_out: &[Set], b: usize| {
        let mut set = if b == 0 || preds[b].is_empty() {
            entry
        } else {
            [0; 4]
        };
        for &q in &preds[b] {
            union(&mut set, &set_out[q]);
        }
        set
    };
    let mut set_out = vec![[0; 4]; n];
    solve(&succs, |b| {
        let mut out = set_in(&set_out, b);
        union(&mut out, &writes[b]);
        out != std::mem::replace(&mut set_out[b], out)
    });
    // Each block's instructions once, backwards, for the peak.
    let mut most = 0;
    for (b, block) in steps.iter().enumerate() {
        // what some path has set before each instruction, and after the last
        let mut set = set_in(&set_out, b);
        let mut before = Vec::with_capacity(block.len());
        for step in block {
            before.push(set);
            for &w in &step.writes {
                insert(&mut set, w);
            }
        }
        let mut live = live_out(&live_in, b);
        most = most.max(count(&live, &set));
        for (step, set_before) in block.iter().zip(&before).rev() {
            let mut busy = live;
            for &w in &step.writes {
                insert(&mut busy, w);
                if step.kills {
                    live[usize::from(w / 64)] &= !(1 << (w % 64));
                }
            }
            most = most.max(count(&busy, &set));
            for &r in &step.reads {
                insert(&mut live, r);
            }
            most = most.max(count(&live, set_before));
            set = *set_before;
        }
    }
    u16::try_from(most).unwrap_or(u16::MAX).min(p.vgprs)
}

/// The VGPRs the hardware sets before `p` runs: a compute program's thread IDs (v0 to v2,
/// `io::raise`), whether or not the program reads them before it writes them (a first write
/// under a narrowed EXEC keeps them for the other lanes). Other stages: the VGPRs `p` reads
/// before it writes them.
pub fn initialized(p: &ir::Program, native: &NativeProgram) -> Vec<u8> {
    match &native.io {
        StageIo::Cs(cs) => (0..cs.thread_id_vgprs()).collect(),
        _ => p.inputs.iter().filter_map(|(r, _)| vgpr(r)).collect(),
    }
}

#[cfg(test)]
thread_local! {
    /// A test's [`cap`], for its thread only.
    pub(super) static TEST_CAP: std::cell::Cell<Option<Option<u32>>> = const { std::cell::Cell::new(None) };
}
