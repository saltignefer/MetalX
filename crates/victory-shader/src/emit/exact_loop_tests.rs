//! [`super::exact_loop`]: the loops it accepts, the ones it refuses, and for each refusal the
//! check that makes it. A small interpreter of the console's wave (`Machine`) runs every
//! program as one wave of 64 lanes and as two waves of 32 (each the same program with only its
//! half's lanes on entry) over a grid of inputs: an accepted loop must give the same stores in
//! both, and each refused one, accepted with the check that refuses it left out, must not.
//! Halves share LDS, a UAV for atomics, and memory another wave writes between any two scalar
//! loads (each load reads a new value). A second oracle runs each lane of the entry alone
//! (`lanes_differ`): it sees a scalar set under a lane-mask branch that both halves take.

use std::collections::BTreeMap;
use crate::fxhash::FxHashMap;

use super::exact_loop::{self, Check};
use super::wave64_tests::{emit_on_wave32, native};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Exit, Program};
use crate::structure;

// --- a few GFX10 encodings ---------------------------------------------------------------

const VCC: u32 = 106;
const EXEC: u32 = 126;
/// A VGPR as a 9-bit source.
const fn v(n: u32) -> u32 {
    256 + n
}
/// An inline integer constant 0..=64.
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
fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}
fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}
fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}
const CMP_EQ_U32_S: u32 = 6;
const CMP_GE_U32_S: u32 = 9;
const S_ENDPGM: u32 = 0xBF81_0000;
const MOV_B32: u32 = 3;
const MOV_B64: u32 = 4;
const BCNT1_B64: u32 = 16;
const AND_SAVEEXEC: u32 = 36;
const ADD_U32: u32 = 0;
const AND_B64: u32 = 15;
const ANDN2_B64: u32 = 21;
const V_MOV: u32 = 1;
const V_READFIRSTLANE: u32 = 2;
const V_LSHRREV: u32 = 0x16;
const V_LSHLREV: u32 = 0x1A;
const V_AND: u32 = 0x1B;
const V_XOR: u32 = 0x1D;
const V_ADD: u32 = 0x25;
const V_FMAC: u32 = 0x2B;
const CMP_EQ_U32: u32 = 0xC2;
const CMP_GT_U32: u32 = 0xC4;
const CMPX_LT_U32: u32 = 0xD1;
const CMPX_EQ_U32: u32 = 0xD2;
const CMPX_GT_U32: u32 = 0xD4;
const CMPX_GE_U32: u32 = 0xD6;
const SCC0: u32 = 4;
const SCC1: u32 = 5;
const VCCZ: u32 = 6;
const EXECZ: u32 = 8;
const BRANCH: u32 = 2;
const S_BARRIER: u32 = 0xBF8A_0000;
const V_CNDMASK: u32 = 1;
const S_WAITCNT_VM0: u32 = 0xBF8C_3F70;
const M0: u32 = 124;
const XOR_B64: u32 = 0x13;
const V_MOVRELD: u32 = 0x42;
const V_MOVRELS: u32 = 0x43;
const V_SWAP: u32 = 0x65;
const EXECNZ: u32 = 9;
/// `buffer_atomic_<op> v<data>, off, s[8:11], 0 offset:2048 glc`
fn atomic(op: u32, data: u32) -> [u32; 2] {
    [0xE000_4800 | op << 18, 0x8002_0000 | data << 8]
}
/// [`atomic`] with `glc` (returning the old value) or without.
fn atomic_cache(op: u32, data: u32, glc: bool) -> [u32; 2] {
    let [w0, w1] = atomic(op, data);
    [if glc { w0 } else { w0 & !0x4000 }, w1]
}
const CSELECT_B64: u32 = 11;
const ATOMIC_SWAP: u32 = 0x30;
const ATOMIC_ADD: u32 = 0x32;
const ATOMIC_UMAX: u32 = 0x38;
/// `s_load_dwordx4 s[12:15], s[4:5], 64`: with [`with_views`] a second UAV.
const SECOND_UAV: [u32; 2] = [0xF408_0000 | 12 << 6 | 2, 125 << 25 | 64];
/// `words` (a buffer instruction on `s[8:11]`) on the second UAV, `s[12:15]`.
fn on_second(words: [u32; 2]) -> [u32; 2] {
    [words[0], words[1] + (1 << 16)]
}
/// `buffer_load_dword v<data>, v0, s[12:15], 0 offset:2048` (no `offen`): the atomics' address.
fn load_cell(data: u32) -> [u32; 2] {
    on_second([0xE000_0800 | 0x0C << 18, 0x8002_0000 | data << 8])
}
/// `buffer_load_dword v<data>, v<addr>, s[12:15], 0 offen offset:2048`
fn load_cell_at(data: u32, addr: u32) -> [u32; 2] {
    let [w0, w1] = load_cell(data);
    [w0 | 0x1000, w1 | addr]
}
/// `buffer_atomic_<op> v<data>, v<addr>, s[12:15], 0 offen offset:2048`
fn atomic_at(op: u32, data: u32, addr: u32) -> [u32; 2] {
    let [w0, w1] = on_second(atomic_cache(op, data, false));
    [w0 | 0x1000, w1 | addr]
}
/// `buffer_store_dword v<data>, v<addr>, s[8:11], 0 offen`
fn store(data: u32, addr: u32) -> [u32; 2] {
    [0xE070_1000, 0x8002_0000 | data << 8 | addr]
}

/// Words with branches to labels.
#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    labels: FxHashMap<&'static str, usize>,
    jumps: Vec<(usize, &'static str)>,
}

impl Asm {
    fn w(&mut self, words: &[u32]) -> &mut Self {
        self.words.extend_from_slice(words);
        self
    }

    fn at(&mut self, label: &'static str) -> &mut Self {
        self.labels.insert(label, self.words.len());
        self
    }

    fn br(&mut self, op: u32, label: &'static str) -> &mut Self {
        self.jumps.push((self.words.len(), label));
        self.words.push(0xBF80_0000 | op << 16);
        self
    }

    fn done(&self) -> Vec<u32> {
        let mut words = self.words.clone();
        for &(at, label) in &self.jumps {
            let offset = self.labels[label] as i32 - (at as i32 + 1);
            words[at] |= u32::from(offset as i16 as u16);
        }
        words
    }
}

/// What the test programs vary.
#[derive(Clone, Copy)]
struct Shape {
    store_in_loop: bool,
    branch_in_loop: bool,
    /// Refused shapes, each by one check.
    counter_after: bool,
    mask_as_data: bool,
    barrier: bool,
    lds_other_half: bool,
    first_lane: bool,
    revive: bool,
    two_exits: bool,
    /// A round cap (`s3`) leaving through a block of its own on the way to the restore, as the
    /// unrolled raymarchers do; `revive_capped` restores EXEC there first.
    capped: bool,
    revive_capped: bool,
    /// The refused shapes of the compiler correctness review (`r-astra-wave32-b1-exact-v2`).
    extra: Extra,
    /// A group barrier after the loop, and a store in the block that goes round again (the
    /// latch: then not only registers, so a lane at the loop limit cannot leave by the exit).
    barrier_after: bool,
    store_in_latch: bool,
}

/// Code in the loop body that makes a refused shape, each its counterexample.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Extra {
    None,
    /// `v_cmp_eq_u32 vcc, 40, v0; v_cndmask_b32 v9, exec_hi|vcc_hi, v9, vcc`: a mask register
    /// as the data operand of the instruction that also reads it as its mask.
    MaskOperandAsData { exec: bool },
    /// `s20 = 0; if (t < 32 | t even) s20 = 1;` under `s_cbranch_execz`, then `v9 += s20`.
    ScalarUnderExec { even: bool },
    /// `buffer_atomic_swap` of 0 in the loop and `buffer_atomic_add` of 1 after it.
    Atomic,
    /// `s_load_dword s20, s[2:3]` (or `s_buffer_load_dword s20, s[8:11]`), then `v9 += s20`.
    ScalarLoad { buffer: bool },
    /// `s_load_dwordx4 s[12:15], s[4:5], 0`: the UAV's descriptor again, from its table (no wave
    /// writes descriptors), accepted.
    DescriptorLoad,
    /// `if (v3 < 2) lanes leave the loop's mask (s_andn2_b64 s[68:69], s[68:69], exec)` under
    /// `s_cbranch_execz` (as `57724872` unrolled): a mask read past the branch that changes
    /// only active lanes' bits, accepted.
    LaneLocalMask,
    // --- the counterexamples of the second review (`r-astra-wave32-b1-exact-v3b`)
    /// `vcc = t < 32; if (vcc != 0) s[68:69] &= ~exec` under `s_cbranch_vccz` with EXEC whole:
    /// the console's wave clears every lane's bit when a low lane has VCC, the high half not.
    MaskUnderVcc,
    /// `s[74:75] = 0; if (t < 32) s[74:75] = s[68:69] & ~exec` under `s_cbranch_execz`, then
    /// `s[68:69] = s[74:75]`: a skip leaves `s[74:75]` at 0, not at the mask, and the high half
    /// leaves the loop.
    MaskIntoOther,
    /// `vcc = s[1:2]` (a mask held as a number), `v9 = vcc ? v3 : v9`: the lowering picks the
    /// lane's bit by console lane, which two host waves of 32 without console lanes lack.
    NumberSelect,
    /// After the loop: `s20 = 0; if (t < 32) s20 = 1` under `s_cbranch_execz`, `v9 += s20`.
    ScalarAfter,
    /// After the loop: `vcc = t == 40; v_cndmask_b32 v9, vcc_hi, v9, vcc`.
    MaskOperandAfter,
    /// `s_load_dwordx4 s[12:15], s[4:5], s2 offset:32` (a table descriptor at a computed offset,
    /// or with `dynamic` unset at byte 32 alone), `s_buffer_load_dword s20, s[12:15]`,
    /// `v9 += s20`: with [`with_views`] byte 32 is a CBV and byte 64 a UAV.
    DescriptorAt { dynamic: bool },
    // --- the counterexamples of the third review (`r-astra-wave32-b1-exact-v4`)
    /// `if (t < 32) { exec = s[72:73]; s[68:69] &= ~exec }` under `s_cbranch_execz`: EXEC
    /// widened back to the loop's before the in-place `m &= ~exec`, so the console's wave
    /// clears the high lanes' bits when a low lane takes the branch, the high half not.
    MaskAfterWiden,
    /// The loop goes round through one of two latches that only set registers (`s55 == 3`
    /// picks): at the loop limit, neither may take the other as the loop's exit.
    TwoLatches,
    /// `if (s2 == 3) return;` after the loop, before the group barrier of `barrier_after`.
    EarlyReturn,
    // --- `VICTORY_SHADER_WAVE32_PROVEN` (W12-155)
    /// A register-index waterfall over `v6 = (v3 + t) & 1` (`CS_PrescalarizeLightLoop`'s
    /// `v_movreld_b32`/`v_movrels_b32` by `m0`): `v[11 + v6] = v3; v13 = v[11 + v6]`, then
    /// `v9 += v13`. With `leak`, the waterfall's last index is read after it too (`v9 += s20`):
    /// the round order, which differs between the wave of 64 and its halves, is then seen.
    IndexWaterfall { leak: bool },
    // --- `VICTORY_SHADER_WAVE32_PROVEN_V3` (W12-219)
    /// S1: `even = t & 1 == 0`; by the scalar `s2 == 3` one of two paths, each `v9 += 1|2` then
    /// `if (any even lane) goto tail` under `s_cbranch_execz`; the tail `s20 = 2; v9 += s20` for
    /// the even lanes is shared by both. With `leak`, `v9 += s20` again after EXEC is restored.
    SharedTail { leak: bool },
    /// S2: `exec &= t < 48` (with `guard`, skipped by `s_cbranch_execz`), `s20 = 0`, then
    /// `if (vcc = exec & (s2 == 3 ? exec : 0)) s20 = 5` under `s_cbranch_vccz` and `v9 += s20`;
    /// without `guard` the add is after EXEC is restored. With `any_lane` the select's SCC is
    /// "some lane has `t < 32`" (`s_and_b64` of a compare), not a scalar. `at` places it in the
    /// loop, after it (where check 5 does not see the select of a mask's SCC), or before the
    /// prologue changes EXEC (then without the narrowing and its skip: the entry EXEC).
    WholeSelect { guard: bool, any_lane: bool, at: Place },
    /// S3: `buffer_atomic_add` of 1 in the loop (`buffer_atomic_swap` with `swap_loop`;
    /// returning the old value into `v9` with `glc`) and `buffer_atomic_add` of 1 after it, on
    /// the second UAV (the stores' is the first).
    CommutingAtomic { glc: bool, swap_loop: bool },
    // --- the counterexamples of the V3 review (`W12-219b`)
    /// S1: after the loop, `s20 = 0`, then a scalar loop of three rounds whose head `D`
    /// (`s20 += 1; v9 += s20`) is entered first from before it and then by
    /// `B: s_cbranch_execz J else D`, round 1 with `exec &= t < 32`: `D` dominates `B`.
    TailHeadsCycle,
    /// S1: as [`Extra::TailHeadsCycle`] with `D: s20 = the round` and `U: v9 += s20`, round 2
    /// going straight to `U` (a second way in).
    TailHeadsCycleTwo,
    /// S1 in the loop: [`Extra::SharedTail`] whose tail counts its runs, `s20 += 1; v9 += s20`.
    TailCounts,
    /// S2: the skip tests `exec &= t < 48`, the select's AND reads `exec &= t < 16`.
    SelectPastSkip,
    /// S3: in the loop `if (cell < 2) atomic_add(cell, 1)`; with `umax` the monotone pre-check
    /// `if (cell < v3) atomic_umax(cell, v3)`: `cell` a plain `buffer_load_dword` of the
    /// atomics' address. With `leak`, `cell` is read again (`v9 += cell` past the join), and
    /// with `gate_leak` the check's EXEC (`v9 += 1` at the join, before EXEC is restored).
    GatedAtomic { umax: bool, leak: bool, gate_leak: bool },
    /// S3: [`Extra::CommutingAtomic`]'s add in the loop, then `v9 += cell` by a plain load of
    /// its address after it.
    AtomicRead,
    // --- the counterexamples of the V3 review (`W12-219c`)
    /// S3: [`Extra::GatedAtomic`]'s monotone pre-check, its `old` (`v14`) then passed on as
    /// [`Launder`] says.
    Laundered(Launder),
    /// S3: [`Extra::CommutingAtomic`]'s add in the loop, then `v9 += cell` by a plain load of its
    /// address through the first UAV binding (`s[8:11]`), which may name the same resource.
    OtherBinding,
    /// S1 after the loop: `s20 = 0; if (s2 == 5) goto M; if (t < 32) { s20 = 5; if (s2 == 3)
    /// goto J } M: exec restored; v9 += s20; J:`: both ways out of the lane branch reach `M`, a
    /// shared tail with a second way in, and its phi of `s20` is read.
    MergeTwo,
}

/// How [`Extra::Laundered`] passes the pre-check's `old` (`v14`) on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Launder {
    /// `v_fmac_f32 v14, 0, v1; v9 += v14`: the destination is the accumulator.
    Fmac,
    /// `exec &= t < 32; v14 = 7; v14 += 1; exec restored; v9 += v14`: the lanes off keep `old`.
    NarrowWrite,
    /// `m0 = 0; v_movreld_b32 v11, v3; v9 += v14`: an M0-relative write over `v11..`.
    IndexedWrite,
    /// `v_swap_b32 v14, v13; v9 += v13`.
    Swap,
    /// The cell of the round's parity (`offen`) for `new = (t ^ 32) << 2`, loaded only in even
    /// rounds (`exec &= v13 == 0`, restored before the compare) and compared in every round: an
    /// odd round compares the last round's `old`.
    NarrowLoad,
    /// [`Launder::NarrowLoad`] loading in every round under the compare's EXEC: admitted.
    EveryRound,
}

/// The atomic operation of the S3 shapes, which write their results with it on the second UAV
/// (a plain store would be an access of the atomics' memory).
fn s3_op(extra: Extra) -> Option<u32> {
    match extra {
        Extra::CommutingAtomic { .. } | Extra::AtomicRead | Extra::OtherBinding | Extra::GatedAtomic { umax: false, .. } => Some(ATOMIC_ADD),
        Extra::GatedAtomic { umax: true, .. } | Extra::Laundered(_) => Some(ATOMIC_UMAX),
        _ => None,
    }
}

/// `v<data>` out to lane address `v<addr>`: [`store`], or with [`s3_op`] its atomic.
fn put(a: &mut Asm, extra: Extra, data: u32, addr: u32) {
    match s3_op(extra) {
        Some(op) => a.w(&atomic_at(op, data, addr)),
        None => a.w(&store(data, addr)),
    };
}

/// Where [`Extra::WholeSelect`] runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Place {
    Loop,
    After,
    Entry,
}

/// [`Extra::WholeSelect`]'s code.
fn whole_select(a: &mut Asm, extra: Extra) {
    let Extra::WholeSelect { guard, any_lane, at } = extra else { return };
    if at != Place::Entry {
        a.w(&[sop1(MOV_B64, 74, EXEC), vopc(CMPX_GT_U32, k(48), 0)]);
    }
    if guard {
        a.br(EXECZ, "select_join");
    }
    a.w(&[sop1(MOV_B32, 20, k(0))]);
    if any_lane {
        a.w(&[vopc(CMP_GT_U32, k(32), 0), sop2(AND_B64, 78, VCC, EXEC)]);
    } else {
        a.w(&[sopc(CMP_EQ_U32_S, 2, k(3))]);
    }
    a.w(&[sop2(CSELECT_B64, 76, EXEC, k(0)), sop2(AND_B64, VCC, EXEC, 76)]);
    a.br(VCCZ, "select_skip");
    a.w(&[sop1(MOV_B32, 20, k(5))]);
    a.at("select_skip");
    if guard || at == Place::Entry {
        a.w(&[vop2(V_ADD, 9, 20, 9)]);
    }
    if at == Place::Entry {
        return;
    }
    a.at("select_join").w(&[sop1(MOV_B64, EXEC, 74)]);
    if !guard {
        a.w(&[vop2(V_ADD, 9, 20, 9)]);
    }
}

/// The console compiler's lane-divergent loop (the sky raymarchers' form): lane `t` goes round
/// `((t >> s1) + s0) & 7` times, adding the round number plus one to v3, and leaves early once
/// v3 equals `(t ^ s2) & 15`; two wave-wide SCC exits, both to the restore of EXEC. v3 is then
/// stored at `4 t`.
fn sky_loop(shape: Shape) -> Vec<u32> {
    let mut a = Asm::default();
    a.w(&[
        vop2(V_LSHLREV, 1, k(2), 0),     // v1 = t << 2
        vop2(V_LSHRREV, 2, 1, 0),        // v2 = t >> s1
        vop2(V_ADD, 2, 0, 2),            // v2 += s0
        vop2(V_AND, 2, k(7), 2),         // v2 &= 7: the trip count
        vop1(V_MOV, 3, k(0)),            // v3 = 0
        vop2(V_XOR, 4, 2, 0),            // v4 = t ^ s2
        vop2(V_AND, 4, k(15), 4),        // v4 &= 15: the early-out value
        vop2(V_ADD, 5, k(64), 0),        // v5 = t + 64
        vop2(V_LSHLREV, 5, k(2), 5),     // v5 <<= 2: a second store slot
        vop2(V_XOR, 7, k(32), 0),        // v7 = t ^ 32: the other half's lane
        vop2(V_LSHLREV, 7, k(2), 7),     // v7 <<= 2
        vop2(V_ADD, 10, k(64), 0),       // v10 = t + 128
        vop2(V_ADD, 10, k(64), 10),
        vop2(V_LSHLREV, 10, k(2), 10),   // v10 <<= 2: a third store slot
        vop1(V_MOV, 9, k(0)),            // v9 = 0
    ]);
    if s3_op(shape.extra).is_some() {
        a.w(&SECOND_UAV);
    }
    if let Extra::WholeSelect { at: Place::Entry, .. } = shape.extra {
        whole_select(&mut a, shape.extra);
    }
    a.w(&[
        sop1(MOV_B64, 64, EXEC),         // s[64:65] = exec
        vopc(CMPX_LT_U32, k(0), 2),      // exec &= 0 < v2
    ]);
    a.br(EXECZ, "restore");
    a.w(&[sop1(MOV_B64, 68, EXEC), sop1(MOV_B32, 55, k(0))]);
    a.br(BRANCH, "body");
    a.at("back").w(&[sop2(AND_B64, EXEC, 0, 68)]);
    if shape.store_in_latch {
        put(&mut a, shape.extra, 3, 5);
    }
    a.at("body").w(&[vop2(V_ADD, 3, 55, 3), vop2(V_ADD, 3, k(1), 3)]);
    match shape.extra {
        Extra::None => {}
        Extra::MaskOperandAsData { exec } => {
            let hi = if exec { EXEC + 1 } else { VCC + 1 };
            a.w(&[vopc(CMP_EQ_U32, k(40), 0), vop2(V_CNDMASK, 9, hi, 9)]);
        }
        Extra::ScalarUnderExec { even } => {
            a.w(&[sop1(MOV_B32, 20, k(0))]);
            if even {
                a.w(&[vop2(V_AND, 6, k(1), 0), vopc(CMP_EQ_U32, k(0), 6)]);
            } else {
                a.w(&[vopc(CMP_GT_U32, k(32), 0)]);
            }
            a.w(&[sop1(AND_SAVEEXEC, 72, VCC)]);
            a.br(EXECZ, "scalar_join");
            a.w(&[sop1(MOV_B32, 20, k(1))]);
            a.at("scalar_join").w(&[sop1(MOV_B64, EXEC, 72), vop2(V_ADD, 9, 20, 9)]);
        }
        Extra::Atomic => {
            a.w(&[vop1(V_MOV, 15, k(0))]).w(&atomic(ATOMIC_SWAP, 15)).w(&[S_WAITCNT_VM0]);
        }
        Extra::ScalarLoad { buffer } => {
            let load = if buffer { 0xF420_0000 | 20 << 6 | 4 } else { 0xF400_0000 | 20 << 6 | 1 };
            a.w(&[load, 125 << 25, vop2(V_ADD, 9, 20, 9)]);
        }
        Extra::DescriptorLoad => {
            a.w(&[0xF408_0000 | 12 << 6 | 2, 125 << 25]);
        }
        Extra::LaneLocalMask => {
            a.w(&[sop1(MOV_B64, 72, EXEC), vopc(CMPX_GT_U32, k(2), 3)]);
            a.br(EXECZ, "mask_join");
            a.w(&[sop2(ANDN2_B64, 68, 68, EXEC)]);
            a.at("mask_join").w(&[sop1(MOV_B64, EXEC, 72)]);
        }
        Extra::MaskAfterWiden => {
            a.w(&[sop1(MOV_B64, 72, EXEC), vopc(CMPX_GT_U32, k(32), 0)]);
            a.br(EXECZ, "widen_join");
            a.w(&[sop1(MOV_B64, EXEC, 72), sop2(ANDN2_B64, 68, 68, EXEC)]);
            a.at("widen_join").w(&[sop1(MOV_B64, EXEC, 72)]);
        }
        Extra::MaskUnderVcc => {
            a.w(&[vopc(CMP_GT_U32, k(32), 0)]);
            a.br(VCCZ, "vcc_join");
            a.w(&[sop2(ANDN2_B64, 68, 68, EXEC)]);
            a.at("vcc_join");
        }
        Extra::MaskIntoOther => {
            a.w(&[sop1(MOV_B64, 74, k(0)), sop1(MOV_B64, 72, EXEC), vopc(CMPX_GT_U32, k(32), 0)]);
            a.br(EXECZ, "other_join");
            a.w(&[sop2(ANDN2_B64, 74, 68, EXEC)]);
            a.at("other_join").w(&[sop1(MOV_B64, EXEC, 72), sop1(MOV_B64, 68, 74)]);
        }
        Extra::NumberSelect => {
            a.w(&[sop1(MOV_B32, VCC, 1), sop1(MOV_B32, VCC + 1, 2), vop2(V_CNDMASK, 9, v(9), 3)]);
        }
        Extra::DescriptorAt { dynamic } => {
            let soffset = if dynamic { 2 } else { 125 };
            a.w(&[0xF408_0000 | 12 << 6 | 2, soffset << 25 | 32]);
            a.w(&[0xF420_0000 | 20 << 6 | 6, 125 << 25, vop2(V_ADD, 9, 20, 9)]);
        }
        Extra::IndexWaterfall { leak } => {
            a.w(&[
                vop2(V_ADD, 6, v(3), 0),         // v6 = t + v3
                vop2(V_AND, 6, k(1), 6),         // v6 &= 1: the index
                sop1(MOV_B64, 74, EXEC),         // s[74:75] = exec
            ]);
            a.at("waterfall").w(&[
                vop1(V_READFIRSTLANE, 20, v(6)), // s20 = the first lane's index
                vopc(CMP_EQ_U32, 20, 6),         // vcc = v6 == s20
                sop1(AND_SAVEEXEC, 72, VCC),     // the lanes holding it
                sop1(MOV_B32, M0, 20),           // m0 = s20
                vop1(V_MOVRELD, 11, v(3)),       // v[11 + m0] = v3
                vop1(V_MOVRELS, 13, v(11)),      // v13 = v[11 + m0]
                sop2(XOR_B64, EXEC, EXEC, 72),   // drop them
            ]);
            a.br(EXECNZ, "waterfall");
            a.w(&[sop1(MOV_B64, EXEC, 74), vop2(V_ADD, 9, v(13), 9)]);
            if leak {
                a.w(&[vop2(V_ADD, 9, 20, 9)]);
            }
        }
        Extra::SharedTail { leak } => {
            a.w(&[
                sop1(MOV_B64, 74, EXEC),         // s[74:75] = exec
                vop2(V_AND, 6, k(1), 0),         // v6 = t & 1
                vopc(CMP_EQ_U32, k(0), 6),       // vcc = even
                sop1(MOV_B64, 76, VCC),          // s[76:77] = the even lanes
                sopc(CMP_EQ_U32_S, 2, k(3)),     // a path by a scalar
            ]);
            a.br(SCC1, "tail_p2");
            a.w(&[vop2(V_ADD, 9, k(1), 9), sop1(AND_SAVEEXEC, 72, 76)]);
            a.br(EXECZ, "tail_join");
            a.br(BRANCH, "tail");
            a.at("tail_p2").w(&[vop2(V_ADD, 9, k(2), 9), sop1(AND_SAVEEXEC, 72, 76)]);
            a.br(EXECZ, "tail_join");
            a.at("tail").w(&[sop1(MOV_B32, 20, k(2)), vop2(V_ADD, 9, 20, 9)]);
            a.at("tail_join").w(&[sop1(MOV_B64, EXEC, 74)]);
            if leak {
                a.w(&[vop2(V_ADD, 9, 20, 9)]);
            }
        }
        Extra::WholeSelect { at: Place::Loop, .. } => whole_select(&mut a, shape.extra),
        Extra::WholeSelect { .. } => {}
        Extra::CommutingAtomic { glc, swap_loop } => {
            let op = if swap_loop { ATOMIC_SWAP } else { ATOMIC_ADD };
            a.w(&[vop1(V_MOV, 15, k(1))]).w(&on_second(atomic_cache(op, 15, glc))).w(&[S_WAITCNT_VM0]);
            if glc {
                a.w(&[vop2(V_ADD, 9, v(15), 9)]);
            }
        }
        Extra::AtomicRead => {
            a.w(&[vop1(V_MOV, 15, k(1))]).w(&on_second(atomic_cache(ATOMIC_ADD, 15, false))).w(&[S_WAITCNT_VM0]);
        }
        Extra::GatedAtomic { umax, leak, gate_leak } => {
            a.w(&[sop1(MOV_B64, 74, EXEC), vop1(V_MOV, 15, if umax { v(3) } else { k(1) })]);
            a.w(&load_cell(14)).w(&[S_WAITCNT_VM0]);
            if umax {
                a.w(&[vopc(CMPX_LT_U32, v(14), 15)]); // exec &= cell < v3
            } else {
                a.w(&[vopc(CMPX_GT_U32, k(2), 14)]); // exec &= cell < 2
            }
            a.br(EXECZ, "gate_join");
            let op = if umax { ATOMIC_UMAX } else { ATOMIC_ADD };
            a.w(&on_second(atomic_cache(op, 15, false))).w(&[S_WAITCNT_VM0]);
            a.at("gate_join");
            if gate_leak {
                a.w(&[vop2(V_ADD, 9, k(1), 9)]);
            }
            a.w(&[sop1(MOV_B64, EXEC, 74)]);
            if leak {
                a.w(&[vop2(V_ADD, 9, v(14), 9)]);
            }
        }
        Extra::TailCounts => {
            a.w(&[
                sop1(MOV_B64, 74, EXEC),
                vop2(V_AND, 6, k(1), 0),
                vopc(CMP_EQ_U32, k(0), 6),
                sop1(MOV_B64, 76, VCC),
                sopc(CMP_EQ_U32_S, 2, k(3)),
            ]);
            a.br(SCC1, "count_p2");
            a.w(&[vop2(V_ADD, 9, k(1), 9), sop1(AND_SAVEEXEC, 72, 76)]);
            a.br(EXECZ, "count_join");
            a.br(BRANCH, "count_tail");
            a.at("count_p2").w(&[vop2(V_ADD, 9, k(2), 9), sop1(AND_SAVEEXEC, 72, 76)]);
            a.br(EXECZ, "count_join");
            a.at("count_tail").w(&[sop2(ADD_U32, 20, 20, k(1)), vop2(V_ADD, 9, 20, 9)]);
            a.at("count_join").w(&[sop1(MOV_B64, EXEC, 74)]);
        }
        Extra::TailHeadsCycle | Extra::TailHeadsCycleTwo | Extra::SelectPastSkip => {}
        Extra::MergeTwo => {}
        Extra::Laundered(launder @ (Launder::NarrowLoad | Launder::EveryRound)) => {
            a.w(&[
                sop1(MOV_B64, 74, EXEC),
                vop1(V_MOV, 15, v(7)),         // new = (t ^ 32) << 2: each lane its own
                vop1(V_MOV, 13, 55),           // v13 = the round
                vop2(V_AND, 13, k(1), 13),
                vop2(V_LSHLREV, 13, k(2), 13), // v13 = (round & 1) * 4: this round's cell
            ]);
            if launder == Launder::NarrowLoad {
                a.w(&[vopc(CMPX_EQ_U32, k(0), 13)]); // exec &= v13 == 0: only even rounds load
            }
            a.w(&load_cell_at(14, 13)).w(&[S_WAITCNT_VM0]);
            if launder == Launder::NarrowLoad {
                a.w(&[sop1(MOV_B64, EXEC, 74)]);
            }
            a.w(&[vopc(CMPX_LT_U32, v(14), 15)]);
            a.br(EXECZ, "launder_join");
            a.w(&atomic_at(ATOMIC_UMAX, 15, 13)).w(&[S_WAITCNT_VM0]);
            a.at("launder_join").w(&[sop1(MOV_B64, EXEC, 74)]);
        }
        Extra::OtherBinding => {
            a.w(&[vop1(V_MOV, 15, k(1))]).w(&on_second(atomic_cache(ATOMIC_ADD, 15, false))).w(&[S_WAITCNT_VM0]);
        }
        Extra::Laundered(launder) => {
            a.w(&[sop1(MOV_B64, 74, EXEC), vop1(V_MOV, 15, v(3))]);
            a.w(&load_cell(14)).w(&[S_WAITCNT_VM0]);
            a.w(&[vopc(CMPX_LT_U32, v(14), 15)]);
            a.br(EXECZ, "launder_join");
            a.w(&on_second(atomic_cache(ATOMIC_UMAX, 15, false))).w(&[S_WAITCNT_VM0]);
            a.at("launder_join").w(&[sop1(MOV_B64, EXEC, 74)]);
            match launder {
                Launder::Fmac => a.w(&[vop2(V_FMAC, 14, k(0), 1), vop2(V_ADD, 9, v(14), 9)]),
                Launder::NarrowWrite => a.w(&[
                    vopc(CMPX_GT_U32, k(32), 0),
                    vop1(V_MOV, 14, k(7)),
                    vop2(V_ADD, 14, k(1), 14),
                    sop1(MOV_B64, EXEC, 74),
                    vop2(V_ADD, 9, v(14), 9),
                ]),
                Launder::IndexedWrite => a.w(&[sop1(MOV_B32, M0, k(0)), vop1(V_MOVRELD, 11, v(3)), vop2(V_ADD, 9, v(14), 9)]),
                Launder::Swap => a.w(&[vop1(V_SWAP, 14, v(13)), vop2(V_ADD, 9, v(13), 9)]),
                Launder::NarrowLoad | Launder::EveryRound => unreachable!(),
            };
        }
        Extra::ScalarAfter | Extra::MaskOperandAfter | Extra::TwoLatches | Extra::EarlyReturn => {}
    }
    if shape.store_in_loop {
        put(&mut a, shape.extra, 3, 5);
    }
    if shape.branch_in_loop {
        // if (v3 < 2) v3 += 1, skipped when no lane takes it
        a.w(&[vopc(CMP_GT_U32, k(2), 3), sop1(AND_SAVEEXEC, 72, VCC)]);
        a.br(EXECZ, "joined");
        a.w(&[vop2(V_ADD, 3, k(1), 3)]);
        a.at("joined").w(&[sop1(MOV_B64, EXEC, 72)]);
    }
    if shape.mask_as_data {
        a.w(&[sop1(BCNT1_B64, 20, EXEC), vop2(V_ADD, 3, 20, 3)]);
    }
    if shape.barrier {
        a.w(&[S_BARRIER]);
    }
    if shape.lds_other_half {
        a.w(&[
            0xD834_0000, 3 << 8 | 1,         // ds_write_b32 v1, v3
            0xD8D8_0000, 6 << 24 | 7,        // ds_read_b32 v6, v7
            vop2(V_ADD, 3, v(6), 3),
        ]);
    }
    if shape.first_lane {
        a.w(&[vop1(V_READFIRSTLANE, 20, v(0)), vop2(V_ADD, 3, 20, 3)]);
    }
    if shape.revive {
        // every lane of the loop's entry counts the round, those that left too
        a.w(&[sop1(MOV_B64, 70, EXEC), sop1(MOV_B64, EXEC, 64), vop2(V_ADD, 9, k(1), 9), sop1(MOV_B64, EXEC, 70)]);
    }
    a.w(&[
        vopc(CMP_EQ_U32, v(4), 3),       // vcc = v3 == v4: leaving early
        sop1(AND_SAVEEXEC, 0, VCC),
        sop2(ANDN2_B64, 68, 68, EXEC),
    ]);
    a.br(SCC0, if shape.two_exits { "early" } else { "restore" });
    a.w(&[
        sop2(AND_B64, EXEC, 0, 68),
        sop2(ADD_U32, 55, 55, k(1)),
    ]);
    if shape.capped || shape.revive_capped {
        a.w(&[sopc(CMP_GE_U32_S, 55, 3)]);
        a.br(SCC1, "capped");
    }
    a.w(&[
        sop1(MOV_B64, 0, EXEC),
        vopc(CMPX_GE_U32, 55, 2),        // the lanes whose rounds are done
        sop2(ANDN2_B64, 68, 68, EXEC),
    ]);
    if shape.extra == Extra::TwoLatches {
        a.br(SCC0, "restore");
        a.w(&[sopc(CMP_EQ_U32_S, 55, k(3))]);
        a.br(SCC1, "back");
        a.w(&[sop2(AND_B64, EXEC, 0, 68)]);
        a.br(BRANCH, "body");
    } else {
        a.br(SCC1, "back");
    }
    if shape.two_exits {
        a.w(&[sop1(MOV_B64, EXEC, 64), vop1(V_MOV, 9, k(2))]);
        a.br(BRANCH, "stored");
        a.at("early").w(&[sop1(MOV_B64, EXEC, 64), vop1(V_MOV, 9, k(1))]);
        a.br(BRANCH, "stored");
    }
    if shape.capped || shape.revive_capped {
        a.br(BRANCH, "restore");
        a.at("capped");
        if shape.revive_capped {
            a.w(&[sop1(MOV_B64, EXEC, 64)]);
        }
        a.w(&[vop1(V_MOV, 3, k(63))]);
    }
    a.at("restore").w(&[sop1(MOV_B64, EXEC, 64)]);
    if shape.counter_after {
        a.w(&[vop1(V_MOV, 3, 55)]);
    }
    a.at("stored");
    if shape.extra == Extra::Atomic {
        a.w(&[vop1(V_MOV, 14, k(1))]).w(&atomic(ATOMIC_ADD, 14)).w(&[S_WAITCNT_VM0]);
    }
    if let Extra::WholeSelect { at: Place::After, .. } = shape.extra {
        whole_select(&mut a, shape.extra);
    }
    if let Extra::CommutingAtomic { .. } = shape.extra {
        a.w(&[vop1(V_MOV, 14, k(1))]).w(&on_second(atomic_cache(ATOMIC_ADD, 14, false))).w(&[S_WAITCNT_VM0]);
    }
    if shape.extra == Extra::AtomicRead {
        a.w(&load_cell(14)).w(&[S_WAITCNT_VM0, vop2(V_ADD, 9, v(14), 9)]);
    }
    if shape.extra == Extra::TailHeadsCycle {
        a.w(&[
            vop1(V_MOV, 8, k(0)),            // v8 = 0: the round, in every lane
            sop1(MOV_B64, 74, EXEC),
            sop1(MOV_B32, 20, k(0)),
        ]);
        a.at("cycle_d").w(&[sop2(ADD_U32, 20, 20, k(1)), vop2(V_ADD, 9, 20, 9)]);
        cycle_latch(&mut a, "cycle_b", "cycle_x");
        a.at("cycle_b");
        a.br(EXECZ, "cycle_j");
        a.br(BRANCH, "cycle_d");
        a.at("cycle_x");
    }
    if shape.extra == Extra::TailHeadsCycleTwo {
        a.w(&[vop1(V_MOV, 8, k(0)), sop1(MOV_B64, 74, EXEC)]);
        a.at("cycle_d").w(&[vop1(V_READFIRSTLANE, 20, v(8))]);
        a.at("cycle_u").w(&[vop2(V_ADD, 9, 20, 9)]);
        cycle_latch(&mut a, "cycle_u", "cycle_x");
        a.br(EXECZ, "cycle_j");
        a.br(BRANCH, "cycle_d");
        a.at("cycle_x");
    }
    if shape.extra == Extra::SelectPastSkip {
        a.w(&[sop1(MOV_B64, 74, EXEC), vopc(CMPX_GT_U32, k(48), 0)]);
        a.br(EXECZ, "past_join");
        a.w(&[
            sop1(MOV_B64, 72, EXEC),
            vopc(CMPX_GT_U32, k(16), 0),
            sop1(MOV_B32, 20, k(0)),
            sopc(CMP_EQ_U32_S, 2, k(3)),
            sop2(CSELECT_B64, 76, EXEC, k(0)),
            sop2(AND_B64, VCC, EXEC, 76),
        ]);
        a.br(VCCZ, "past_skip");
        a.w(&[sop1(MOV_B32, 20, k(5))]);
        a.at("past_skip").w(&[sop1(MOV_B64, EXEC, 72), vop2(V_ADD, 9, 20, 9)]);
        a.at("past_join").w(&[sop1(MOV_B64, EXEC, 74)]);
    }
    if shape.extra == Extra::OtherBinding {
        // `buffer_load_dword v14, v0, s[8:11], 0 offset:2048`: the cell through the first UAV
        a.w(&[0xE000_0800 | 0x0C << 18, 0x8002_0000 | 14 << 8, S_WAITCNT_VM0, vop2(V_ADD, 9, v(14), 9)]);
    }
    if shape.extra == Extra::MergeTwo {
        a.w(&[sop1(MOV_B32, 20, k(0)), sop1(MOV_B64, 72, EXEC), sopc(CMP_EQ_U32_S, 2, k(5))]);
        a.br(SCC1, "merge_m");
        a.w(&[vopc(CMPX_GT_U32, k(32), 0)]);
        a.br(EXECZ, "merge_m");
        a.w(&[sop1(MOV_B32, 20, k(5)), sopc(CMP_EQ_U32_S, 2, k(3))]);
        a.br(SCC1, "merge_j");
        a.at("merge_m").w(&[sop1(MOV_B64, EXEC, 72), vop2(V_ADD, 9, 20, 9)]);
        a.at("merge_j").w(&[sop1(MOV_B64, EXEC, 72)]);
    }
    if shape.extra == Extra::ScalarAfter {
        a.w(&[sop1(MOV_B32, 20, k(0)), vopc(CMP_GT_U32, k(32), 0), sop1(AND_SAVEEXEC, 72, VCC)]);
        a.br(EXECZ, "after_join");
        a.w(&[sop1(MOV_B32, 20, k(1))]);
        a.at("after_join").w(&[sop1(MOV_B64, EXEC, 72), vop2(V_ADD, 9, 20, 9)]);
    }
    if shape.extra == Extra::MaskOperandAfter {
        a.w(&[vopc(CMP_EQ_U32, k(40), 0), vop2(V_CNDMASK, 9, VCC + 1, 9)]);
    }
    if shape.extra == Extra::EarlyReturn {
        a.w(&[sopc(CMP_EQ_U32_S, 2, k(3))]);
        a.br(SCC1, "out");
    }
    if shape.barrier_after {
        a.w(&[S_BARRIER]);
    }
    // (an S3 shape's `v3` to `v5`'s slots: `v1`'s first two are the cells of the loop's atomics)
    put(&mut a, shape.extra, 3, if s3_op(shape.extra).is_some() { 5 } else { 1 });
    put(&mut a, shape.extra, 9, 10);
    if shape.extra == Extra::EarlyReturn {
        a.at("out").w(&[S_ENDPGM]);
    }
    a.done()
}

/// The latch `J` of [`Extra::TailHeadsCycle`]'s scalar loop: EXEC restored, the round counted;
/// out to `out` after round 3, round 2 to `two`, round 1 with `exec &= t < 32`, on to `B` next.
fn cycle_latch(a: &mut Asm, two: &'static str, out: &'static str) {
    a.at("cycle_j").w(&[
        sop1(MOV_B64, EXEC, 74),
        vop2(V_ADD, 8, k(1), 8),
        vop1(V_READFIRSTLANE, 21, v(8)),
        sopc(CMP_EQ_U32_S, 21, k(3)),
    ]);
    a.br(SCC1, out);
    a.w(&[sopc(CMP_EQ_U32_S, 21, k(2))]);
    a.br(SCC1, two);
    a.w(&[vopc(CMPX_GT_U32, k(32), 0)]);
}

/// `if (WaveActiveAnyTrue(t == s1)) v2 = 2; else v2 = 1;` with EXEC unchanged: SCC of a mask
/// operation that is no loop exit.
fn any_lane_select() -> Vec<u32> {
    let mut a = Asm::default();
    a.w(&[vop2(V_LSHLREV, 1, k(2), 0), vopc(CMP_EQ_U32, 1, 0), sop2(AND_B64, 18, VCC, EXEC)]);
    a.br(SCC1, "set");
    a.w(&[vop1(V_MOV, 2, k(1))]);
    a.br(BRANCH, "store");
    a.at("set").w(&[vop1(V_MOV, 2, k(2))]);
    a.at("store").w(&store(2, 1));
    a.done()
}

// --- the console's wave ------------------------------------------------------------------

/// Memory the waves of a group share: LDS, a UAV the atomics use, and the number of scalar
/// loads so far (each reads a new value, as if another wave wrote the memory in between).
#[derive(Default)]
struct Shared {
    lds: FxHashMap<u32, u32>,
    uav: BTreeMap<u32, u32>,
    loads: u32,
}

/// One console wave of 64 lanes: scalar registers, VGPRs, stores and barriers.
struct Machine<'a> {
    s: [u32; 256],
    scc: bool,
    v: Vec<[u32; 64]>,
    stores: BTreeMap<u32, u32>,
    mem: &'a mut Shared,
    barriers: u32,
}

impl Machine<'_> {
    fn mask(&self, code: u32) -> u64 {
        u64::from(self.s[code as usize]) | u64::from(self.s[code as usize + 1]) << 32
    }

    fn set_mask(&mut self, code: u32, m: u64) {
        self.s[code as usize] = m as u32;
        self.s[code as usize + 1] = (m >> 32) as u32;
    }

    fn scalar(&self, op: &Operand, k: usize) -> u32 {
        match *op {
            Operand::Scalar { code, .. } if code == NULL => 0,
            Operand::Scalar { code, .. } => self.s[usize::from(code) + k],
            Operand::Const(c @ 128..=192) => if k == 0 { u32::from(c) - 128 } else { 0 },
            Operand::Const(c @ 193..=208) => if k == 0 { (192 - i32::from(c)) as u32 } else { u32::MAX },
            Operand::Literal(x) => if k == 0 { x } else { 0 },
            _ => panic!("operand {op:?}"),
        }
    }

    fn s64(&self, op: &Operand) -> u64 {
        u64::from(self.scalar(op, 0)) | u64::from(self.scalar(op, 1)) << 32
    }

    fn lane(&self, op: &Operand, l: usize) -> u32 {
        match *op {
            Operand::Vector { reg, .. } => self.v[usize::from(reg)][l],
            _ => self.scalar(op, 0),
        }
    }

    fn write(&mut self, dst: &Option<Operand>, wide: bool, value: u64) {
        if let Some(Operand::Scalar { code, .. }) = *dst
            && code != NULL
        {
            self.s[usize::from(code)] = value as u32;
            if wide {
                self.s[usize::from(code) + 1] = (value >> 32) as u32;
            }
        }
    }

    fn step(&mut self, inst: &ir::Inst) {
        let name = inst.name();
        let exec = self.mask(EXEC);
        let active = |l: usize| exec >> l & 1 != 0;
        match &inst.fields {
            Fields::Sop { dst, src, .. } => {
                let (a, c) = (|m: &Self| m.s64(&src[0]), |m: &Self| m.s64(&src[1]));
                match name {
                    "s_mov_b32" => self.write(dst, false, u64::from(self.scalar(&src[0], 0))),
                    "s_mov_b64" => self.write(dst, true, a(self)),
                    "s_cselect_b64" => {
                        let r = if self.scc { a(self) } else { c(self) };
                        self.write(dst, true, r);
                    }
                    "s_and_saveexec_b64" => {
                        let new = a(self) & exec;
                        self.write(dst, true, exec);
                        self.set_mask(EXEC, new);
                        self.scc = new != 0;
                    }
                    "s_and_b64" | "s_andn2_b64" | "s_or_b64" | "s_xor_b64" => {
                        let (x, y) = (a(self), c(self));
                        let r = match name {
                            "s_and_b64" => x & y,
                            "s_andn2_b64" => x & !y,
                            "s_or_b64" => x | y,
                            _ => x ^ y,
                        };
                        self.write(dst, true, r);
                        self.scc = r != 0;
                    }
                    "s_add_u32" => {
                        let (r, carry) = self.scalar(&src[0], 0).overflowing_add(self.scalar(&src[1], 0));
                        self.write(dst, false, u64::from(r));
                        self.scc = carry;
                    }
                    "s_cmp_ge_u32" => self.scc = self.scalar(&src[0], 0) >= self.scalar(&src[1], 0),
                    "s_cmp_eq_u32" => self.scc = self.scalar(&src[0], 0) == self.scalar(&src[1], 0),
                    "s_bcnt1_i32_b64" => {
                        let r = a(self).count_ones();
                        self.write(dst, false, u64::from(r));
                        self.scc = r != 0;
                    }
                    _ => panic!("no model of {name}"),
                }
            }
            Fields::Sopp { .. } => {
                if name == "s_barrier" {
                    self.barriers += 1;
                }
            }
            Fields::Smem { data: Some(Operand::Scalar { code, dwords }), .. }
                if name.starts_with("s_load") || name.starts_with("s_buffer_load") =>
            {
                for k in 0..*dwords {
                    self.s[usize::from(code + k)] = self.mem.loads;
                }
                self.mem.loads += 1;
            }
            Fields::Valu(valu) => {
                let src = &valu.src;
                if let Some(op) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")) {
                    let mut r = 0u64;
                    for l in (0..64).filter(|&l| active(l)) {
                        let (x, y) = (self.lane(&src[0], l), self.lane(&src[1], l));
                        let holds = match op {
                            "lt_u32" => x < y,
                            "eq_u32" => x == y,
                            "gt_u32" => x > y,
                            "ge_u32" => x >= y,
                            _ => panic!("no model of {name}"),
                        };
                        r |= u64::from(holds) << l;
                    }
                    if name.starts_with("v_cmpx") {
                        self.set_mask(EXEC, r);
                    } else {
                        self.write(&valu.dst, true, r);
                    }
                    return;
                }
                if let Some(rel) = name.strip_prefix("v_movrel") {
                    // `v_movreld_b32 vD, vS`: v[D + m0] = vS; `v_movrels_b32 vD, vS`: vD = v[S + m0]
                    let (Some(Operand::Vector { reg: d, .. }), Operand::Vector { reg: s, .. }) = (valu.dst, src[0]) else {
                        panic!("{name}")
                    };
                    let m0 = self.s[M0 as usize] as usize;
                    let (d, s) = match rel {
                        "d_b32" => (usize::from(d) + m0, usize::from(s)),
                        "s_b32" => (usize::from(d), usize::from(s) + m0),
                        _ => panic!("no model of {name}"),
                    };
                    for l in (0..64).filter(|&l| active(l)) {
                        self.v[d][l] = self.v[s][l];
                    }
                    return;
                }
                if name == "v_readfirstlane_b32" {
                    let first = if exec == 0 { 0 } else { exec.trailing_zeros() as usize };
                    let value = self.lane(&src[0], first);
                    self.write(&valu.dst, false, u64::from(value));
                    return;
                }
                if name == "v_swap_b32" {
                    let (Some(Operand::Vector { reg: d, .. }), Operand::Vector { reg: s, .. }) = (valu.dst, src[0]) else {
                        panic!("{name}")
                    };
                    for l in (0..64).filter(|&l| active(l)) {
                        let (x, y) = (self.v[usize::from(d)][l], self.v[usize::from(s)][l]);
                        self.v[usize::from(d)][l] = y;
                        self.v[usize::from(s)][l] = x;
                    }
                    return;
                }
                let Some(Operand::Vector { reg, .. }) = valu.dst else { panic!("{name}") };
                for l in (0..64).filter(|&l| active(l)) {
                    let x = self.lane(&src[0], l);
                    let y = src.get(1).map(|o| self.lane(o, l)).unwrap_or(0);
                    self.v[usize::from(reg)][l] = match name {
                        "v_mov_b32" => x,
                        "v_fmac_f32" => self.v[usize::from(reg)][l].wrapping_add(x.wrapping_mul(y)),
                        "v_cndmask_b32" => if self.s64(&src[2]) >> l & 1 != 0 { y } else { x },
                        "v_add_nc_u32" => x.wrapping_add(y),
                        "v_and_b32" => x & y,
                        "v_xor_b32" => x ^ y,
                        "v_lshlrev_b32" => y << (x & 31),
                        "v_lshrrev_b32" => y >> (x & 31),
                        _ => panic!("no model of {name}"),
                    };
                }
            }
            Fields::Buffer { data: Some(Operand::Vector { reg: d, .. }), addr, offen, offset, cache, .. }
                if matches!(name, "buffer_atomic_swap" | "buffer_atomic_add" | "buffer_atomic_umax") =>
            {
                for l in (0..64).filter(|&l| active(l)) {
                    let at = u32::from(*offset) + if *offen { self.lane(addr, l) } else { 0 };
                    let cell = self.mem.uav.entry(at).or_default();
                    let old = *cell;
                    let data = &mut self.v[usize::from(*d)][l];
                    *cell = match name {
                        "buffer_atomic_swap" => *data,
                        "buffer_atomic_umax" => old.max(*data),
                        _ => old.wrapping_add(*data),
                    };
                    if cache.glc {
                        *data = old;
                    }
                }
            }
            Fields::Buffer { data: Some(Operand::Vector { reg: d, .. }), addr, offen, offset, .. } if name == "buffer_load_dword" => {
                for l in (0..64).filter(|&l| active(l)) {
                    let at = u32::from(*offset) + if *offen { self.lane(addr, l) } else { 0 };
                    self.v[usize::from(*d)][l] = self.mem.uav.get(&at).copied().unwrap_or(0);
                }
            }
            Fields::Buffer { data: Some(Operand::Vector { reg: d, .. }), addr: Operand::Vector { reg: at, .. }, .. }
                if name == "buffer_store_dword" =>
            {
                for l in (0..64).filter(|&l| active(l)) {
                    self.stores.insert(self.v[usize::from(*at)][l], self.v[usize::from(*d)][l]);
                }
            }
            Fields::Ds { dst, addr: Some(Operand::Vector { reg: at, .. }), data, .. } => {
                for l in (0..64).filter(|&l| active(l)) {
                    let at = self.v[usize::from(*at)][l];
                    match (name, dst, data.first()) {
                        ("ds_write_b32", _, Some(&Operand::Vector { reg, .. })) => {
                            let value = self.v[usize::from(reg)][l];
                            self.mem.lds.insert(at, value);
                        }
                        ("ds_read_b32", Some(Operand::Vector { reg, .. }), _) => {
                            self.v[usize::from(*reg)][l] = self.mem.lds.get(&at).copied().unwrap_or(0);
                        }
                        _ => panic!("no model of {name}"),
                    }
                }
            }
            other => panic!("no model of {name}: {other:?}"),
        }
    }

    /// Runs the program from the entry with `entry` as EXEC.
    fn run(p: &Program, consts: [u32; 4], entry: u64, mem: &mut Shared) -> (BTreeMap<u32, u32>, u32) {
        let mut m = Machine {
            s: [0; 256],
            scc: false,
            v: vec![[0; 64]; 16],
            stores: BTreeMap::new(),
            mem,
            barriers: 0,
        };
        m.s[..4].copy_from_slice(&consts);
        m.set_mask(EXEC, entry);
        for l in 0..64 {
            m.v[0][l] = l as u32;
        }
        let mut b = 0;
        for _ in 0..100_000 {
            for inst in &p.blocks[b].insts {
                m.step(inst);
            }
            b = match p.blocks[b].exit {
                Exit::Jump(t) => t,
                Exit::Branch { taken, not_taken } => {
                    let branch = p.blocks[b].insts.last().unwrap();
                    let holds = match branch.name() {
                        "s_cbranch_scc0" => !m.scc,
                        "s_cbranch_scc1" => m.scc,
                        "s_cbranch_execz" => m.mask(EXEC) == 0,
                        "s_cbranch_execnz" => m.mask(EXEC) != 0,
                        "s_cbranch_vccz" => m.mask(VCC) == 0,
                        "s_cbranch_vccnz" => m.mask(VCC) != 0,
                        n => panic!("no model of {n}"),
                    };
                    if holds { taken } else { not_taken }
                }
                Exit::End => return (m.stores, m.barriers),
                Exit::Indirect => panic!("indirect exit"),
            };
        }
        panic!("no end");
    }
}

const ENTRIES: [u64; 5] = [
    u64::MAX,
    0x5555_5555_5555_5555,
    0x0000_FFFF_FFFF_0000,
    0xF0F0_0F0F_F0F0_0F0F,
    0x8000_0000_0000_0001,
];

/// The first input where the wave of 64 and the two waves of 32 differ: in their stores, the
/// UAV their atomics leave, or the barriers each half meets (a host group would hang).
fn halves_differ(p: &Program) -> Option<String> {
    for s0 in 0..8 {
        for s1 in 0..6 {
            for s2 in 0..16 {
                for entry in ENTRIES {
                    let consts = [s0, s1, s2, (s0 + s2) % 8 + 1];
                    let mut one = Shared::default();
                    let (whole, _) = Machine::run(p, consts, entry, &mut one);
                    let mut two = Shared::default();
                    let (mut halves, lo) = Machine::run(p, consts, entry & 0xFFFF_FFFF, &mut two);
                    let (high, hi) = Machine::run(p, consts, entry & !0xFFFF_FFFF, &mut two);
                    halves.extend(high);
                    if whole != halves || one.uav != two.uav || lo != hi {
                        return Some(format!("s0..s2 {s0} {s1} {s2}, entry {entry:#x}: barriers {lo}/{hi}"));
                    }
                }
            }
        }
    }
    None
}

/// The first input where the wave of 64 and its lanes each run alone differ in their stores
/// (a coarser grid than [`halves_differ`]'s).
fn lanes_differ(p: &Program) -> Option<String> {
    for s0 in [0, 3, 6] {
        for s1 in [0, 5] {
            for s2 in [0, 9] {
                for entry in ENTRIES {
                    let consts = [s0, s1, s2, (s0 + s2) % 8 + 1];
                    let (whole, _) = Machine::run(p, consts, entry, &mut Shared::default());
                    let mut mem = Shared::default();
                    let mut lanes = BTreeMap::new();
                    for l in (0..64).filter(|&l| entry >> l & 1 != 0) {
                        lanes.extend(Machine::run(p, consts, 1 << l, &mut mem).0);
                    }
                    if whole != lanes {
                        return Some(format!("s0..s2 {s0} {s1} {s2}, entry {entry:#x}"));
                    }
                }
            }
        }
    }
    None
}

fn program(words: &[u32]) -> (crate::native::NativeProgram, Program) {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    (native, p)
}

/// `native` with a CBV at byte 32 of its table and a UAV at byte 64.
fn with_views(mut native: crate::native::NativeProgram) -> crate::native::NativeProgram {
    use crate::native::{ResourceType, RootType, UsedResource};
    for (kind, dword) in [(ResourceType::Cbv, 8), (ResourceType::Uav, 16)] {
        native.used.push(UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: dword,
            lower_bound: dword / 4,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        });
    }
    native
}

fn proved(native: &crate::native::NativeProgram, p: &Program, skip: &[Check]) -> Result<(), &'static str> {
    let st = structure::structure(p).unwrap();
    let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).unwrap();
    exact_loop::proof_without(p, &st, exact_loop::Memory { native, res: &res }, skip).map_err(|e| e.1)
}

const ACCEPTED: [Shape; 6] = [
    Shape { store_in_loop: false, branch_in_loop: false, ..NONE },
    Shape { store_in_loop: true, ..NONE },
    Shape { branch_in_loop: true, ..NONE },
    Shape { store_in_loop: true, branch_in_loop: true, ..NONE },
    Shape { capped: true, ..NONE },
    Shape { capped: true, store_in_loop: true, branch_in_loop: true, ..NONE },
];
const NONE: Shape = Shape {
    store_in_loop: false,
    branch_in_loop: false,
    counter_after: false,
    mask_as_data: false,
    barrier: false,
    lds_other_half: false,
    first_lane: false,
    revive: false,
    two_exits: false,
    capped: false,
    revive_capped: false,
    extra: Extra::None,
    barrier_after: false,
    store_in_latch: false,
};

#[test]
fn the_test_programs_decode_as_written() {
    let (native, _) = program(&sky_loop(Shape { branch_in_loop: true, store_in_loop: true, capped: true, ..NONE }));
    let text: Vec<String> = crate::gfx10::decode(&native.code).unwrap().iter().map(|i| i.text(true)).collect();
    let text = text.join("\n");
    for line in [
        "v_lshrrev_b32 v2, s1, v0",
        "v_cmpx_lt_u32 exec, 0, v2",
        "s_mov_b64 s[68:69], exec",
        "s_and_b64 exec, s[0:1], s[68:69]",
        "s_and_saveexec_b64 s[0:1], vcc",
        "s_andn2_b64 s[68:69], s[68:69], exec",
        "s_add_u32 s55, s55, 1",
        "v_cmpx_ge_u32 exec, s55, v2",
        "v_cmp_eq_u32 vcc, v4, v3",
        "s_cmp_ge_u32 s55, s3",
        "buffer_store_dword v3, v5, s[8:11], 0 offen",
    ] {
        assert!(text.contains(line), "{line} not in\n{text}");
    }
    let (native, _) = program(&sky_loop(Shape { lds_other_half: true, mask_as_data: true, first_lane: true, ..NONE }));
    let text: Vec<String> = crate::gfx10::decode(&native.code).unwrap().iter().map(|i| i.text(true)).collect();
    let text = text.join("\n");
    for name in ["ds_write_b32", "ds_read_b32", "s_bcnt1_i32_b64 s20, exec", "v_readfirstlane_b32 s20, v0"] {
        assert!(text.contains(name), "{name} not in\n{text}");
    }
    for (extra, lines) in [
        (Extra::MaskOperandAsData { exec: true }, &["v_cndmask_b32 v9, exec_hi, v9, vcc"][..]),
        (Extra::MaskOperandAsData { exec: false }, &["v_cndmask_b32 v9, vcc_hi, v9, vcc"]),
        (Extra::ScalarUnderExec { even: true }, &["s_and_saveexec_b64 s[72:73], vcc", "s_cbranch_execz", "s_mov_b32 s20, 1"]),
        (Extra::Atomic, &["buffer_atomic_swap v15", "buffer_atomic_add v14"]),
        (Extra::ScalarLoad { buffer: false }, &["s_load_dword s20, s[2:3]"]),
        (Extra::ScalarLoad { buffer: true }, &["s_buffer_load_dword s20, s[8:11]"]),
        (Extra::DescriptorLoad, &["s_load_dwordx4 s[12:15], s[4:5]"]),
        (Extra::LaneLocalMask, &["v_cmpx_gt_u32 exec, 2, v3", "s_andn2_b64 s[68:69], s[68:69], exec"]),
        (Extra::MaskAfterWiden, &["v_cmpx_gt_u32 exec, 32, v0", "s_mov_b64 exec, s[72:73]", "s_andn2_b64 s[68:69], s[68:69], exec"]),
        (Extra::TwoLatches, &["s_cmp_eq_u32 s55, 3", "s_cbranch_scc0"]),
        (Extra::EarlyReturn, &["s_cmp_eq_u32 s2, 3", "s_endpgm"]),
        (
            Extra::IndexWaterfall { leak: false },
            &[
                "v_readfirstlane_b32 s20, v6",
                "v_cmp_eq_u32 vcc, s20, v6",
                "s_mov_b32 m0, s20",
                "v_movreld_b32 v11, v3",
                "v_movrels_b32 v13, v11",
                "s_xor_b64 exec, exec, s[72:73]",
                "s_cbranch_execnz",
            ],
        ),
        (Extra::MaskUnderVcc, &["v_cmp_gt_u32 vcc, 32, v0", "s_cbranch_vccz", "s_andn2_b64 s[68:69], s[68:69], exec"]),
        (Extra::MaskIntoOther, &["s_andn2_b64 s[74:75], s[68:69], exec", "s_mov_b64 s[68:69], s[74:75]"]),
        (Extra::NumberSelect, &["s_mov_b32 vcc_lo, s1", "s_mov_b32 vcc_hi, s2", "v_cndmask_b32 v9, v9, v3, vcc"]),
        (Extra::ScalarAfter, &["s_and_saveexec_b64 s[72:73], vcc", "s_mov_b32 s20, 1"]),
        (Extra::MaskOperandAfter, &["v_cndmask_b32 v9, vcc_hi, v9, vcc"]),
        (Extra::DescriptorAt { dynamic: true }, &["s_load_dwordx4 s[12:15], s[4:5], s2", "s_buffer_load_dword s20, s[12:15]"]),
    ] {
        let (native, _) = program(&sky_loop(Shape { extra, ..NONE }));
        let text: Vec<String> = crate::gfx10::decode(&native.code).unwrap().iter().map(|i| i.text(true)).collect();
        let text = text.join("\n");
        for line in lines {
            assert!(text.contains(line), "{line} not in\n{text}");
        }
    }
}

#[test]
fn the_sky_loop_exits_are_proved_and_each_half_leaving_alone_changes_nothing() {
    for shape in ACCEPTED {
        let (native, p) = program(&sky_loop(shape));
        let st = structure::structure(&p).unwrap();
        assert_eq!(st.wave_scc.len(), 2, "both exits are wave-wide SCC branches");
        assert_eq!(proved(&native, &p, &[]), Ok(()));
        assert_eq!(halves_differ(&p), None);
    }
}

#[test]
fn each_refusal_is_needed_one_check_at_a_time() {
    let cases: [(Shape, Check, &str); 19] = [
        (Shape { revive_capped: true, ..NONE }, Check::DeadLanes, exact_loop::DEAD_LANES),
        (Shape { counter_after: true, ..NONE }, Check::LiveOut, exact_loop::LIVE_OUT),
        (Shape { mask_as_data: true, ..NONE }, Check::MaskData, exact_loop::MASK_DATA),
        (Shape { barrier: true, ..NONE }, Check::LoopOps, exact_loop::LOOP_OPS),
        (Shape { lds_other_half: true, ..NONE }, Check::LoopOps, exact_loop::LOOP_OPS),
        (Shape { first_lane: true, ..NONE }, Check::LoopOps, exact_loop::LOOP_OPS),
        (Shape { revive: true, ..NONE }, Check::DeadLanes, exact_loop::DEAD_LANES),
        (Shape { two_exits: true, ..NONE }, Check::OneExit, exact_loop::ONE_EXIT),
        // the review's counterexamples (P1.1 to P1.4)
        (Shape { extra: Extra::MaskOperandAsData { exec: true }, ..NONE }, Check::MaskData, exact_loop::MASK_DATA),
        (Shape { extra: Extra::MaskOperandAsData { exec: false }, ..NONE }, Check::MaskData, exact_loop::MASK_DATA),
        (Shape { extra: Extra::ScalarUnderExec { even: false }, ..NONE }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
        (Shape { extra: Extra::Atomic, ..NONE }, Check::LoopOps, exact_loop::LOOP_ATOMIC),
        (Shape { extra: Extra::ScalarLoad { buffer: false }, ..NONE }, Check::LoopOps, exact_loop::LOOP_SCALAR_LOAD),
        (Shape { extra: Extra::ScalarLoad { buffer: true }, ..NONE }, Check::LoopOps, exact_loop::LOOP_SCALAR_LOAD),
        // the second review's (P1.2 and P1.1 still open)
        (Shape { extra: Extra::MaskUnderVcc, ..NONE }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
        (Shape { extra: Extra::MaskIntoOther, ..NONE }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
        (Shape { extra: Extra::ScalarAfter, ..NONE }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
        (Shape { extra: Extra::MaskOperandAfter, ..NONE }, Check::MaskData, exact_loop::MASK_DATA),
        // the third review's (P1.2: EXEC widened before the in-place `m &= ~exec`)
        (Shape { extra: Extra::MaskAfterWiden, ..NONE }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    ];
    for (shape, check, why) in cases {
        let (native, p) = program(&sky_loop(shape));
        assert_eq!(proved(&native, &p, &[]), Err(why), "{check:?}");
        assert_eq!(proved(&native, &p, &[check]), Ok(()), "{check:?} alone refuses it");
        assert!(halves_differ(&p).is_some(), "{check:?} {:?}: the halves must differ somewhere", shape.extra);
    }
}

/// The review's P2 fixture: a scalar set under `s_cbranch_execz` for the even lanes. Both halves
/// hold even lanes on most entries, so they agree with the wave of 64 where the lanes alone do
/// not; check 7 refuses it all the same.
#[test]
fn a_scalar_set_under_a_lane_branch_both_halves_take_is_refused() {
    let (native, p) = program(&sky_loop(Shape { extra: Extra::ScalarUnderExec { even: true }, ..NONE }));
    assert_eq!(proved(&native, &p, &[]), Err(exact_loop::MASKED_SCALAR));
    assert_eq!(proved(&native, &p, &[Check::MaskedScalar]), Ok(()), "check 7 alone refuses it");
    assert!(lanes_differ(&p).is_some(), "each lane alone must differ somewhere");
}

/// Check 4 refuses scalar loads of memory a wave may write (P1.4), not those of descriptors.
#[test]
fn a_descriptor_load_in_the_loop_is_accepted() {
    let (native, p) = program(&sky_loop(Shape { extra: Extra::DescriptorLoad, ..NONE }));
    assert_eq!(proved(&native, &p, &[]), Ok(()));
    assert_eq!(halves_differ(&p), None);
}

/// Check 4 (P1.4, second review): a table descriptor at a computed offset may be the UAV past
/// the CBV the constant offset names, so its scalar loads are refused; at byte 32 alone it is
/// the CBV, accepted.
#[test]
fn a_scalar_load_through_a_descriptor_at_a_computed_offset_is_refused() {
    let (native, p) = program(&sky_loop(Shape { extra: Extra::DescriptorAt { dynamic: true }, ..NONE }));
    let native = with_views(native);
    assert_eq!(proved(&native, &p, &[]), Err(exact_loop::LOOP_SCALAR_LOAD));
    assert_eq!(proved(&native, &p, &[Check::LoopOps]), Ok(()), "check 4 alone refuses it");
    assert!(halves_differ(&p).is_some(), "each half loads its own value");
    let (native, p) = program(&sky_loop(Shape { extra: Extra::DescriptorAt { dynamic: false }, ..NONE }));
    assert_eq!(proved(&with_views(native), &p, &[]), Ok(()), "the CBV at byte 32");
}

/// The lowering of an accepted loop (P1.1, second review): a lane mask held as a number picks
/// each lane's bit by console lane; the exact form has none, so it is refused there and the
/// program keeps the form it has without the switch.
#[test]
fn a_mask_held_as_a_number_keeps_the_form_without_the_switch() {
    let (native, p) = program(&sky_loop(Shape { extra: Extra::NumberSelect, ..NONE }));
    assert_eq!(proved(&native, &p, &[]), Ok(()));
    let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
    let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
    assert_eq!(on, unset);
}

/// A lane at the loop limit in the latch (a block that only sets the next round's registers)
/// leaves by the loop's exit, as at a counted branch, so a group barrier after the loop meets
/// both host waves: the exact form is taken. With a store in the latch it would return there,
/// and the other host wave would wait at the barrier: refused.
#[test]
fn a_loop_limit_before_a_group_barrier_leaves_by_the_exit_or_is_refused() {
    for (store_in_latch, exact) in [(false, true), (true, false)] {
        let shape = Shape { barrier_after: true, store_in_latch, ..NONE };
        let (native, p) = program(&sky_loop(shape));
        assert_eq!(proved(&native, &p, &[]), Ok(()), "store in latch {store_in_latch}");
        assert_eq!(halves_differ(&p), None);
        let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
        let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
        assert_eq!(on != unset, exact, "store in latch {store_in_latch}");
        if exact {
            assert!(matches!(super::last_wave(), None | Some(32)));
        }
    }
}

/// A lane at the loop limit in one of two latches that only set registers (third review): the
/// other latch goes round again, so it is no exit; such a lane returns, and with a group
/// barrier after the loop the exact form is refused (it took the other latch, and at the limit
/// the two sent the lane to each other for ever).
#[test]
fn a_loop_limit_in_one_of_two_latches_does_not_take_the_other() {
    for barrier_after in [false, true] {
        let (native, p) = program(&sky_loop(Shape { barrier_after, extra: Extra::TwoLatches, ..NONE }));
        assert_eq!(proved(&native, &p, &[]), Ok(()), "barrier {barrier_after}");
        assert_eq!(halves_differ(&p), None);
        let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
        let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
        assert_eq!(on != unset, !barrier_after, "barrier {barrier_after}");
    }
}

/// A return around the group barrier (third review): `if (s2 == 3) return;` after the loop
/// leaves no loop-limit abort, yet one host wave could return there while the other waits at
/// the barrier, so the exact form is refused; without the barrier it is taken.
#[test]
fn a_return_around_a_group_barrier_refuses_the_exact_form() {
    for barrier_after in [false, true] {
        let (native, p) = program(&sky_loop(Shape { barrier_after, extra: Extra::EarlyReturn, ..NONE }));
        assert_eq!(proved(&native, &p, &[]), Ok(()), "barrier {barrier_after}");
        let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
        let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
        assert_eq!(on != unset, !barrier_after, "barrier {barrier_after}");
    }
}

/// Check 7 lets a lane-local mask (`s_andn2_b64 m, m, exec`) leave a lane-mask branch.
#[test]
fn a_loop_mask_narrowed_under_a_lane_branch_is_accepted() {
    let (native, p) = program(&sky_loop(Shape { extra: Extra::LaneLocalMask, ..NONE }));
    assert_eq!(proved(&native, &p, &[]), Ok(()));
    assert_eq!(halves_differ(&p), None);
    assert_eq!(lanes_differ(&p), None);
}

#[test]
fn the_accepted_loops_give_each_lane_alone_the_same_stores() {
    for shape in ACCEPTED {
        let (_, p) = program(&sky_loop(shape));
        assert_eq!(lanes_differ(&p), None);
    }
}

#[test]
fn an_any_lane_select_is_no_loop_exit() {
    let (native, p) = program(&any_lane_select());
    let st = structure::structure(&p).unwrap();
    assert_eq!(st.wave_scc.len(), 1);
    assert_eq!(proved(&native, &p, &[]), Err(exact_loop::NO_LOOP_EXIT));
    assert!(halves_differ(&p).is_some());
}

#[test]
fn the_switch_takes_a_proved_loop_to_direct_wave32_and_off_changes_nothing() {
    for shape in ACCEPTED {
        let (native, p) = program(&sky_loop(shape));
        let unset = emit_on_wave32(&native, &p).map(|s| s.dxil);
        let wave_unset = super::last_wave();
        let off = exact_loop::with_on(false, || emit_on_wave32(&native, &p).map(|s| s.dxil));
        assert_eq!(off.as_ref().ok(), unset.as_ref().ok(), "mode 0 is the build without the switch");
        assert_eq!(wave_unset, super::last_wave());
        let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).expect("the exact form");
        // (per lane, the loop needs no wave operation at all: no wave size either)
        assert!(matches!(super::last_wave(), None | Some(32)), "a direct form: {:?}", super::last_wave());
        assert!(on.dxil.len() < unset.as_ref().map_or(usize::MAX, Vec::len), "smaller than {wave_unset:?}");
        assert_ne!(Some(&on.dxil), unset.as_ref().ok(), "the switch changes the form");
    }
    // a refused loop is translated as without the switch
    let (native, p) = program(&sky_loop(Shape { counter_after: true, ..NONE }));
    let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
    let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
    assert_eq!(on, unset);
}

#[test]
fn the_switch_value_selects_off_all_sky_or_listed_containers() {
    use exact_loop::{Choice, SKY};
    // a full BLAKE3 hex digest, as the caller passes it, starting with `head`
    let hash = |head: &str| format!("{head}{}", "0".repeat(48));
    let other = hash("0123456789abcdef");
    for off in [Some("0"), Some(" 0 "), Some("off"), Some("junk"), Some(",,")] {
        let choice = Choice::parse(off);
        assert_eq!(choice, Choice::Off, "{off:?}");
        assert!(SKY.iter().all(|h| !choice.selects(&hash(h))) && !choice.selects(&other));
    }
    for all in ["1", " 1", "all"] {
        let choice = Choice::parse(Some(all));
        assert_eq!(choice, Choice::All);
        assert!(SKY.iter().all(|h| choice.selects(&hash(h))) && choice.selects(&other));
    }
    let sky = Choice::parse(Some("sky"));
    // unset or empty: the sky trio, no other container
    for unset in [None, Some(""), Some("  ")] {
        let choice = Choice::parse(unset);
        assert_eq!(choice, sky, "{unset:?}");
        assert!(!choice.selects(&other), "{unset:?}");
    }
    assert!(SKY.iter().all(|h| sky.selects(&hash(h))), "the sky trio");
    assert!(sky.selects(&hash("a64f464c720ebaed")) && sky.selects(&hash("cf7a9d328289d2a8")));
    assert!(sky.selects(&hash("9938c251a313fe28")));
    assert!(!sky.selects(&other) && !sky.selects(&hash("57724872aaaaaaaa")), "only the sky trio");
    assert!(!sky.selects("a64f464c"), "a short hash names nothing");
    let listed = Choice::parse(Some(" 0123456789ABCDEF , not-a-hash,9938c251a313fe28"));
    assert!(listed.selects(&other) && listed.selects(&hash("9938c251a313fe28")));
    assert!(!listed.selects(&hash("a64f464c720ebaed")) && !listed.selects(&hash("cf7a9d328289d2a8")));
    let both = Choice::parse(Some("sky,0123456789abcdef"));
    assert!(both.selects(&other) && SKY.iter().all(|h| both.selects(&hash(h))));
}

#[test]
fn a_container_choice_scopes_the_switch_on_this_thread() {
    // no container choice: off (unset means `sky`, which names containers, not `all`)
    assert!(!exact_loop::on());
    assert!(super::with_wave32_exact_loop(true, exact_loop::on));
    assert!(!exact_loop::on(), "restored after the translation");
    assert!(!super::with_wave32_exact_loop(false, exact_loop::on));
    let (native, p) = program(&sky_loop(ACCEPTED[0]));
    let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
    let not_chosen = super::with_wave32_exact_loop(false, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
    assert_eq!(not_chosen, unset, "a container left out is translated as without the switch");
    let chosen = super::with_wave32_exact_loop(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
    let on = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
    assert!(chosen.is_some() && chosen == on, "a chosen container takes the exact form");
}

// --- `VICTORY_SHADER_WAVE32_PROVEN` (W12-155) ---------------------------------------------

/// `CS_PrescalarizeLightLoop` (`11eeb27c`): a register-index waterfall inside a loop with
/// wave-wide exits. Without the switch the first-lane read refuses the loop; with it the
/// waterfall is each lane's own, and the wave of 64, its halves and each lane alone store the
/// same.
#[test]
fn a_register_index_waterfall_in_the_loop_is_proved_with_the_switch() {
    for base in ACCEPTED {
        let shape = Shape { extra: Extra::IndexWaterfall { leak: false }, ..base };
        let (native, p) = program(&sky_loop(shape));
        assert_eq!(super::lower::first_lane::index_waterfalls_of(&p).len(), 1, "one waterfall");
        assert_eq!(exact_loop::with_proven(false, || proved(&native, &p, &[])), Err(exact_loop::LOOP_OPS));
        assert_eq!(exact_loop::with_proven(true, || proved(&native, &p, &[])), Ok(()));
        assert_eq!(halves_differ(&p), None);
        assert_eq!(lanes_differ(&p), None);
    }
}

/// The negative mutations: a waterfall whose index is read past it, and the first-lane read,
/// LDS exchange, group barrier and mask count the plain loops refuse, stay refused with the
/// switch, and each lets the halves differ from the wave of 64.
#[test]
fn the_switch_admits_no_other_cross_lane_read() {
    let leak = Shape { extra: Extra::IndexWaterfall { leak: true }, ..NONE };
    let (native, p) = program(&sky_loop(leak));
    assert!(super::lower::first_lane::index_waterfalls_of(&p).is_empty(), "read past it: no waterfall");
    assert_eq!(exact_loop::with_proven(true, || proved(&native, &p, &[])), Err(exact_loop::LOOP_OPS));
    assert!(halves_differ(&p).is_some(), "the last index tells the halves apart");
    for (shape, why) in [
        (Shape { first_lane: true, ..NONE }, exact_loop::LOOP_OPS),
        (Shape { lds_other_half: true, ..NONE }, exact_loop::LOOP_OPS),
        (Shape { barrier: true, ..NONE }, exact_loop::LOOP_OPS),
        (Shape { mask_as_data: true, ..NONE }, exact_loop::MASK_DATA),
        (Shape { counter_after: true, ..NONE }, exact_loop::LIVE_OUT),
    ] {
        let (native, p) = program(&sky_loop(shape));
        assert_eq!(exact_loop::with_proven(true, || proved(&native, &p, &[])), Err(why));
        assert!(halves_differ(&p).is_some());
    }
}

#[test]
fn the_proven_switch_is_off_unset_and_selects_like_the_exact_loop_switch() {
    use exact_loop::{Choice, parse_proven};
    for off in [None, Some(""), Some("  "), Some("0"), Some("off"), Some("junk")] {
        assert_eq!(parse_proven(off), Choice::Off, "{off:?}");
    }
    assert_eq!(parse_proven(Some("1")), Choice::All);
    assert_eq!(parse_proven(Some("all")), Choice::All);
    let listed = parse_proven(Some("11EEB27C2D15980D"));
    assert!(listed.selects(&format!("11eeb27c2d15980d{}", "0".repeat(48))));
    assert!(!listed.selects(&format!("0a5ecfee6b79e13b{}", "0".repeat(48))));
}

/// End to end: the switch's waterfall loop translates to a direct form with no wave size and no
/// group barrier, smaller than the scheduled form; off, nothing changes.
#[test]
fn the_proven_switch_takes_the_waterfall_loop_to_direct_wave32() {
    let (native, p) = program(&sky_loop(Shape { extra: Extra::IndexWaterfall { leak: false }, ..NONE }));
    let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
    let strict = exact_loop::with_on(true, || emit_on_wave32(&native, &p)).map(|s| s.dxil).ok();
    assert_eq!(strict, unset, "without the switch the exact form is refused");
    let on = exact_loop::with_proven(true, || exact_loop::with_on(true, || emit_on_wave32(&native, &p)))
        .expect("the exact form");
    assert!(matches!(super::last_wave(), None | Some(32)), "a direct form: {:?}", super::last_wave());
    assert!(on.dxil.len() < unset.as_ref().map_or(usize::MAX, Vec::len));
    let off = exact_loop::with_proven(false, || exact_loop::with_on(true, || emit_on_wave32(&native, &p)))
        .map(|s| s.dxil)
        .ok();
    assert_eq!(off, unset);
}

// --- `VICTORY_SHADER_WAVE32_PROVEN_V3` (W12-219) ------------------------------------------

/// [`program`] with [`with_views`]' views (the atomics' second UAV at byte 64).
fn program_v3(shape: Shape) -> (crate::native::NativeProgram, Program) {
    let (native, p) = program(&sky_loop(shape));
    (with_views(native), p)
}

fn proved_v3(native: &crate::native::NativeProgram, p: &Program, v3: bool, skip: &[Check]) -> Result<(), &'static str> {
    super::exact_loop_v3::with_v3(v3, || proved(native, p, skip))
}

/// What V3 admits, each with the check it relaxes.
const V3_PATTERNS: [(Extra, &str); 7] = [
    (Extra::SharedTail { leak: false }, exact_loop::MASKED_SCALAR),
    (Extra::WholeSelect { guard: true, any_lane: false, at: Place::Loop }, exact_loop::MASKED_SCALAR),
    (Extra::WholeSelect { guard: true, any_lane: false, at: Place::After }, exact_loop::MASKED_SCALAR),
    (Extra::WholeSelect { guard: false, any_lane: false, at: Place::Entry }, exact_loop::MASKED_SCALAR),
    (Extra::CommutingAtomic { glc: false, swap_loop: false }, exact_loop::LOOP_ATOMIC),
    // the monotone pre-check `if (cell < v3) atomic_umax(cell, v3)`
    (Extra::GatedAtomic { umax: true, leak: false, gate_leak: false }, exact_loop::LOOP_ATOMIC),
    // the pre-check on the round's cell, loaded under the compare's EXEC
    (Extra::Laundered(Launder::EveryRound), exact_loop::LOOP_ATOMIC),
];

/// The counterexamples each V3 rule keeps out, with the check that refuses them and why.
const V3_COUNTEREXAMPLES: [(Extra, Check, &str); 19] = [
    // S1: the shared tail's scalar read past it
    (Extra::SharedTail { leak: true }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    // S1: a block of the tail dominates the branch: the loop through it carries its scalar
    (Extra::TailHeadsCycle, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    (Extra::TailHeadsCycleTwo, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    // S2: no skip of an empty EXEC before the select (a half with no lane goes the other way)
    (Extra::WholeSelect { guard: false, any_lane: false, at: Place::Loop }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    // S2: the select on "some lane" (a lane mask), not a scalar
    (Extra::WholeSelect { guard: true, any_lane: true, at: Place::After }, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    // S2: the skip tests another EXEC than the one the select's AND reads
    (Extra::SelectPastSkip, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
    // S3: the atomic returns the old value
    (Extra::CommutingAtomic { glc: true, swap_loop: false }, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S3: a swap in the loop, an add after it: the two do not commute
    (Extra::CommutingAtomic { glc: false, swap_loop: true }, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S3: `if (cell < 2) atomic_add(cell, 1)`: a plain read of the atomics' address
    (Extra::GatedAtomic { umax: false, leak: false, gate_leak: false }, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S3: the monotone pre-check whose `cell` is read again, or whose EXEC runs more than the umax
    (Extra::GatedAtomic { umax: true, leak: true, gate_leak: false }, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    (Extra::GatedAtomic { umax: true, leak: false, gate_leak: true }, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S3: `v9 += cell` after the loop's adds
    (Extra::AtomicRead, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S3: the pre-check's `old` kept by an accumulator, a write under a narrower EXEC, an
    // M0-relative write or a swap; or loaded under a narrower EXEC than the compare's
    (Extra::Laundered(Launder::Fmac), Check::LoopOps, exact_loop::LOOP_ATOMIC),
    (Extra::Laundered(Launder::NarrowWrite), Check::LoopOps, exact_loop::LOOP_ATOMIC),
    (Extra::Laundered(Launder::IndexedWrite), Check::LoopOps, exact_loop::LOOP_ATOMIC),
    (Extra::Laundered(Launder::Swap), Check::LoopOps, exact_loop::LOOP_ATOMIC),
    (Extra::Laundered(Launder::NarrowLoad), Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S3: a load of the atomics' cell through another UAV binding (one resource may be both)
    (Extra::OtherBinding, Check::LoopOps, exact_loop::LOOP_ATOMIC),
    // S1: both ways out of the lane branch merge into a read phi of the scalar it sets
    (Extra::MergeTwo, Check::MaskedScalar, exact_loop::MASKED_SCALAR),
];

/// What V3 admits: refused without it (by the check it relaxes), accepted with it, and the wave
/// of 64 and its two halves agree on every input.
#[test]
fn the_v3_patterns_are_admitted_only_with_the_switch_and_change_nothing() {
    for (extra, without) in V3_PATTERNS {
        for store_in_loop in [false, true] {
            let (native, p) = program_v3(Shape { extra, store_in_loop, ..NONE });
            assert_eq!(proved_v3(&native, &p, false, &[]), Err(without), "{extra:?} without V3");
            assert_eq!(proved_v3(&native, &p, true, &[]), Ok(()), "{extra:?} with V3");
            assert_eq!(halves_differ(&p), None, "{extra:?}");
        }
    }
}

/// The counterexamples each V3 rule keeps out: with V3 still refused by the same check, accepted
/// with that check left out, and then the halves differ from the wave of 64 somewhere.
#[test]
fn the_v3_counterexamples_are_refused_and_each_refusal_is_needed() {
    for (extra, check, why) in V3_COUNTEREXAMPLES {
        let (native, p) = program_v3(Shape { extra, ..NONE });
        assert_eq!(proved_v3(&native, &p, true, &[]), Err(why), "{extra:?}");
        assert_eq!(proved_v3(&native, &p, true, &[check]), Ok(()), "{extra:?}: {check:?} alone refuses it");
        assert!(halves_differ(&p).is_some(), "{extra:?}: the halves must differ somewhere");
    }
}

/// S1's tail that counts its runs inside the loop: no block of it dominates the branch, and the
/// count reaches the next run through a phi outside it, which check 7 sees read there.
#[test]
fn a_shared_tail_counting_its_runs_is_refused_by_its_phi() {
    let (native, p) = program_v3(Shape { extra: Extra::TailCounts, ..NONE });
    assert_eq!(proved_v3(&native, &p, true, &[]), Err(exact_loop::MASKED_SCALAR));
}

/// End to end: with V3 the exact form takes each pattern to direct wave32; V3 off (with the
/// exact form on, and V3 on with the exact form off) gives the unset build's DXIL byte for byte,
/// and so does V3 with each counterexample.
#[test]
fn the_v3_switch_takes_its_patterns_to_direct_wave32_and_off_changes_nothing() {
    use super::exact_loop_v3::with_v3 as v3;
    for (extra, _) in V3_PATTERNS {
        let (native, p) = program_v3(Shape { extra, ..NONE });
        let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).expect("the unset build");
        let wave_unset = super::last_wave();
        let off = v3(false, || exact_loop::with_on(true, || emit_on_wave32(&native, &p))).map(|s| s.dxil);
        assert_eq!(off.as_ref().ok(), Some(&unset), "{extra:?}: V3 off is the unset build");
        assert_eq!(super::last_wave(), wave_unset, "{extra:?}");
        let idle = v3(true, || exact_loop::with_on(false, || emit_on_wave32(&native, &p))).map(|s| s.dxil);
        assert_eq!(idle.as_ref().ok(), Some(&unset), "{extra:?}: V3 without the exact form is the unset build");
        let on = v3(true, || exact_loop::with_on(true, || emit_on_wave32(&native, &p))).expect("the exact form").dxil;
        assert!(matches!(super::last_wave(), None | Some(32)), "{extra:?}: a direct form: {:?}", super::last_wave());
        assert!(on.len() < unset.len(), "{extra:?}: smaller than {wave_unset:?}");
    }
    for (extra, _, _) in V3_COUNTEREXAMPLES {
        let (native, p) = program_v3(Shape { extra, ..NONE });
        let unset = emit_on_wave32(&native, &p).map(|s| s.dxil).ok();
        let on = v3(true, || exact_loop::with_on(true, || emit_on_wave32(&native, &p))).map(|s| s.dxil).ok();
        assert_eq!(on, unset, "{extra:?}: refused, so as without the switch");
    }
}

#[test]
fn the_v3_test_programs_decode_as_written() {
    for (extra, lines) in [
        (Extra::SharedTail { leak: false }, &["s_and_saveexec_b64 s[72:73], s[76:77]", "s_cbranch_execz", "s_mov_b32 s20, 2"][..]),
        (
            Extra::WholeSelect { guard: true, any_lane: false, at: Place::Loop },
            &["s_cselect_b64 s[76:77], exec, 0", "s_and_b64 vcc, exec, s[76:77]", "s_cbranch_vccz"],
        ),
        (Extra::WholeSelect { guard: true, any_lane: true, at: Place::After }, &["s_and_b64 s[78:79], vcc, exec"]),
        (Extra::CommutingAtomic { glc: false, swap_loop: true }, &["buffer_atomic_swap v15", "buffer_atomic_add v14"]),
        (Extra::GatedAtomic { umax: true, leak: false, gate_leak: false }, &["buffer_load_dword v14, v0, s[12:15], 0 offset:2048", "v_cmpx_lt_u32 exec, v14, v15", "buffer_atomic_umax v15"]),
        (Extra::GatedAtomic { umax: false, leak: false, gate_leak: false }, &["v_cmpx_gt_u32 exec, 2, v14", "buffer_atomic_add v15"]),
        (Extra::TailHeadsCycle, &["s_add_u32 s20, s20, 1", "v_readfirstlane_b32 s21, v8"]),
        (Extra::SelectPastSkip, &["v_cmpx_gt_u32 exec, 48, v0", "v_cmpx_gt_u32 exec, 16, v0", "s_and_b64 vcc, exec, s[76:77]"]),
        (Extra::Laundered(Launder::Fmac), &["v_fmac_f32 v14, 0, v1", "v_add_nc_u32 v9, v14, v9"]),
        (Extra::Laundered(Launder::IndexedWrite), &["v_movreld_b32 v11, v3"]),
        (Extra::Laundered(Launder::Swap), &["v_swap_b32 v14, v13"]),
        (Extra::Laundered(Launder::NarrowLoad), &["v_cmpx_eq_u32 exec, 0, v13", "buffer_load_dword v14, v13, s[12:15], 0 offen offset:2048"]),
        (Extra::OtherBinding, &["buffer_load_dword v14, v0, s[8:11], 0 offset:2048"]),
        (Extra::GatedAtomic { umax: true, leak: false, gate_leak: false }, &["buffer_atomic_umax v9, v10, s[12:15], 0 offen offset:2048"]),
    ] {
        let (native, _) = program(&sky_loop(Shape { extra, ..NONE }));
        let text: Vec<String> = crate::gfx10::decode(&native.code).unwrap().iter().map(|i| i.text(true)).collect();
        let text = text.join("\n");
        for line in lines {
            assert!(text.contains(line), "{line} not in\n{text}");
        }
        assert!(!text.contains("glc") || !matches!(extra, Extra::CommutingAtomic { glc: false, .. }), "no glc in\n{text}");
    }
}

/// Pins P2 #1 (explicit `=0` on sibling levers respected under `VICTORY_SHADER_WAVE64_OPT_V2=1`)
/// and Mutant #4 (S2b rejects vector-operand `v_cmp`, plus positive S2a & S2b unit tests).
#[test]
fn wave64_opt_v2_respects_explicit_off_and_pins_s2a_s2b() {
    use super::exact_loop::{Choice, is_explicitly_off, on_with, selected_for_with};
    use super::exact_loop_v3::{self, definitions, idoms, whole_wave_select};
    use crate::fxhash::FxHashSet;

    // --- P2 #1: explicit `=0` / `off` on sibling levers is never overridden by V2=1 ---
    assert!(is_explicitly_off(Some("0")));
    assert!(is_explicitly_off(Some(" off ")));
    assert!(!is_explicitly_off(None));
    assert!(!is_explicitly_off(Some("")));
    assert!(!is_explicitly_off(Some("1")));
    assert!(!is_explicitly_off(Some("sky")));

    let hash = "3c689ab200000000";
    let sky_default = Choice::parse(None);
    let off = Choice::Off;
    let all = Choice::All;
    // Unset sibling levers: V2=1 enables exact_loop & v3.
    assert!(selected_for_with(hash, true, &sky_default, false, &off, &off, &off));
    assert!(on_with(true, &sky_default, false, &off, &off, &off));
    assert!(exact_loop_v3::on_with(true, &off, false, false, false, false));
    // Explicit EXACT_LOOP=0: V2=1 must NOT force exact_loop or v3 on.
    assert!(!selected_for_with(hash, true, &off, true, &off, &off, &off));
    assert!(!on_with(true, &off, true, &off, &off, &off));
    assert!(!exact_loop_v3::on_with(true, &off, false, true, false, false));
    // Explicit PROVEN_V3=0 or PROVEN_V2=0 or PROVEN=0: V2=1 must NOT force v3 on.
    assert!(!exact_loop_v3::on_with(true, &off, true, false, false, false));
    assert!(!exact_loop_v3::on_with(true, &off, false, false, false, true));
    assert!(!exact_loop_v3::on_with(true, &off, false, false, true, false));
    // Explicit PROVEN_V3=1 still turns v3/exact_loop on even if EXACT_LOOP=0.
    assert!(selected_for_with(hash, true, &off, true, &off, &off, &all));
    assert!(on_with(true, &off, true, &off, &off, &all));
    assert!(exact_loop_v3::on_with(true, &all, false, true, false, false));

    let vop3_cmp = |op: u32, sdst: u32, src0: u32, src1: u32| -> [u32; 2] {
        [0xD400_0000 | (op << 16) | sdst, (src1 << 9) | src0]
    };
    let branch_rel = |op: u32, delta: i16| 0xBF80_0000 | (op << 16) | (delta as u16 as u32);
    let eval_s2 = |words: &[u32], v2_on: bool| -> bool {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 16).expect("ir::build");
        let def = definitions(&p);
        let idom = idoms(&p);
        let masks: FxHashSet<ir::Value> = FxHashSet::default();
        let vcc_b = p
            .blocks
            .iter()
            .position(|blk| blk.insts.last().is_some_and(|i| i.name() == "s_cbranch_vccz"))
            .expect("s_cbranch_vccz block");
        super::with_wave64_opt_v2(v2_on, || {
            exact_loop_v3::with_v3(true, || whole_wave_select(&p, vcc_b, &masks, &def, &idom))
        })
    };

    // --- Positive S2a: dominator `s_cbranch_execz` past a multi-pred diamond join ---
    // b0: v_cmpx_gt_u32 exec, 16, v0; s_cbranch_execz end
    // b1 (sole pred b0 -> exec != 0): s_cmp_eq_u32 s2, 0; s_cbranch_scc1 b3
    // b2: s_mov_b32 s3, 1
    // b3 (2 preds: b1, b2 — straight-line walk fails, dominator walk finds b0->b1!):
    //     s_cmp_eq_u32 s2, 0; s_cselect_b64 s[76:77], exec, 0;
    //     s_and_b64 vcc, exec, s[76:77]; s_cbranch_vccz end; s_mov_b32 s4, 1; end: s_endpgm
    let s2a_pos = [
        vopc(CMPX_GT_U32, k(16), 0),
        branch_rel(EXECZ, 8),
        sopc(CMP_EQ_U32_S, 2, k(0)),
        branch_rel(SCC1, 1),
        sop1(MOV_B32, 3, k(1)),
        sopc(CMP_EQ_U32_S, 2, k(0)),
        sop2(CSELECT_B64, 76, EXEC, k(0)),
        sop2(AND_B64, VCC, EXEC, 76),
        branch_rel(VCCZ, 1),
        sop1(MOV_B32, 4, k(1)),
        S_ENDPGM,
    ];
    assert!(!eval_s2(&s2a_pos, false), "S2a diamond requires V2=1");
    assert!(eval_s2(&s2a_pos, true), "S2a dominator active-lane guard accepted under V2=1");

    // --- Negative S2a: EXEC narrowed after the dominating `s_cbranch_execz` without a fresh guard ---
    let s2a_neg = [
        vopc(CMPX_GT_U32, k(16), 0),
        branch_rel(EXECZ, 9),
        sopc(CMP_EQ_U32_S, 2, k(0)),
        branch_rel(SCC1, 1),
        sop1(MOV_B32, 3, k(1)),
        vopc(CMPX_GT_U32, k(8), 0), // new SSA exec, never guarded by s_cbranch_execz!
        sopc(CMP_EQ_U32_S, 2, k(0)),
        sop2(CSELECT_B64, 76, EXEC, k(0)),
        sop2(AND_B64, VCC, EXEC, 76),
        branch_rel(VCCZ, 1),
        sop1(MOV_B32, 4, k(1)),
        S_ENDPGM,
    ];
    assert!(
        !eval_s2(&s2a_neg, true),
        "S2a must reject EXEC narrowed past the dominating s_cbranch_execz"
    );

    // --- Positive S2b (direct scalar-operand `v_cmp_eq_u32 vcc, s2, 0`) ---
    let [vcmp_s0, vcmp_s1] = vop3_cmp(CMP_EQ_U32, VCC, 2, k(0));
    let s2b_direct = [vcmp_s0, vcmp_s1, branch_rel(VCCZ, 1), sop1(MOV_B32, 4, k(1)), S_ENDPGM];
    assert!(!eval_s2(&s2b_direct, false), "S2b direct scalar v_cmp requires V2=1");
    assert!(eval_s2(&s2b_direct, true), "S2b direct scalar v_cmp accepted under V2=1");

    // --- Positive S2b (compound uniform mask: `s_andn2_b64 vcc, exec, (v_cmp_scalar | s_cselect)`) ---
    const OR_B64: u32 = 17;
    let [vcmp_m0, vcmp_m1] = vop3_cmp(CMP_EQ_U32, 76, 2, k(0));
    let s2b_compound = [
        vcmp_m0,
        vcmp_m1,
        sopc(CMP_EQ_U32_S, 3, k(0)),
        sop2(CSELECT_B64, 78, EXEC, k(0)),
        sop2(OR_B64, 76, 76, 78),
        sop2(ANDN2_B64, VCC, EXEC, 76),
        branch_rel(VCCZ, 1),
        sop1(MOV_B32, 4, k(1)),
        S_ENDPGM,
    ];
    assert!(!eval_s2(&s2b_compound, false), "S2b compound mask requires V2=1");
    assert!(eval_s2(&s2b_compound, true), "S2b compound uniform mask accepted under V2=1");

    // --- Mutant #4: S2b MUST reject vector-operand `v_cmp` (both direct and compound) ---
    let [vcmp_v0, vcmp_v1] = vop3_cmp(CMP_EQ_U32, VCC, v(0), k(0));
    let s2b_vec_direct = [vcmp_v0, vcmp_v1, branch_rel(VCCZ, 1), sop1(MOV_B32, 4, k(1)), S_ENDPGM];
    assert!(
        !eval_s2(&s2b_vec_direct, true),
        "S2b must reject direct vector-operand v_cmp"
    );

    let [vcmp_vm0, vcmp_vm1] = vop3_cmp(CMP_EQ_U32, 76, v(0), k(0));
    let s2b_vec_compound = [
        vcmp_vm0,
        vcmp_vm1,
        sop2(AND_B64, VCC, EXEC, 76),
        branch_rel(VCCZ, 1),
        sop1(MOV_B32, 4, k(1)),
        S_ENDPGM,
    ];
    assert!(
        !eval_s2(&s2b_vec_compound, true),
        "S2b must reject compound vector-operand v_cmp"
    );
}



// --- `VICTORY_SHADER_OWN_INDEX_WATERFALL` -----------------------------------------------------
#[path = "own_index_waterfall_tests.rs"]
mod own_index_waterfall_tests;
