//! `VICTORY_SHADER_WAVE32_EXACT_LOOP=1` (`sky` by default, `0` or `off` for none): a console wave64 compute program
//! stopped only by wave-wide SCC branches ([`Structured::wave_scc`]) that are proven exits of
//! lane-divergent loops runs as two host waves of 32 lanes, each leaving the loop when its own
//! lanes are done, with no paired or scheduled form.
//!
//! The console compiler closes a lane-divergent loop with the loop's lane mask in an SGPR pair:
//!
//! ```text
//!   s_andn2_b64   s[68:69], s[68:69], exec   ; the lanes leaving now drop out
//!   s_cbranch_scc0 exit                      ; no lane of the wave is left
//!   s_and_b64     exec, s[0:1], s[68:69]     ; the next iteration runs only those left
//! ```
//!
//! SCC there is "some lane of the 64 is still in the loop". Cut into two host waves, a half
//! whose lanes are all done leaves while the console would keep going round with them
//! inactive. [`proof`] shows those extra rounds change nothing any lane can see, so leaving
//! early is exact. For a lane `l` that the branch's mask no longer has (a *dead* lane), with
//! `L` the smallest natural loop holding the branch and the edge it takes while some lane is
//! left, but not the other edge:
//!
//! 1. **Loop exit** (`LOOP_EXIT`): the branch reads the SCC of a lane-mask operation of its own
//!    block whose result (the mask `R`) is not written again before it; "some lane is set" stays
//!    in `L`, "no lane" leaves it.
//! 2. **One way out** (`ONE_EXIT`): the wave-wide exits of `L` all go to one block `X` (past
//!    blocks that only jump), and every other edge out of `L` leads to `X` through blocks that
//!    neither end the program nor come back into `L` (an unrolled loop's round cap, say). Those
//!    blocks join `L` for checks 3 to 7: call the two together the scope `L'`. A lane leaving
//!    early arrives where the console's wave does.
//! 3. **Dead lanes stay dead** (`DEAD_LANES`): from the edge that stays, along every path in
//!    `L'` until `X`, EXEC never holds `l` at a vector instruction. Proved by abstract
//!    interpretation of the lane-mask registers ([`dead_lanes`]): `R` lacks `l`; AND with a
//!    mask without `l`, OR/XOR of two such masks, a compare (whose result has no inactive lane)
//!    and copies keep a mask without `l`; anything else (a mask saved before the loop, a
//!    constant, a scalar result) may have `l`.
//!    So the console's extra rounds write no VGPR, memory or LDS for `l`.
//! 4. **Nothing in `L'` sees the other half or the round count** (`LOOP_OPS`): no group barrier
//!    (each half meets it a different number of times: a hang), no LDS or GDS access (the halves
//!    no longer run in step), no cross-lane read (`v_readlane`, `v_readfirstlane`,
//!    `v_writelane`, `v_mbcnt`, permutes, DPP), no scalar store, atomic, message, cache or
//!    hardware-register operation, no buffer or flat load to LDS. Also no vector atomic
//!    (`LOOP_ATOMIC`): a half that leaves early runs its atomics after the loop before the other
//!    half's in-loop ones, an order the console's wave never has. And no scalar memory read of
//!    memory a wave may write during the dispatch (`LOOP_SCALAR_LOAD`): the console's wave
//!    loads one value for its 64 lanes per round, each half its own, and another wave may write
//!    in between. Allowed ([`read_only_load`]): `s_load` of descriptors (a table or heap root
//!    parameter) or of the program's constants, and `s_load` or `s_buffer_load` of a constant
//!    buffer or read-only view (D3D12 lets no view write those during the dispatch). Title
//!    memory by address ([`crate::resource::MEMORY`]), UAVs, untraced loads and descriptors
//!    read at a computed offset (`32 + s2` may be past the CBV, at a UAV) are refused.
//! 5. **No mask read as data in `L'`** (`MASK_DATA`): a value derived from EXEC or a compare is
//!    read in `L'` only by lane-mask operations, copies, branches, and as the lane-mask operand of
//!    `v_cndmask`/carry-ins or the implicit VCC of `v_div_fmas` (not by `s_cmp_eq/lg_u64`, whose
//!    branch is the wave's). Checked by operand position: EXEC, VCC or any SGPR holding a mask in
//!    an explicit data operand (`v_cndmask_b32 v9, vcc_hi, v9, vcc`) is refused even where the
//!    same register is also the mask operand or EXEC is read implicitly. Scalars computed in `L'`
//!    then depend on the round number and on scalars from before `L` only, the same in each half
//!    and on the console. Outside every `L'` the data operands of `v_cndmask`/carry-ins are
//!    checked by position too ([`mask_select_data`]): the lowering reads them as numbers.
//! 6. **No scalar leaves `L'`** (`LIVE_OUT`): no SGPR, VCC, M0, EXEC or SCC value defined in
//!    `L'` is read past it (directly or through a phi that is read). The console's extra rounds
//!    advance scalars (a round counter) that the half that left early does not.
//! 7. **No scalar leaves a lane-mask branch** (`MASKED_SCALAR`): for every branch in `L'` on EXEC
//!    or VCC (`s_cbranch_execz`...), or on the SCC of a mask that is not a wave-wide exit, no
//!    SGPR, VCC, M0 or SCC value defined in the blocks it guards is read outside those blocks,
//!    but for `s_andn2_b64 m, m, exec` in place of a mask from before them under
//!    `s_cbranch_execz` (it changes only active lanes' bits and the wave skips only with none,
//!    so every lane's bit is the same whether the blocks run or not; under VCCZ, or into
//!    another register, it is not), and for a phi of copies of one value from before them (a
//!    parked scalar restored). The same holds for the branches outside every `L'` (before,
//!    after or around the loops), on the program's own graph ([`masked_scalars_outside`]),
//!    where the halves run apart too; values of `L'` read past it are check 6's. The guarded blocks
//!    are those reachable from the branch before its immediate post-dominator on the loop's own
//!    graph ([`masked_scalars`]: the wave-wide exits' leave edges left out, back edges and edges
//!    out of `L'` to one end); a branch whose blocks lead back to it or are entered another way
//!    is refused. Whether the branch
//!    runs them depends on every lane of the wave: `s20 = 1` under `s_cbranch_execz` would reach
//!    the lanes of a half none of whose lanes took it on the console, but not on the host.
//!
//! With these, a live lane runs the same rounds with the same scalars in each form (by
//! induction on the round number: its scalars come from 5 and 7, its control from the same
//! scalars and its own mask bits), and a dead lane reaches `X` with the VGPRs, memory and scalars
//! from before `L` that it would have reached `X` with on the console (3, 2, 6). The halves'
//! memory effects are then lane-local stores each lane does in both forms, in the same per-lane
//! order.
//!
//! Every wave-wide SCC branch of the program must pass, since the retry changes them all, and
//! the retry must leave every other branch as it was ([`super::exact_loop_form`]).
//! Assumed, as by every direct form of this translator (decision 0003): branches on EXEC or VCC
//! (`s_cbranch_execz`...) skip only vector work the lanes outside the mask would not change
//! (scalars set there are check 7's); lanes of one wave do not communicate through memory
//! without a barrier.

use std::collections::BTreeMap;
use crate::fxhash::{FxHashMap, FxHashSet};

use crate::gfx10::{Fields, NULL, Operand, Valu};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::native::{NativeProgram, ResourceType, RootType};
use crate::resource::{CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::Structured;

use super::exact_loop_v3 as v3;

/// What the scalar-load part of check 4 reads: the program's root signature and where its
/// loads and descriptors come from.
#[derive(Clone, Copy)]
pub(super) struct Memory<'a> {
    pub native: &'a NativeProgram,
    pub res: &'a Resources,
}

/// A refusal: the byte offset of the block or instruction, and why.
pub(super) type Refusal = (usize, &'static str);

pub(super) const NO_LOOP_EXIT: &str = "a wave-wide SCC branch that is not a loop exit";
pub(super) const ONE_EXIT: &str = "a loop with a wave-wide SCC exit and another way out";
pub(super) const DEAD_LANES: &str = "a lane past a wave-wide loop exit could run vector code";
pub(super) const LOOP_OPS: &str = "a cross-lane, barrier or scalar side effect in a wave-wide exit loop";
pub(super) const MASK_DATA: &str = "a lane mask read as data in a wave-wide exit loop";
pub(super) const LIVE_OUT: &str = "a scalar of a wave-wide exit loop read after it";
pub(super) const LOOP_ATOMIC: &str = "a vector atomic in a wave-wide exit loop";
pub(super) const LOOP_SCALAR_LOAD: &str = "a scalar memory read in a wave-wide exit loop";
pub(super) const MASKED_SCALAR: &str =
    "a scalar set under a lane-mask branch in a wave-wide exit loop and read past the branch";

/// The checks of [`proof`], for tests that leave one out to show it is needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Check {
    OneExit,
    DeadLanes,
    LoopOps,
    MaskData,
    LiveOut,
    MaskedScalar,
}

/// The sky trio (first 16 hex digits of the BLAKE3 of the container, as logs name shaders):
/// the programs whose exact form measured faster in ABBA4 (-1.4..-3.1 ms) while the other
/// promoted programs measured slower.
pub const SKY: [&str; 3] = ["a64f464c720ebaed", "cf7a9d328289d2a8", "9938c251a313fe28"];

/// What `VICTORY_SHADER_WAVE32_EXACT_LOOP` unset or empty means.
pub const DEFAULT: &str = "sky";

/// The value of `VICTORY_SHADER_WAVE32_EXACT_LOOP`: unset or empty `sky` ([`DEFAULT`]); `0` or
/// `off` off; `1` (or `all`) every program the proof admits; otherwise a comma-separated list
/// of `sky` ([`SKY`]) and 16-hex-digit container hashes (none valid: off).
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Choice {
    Off,
    All,
    Hashes(Vec<String>),
}

impl Choice {
    pub(super) fn parse(value: Option<&str>) -> Choice {
        let value = match value.map(str::trim).unwrap_or("") {
            "" => DEFAULT,
            value => value,
        };
        match value {
            "0" | "off" => return Choice::Off,
            "1" | "all" => return Choice::All,
            _ => {}
        }
        let mut hashes = Vec::new();
        for item in value.split(',').map(str::trim) {
            if item == "sky" {
                hashes.extend(SKY.iter().map(|h| (*h).to_owned()));
            } else if item.len() == 16 && item.bytes().all(|b| b.is_ascii_hexdigit()) {
                hashes.push(item.to_ascii_lowercase());
            }
        }
        hashes.sort_unstable();
        hashes.dedup();
        if hashes.is_empty() { Choice::Off } else { Choice::Hashes(hashes) }
    }

    /// Whether the container whose BLAKE3 hex digest is `hash` takes the exact form.
    pub(super) fn selects(&self, hash: &str) -> bool {
        match self {
            Choice::Off => false,
            Choice::All => true,
            Choice::Hashes(list) => {
                hash.get(..16).is_some_and(|h| list.binary_search(&h.to_ascii_lowercase()).is_ok())
            }
        }
    }
}

pub(super) fn is_explicitly_off(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("0" | "off"))
}

fn choice() -> &'static Choice {
    static CHOICE: std::sync::OnceLock<Choice> = std::sync::OnceLock::new();
    CHOICE.get_or_init(|| {
        Choice::parse(std::env::var("VICTORY_SHADER_WAVE32_EXACT_LOOP").ok().as_deref())
    })
}

pub(super) fn choice_explicitly_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        is_explicitly_off(std::env::var("VICTORY_SHADER_WAVE32_EXACT_LOOP").ok().as_deref())
    })
}

pub(super) fn selected_for_with(
    hash: &str,
    opt_v2: bool,
    exact_choice: &Choice,
    exact_off: bool,
    proven_c: &Choice,
    v2_c: &Choice,
    v3_c: &Choice,
) -> bool {
    (opt_v2 && !exact_off)
        || exact_choice.selects(hash)
        || proven_c.selects(hash)
        || v2_c.selects(hash)
        || v3_c.selects(hash)
}

/// Whether the container whose BLAKE3 hex digest is `hash` takes the exact form under
/// `VICTORY_SHADER_WAVE32_EXACT_LOOP` or `VICTORY_SHADER_WAVE32_PROVEN` (or its v2 and v3; see
/// [`Choice`]).
pub(super) fn selected_for(hash: &str) -> bool {
    selected_for_with(
        hash,
        super::wave64_opt_v2(),
        choice(),
        choice_explicitly_off(),
        proven_choice(),
        v2_choice(),
        v3::choice(),
    )
}

thread_local! {
    /// See [`with_selected`].
    static SELECTED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` (a translation, on this thread) with the exact form chosen for its container
/// ([`selected_for`]). The caller decides by the container's hash; the shader cache keys on
/// the container and the switch's value, and the [`SKY`] list is part of the translator's
/// sources.
pub(super) fn with_selected<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SELECTED.set(self.0);
        }
    }
    let _restore = Restore(SELECTED.replace(Some(on)));
    f()
}

pub(super) fn on_with(
    opt_v2: bool,
    exact_choice: &Choice,
    exact_off: bool,
    proven_c: &Choice,
    v2_c: &Choice,
    v3_c: &Choice,
) -> bool {
    (opt_v2 && !exact_off)
        || *exact_choice == Choice::All
        || *proven_c == Choice::All
        || *v2_c == Choice::All
        || *v3_c == Choice::All
}

/// Whether the program being translated on this thread takes the exact form: as its caller
/// chose ([`with_selected`]), or, translated without a container hash, only with
/// `VICTORY_SHADER_WAVE32_EXACT_LOOP=1`.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    SELECTED.get().unwrap_or_else(|| {
        on_with(
            super::wave64_opt_v2(),
            choice(),
            choice_explicitly_off(),
            proven_choice(),
            v2_choice(),
            v3::choice(),
        )
    })
}

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the switch set to `on` on this thread (tests).
#[cfg(test)]
pub(super) fn with_on<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_ON.replace(Some(on));
    let r = f();
    TEST_ON.set(was);
    r
}

/// `VICTORY_SHADER_WAVE32_PROVEN` (off by default; `1` or `all` for every program, or a list of
/// `sky` and 16-hex-digit container hashes): the containers it names take the exact form as
/// under `VICTORY_SHADER_WAVE32_EXACT_LOOP`, and while it is set [`proof`] also admits loops
/// holding a register-index waterfall ([`super::lower::first_lane::index_waterfalls_of`]): the
/// `v_movrels_b32`/`v_movreld_b32` of a lane-dependent index done once per index value among
/// the lanes left. Each lane's registers end the same whichever lanes share its round, so a
/// host wave of 32 running the waterfall over its own lanes is exact
/// (`scripts/formal/wave32_proven.py`).
pub(super) fn proven() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PROVEN.get() {
        return on;
    }
    *proven_choice() != Choice::Off || v2()
}

/// `VICTORY_SHADER_WAVE32_PROVEN_V2` (W12-183; off by default, values as
/// `VICTORY_SHADER_WAVE32_PROVEN`): the containers it names take the exact form, everything
/// [`proven`] admits is admitted, and while it is set:
/// - [`proof`] also admits loops holding a descriptor waterfall ([`descriptor_waterfalls`]):
///   each lane is served once with the descriptor of its own index, whatever lanes share its
///   round, as a register-index waterfall moves each lane's own registers;
/// - a program in the exact form (or, translated while it is set, any program) whose group is
///   several console waves (a multiple of 64 threads) may take the direct wave32 split with a
///   group barrier before each LDS access, as one console wave does, when every scalar branch
///   decides alike in every wave of the group ([`super::multi_wave`]).
///
/// With it unset nothing differs from `VICTORY_SHADER_WAVE32_PROVEN` alone
/// (`scripts/formal/wave32_proven_v2/check.py`).
pub(super) fn v2() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_V2.get() {
        return on;
    }
    *v2_choice() != Choice::Off || v3::on()
}

fn v2_choice() -> &'static Choice {
    static CHOICE: std::sync::OnceLock<Choice> = std::sync::OnceLock::new();
    CHOICE.get_or_init(|| parse_proven(std::env::var("VICTORY_SHADER_WAVE32_PROVEN_V2").ok().as_deref()))
}

pub(super) fn v2_explicitly_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        is_explicitly_off(std::env::var("VICTORY_SHADER_WAVE32_PROVEN_V2").ok().as_deref())
    })
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_PROVEN_V2`: `None` while off
/// (or `"0"` when `VICTORY_SHADER_WAVE64_OPT_V2=1` and explicitly disabled).
pub(super) fn v2_key() -> Option<String> {
    match v2_choice() {
        Choice::Off => (super::wave64_opt_v2() && v2_explicitly_off()).then(|| "0".to_owned()),
        Choice::All => Some("all".to_owned()),
        Choice::Hashes(list) => Some(list.join(",")),
    }
}

#[cfg(test)]
thread_local! {
    static TEST_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `VICTORY_SHADER_WAVE32_PROVEN_V2` read as `on` on this thread (tests).
#[cfg(test)]
pub(super) fn with_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_V2.replace(Some(on));
    let r = f();
    TEST_V2.set(was);
    r
}

/// The value of `VICTORY_SHADER_WAVE32_PROVEN` ([`proven`]): as [`Choice::parse`] reads
/// `VICTORY_SHADER_WAVE32_EXACT_LOOP`, but unset or empty is off.
pub(super) fn parse_proven(value: Option<&str>) -> Choice {
    match value.map(str::trim) {
        None | Some("") => Choice::Off,
        value => Choice::parse(value),
    }
}

fn proven_choice() -> &'static Choice {
    static CHOICE: std::sync::OnceLock<Choice> = std::sync::OnceLock::new();
    CHOICE.get_or_init(|| parse_proven(std::env::var("VICTORY_SHADER_WAVE32_PROVEN").ok().as_deref()))
}

pub(super) fn proven_explicitly_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        is_explicitly_off(std::env::var("VICTORY_SHADER_WAVE32_PROVEN").ok().as_deref())
    })
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_PROVEN`: `None` while off (the
/// keys stay as they were before the switch), else `all`, the sorted hash list, or `"0"`
/// when `VICTORY_SHADER_WAVE64_OPT_V2=1` and explicitly disabled.
pub(super) fn proven_key() -> Option<String> {
    match proven_choice() {
        Choice::Off => (super::wave64_opt_v2() && proven_explicitly_off()).then(|| "0".to_owned()),
        Choice::All => Some("all".to_owned()),
        Choice::Hashes(list) => Some(list.join(",")),
    }
}

#[cfg(test)]
thread_local! {
    static TEST_PROVEN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `VICTORY_SHADER_WAVE32_PROVEN` read as `on` on this thread (tests).
#[cfg(test)]
pub(super) fn with_proven<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_PROVEN.replace(Some(on));
    let r = f();
    TEST_PROVEN.set(was);
    r
}

/// Whether every wave-wide SCC branch of `p` (as structured in `st`, without
/// [`crate::structure::with_split_mask_scc`]) is a loop exit each host wave of 32 lanes may take
/// on its own: see the module notes.
pub(super) fn proof(p: &Program, st: &Structured, mem: Memory) -> Result<(), Refusal> {
    proof_without(p, st, mem, &[])
}

pub(super) fn proof_without(p: &Program, st: &Structured, mem: Memory, skip: &[Check]) -> Result<(), Refusal> {
    let on = |c: Check| !skip.contains(&c);
    if st.wave_scc.is_empty() {
        return Err((0, NO_LOOP_EXIT));
    }
    let fall = if v2() { descriptor_waterfalls(p, mem.res) } else { vec![false; p.blocks.len()] };
    let loops = natural_loops(p);
    let mut branches: Vec<usize> = st.wave_scc.iter().copied().collect();
    branches.sort_unstable();
    // per loop (by its blocks): where its wave-wide exits go, and for each the mask pair it
    // leaves dead lanes out of and the block the wave goes on to while some lane is left
    let mut checked: BTreeMap<Vec<bool>, (usize, Vec<(u8, usize, usize)>)> = BTreeMap::new();
    for b in branches {
        let refused = |what| (p.blocks[b].offset, what);
        let exit = loop_exit(p, b).ok_or(refused(NO_LOOP_EXIT))?;
        let body = loops
            .iter()
            .filter(|body| body[b] && body[exit.stay] && !body[exit.leave])
            .min_by_key(|body| body.iter().filter(|&&x| x).count())
            .ok_or(refused(NO_LOOP_EXIT))?;
        let leave = past_jumps(p, exit.leave);
        let (to, exits) = checked.entry(body.clone()).or_insert((leave, Vec::new()));
        if *to != leave && on(Check::OneExit) {
            return Err(refused(ONE_EXIT));
        }
        exits.push((exit.mask, exit.stay, b));
    }
    let mut scopes: Vec<Vec<bool>> = Vec::new();
    for (body, (to, exits)) in &checked {
        // the loop and the blocks its other exits run before they reach `to`
        let scope = if on(Check::OneExit) { one_exit(p, body, *to)? } else { body.clone() };
        if on(Check::LoopOps) {
            loop_ops(p, &scope, mem, &fall)?;
        }
        if on(Check::MaskData) {
            mask_data(p, &scope)?;
        }
        if on(Check::LiveOut) {
            escapes(p, &scope, |r| matches!(r, Reg::S(_) | Reg::Scc), LIVE_OUT)?;
        }
        if on(Check::MaskedScalar) {
            masked_scalars(p, st, body, &scope, exits, &fall)?;
        }
        if on(Check::DeadLanes) {
            for &(mask, stay, _) in exits {
                dead_lanes(p, &scope, mask, stay)?;
            }
        }
        scopes.push(scope);
    }
    // the blocks before and after the loops run in two host waves as well
    let outside: Vec<bool> = (0..p.blocks.len()).map(|q| !scopes.iter().any(|s| s[q])).collect();
    if on(Check::MaskData) {
        mask_select_data(p, &outside)?;
    }
    if on(Check::MaskedScalar) {
        masked_scalars_outside(p, st, &scopes, &fall)?;
    }
    Ok(())
}

struct LoopExit {
    /// The first register of the mask pair whose SCC the branch reads.
    mask: u8,
    /// Where the branch goes when some lane is set in that mask, and when none is.
    stay: usize,
    leave: usize,
}

/// The branch closing block `b` as a loop exit: `s_cbranch_scc0/1` on the SCC of a 64-bit
/// lane-mask operation of the same block whose result is not overwritten before the branch.
fn loop_exit(p: &Program, b: usize) -> Option<LoopExit> {
    let block = &p.blocks[b];
    let Exit::Branch { taken, not_taken } = block.exit else { return None };
    let branch = block.insts.last()?;
    let scc = branch.read(Reg::Scc)?;
    let (stay, leave) = match branch.name() {
        "s_cbranch_scc1" => (taken, not_taken),
        "s_cbranch_scc0" => (not_taken, taken),
        _ => return None,
    };
    let at = block.insts.iter().rposition(|i| i.write(Reg::Scc) == Some(scc))?;
    let writer = &block.insts[at];
    let op = writer.name().strip_prefix("s_")?.strip_suffix("_b64")?;
    if !MASK_OPS.contains(&op) {
        return None;
    }
    let &Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 2 }), .. } = &writer.fields else {
        return None;
    };
    if code == NULL || code == EXEC {
        return None;
    }
    let mask = [Reg::S(code), Reg::S(code + 1)];
    let kept = block.insts[at + 1..].iter().all(|i| mask.iter().all(|&r| i.write(r).is_none()));
    (kept && taken != not_taken).then_some(LoopExit { mask: code, stay, leave })
}

/// `b`, or where a chain of blocks that only jump leads from it.
fn past_jumps(p: &Program, mut b: usize) -> usize {
    for _ in 0..p.blocks.len() {
        match p.blocks[b].exit {
            Exit::Jump(t) if p.blocks[b].insts.iter().all(|i| i.name() == "s_branch") => b = t,
            _ => break,
        }
    }
    b
}

/// The 64-bit lane-mask operations whose SCC is "some lane of the result is set".
const MASK_OPS: [&str; 10] = ["and", "or", "xor", "andn2", "orn2", "nand", "nor", "xnor", "andn1", "orn1"];

/// The blocks of each natural loop, loops of one header merged.
fn natural_loops(p: &Program) -> Vec<Vec<bool>> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = i;
    }
    let mut by_head: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
    for latch in (0..n).filter(|&b| rpo[b] != usize::MAX) {
        for head in p.blocks[latch].exit.successors().into_iter().filter(|&h| rpo[h] <= rpo[latch]) {
            let body = by_head.entry(head).or_insert_with(|| vec![false; n]);
            body[head] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if std::mem::replace(&mut body[b], true) {
                    continue;
                }
                stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
            }
        }
    }
    by_head.into_values().collect()
}

/// The blocks of `body` and those the wave runs between another exit of it and `to`, where
/// every wave-wide exit goes: they must all lead to `to`, without ending the program or coming
/// back into the loop.
fn one_exit(p: &Program, body: &[bool], to: usize) -> Result<Vec<bool>, Refusal> {
    let mut scope = body.to_vec();
    let mut stack: Vec<usize> = (0..p.blocks.len()).filter(|&q| body[q]).collect();
    while let Some(q) = stack.pop() {
        let block = &p.blocks[q];
        if matches!(block.exit, Exit::End | Exit::Indirect) {
            return Err((block.offset, ONE_EXIT));
        }
        for s in block.exit.successors() {
            if s == to || body[s] && body[q] {
                continue;
            }
            if body[s] {
                return Err((block.offset, ONE_EXIT));
            }
            if !std::mem::replace(&mut scope[s], true) {
                stack.push(s);
            }
        }
    }
    Ok(scope)
}

fn is_vector(inst: &Inst) -> bool {
    !matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. })
}

fn loop_ops(p: &Program, body: &[bool], mem: Memory, fall: &[bool]) -> Result<(), Refusal> {
    // `VICTORY_SHADER_WAVE32_PROVEN`: the first-lane reads opening a register-index waterfall
    // ([`super::lower::first_lane::index_waterfalls_of`]) are each lane's own (see [`proven`]).
    let waterfalls = if proven() { super::lower::first_lane::index_waterfalls_of(p) } else { FxHashSet::default() };
    const SCALAR: [&str; 15] = [
        "s_barrier", "s_sendmsg", "s_store", "s_scratch_store", "s_buffer_store", "s_atomic",
        "s_buffer_atomic", "s_dcache", "s_setreg", "s_getreg", "s_trap", "s_memtime",
        "s_memrealtime", "s_icache", "s_ttrace",
    ];
    const LANES: [&str; 6] =
        ["v_readlane", "v_readfirstlane", "v_writelane", "v_mbcnt", "v_permlane", "v_swap_rel"];
    for (b, block) in p.blocks.iter().enumerate().filter(|&(q, _)| body[q]) {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            // (`VICTORY_SHADER_WAVE32_PROVEN_V2`: or a descriptor waterfall's, [`descriptor_waterfalls`])
            let waterfall = name == "v_readfirstlane_b32"
                && (fall[b] || inst.writes.first().is_some_and(|&(_, v)| waterfalls.contains(&v)));
            let refused = !waterfall && SCALAR.iter().chain(&LANES).any(|s| name.starts_with(s))
                || match &inst.fields {
                    Fields::Ds { .. } | Fields::Exp { .. } => true,
                    Fields::Valu(v) => v.dpp.is_some(),
                    Fields::Buffer { lds, .. } | Fields::Flat { lds, .. } => *lds,
                    _ => false,
                };
            if refused {
                return Err((inst.machine.offset, LOOP_OPS));
            }
            let memory = matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. });
            // (`VICTORY_SHADER_WAVE32_PROVEN_V3` S3: one commuting update returning nothing)
            if memory && name.contains("_atomic_") && !(v3::on() && v3::commuting_atomics(p, mem)) {
                return Err((inst.machine.offset, LOOP_ATOMIC));
            }
            if matches!(inst.fields, Fields::Smem { .. }) && !read_only_load(mem, (b, i), name) {
                return Err((inst.machine.offset, LOOP_SCALAR_LOAD));
            }
        }
    }
    Ok(())
}

/// Whether the scalar load `name` at `site` reads memory no wave writes during the dispatch:
/// an `s_load` of descriptors (through a table or heap root parameter) or of the program's own
/// constants, or an `s_load`/`s_buffer_load` of a constant buffer or a read-only view.
pub(super) fn read_only_load(mem: Memory, site: Site, name: &str) -> bool {
    if name.starts_with("s_buffer_load") {
        return mem.res.descriptors.iter().any(|d| d.site == site && d.role == Role::Resource)
            && mem.res.descriptors.iter().filter(|d| d.site == site && d.role == Role::Resource).all(|d| read_only_view(mem, &d.source));
    }
    if !name.starts_with("s_load") {
        return false;
    }
    let Some(&(_, a)) = mem.res.scalar.iter().find(|(s, _)| *s == site) else { return false };
    if a.param == CODE {
        return true;
    }
    if a.param == MEMORY {
        return false;
    }
    let Some(rp) = mem.native.layout.get(a.param) else { return false };
    match rp.root {
        RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap => true,
        RootType::Descriptor => root_view_read_only(mem, rp.user_data),
        _ => false,
    }
}

fn read_only_kind(kind: ResourceType) -> bool {
    matches!(kind, ResourceType::Cbv | ResourceType::Srv)
}

/// Whether the root descriptor at user SGPR `user_data` is a constant buffer or read-only view.
fn root_view_read_only(mem: Memory, user_data: u8) -> bool {
    let mut used = mem.native.used.iter().filter(|u| u.root == RootType::Descriptor && u.user_data == user_data).peekable();
    used.peek().is_some() && used.all(|u| read_only_kind(u.kind))
}

/// Whether every descriptor `src` may be is a constant buffer or a read-only view.
pub(super) fn read_only_view(mem: Memory, src: &Source) -> bool {
    match src {
        Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
            !args.is_empty() && args.iter().all(|a| read_only_view(mem, a))
        }
        Source::LanePhi { args, .. } => args.iter().flatten().all(|a| read_only_view(mem, a)),
        // (an address with a computed term may reach any view: `32 + s2` past a table's CBV)
        Source::Built { address, .. } => {
            address.dynamic.is_none()
                && mem
                    .native
                    .layout
                    .get(address.param)
                    .is_some_and(|rp| rp.root == RootType::Descriptor && root_view_read_only(mem, rp.user_data))
        }
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            let Some(&(_, a)) = mem.res.scalar.iter().find(|(s, _)| s == load) else { return false };
            if a.dynamic.is_some() {
                return false;
            }
            let Some(rp) = mem.native.layout.get(a.param) else { return false };
            if rp.root != RootType::Table {
                return false;
            }
            // the range the descriptor's table dword falls in (as the lowering's `used_kind`)
            let dword = a.offset / 4 + u32::from(*first);
            mem.native
                .used
                .iter()
                .filter(|u| u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords <= dword)
                .max_by_key(|u| u.table_offset_dwords)
                .is_some_and(|u| read_only_kind(u.kind))
        }
        Source::Constant(_) => false,
    }
}

/// Values derived from lane masks: EXEC, SGPRs a vector instruction writes (compare and carry
/// results), and what scalar instructions and phis make of them.
pub(super) fn mask_values(p: &Program) -> FxHashSet<Value> {
    let mut masks: FxHashSet<Value> = p
        .inputs
        .iter()
        .filter(|(r, _)| matches!(r, Reg::S(c) if *c == EXEC || *c == EXEC + 1))
        .map(|&(_, v)| v)
        .collect();
    loop {
        let before = masks.len();
        for block in &p.blocks {
            for phi in &block.phis {
                if phi.args.iter().any(|a| masks.contains(a)) {
                    masks.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let vector = is_vector(inst);
                let reads_mask = !vector && inst.reads.iter().any(|(_, v)| masks.contains(v));
                for &(r, v) in &inst.writes {
                    let mask = match r {
                        Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                        Reg::S(_) if vector => !name.starts_with("v_readlane") && !name.starts_with("v_readfirstlane"),
                        Reg::S(_) | Reg::Scc => reads_mask,
                        Reg::V(_) => false,
                    };
                    if mask {
                        masks.insert(v);
                    }
                }
            }
        }
        if masks.len() == before {
            return masks;
        }
    }
}

/// The lane-mask operand of a vector instruction that has one (index into its sources; the
/// implicit VCC of `v_div_fmas` is in none).
fn mask_operand(name: &str) -> Option<usize> {
    const TAKES: [&str; 6] = [
        "v_cndmask_b32", "v_addc_co_u32", "v_add_co_ci_u32", "v_sub_co_ci_u32", "v_subrev_co_ci_u32",
        "v_subb_co_u32",
    ];
    TAKES.contains(&name).then_some(2)
}

/// Whether a vector instruction reads the lane masks `read` (registers holding a value of
/// `masks`) only as masks: EXEC implicitly, the mask operand, `v_div_fmas`'s VCC. Every explicit
/// data operand is checked by position, so `v_cndmask_b32 v9, vcc_hi, v9, vcc` or EXEC as a
/// source is data even though the same register is also read as a mask.
fn vector_masks_ok(inst: &Inst, srcs: &[(usize, &Operand)], mask_at: Option<usize>, read: &[Reg], masks: &FxHashSet<Value>) -> bool {
    let is_mask = |c: u8| {
        c == EXEC || c == EXEC + 1 || inst.read(Reg::S(c)).is_some_and(|v| masks.contains(&v))
    };
    let data_ok =
        srcs.iter().filter(|(i, _)| Some(*i) != mask_at).all(|(_, op)| scalar_codes(op).into_iter().all(|c| !is_mask(c)));
    let mut allowed: Vec<u8> = srcs.iter().filter(|(i, _)| Some(*i) == mask_at).flat_map(|(_, op)| scalar_codes(op)).collect();
    if inst.name().starts_with("v_div_fmas") {
        allowed.extend([VCC, VCC + 1]);
    }
    data_ok && read.iter().all(|r| matches!(r, Reg::S(c) if *c == EXEC || *c == EXEC + 1 || allowed.contains(c)))
}

/// The explicit operands of a vector instruction, numbered (VALU sources in order).
fn vector_sources(fields: &Fields) -> Vec<(usize, &Operand)> {
    let ops: Vec<&Operand> = match fields {
        Fields::Valu(Valu { src, .. }) => src.iter().collect(),
        Fields::Vintrp { src, attr, .. } => vec![src, attr],
        Fields::Ds { addr, data, .. } => addr.iter().chain(data).collect(),
        Fields::Buffer { data, addr, rsrc, soffset, .. } => data.iter().chain([addr, rsrc, soffset]).collect(),
        Fields::Image { data, addr, rsrc, sampler, .. } => [data].into_iter().chain(addr).chain([rsrc]).chain(sampler).collect(),
        Fields::Flat { addr, data, saddr, .. } => addr.iter().chain(data).chain(saddr).collect(),
        Fields::Exp { src, .. } => src.iter().flatten().collect(),
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => Vec::new(),
    };
    ops.into_iter().enumerate().collect()
}

fn scalar_codes(op: &Operand) -> Vec<u8> {
    match *op {
        Operand::Scalar { code, dwords } if code != NULL => (0..dwords).map(|k| code + k).collect(),
        _ => Vec::new(),
    }
}

fn mask_data(p: &Program, body: &[bool]) -> Result<(), Refusal> {
    let masks = mask_values(p);
    for (_, block) in p.blocks.iter().enumerate().filter(|&(q, _)| body[q]) {
        for inst in &block.insts {
            let name = inst.name();
            let read: Vec<Reg> = inst
                .reads
                .iter()
                .filter(|(r, v)| masks.contains(v) && !matches!(r, Reg::V(_)))
                .map(|&(r, _)| r)
                .collect();
            if read.is_empty() {
                continue;
            }
            let ok = match &inst.fields {
                Fields::Sop { .. } => {
                    let op = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b64"));
                    let logical = op.is_some_and(|op| {
                        let f = op
                            .strip_suffix("_saveexec")
                            .or_else(|| op.strip_suffix("_wrexec"))
                            .unwrap_or(op);
                        MASK_OPS.contains(&f) || matches!(op, "mov" | "not")
                    });
                    // (a select on the SCC of a mask operation picks by "some lane")
                    let select = op == Some("cselect") && !read.contains(&Reg::Scc);
                    logical || select || name == "s_mov_b32"
                }
                Fields::Sopp { .. } => matches!(
                    name,
                    "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_execz" | "s_cbranch_execnz"
                        | "s_cbranch_vccz" | "s_cbranch_vccnz"
                ),
                Fields::Smem { .. } => false,
                // (other vector instructions have no mask operand: they read EXEC only)
                fields => {
                    let mask_at = if matches!(fields, Fields::Valu(_)) { mask_operand(name) } else { None };
                    vector_masks_ok(inst, &vector_sources(fields), mask_at, &read, &masks)
                }
            };
            if !ok {
                return Err((inst.machine.offset, MASK_DATA));
            }
        }
    }
    Ok(())
}

/// Check 5's operand positions for the vector instructions with a lane-mask operand in the
/// blocks of `body` (those outside the loops): EXEC, VCC or a mask SGPR in a data operand
/// (`v_cndmask_b32 v9, vcc_hi, v9, vcc`) is refused. The lowering takes the mask operand as
/// this lane's bit but would read such a data operand as a number of 32 lanes per host wave.
fn mask_select_data(p: &Program, body: &[bool]) -> Result<(), Refusal> {
    let masks = mask_values(p);
    for (_, block) in p.blocks.iter().enumerate().filter(|&(q, _)| body[q]) {
        for inst in &block.insts {
            let Fields::Valu(_) = &inst.fields else { continue };
            let Some(at) = mask_operand(inst.name()) else { continue };
            let srcs = vector_sources(&inst.fields);
            let mut data = srcs.iter().filter(|(i, _)| *i != at).flat_map(|(_, op)| scalar_codes(op));
            if data.any(|c| c == EXEC || c == EXEC + 1 || inst.read(Reg::S(c)).is_some_and(|v| masks.contains(&v))) {
                return Err((inst.machine.offset, MASK_DATA));
            }
        }
    }
    Ok(())
}

/// `Err(what)` if a value of a register `scalar` picks, defined in the blocks of `body`, is
/// read outside them, directly or through a phi that is read.
fn escapes(p: &Program, body: &[bool], scalar: impl Fn(Reg) -> bool, what: &'static str) -> Result<(), Refusal> {
    escapes_but(p, body, scalar, &FxHashSet::default(), &FxHashMap::default(), what)
}

/// [`escapes`] for the values not in `exempt`, and for no phi whose arguments are all copies
/// ([`copies`]) of one value from outside `body`: whichever way the wave went, it reads that.
/// Values read by any instruction, directly or through a chain of phis.
fn read_values(p: &Program) -> FxHashSet<Value> {
    let mut phi_by_val: FxHashMap<Value, &[Value]> = FxHashMap::default();
    for block in &p.blocks {
        for phi in &block.phis {
            phi_by_val.insert(phi.value, &phi.args);
        }
    }
    let mut read: FxHashSet<Value> = FxHashSet::default();
    let mut work: Vec<Value> = Vec::new();
    for block in &p.blocks {
        for inst in &block.insts {
            for &(_, v) in &inst.reads {
                if read.insert(v) {
                    work.push(v);
                }
            }
        }
    }
    while let Some(v) = work.pop() {
        if let Some(args) = phi_by_val.get(&v) {
            for &a in *args {
                if read.insert(a) {
                    work.push(a);
                }
            }
        }
    }
    read
}

fn escapes_but(
    p: &Program,
    body: &[bool],
    scalar: impl Fn(Reg) -> bool,
    exempt: &FxHashSet<Value>,
    copies: &FxHashMap<Value, Value>,
    what: &'static str,
) -> Result<(), Refusal> {
    let read = read_values(p);
    escapes_but_with_read(p, body, scalar, exempt, copies, &read, what)
}

fn escapes_but_with_read(
    p: &Program,
    body: &[bool],
    scalar: impl Fn(Reg) -> bool,
    exempt: &FxHashSet<Value>,
    copies: &FxHashMap<Value, Value>,
    read: &FxHashSet<Value>,
    what: &'static str,
) -> Result<(), Refusal> {
    let mut inside: FxHashSet<Value> = FxHashSet::default();
    for (_, block) in p.blocks.iter().enumerate().filter(|&(q, _)| body[q]) {
        inside.extend(block.phis.iter().filter(|phi| scalar(phi.reg)).map(|phi| phi.value));
        for inst in &block.insts {
            inside.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
        }
    }
    inside.retain(|v| !exempt.contains(v));
    if inside.is_empty() {
        return Ok(());
    }
    for (_, block) in p.blocks.iter().enumerate().filter(|&(q, _)| !body[q]) {
        for inst in &block.insts {
            if inst.reads.iter().any(|(r, v)| scalar(*r) && inside.contains(v)) {
                return Err((inst.machine.offset, what));
            }
        }
        for phi in block.phis.iter().filter(|phi| read.contains(&phi.value)) {
            let source = |a: &Value| copies.get(a).copied().unwrap_or(*a);
            let one = phi.args.first().map(source).filter(|v| phi.args.iter().all(|a| source(a) == *v));
            if one.is_some_and(|v| !inside.contains(&v) && !defined_in(p, body, v)) {
                continue;
            }
            if phi.args.iter().any(|a| inside.contains(a)) {
                return Err((block.offset, what));
            }
        }
    }
    Ok(())
}

/// Check 7 of the module notes, for the loop `body` (with its scope `scope` and wave-wide exits
/// `exits`): for each branch of `scope` on EXEC, VCC, or the SCC of a mask that is not a
/// wave-wide exit, no scalar but EXEC defined in the blocks it guards is read outside them.
///
/// The blocks are found on the loop's own graph: the wave-wide exits' leave edges are left out
/// (a half whose lanes are all done leaving early is what the other checks prove exact), and the
/// edges back to the loop's header or out of `scope` go to one end. A branch then guards the
/// blocks reachable from it before its immediate post-dominator; they must be entered from the
/// branch only and not lead back to it.
fn masked_scalars(
    p: &Program,
    st: &Structured,
    body: &[bool],
    scope: &[bool],
    exits: &[(u8, usize, usize)],
    fall: &[bool],
) -> Result<(), Refusal> {
    let n = p.blocks.len();
    let end = n;
    let header = |q: usize| body[q] && p.blocks[q].preds.iter().any(|&r| !body[r]);
    let succ: Vec<Vec<usize>> = (0..n)
        .map(|q| {
            if !scope[q] {
                return Vec::new();
            }
            let leave = exits.iter().find(|e| e.2 == q).and_then(|_| loop_exit(p, q)).map(|e| e.leave);
            let mut out: Vec<usize> = Vec::new();
            for s in p.blocks[q].exit.successors() {
                let to = if Some(s) == leave {
                    continue;
                } else if !scope[s] || body[q] && header(s) {
                    end
                } else {
                    s
                };
                if !out.contains(&to) {
                    out.push(to);
                }
            }
            if matches!(p.blocks[q].exit, Exit::End | Exit::Indirect) {
                out.push(end);
            }
            out
        })
        .collect();
    guarded_scalars(p, st, &succ, scope, &FxHashSet::default(), fall)
}

/// Check 7 for the branches outside every wave-wide exit loop's scope (before the loops and
/// after them, or around them): the two host waves run apart there too, each deciding a branch
/// on EXEC or VCC by its own lanes. Their blocks are found on the program's own graph, its ends
/// to one end; a branch whose blocks lead back to it (in another loop) is refused.
fn masked_scalars_outside(p: &Program, st: &Structured, scopes: &[Vec<bool>], fall: &[bool]) -> Result<(), Refusal> {
    let n = p.blocks.len();
    let mut reached = vec![false; n];
    for b in crate::ir::reverse_postorder(&p.blocks) {
        reached[b] = true;
    }
    let succ: Vec<Vec<usize>> = (0..n)
        .map(|q| {
            if !reached[q] {
                return Vec::new();
            }
            let mut out = p.blocks[q].exit.successors();
            out.dedup();
            if matches!(p.blocks[q].exit, Exit::End | Exit::Indirect) {
                out.push(n);
            }
            out
        })
        .collect();
    let outside: Vec<bool> = (0..n).map(|q| reached[q] && !scopes.iter().any(|s| s[q])).collect();
    // (a scalar of a loop's scope read past it is check 6's)
    let in_scopes: Vec<bool> = (0..n).map(|q| scopes.iter().any(|s| s[q])).collect();
    let scoped: FxHashSet<Value> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|&(q, _)| in_scopes[q])
        .flat_map(|(_, b)| b.phis.iter().map(|phi| phi.value).chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1))))
        .collect();
    guarded_scalars(p, st, &succ, &outside, &scoped, fall)
}

/// Check 7 on the graph `succ` (node `succ.len()` the end) for the mask branches closing the
/// blocks of `branches`, the values of `exempt` left out.
fn guarded_scalars(
    p: &Program,
    st: &Structured,
    succ: &[Vec<usize>],
    branches: &[bool],
    exempt: &FxHashSet<Value>,
    fall: &[bool],
) -> Result<(), Refusal> {
    let n = p.blocks.len();
    let end = n;
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (q, ss) in succ.iter().enumerate() {
        for &s in ss {
            preds[s].push(q);
        }
    }
    let ipdom = post_dominators(succ, &preds);
    let masks = mask_values(p);
    let copies = copies(p);
    let read = read_values(p);
    let waterfalls = waterfall_blocks(p);
    // (`VICTORY_SHADER_WAVE32_PROVEN_V3` S2: branches every half decides as the console's wave;
    // S1: the dominators that keep a shared tail out of a cycle through its branch)
    let (def, idom) = if v3::on() { (v3::definitions(p), v3::idoms(p)) } else { (FxHashMap::default(), Vec::new()) };
    let not_exec = |r: Reg| match r {
        Reg::S(c) => c != EXEC && c != EXEC + 1,
        Reg::Scc => true,
        Reg::V(_) => false,
    };
    for (b, block) in p.blocks.iter().enumerate().filter(|&(q, _)| branches[q]) {
        let Some(branch) = block.insts.last() else { continue };
        // (a register-index waterfall's retry: every scalar it sets is read only in its block)
        if !matches!(block.exit, Exit::Branch { .. }) || waterfalls[b] || fall[b] {
            continue;
        }
        if v3::on() && v3::whole_wave_select(p, b, &masks, &def, &idom) {
            continue;
        }
        let on_mask = match branch.name() {
            "s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_vccz" | "s_cbranch_vccnz" => true,
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                !st.wave_scc.contains(&b) && branch.read(Reg::Scc).is_some_and(|v| masks.contains(&v))
            }
            _ => false,
        };
        if !on_mask {
            continue;
        }
        let refused = (block.offset, MASKED_SCALAR);
        // (a successor with no way to the end would leave the join too early)
        if succ[b].iter().any(|&s| s != end && ipdom[s].is_none()) {
            return Err(refused);
        }
        let join = ipdom[b].ok_or(refused)?;
        let mut region = vec![false; n + 1];
        let mut stack: Vec<usize> = succ[b].iter().copied().filter(|&s| s != join).collect();
        for &s in &stack {
            region[s] = true;
        }
        while let Some(q) = stack.pop() {
            for &s in &succ[q] {
                if s == b {
                    return Err(refused);
                }
                if s != join && !std::mem::replace(&mut region[s], true) {
                    stack.push(s);
                }
            }
        }
        // (`VICTORY_SHADER_WAVE32_PROVEN_V3` S1: a tail shared with another way in, none of
        // whose blocks dominates the branch or merges both ways out of it into a read scalar
        // phi, [`v3`])
        if (0..n).any(|y| region[y] && preds[y].iter().any(|&q| q != b && !region[q]))
            && (!v3::on() || v3::dominates_branch(&idom, &region, b) || v3::merges_read_scalar(p, succ, b, join))
        {
            return Err(refused);
        }
        region.truncate(n);
        // (only a skip on EXEC itself: a VCC or mask-SCC skip is decided by lanes whose bits
        // the blocks change)
        let mut exempt = exempt.clone();
        if branch.name() == "s_cbranch_execz" {
            exempt.extend(lane_local(p, &region));
        }
        escapes_but_with_read(p, &region, not_exec, &exempt, &copies, &read, MASKED_SCALAR)?;
    }
    Ok(())
}

/// The blocks that are a whole register-index waterfall
/// ([`super::lower::first_lane::index_waterfalls_of`]) under `VICTORY_SHADER_WAVE32_PROVEN`.
fn waterfall_blocks(p: &Program) -> Vec<bool> {
    let mut out = vec![false; p.blocks.len()];
    if !proven() {
        return out;
    }
    let reads = super::lower::first_lane::index_waterfalls_of(p);
    for (b, block) in p.blocks.iter().enumerate() {
        out[b] = block.insts.first().and_then(|i| i.writes.first()).is_some_and(|&(_, v)| reads.contains(&v));
    }
    out
}

/// The blocks of the loop headed by `header` whose back edges come from the blocks `latch`
/// picks: the header and every block that reaches a latch without passing it. A lane the loop
/// limit stops must go to a block outside them, or it goes round for ever (two latches each
/// taking the other's way at the limit).
pub(super) fn loop_blocks(p: &Program, header: usize, latch: impl Fn(usize) -> bool) -> Vec<bool> {
    let mut body = vec![false; p.blocks.len()];
    body[header] = true;
    let mut stack: Vec<usize> = p.blocks[header].preds.iter().copied().filter(|&q| latch(q)).collect();
    while let Some(q) = stack.pop() {
        if !std::mem::replace(&mut body[q], true) {
            stack.extend(p.blocks[q].preds.iter().copied());
        }
    }
    body
}

/// Each scalar value a chain of `s_mov_b32`/`s_mov_b64` copies (a parked scalar's save and
/// restore among them) makes, and the value it copies.
fn copies(p: &Program) -> FxHashMap<Value, Value> {
    let mut of: FxHashMap<Value, Value> = FxHashMap::default();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Sop { dst: Some(Operand::Scalar { code: d, .. }), src, .. } = &inst.fields else { continue };
        let (dwords, Some(&Operand::Scalar { code: s, .. })) = (
            match inst.name() {
                "s_mov_b32" => 1,
                "s_mov_b64" => 2,
                _ => continue,
            },
            src.first(),
        ) else {
            continue;
        };
        if *d == NULL || s == NULL {
            continue;
        }
        for k in 0..dwords {
            if let (Some(w), Some(r)) = (inst.write(Reg::S(d + k)), inst.read(Reg::S(s + k))) {
                of.insert(w, r);
            }
        }
    }
    // to the first value of each chain
    let keys: Vec<Value> = of.keys().copied().collect();
    for v in keys {
        let mut at = of[&v];
        for _ in 0..of.len() {
            match of.get(&at) {
                Some(&next) if next != at => at = next,
                _ => break,
            }
        }
        of.insert(v, at);
    }
    of
}

/// Whether value `v` is defined (by a phi or an instruction) in the blocks of `body`.
fn defined_in(p: &Program, body: &[bool], v: Value) -> bool {
    p.blocks.iter().enumerate().filter(|&(q, _)| body[q]).any(|(_, b)| {
        b.phis.iter().any(|phi| phi.value == v) || b.insts.iter().any(|i| i.writes.iter().any(|w| w.1 == v))
    })
}

/// The values the blocks of `region` (skipped by `s_cbranch_execz`) define as
/// `s_andn2_b64 m, m, exec` of a mask `m` from before them (or so defined), in place: only
/// active lanes' bits change, and the wave skips the blocks only when it has none, so for
/// every lane the result is the same whether the wave runs the blocks or skips them. Into
/// another register `d` it is not: a skip leaves `d` as it was, not `m`. Nor after EXEC is
/// widened in the blocks (a saved EXEC restored): the wave would clear the bits of lanes the
/// branch had left out, which a skip keeps.
fn lane_local(p: &Program, region: &[bool]) -> FxHashSet<Value> {
    // each value the blocks define, with the instruction that does (none for a phi)
    let def: FxHashMap<Value, Option<&Inst>> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|&(q, _)| region[q])
        .flat_map(|(_, b)| {
            b.phis.iter().map(|phi| (phi.value, None)).chain(b.insts.iter().flat_map(|i| i.writes.iter().map(move |w| (w.1, Some(i)))))
        })
        .collect();
    let defined: FxHashSet<Value> = def.keys().copied().collect();
    let mut local: FxHashSet<Value> = FxHashSet::default();
    loop {
        let before = local.len();
        for (_, block) in p.blocks.iter().enumerate().filter(|&(q, _)| region[q]) {
            for inst in &block.insts {
                let Fields::Sop { dst: Some(Operand::Scalar { code: d, dwords: 2 }), src, .. } = &inst.fields else {
                    continue;
                };
                let exec_second = matches!(src.get(1), Some(Operand::Scalar { code, dwords: 2 }) if *code == EXEC);
                let Some(Operand::Scalar { code, dwords: 2 }) = src.first() else { continue };
                if inst.name() != "s_andn2_b64" || !exec_second || *code == EXEC || d != code {
                    continue;
                }
                if !(0..2).all(|k| inst.read(Reg::S(EXEC + k)).is_some_and(|v| exec_narrowed(&def, v, EXEC + k))) {
                    continue;
                }
                let from = [Reg::S(*code), Reg::S(*code + 1)];
                let ok = from.iter().all(|&r| inst.read(r).is_some_and(|v| !defined.contains(&v) || local.contains(&v)));
                if ok {
                    local.extend(inst.writes.iter().filter(|w| matches!(w.0, Reg::S(_))).map(|w| w.1));
                }
            }
        }
        if local.len() == before {
            return local;
        }
    }
}

/// Whether EXEC dword `v` (of register `half`) holds, in every lane, at most what EXEC held on
/// entry to the blocks whose definitions `def` holds: it is from before them, or set in them
/// only by instructions that narrow EXEC (`v_cmpx_*`, `s_and_saveexec_b64`,
/// `s_and_b64`/`s_andn2_b64 exec, exec, x`). A copy, a restore or a phi may widen it.
fn exec_narrowed(def: &FxHashMap<Value, Option<&Inst>>, mut v: Value, half: u8) -> bool {
    for _ in 0..=def.len() {
        let inst = match def.get(&v) {
            None => return true,
            Some(None) => return false,
            Some(Some(inst)) => inst,
        };
        let name = inst.name();
        let narrows = name.starts_with("v_cmpx")
            || name == "s_and_saveexec_b64"
            || matches!(
                (&inst.fields, name),
                (Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 2 }), src, .. }, "s_and_b64" | "s_andn2_b64")
                    if *code == EXEC && matches!(src.first(), Some(Operand::Scalar { code, dwords: 2 }) if *code == EXEC)
            );
        // (the old EXEC that this write narrows)
        match inst.read(Reg::S(half)) {
            Some(old) if narrows && inst.writes.iter().any(|w| w == &(Reg::S(half), v)) => v = old,
            _ => return false,
        }
    }
    false
}

/// The immediate post-dominator of each node of the graph `succ` (with predecessors `preds`),
/// whose node `succ.len()` is the end: `None` for a node with no way to the end.
fn post_dominators(succ: &[Vec<usize>], preds: &[Vec<usize>]) -> Vec<Option<usize>> {
    let n = succ.len();
    let mut order = vec![usize::MAX; n + 1];
    let mut post = Vec::with_capacity(n + 1);
    let mut seen = vec![false; n + 1];
    seen[n] = true;
    let mut stack = vec![(n, 0)];
    while let Some(&(x, i)) = stack.last() {
        if let Some(&y) = preds[x].get(i) {
            stack.last_mut().expect("not empty").1 += 1;
            if !std::mem::replace(&mut seen[y], true) {
                stack.push((y, 0));
            }
        } else {
            order[x] = post.len();
            post.push(x);
            stack.pop();
        }
    }
    let mut ipdom: Vec<Option<usize>> = vec![None; n + 1];
    ipdom[n] = Some(n);
    let up = |ipdom: &[Option<usize>], mut a: usize, mut b: usize| {
        while a != b {
            while order[a] < order[b] {
                a = ipdom[a].expect("processed");
            }
            while order[b] < order[a] {
                b = ipdom[b].expect("processed");
            }
        }
        a
    };
    loop {
        let mut changed = false;
        for &b in post.iter().rev().skip(1) {
            let mut new = None;
            for &s in succ[b].iter().filter(|&&s| ipdom[s].is_some()) {
                new = Some(new.map_or(s, |x| up(&ipdom, s, x)));
            }
            if new != ipdom[b] {
                ipdom[b] = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    ipdom.truncate(n);
    ipdom
}

/// Scalar register codes (including the IR's parked ones) whose dead lane's bit is known clear.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Clear([u64; 4]);

impl Clear {
    fn get(&self, code: u16) -> bool {
        code < 256 && self.0[usize::from(code / 64)] >> (code % 64) & 1 != 0
    }

    fn set(&mut self, code: u16, clear: bool) {
        if code < 256 {
            let bit = 1u64 << (code % 64);
            let word = &mut self.0[usize::from(code / 64)];
            *word = if clear { *word | bit } else { *word & !bit };
        }
    }

    fn meet(&mut self, other: &Clear) -> bool {
        let before = self.0;
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= b;
        }
        self.0 != before
    }

    /// Dword `k` of a lane-mask operand: clear when it is a register known clear or zero.
    fn operand(&self, op: &Operand, k: u16) -> bool {
        match *op {
            Operand::Scalar { code, .. } if code == NULL => true,
            Operand::Scalar { code, .. } => self.get(u16::from(code) + k),
            Operand::Const(128) | Operand::Literal(0) => true,
            _ => false,
        }
    }
}

/// `f(a, c)` of two mask dwords: whether its dead lane's bit is clear when `a`'s or `c`'s is.
fn clear_after(f: &str, a: bool, c: bool) -> Option<bool> {
    Some(match f {
        "and" => a || c,
        "or" | "xor" => a && c,
        "andn2" => a,
        "andn1" => c,
        "orn2" | "orn1" | "nand" | "nor" | "xnor" => false,
        _ => return None,
    })
}

/// One instruction run by a dead lane's wave: `Err` if EXEC may hold the lane at a vector
/// instruction.
fn dead_step(inst: &Inst, clear: &mut Clear) -> Result<(), Refusal> {
    let exec = [u16::from(EXEC), u16::from(EXEC) + 1];
    let name = inst.name();
    if is_vector(inst) {
        if !exec.iter().all(|&e| clear.get(e)) {
            return Err((inst.machine.offset, DEAD_LANES));
        }
        // a compare leaves inactive lanes' bits clear; nothing else is followed
        for &(r, _) in &inst.writes {
            if let Reg::S(c) = r {
                clear.set(u16::from(c), name.starts_with("v_cmp"));
            }
        }
        return Ok(());
    }
    let mut next = *clear;
    for &(r, _) in &inst.writes {
        if let Reg::S(c) = r {
            next.set(u16::from(c), false);
        }
    }
    if let Fields::Sop { dst, src, .. } = &inst.fields
        && let Some(op) = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b64"))
    {
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => Some(u16::from(*code)),
            _ => None,
        };
        for k in 0..2u16 {
            let a = src.first().map(|o| clear.operand(o, k));
            let c = src.get(1).map(|o| clear.operand(o, k));
            let e = clear.get(exec[usize::from(k)]);
            // (`dst` is EXEC itself for a plain operation that writes it)
            let (to_dst, to_exec) = match save {
                Some(saveexec) => {
                    let new = a.and_then(|a| clear_after(f, a, e));
                    (if saveexec { Some(e) } else { new }, new)
                }
                None => match op {
                    "mov" => (a, None),
                    "cselect" => (a.zip(c).map(|(a, c)| a && c), None),
                    _ => (a.zip(c).and_then(|(a, c)| clear_after(op, a, c)), None),
                },
            };
            if let (Some(d), Some(v)) = (dst, to_dst) {
                next.set(d + k, v);
            }
            if let Some(v) = to_exec {
                next.set(exec[usize::from(k)], v);
            }
        }
    }
    *clear = next;
    Ok(())
}

/// Condition 3 of the module notes for the exit whose mask pair starts at `mask` and which
/// stays in `body` through `stay`.
fn dead_lanes(p: &Program, body: &[bool], mask: u8, stay: usize) -> Result<(), Refusal> {
    let mut entry: Vec<Option<Clear>> = vec![None; p.blocks.len()];
    let mut seed = Clear([0; 4]);
    seed.set(u16::from(mask), true);
    seed.set(u16::from(mask) + 1, true);
    entry[stay] = Some(seed);
    let mut work = vec![stay];
    while let Some(b) = work.pop() {
        let Some(mut clear) = entry[b] else { continue };
        for inst in &p.blocks[b].insts {
            dead_step(inst, &mut clear)?;
        }
        for s in p.blocks[b].exit.successors().into_iter().filter(|&s| body[s]) {
            let changed = match &mut entry[s] {
                Some(e) => e.meet(&clear),
                e @ None => {
                    *e = Some(clear);
                    true
                }
            };
            if changed {
                work.push(s);
            }
        }
    }
    Ok(())
}

/// `VICTORY_SHADER_WAVE32_PROVEN_V2`: the blocks that are a whole descriptor waterfall (the
/// console compiler's loop over the distinct descriptor indices of the lanes left, its first-lane
/// reads and compares proven by [`crate::resource`]'s `waterfall`) whose every lane ends the same
/// whichever lanes share its round:
///
/// - D1 the block loops back to itself on `s_cbranch_execnz`, and every `v_readfirstlane_b32`
///   in it is a proven waterfall read, every vector compare a proven waterfall compare;
/// - D2 the vector and memory work other than those runs between the compare that narrows
///   EXEC to the lanes served and the last EXEC write (the drop of those lanes), with no EXEC
///   write in between: once per lane, under its own index. It writes only VGPRs and memory
///   (no atomic, no LDS), reads no VCC/EXEC/M0 operand and no scalar the rounds carry (made
///   from the block's scalar phis but EXEC: the lanes left, a round count), and has no DPP,
///   SDWA, lane, permute, mbcnt, interpolation or compare;
/// - D3 every scalar but EXEC set in the block (the read index, the descriptor, the masks) is
///   read only in the block: the order and number of rounds, which differ between a wave of 64
///   and its halves, are not seen. EXEC leaves it empty in both forms.
///
/// The resource proof leaves out the per-lane work besides the access (its noted shortcut); D2
/// is what covers it here (`scripts/formal/wave32_proven_v2/check.py`, model D).
pub(super) fn descriptor_waterfalls(p: &Program, res: &Resources) -> Vec<bool> {
    let mut out = vec![false; p.blocks.len()];
    if res.waterfall.reads.is_empty() {
        return out;
    }
    let mut readers: FxHashMap<Value, FxHashSet<usize>> = FxHashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            for &a in &phi.args {
                readers.entry(a).or_default().insert(b);
            }
        }
        for inst in &block.insts {
            for &(_, v) in &inst.reads {
                readers.entry(v).or_default().insert(b);
            }
        }
    }
    let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    for (b, block) in p.blocks.iter().enumerate() {
        let insts = &block.insts;
        let Exit::Branch { taken, not_taken } = block.exit else { continue };
        if taken != b || not_taken == b || insts.last().is_none_or(|i| i.name() != "s_cbranch_execnz") {
            continue;
        }
        let compare = |i: usize| res.waterfall.compares.contains(&(b, i));
        let read = |inst: &Inst| {
            inst.name() == "v_readfirstlane_b32"
                && inst.writes.first().is_some_and(|(_, v)| res.waterfall.reads.contains(v))
        };
        // D1
        let Some(last_compare) = (0..insts.len()).rev().find(|&i| compare(i)) else { continue };
        if !insts.iter().any(read) {
            continue;
        }
        let writes_exec = |inst: &Inst| inst.writes.iter().any(|w| exec(w.0));
        // D2: EXEC narrowed to the lanes served (by the compare itself, or the next EXEC
        // write), and the drop: the last EXEC write
        let Some(narrow) = (last_compare..insts.len()).find(|&i| writes_exec(&insts[i])) else { continue };
        let Some(drop) = (0..insts.len()).rev().find(|&i| writes_exec(&insts[i])) else { continue };
        if drop <= narrow {
            continue;
        }
        // the scalars one round hands the next: the block's scalar phis but EXEC, and what
        // the block's scalar instructions make of them
        let mut carried: FxHashSet<Value> =
            block.phis.iter().filter(|phi| !matches!(phi.reg, Reg::V(_)) && !exec(phi.reg)).map(|phi| phi.value).collect();
        for inst in insts.iter().filter(|i| !is_vector(i)) {
            if inst.reads.iter().any(|(r, v)| !exec(*r) && carried.contains(v)) {
                carried.extend(inst.writes.iter().filter(|w| !matches!(w.0, Reg::V(_)) && !exec(w.0)).map(|w| w.1));
            }
        }
        let reads_carried = |inst: &Inst| inst.reads.iter().any(|(r, v)| !matches!(r, Reg::V(_)) && carried.contains(v));
        let ok = insts.iter().enumerate().all(|(i, inst)| {
            let name = inst.name();
            if narrow < i && i < drop && writes_exec(inst) {
                return false;
            }
            if is_vector(inst) && reads_carried(inst) {
                return false;
            }
            if read(inst) || compare(i) {
                return i <= narrow;
            }
            match &inst.fields {
                Fields::Sop { .. } | Fields::Smem { .. } => !name.contains("_store") && !name.contains("_atomic"),
                Fields::Sopp { .. } => {
                    matches!(name, "s_waitcnt" | "s_nop") || i + 1 == insts.len() && name == "s_cbranch_execnz"
                }
                Fields::Valu(f) => {
                    narrow < i
                        && i < drop
                        && name != "v_readfirstlane_b32"
                        && f.dpp.is_none()
                        && f.sdwa.is_none()
                        && inst.writes.iter().all(|w| matches!(w.0, Reg::V(_)))
                        && f.src.iter().all(|op| !matches!(op, Operand::Scalar { code, .. } if *code >= VCC))
                        && !["lane", "mbcnt", "permlane", "interp", "cmp"].iter().any(|n| name.contains(n))
                }
                Fields::Image { .. } | Fields::Buffer { lds: false, .. } | Fields::Flat { lds: false, .. } => {
                    narrow < i && i < drop && !name.contains("_atomic")
                }
                _ => false,
            }
        });
        // D3
        let inside = |v: &Value| readers.get(v).is_none_or(|r| r.iter().all(|&q| q == b));
        let scalars_inside = block.phis.iter().filter(|phi| !matches!(phi.reg, Reg::V(_)) && !exec(phi.reg)).all(|phi| inside(&phi.value))
            && insts.iter().flat_map(|i| &i.writes).filter(|w| !matches!(w.0, Reg::V(_)) && !exec(w.0)).all(|w| inside(&w.1));
        out[b] = ok && scalars_inside;
    }
    out
}
