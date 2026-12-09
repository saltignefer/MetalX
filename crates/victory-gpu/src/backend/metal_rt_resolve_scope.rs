//! `VICTORY_METAL_RT_RESOLVE_SCOPE` (R1, off by default): which compute
//! encoder the ray-resolve hazard planner (`VICTORY_METAL_RT_RESOLVE_BATCH`,
//! W12-104/104b/104c) takes, by its content rather than its head.
//!
//! The planner was keyed on [`RT_RESOLVE_BATCH_HEAD`] alone. The ray-resolve
//! chain now opens with another head (`aab1b3c7`), so it ran serially. Under
//! `chain` an encoder with at least [`MIN_RESOLVE`] ray-resolve dispatches,
//! whose own head no other hazard scope takes, is planned under
//! [`RT_RESOLVE_BATCH_HEAD`] by the same rules, with sole backing and IdRound
//! (Loopy, R1 SPEC §1). `shadow` changes no live decision; the plan `chain`
//! would give is counted (`[vm-rt-resolve-scope]`).
//!
//! Everything the encoder loop takes from the lever is one value of
//! [`plan`] (an [`EncoderPlan`]), a join ([`joins`]), the parts of a joined
//! encoder ([`scope_parts`]), a dry gate ([`dry_gate`]), a round key
//! ([`round_key`]) and the queue's list edge ([`may_head_concurrent`]): pure
//! functions the host tests run. The `*_env` wrappers read the switches.
//!
//! An encoder that took kept writes (U1+U2, Resy `r1-skip-write-100pct-fix-spec`,
//! Loopy R1 SPEC §5): under `chain` every part of a taken encoder inherits
//! its scope unless another hazard scope takes the part's head, and a
//! one-dispatch part joins ([`scope_parts`]): each part is a barrier
//! interval of its own (the full fences around `WriteBuffer`), and the
//! encoder's plan is one wave with sole backing decided over all of it.
//! `shadow` plans such an encoder dry by the same choice ([`choose_dry`]).

use super::metal_ccs_hazards::{RtRefusal, RtResolveBatch};
use super::metal_submit_plan::{ComputeStep, ConcurrentCs, ConcurrentCsConfig, RT_RESOLVE_BATCH_HEAD, SerialCs};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Unset or any other value: as before the lever.
    Off,
    /// `shadow`: live plans unchanged, `chain`'s plan counted.
    Shadow,
    /// `chain`: encoders taken by content.
    Chain,
}

impl Mode {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("chain") => Self::Chain,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    /// A value other levers take as on that this one reads as off.
    fn misread(value: Option<&str>) -> bool {
        value.map(str::trim).is_some_and(|value| ["1", "on", "true", "all"].iter().any(|on| on.eq_ignore_ascii_case(value)))
    }

    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = victory_flags::flag_var!("VICTORY_METAL_RT_RESOLVE_SCOPE");
            let mode = Self::parse(value.as_deref());
            if Self::misread(value.as_deref()) {
                tracing::warn!(value = value.as_deref().unwrap_or(""),
                    "[vm-rt-resolve-scope] VICTORY_METAL_RT_RESOLVE_SCOPE takes `chain` or `shadow`: this value is off");
            }
            if mode != Self::Off {
                tracing::info!(?mode, min_resolve = MIN_RESOLVE, head = RT_RESOLVE_BATCH_HEAD,
                    "[vm-rt-resolve-scope] ray-resolve hazard scope by encoder content (VICTORY_METAL_RT_RESOLVE_SCOPE)");
            }
            mode
        })
    }
}

/// `K`: the ray-resolve dispatches an encoder needs to be taken. The chain
/// has ~500 a frame; the next RT encoder (`11eeb27c`, taken by head) 15.
pub(super) const MIN_RESOLVE: usize = 16;

/// Why `shadow` plans no dry encoder for one with ray-resolve dispatches
/// (`skip_*` of `[vm-rt-resolve-scope]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Skip {
    /// Fewer than [`MIN_RESOLVE`].
    Small,
    /// Its own head is ordered by hazards already (another scope's plan).
    Hazards,
    /// It took kept value writes or copies and a part between them would
    /// not join under `chain` ([`SerialCs::WriteParts`]).
    Write,
    /// The chooser does not order the RT head by hazards, or
    /// `VICTORY_METAL_RT_RESOLVE_BATCH` is not `1`: the dry wave would list
    /// ray-resolve dispatches the live `chain` wave does not (Loopy, R1
    /// SPEC §5.2.4).
    Batch,
}

impl Skip {
    const COUNT: usize = 4;
    const KEYS: [&'static str; Self::COUNT] = ["small", "hazards", "write", "batch"];
}

/// The scope of one compute encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EncoderScope<'a> {
    /// The head the live chooser, the RT wave and its hoist guard are asked
    /// with: the encoder's own, or [`RT_RESOLVE_BATCH_HEAD`] under `chain`.
    pub(super) head: &'a str,
    /// Under `shadow`, the head `chain` would plan the encoder under.
    pub(super) dry: Option<&'static str>,
    /// Under `chain`, an encoder of the RT scope requires sole backing of
    /// its buffer stores (`DispatchAccess::require_sole_backing`, as
    /// `HOP_HEADS` and `TOP15_HEADS` do): the wave compares names, and a
    /// second mapping of a store's bytes is another name (Loopy, R1 SPEC §1.2).
    pub(super) sole: bool,
    /// Under `shadow`, why an encoder with ray-resolve dispatches has no `dry`.
    pub(super) skip: Option<Skip>,
}

/// The scope of an encoder headed by `head` with `resolve()` ray-resolve
/// dispatches ([`resolve_count`]), with the switch at `mode`.
/// `own_hazards()`: its own head is ordered by hazards already (particle,
/// cull, hop, class or top-15 scopes): such an encoder keeps its own plan.
/// Neither is asked off or of the RT head.
pub(super) fn decide<'a>(
    mode: Mode, head: &'a str, resolve: impl FnOnce() -> usize, own_hazards: impl FnOnce() -> bool,
) -> EncoderScope<'a> {
    let own = EncoderScope { head, dry: None, sole: false, skip: None };
    if mode == Mode::Off {
        return own;
    }
    if head.eq_ignore_ascii_case(RT_RESOLVE_BATCH_HEAD) {
        return EncoderScope { sole: mode == Mode::Chain, ..own };
    }
    let shadow_skip = |why| EncoderScope { skip: (mode == Mode::Shadow).then_some(why), ..own };
    match resolve() {
        0 => return own,
        n if n < MIN_RESOLVE => return shadow_skip(Skip::Small),
        _ => {}
    }
    if own_hazards() {
        return shadow_skip(Skip::Hazards);
    }
    match mode {
        Mode::Chain => EncoderScope { head: RT_RESOLVE_BATCH_HEAD, sole: true, ..own },
        Mode::Shadow => EncoderScope { dry: Some(RT_RESOLVE_BATCH_HEAD), ..own },
        Mode::Off => own,
    }
}

/// Whether the RT wave of `head` lists ray-resolve dispatches with
/// `VICTORY_METAL_RT_RESOLVE_BATCH` at `batch`: the RT head, with `1`, or
/// on at all for a `dry` plan (`metal_ccs_hazards::rt_batch_head`).
pub(super) fn rt_takes(batch: RtResolveBatch, head: &str, dry: bool) -> bool {
    (if dry { batch != RtResolveBatch::Off } else { batch == RtResolveBatch::On }) && head.eq_ignore_ascii_case(RT_RESOLVE_BATCH_HEAD)
}

/// Everything an encoder's live plan takes from its scope, decided once:
/// the chooser's and the waves' head, the wave's ray-resolve listing, the
/// forced hoist guard's, sole backing, and `shadow`'s dry head. The encoder
/// loop binds every field (Loopy, R1 SPEC §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EncoderPlan<'a> {
    pub(super) head: &'a str,
    pub(super) rt_wave: bool,
    pub(super) rt_hoist: bool,
    pub(super) sole: bool,
    /// `chain` took the encoder into the RT scope (its own head or by
    /// content): its parts between kept writes inherit the scope
    /// ([`scope_parts`]).
    pub(super) taken: bool,
    pub(super) dry: Option<&'static str>,
}

/// The [`EncoderPlan`] of `scope` with `VICTORY_METAL_RT_RESOLVE_BATCH` at
/// `batch`; `own_sole`: the own head's sole-backing rule
/// (`metal_submit_plan::sole_backing_head`). Sole backing is the encoder's,
/// never a part's: a part headed by another scope is planned by the same
/// wave (Loopy, R1 SPEC §5.3 `SolePerPart`).
pub(super) fn plan(scope: EncoderScope<'_>, batch: RtResolveBatch, own_sole: bool) -> EncoderPlan<'_> {
    let RtListing { wave, hoist } = listing(rt_takes(batch, scope.head, false));
    let taken = scope.sole && scope.head.eq_ignore_ascii_case(RT_RESOLVE_BATCH_HEAD);
    EncoderPlan { head: scope.head, rt_wave: wave, rt_hoist: hoist, sole: own_sole || scope.sole, taken, dry: scope.dry }
}

/// [`plan`] of the encoder headed by `head` with the run's switches; off,
/// one flag check and the base's values. Counts `chain`'s taken encoders and
/// `shadow`'s skips.
pub(super) fn plan_env<'a>(
    head: &'a str, resolve: impl FnOnce() -> usize, own_hazards: impl FnOnce() -> bool, own_sole: bool,
) -> EncoderPlan<'a> {
    let mode = Mode::get();
    let scope = match mode {
        Mode::Off => EncoderScope { head, dry: None, sole: false, skip: None },
        mode => decide(mode, head, resolve, own_hazards),
    };
    if mode == Mode::Chain && !std::ptr::eq(scope.head, head) {
        note(|totals| totals.taken += 1, Some(head));
    }
    if let Some(why) = scope.skip {
        note(|totals| totals.skips[why as usize] += 1, None);
    }
    plan(scope, RtResolveBatch::get(), own_sole)
}

/// The head [`plan_env`] would ask for the encoder headed by `head`, counted
/// nowhere (the E5 prescan's run, which the encoder loop plans again).
pub(super) fn scope_head_env(head: &str, resolve: impl FnOnce() -> usize, own_hazards: impl FnOnce() -> bool) -> &str {
    match Mode::get() {
        Mode::Off => head,
        mode => decide(mode, head, resolve, own_hazards).head,
    }
}

/// [`may_head_concurrent`] with the run's switch.
pub(super) fn may_head_concurrent_env(own_takes: bool, resolve: impl FnOnce() -> bool) -> bool {
    own_takes || may_head_concurrent(Mode::get(), false, resolve)
}

/// `shadow`'s dry head of an encoder whose plan named one (`dry`), unless
/// the live plan orders it by hazards already (`live_hazards`),
/// `VICTORY_METAL_RT_RESOLVE_BATCH` is not `1` (`batch_on`), or `chain`'s
/// choice for it ([`choose_dry`]) is not [`ConcurrentCs::Hazards`]:
/// [`Skip::Write`] when a part between its kept writes would not join.
pub(super) fn dry_gate(
    dry: Option<&'static str>, live_hazards: bool, batch_on: bool, rt_choice: impl FnOnce() -> Result<ConcurrentCs, SerialCs>,
) -> Result<Option<&'static str>, Skip> {
    let Some(head) = dry else { return Ok(None) };
    if live_hazards {
        return Err(Skip::Hazards);
    }
    if !batch_on {
        return Err(Skip::Batch);
    }
    match rt_choice() {
        Ok(ConcurrentCs::Hazards) => Ok(Some(head)),
        Err(SerialCs::WriteParts) => Err(Skip::Write),
        _ => Err(Skip::Batch),
    }
}

/// [`dry_gate`] with the run's `VICTORY_METAL_RT_RESOLVE_BATCH`, its skip counted.
pub(super) fn dry_gate_env(
    dry: Option<&'static str>, live_hazards: bool, rt_choice: impl FnOnce() -> Result<ConcurrentCs, SerialCs>,
) -> Option<&'static str> {
    dry_gate(dry, live_hazards, RtResolveBatch::get() == RtResolveBatch::On, rt_choice).unwrap_or_else(|why| {
        note(|totals| totals.skips[why as usize] += 1, None);
        None
    })
}

/// The live chooser of an encoder of `encoded` dispatches asked with `head`
/// (`EncoderPlan::head`), `taken` by `chain` or not. `writes`: the parts
/// `(dispatches, head)` between its kept writes, none when it took none;
/// `resolves()` their ray-resolve dispatches ([`scope_parts`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn choose_live<'a>(
    config: &ConcurrentCsConfig, mode: Mode, head: &str, taken: bool, encoded: usize, writes: Option<Vec<(usize, &'a str)>>,
    resolves: impl FnOnce() -> Vec<usize>, own_hazards: impl Fn(&str) -> bool,
) -> Result<ConcurrentCs, SerialCs> {
    let Some(parts) = writes else { return config.choose(encoded, head) };
    let ScopedParts { parts, single } = scope_parts(mode, taken, parts, resolves, own_hazards);
    config.choose_across_writes_with(encoded, head, parts, single)
}

/// `shadow`'s ask for an encoder `chain` would take ([`dry_gate`]): exactly
/// [`choose_live`] under `chain` for a taken encoder, so a dry plan is the
/// plan `chain` would encode (Loopy, R1 SPEC I7).
pub(super) fn choose_dry<'a>(
    config: &ConcurrentCsConfig, encoded: usize, writes: Option<Vec<(usize, &'a str)>>, resolves: impl FnOnce() -> Vec<usize>,
    own_hazards: impl Fn(&str) -> bool,
) -> Result<ConcurrentCs, SerialCs> {
    choose_live(config, Mode::Chain, RT_RESOLVE_BATCH_HEAD, true, encoded, writes, resolves, own_hazards)
}

/// The structure of the parts of an encoder with kept writes that `shadow`
/// asks ([`dry_gate`] past `Small`, `Hazards` and `Batch`): what U2 inherits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PartCensus {
    pub(super) write_encoders: u64,
    /// Parts with an encoded dispatch.
    pub(super) write_parts: u64,
    /// Parts with 1 to [`MIN_RESOLVE`] - 1 ray-resolve dispatches.
    pub(super) part_small: u64,
    /// Parts with none.
    pub(super) part_noresolve: u64,
    /// Parts of one encoded dispatch.
    pub(super) part_single: u64,
    /// Parts whose head another hazard scope takes (they keep it).
    pub(super) part_foreign: u64,
    /// Encoded dispatches of all parts.
    pub(super) part_dispatches: u64,
}

impl PartCensus {
    fn add(&mut self, other: &Self) {
        let Self { write_encoders, write_parts, part_small, part_noresolve, part_single, part_foreign, part_dispatches } = other;
        self.write_encoders += write_encoders;
        self.write_parts += write_parts;
        self.part_small += part_small;
        self.part_noresolve += part_noresolve;
        self.part_single += part_single;
        self.part_foreign += part_foreign;
        self.part_dispatches += part_dispatches;
    }
}

/// The [`PartCensus`] of one encoder's `parts` (`(dispatches, head)`) with
/// `resolves` ray-resolve dispatches each, in order.
pub(super) fn census(parts: &[(usize, &str)], resolves: &[usize], own_hazards: impl Fn(&str) -> bool) -> PartCensus {
    debug_assert_eq!(parts.len(), resolves.len());
    let mut census = PartCensus { write_encoders: 1, ..PartCensus::default() };
    for (&(count, head), &resolve) in parts.iter().zip(resolves).filter(|((count, _), _)| *count != 0) {
        census.write_parts += 1;
        census.part_dispatches += count as u64;
        census.part_noresolve += u64::from(resolve == 0);
        census.part_small += u64::from((1..MIN_RESOLVE).contains(&resolve));
        census.part_single += u64::from(count == 1);
        census.part_foreign += u64::from(!head.eq_ignore_ascii_case(RT_RESOLVE_BATCH_HEAD) && own_hazards(head));
    }
    census
}

/// Adds one encoder's [`PartCensus`] (`shadow`).
pub(super) fn note_census(census: &PartCensus) {
    note(|totals| totals.census.add(census), None);
}

/// `chain`: a taken encoder that stays serial because a part would not join
/// (`write_parts_serial`); U2 leaves none but a part headed by another scope
/// whose own chooser is not [`ConcurrentCs::Hazards`].
pub(super) fn note_live_choice(mode: Mode, taken: bool, choice: Result<ConcurrentCs, SerialCs>) {
    if mode == Mode::Chain && taken && choice == Err(SerialCs::WriteParts) {
        note(|totals| totals.write_parts_serial += 1, None);
    }
}

/// IdRound (Loopy, R1 SPEC §1.1): under `chain` a ray-resolve batch is one
/// shader's bins of one argument resource (`DispatchAccess::rt_round`). Two
/// binning rounds of one shader into one view share no pixel contract.
pub(super) fn id_round() -> bool {
    Mode::get() == Mode::Chain
}

/// A ray-resolve dispatch's argument resource is not known: under IdRound
/// it batches with none (`RtRefusal::Round`).
pub(super) const ROUND_UNKNOWN: u64 = u64::MAX;

/// `DispatchAccess::rt_round` of an indirect dispatch whose arguments the
/// title took from the resource at `title_base` (`MetalIndirectArgs::round`,
/// `resource::buffer_bytes(arguments)`; 0 unknown), with IdRound `on`: 0
/// off, the resource's base, or [`ROUND_UNKNOWN`]. Not the Metal wrapper the
/// arguments are read through: one 2 MiB window of title memory holds many
/// argument buffers (`MetalBindCache::window`).
pub(super) fn round_key(on: bool, title_base: u64) -> u64 {
    match (on, title_base) {
        (false, _) => 0,
        (true, 0 | ROUND_UNKNOWN) => ROUND_UNKNOWN,
        (true, base) => base,
    }
}

/// Whether the shadow planner's pass shares the live encoder's access memo:
/// only when it collects as the live plan did (backing, ray-resolve listing
/// and sole backing). A memo of the other listing would hoist or batch by
/// accesses the pass's wave does not list (Loopy, R1 SPEC §3).
pub(super) fn shares_memo(pass: (bool, bool, bool), live: (bool, bool, bool)) -> bool {
    pass == live
}

/// The guest queue's list edge (`queue::join_lists`): whether a dispatch may
/// head a concurrent compute encoder. Its own head's chooser says so
/// (`own_takes`); under `chain` so may any ray-resolve dispatch, whose run
/// the scope may take.
pub(super) fn may_head_concurrent(mode: Mode, own_takes: bool, resolve: impl FnOnce() -> bool) -> bool {
    own_takes || (mode == Mode::Chain && resolve())
}

/// The ray-resolve dispatches among an encoder's dispatches, by
/// `MetalCmd::shader.is_ray_resolve()`.
pub(super) fn resolve_count(ray_resolve: impl IntoIterator<Item = bool>) -> usize {
    ray_resolve.into_iter().filter(|&resolve| resolve).count()
}

/// One op of a compute run as its parts see it: the parts are the runs of
/// dispatches between kept value writes and copies
/// (`VICTORY_METAL_WRITE_BUFFER_IN_CS`, `metal_render::parts_between_writes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PartOp {
    /// A title dispatch, ray-resolve or not.
    Dispatch { resolve: bool },
    /// A kept value write or copy: it ends a part.
    Kept,
    /// Anything else (a title barrier, a skin fill): inside a part.
    Through,
    /// The run can end here: it ends the part being looked ahead.
    End,
}

/// The ray-resolve dispatches of the part opened by the first dispatch of
/// `ops` (kept ops and barriers before it skipped), up to the next kept op
/// or the end of the run.
pub(super) fn part_resolves(ops: impl IntoIterator<Item = PartOp>) -> usize {
    let mut ops = ops.into_iter().skip_while(|op| matches!(op, PartOp::Kept | PartOp::Through)).peekable();
    if !matches!(ops.peek(), Some(PartOp::Dispatch { .. })) {
        return 0;
    }
    ops.take_while(|op| matches!(op, PartOp::Dispatch { .. } | PartOp::Through))
        .filter(|op| *op == PartOp::Dispatch { resolve: true }).count()
}

/// The ray-resolve dispatches of each part of an encoder's ops, in order, as
/// `metal_render::parts_between_writes` cuts them (its `End` is inside).
pub(super) fn parts_resolves(ops: impl IntoIterator<Item = PartOp>) -> Vec<usize> {
    let mut parts = Vec::new();
    let mut part: Option<usize> = None;
    for op in ops {
        match op {
            PartOp::Dispatch { resolve } => *part.get_or_insert(0) += usize::from(resolve),
            PartOp::Kept => parts.extend(part.take()),
            PartOp::Through | PartOp::End => {}
        }
    }
    parts.extend(part);
    parts
}

/// Whether a run takes a kept write and the dispatch after it
/// (`ConcurrentCsConfig::joins_across_write`, `join`), and whether `chain`
/// would where the live rule splits (`shadow`'s `dry_joins`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Join {
    pub(super) live: bool,
    pub(super) dry: bool,
}

/// [`Join`] of a run whose first part is headed by `head` with `head_resolve`
/// ray-resolve dispatches, and the part after the write, headed by `next`
/// with `next_resolve`; `own_hazards` as [`decide`] asks it. Under `chain`
/// the two are asked under their scope only when both take the RT scope:
/// one RT chain then joins across the title's write, as one encoder would
/// have held it. Any other pair keeps the base rule on its own heads, so no
/// other hazard scope (particle, hop, top-15) takes a chain part or splits
/// differently.
pub(super) fn joins(
    mode: Mode, join: impl Fn(&str, &str) -> bool, own_hazards: impl Fn(&str) -> bool,
    (head, head_resolve): (&str, usize), (next, next_resolve): (&str, usize),
) -> Join {
    let scoped = || {
        let rt = |own: &str, resolve: usize| {
            let head = decide(Mode::Chain, own, || resolve, || own_hazards(own)).head;
            head.eq_ignore_ascii_case(RT_RESOLVE_BATCH_HEAD).then_some(RT_RESOLVE_BATCH_HEAD)
        };
        rt(head, head_resolve).zip(rt(next, next_resolve)).map(|(head, next)| join(head, next))
    };
    match mode {
        Mode::Off => Join { live: join(head, next), dry: false },
        Mode::Chain => Join { live: scoped().unwrap_or_else(|| join(head, next)), dry: false },
        Mode::Shadow => {
            let live = join(head, next);
            Join { live, dry: !live && scoped() == Some(true) }
        }
    }
}

/// [`joins`] with the run's switch; `count`: the encoder loop's call, whose
/// joins (`chain`) and would-be joins (`shadow`) are counted, not the E5
/// prescan's.
pub(super) fn joins_env(
    join: impl Fn(&str, &str) -> bool, own_hazards: impl Fn(&str) -> bool, head: (&str, usize), next: (&str, usize), count: bool,
) -> bool {
    let mode = Mode::get();
    let join = joins(mode, join, own_hazards, head, next);
    let (joins, dry_joins) = join_counts(mode, join, count);
    if joins + dry_joins != 0 {
        note(|totals| (totals.joins, totals.dry_joins) = (totals.joins + joins, totals.dry_joins + dry_joins), None);
    }
    join.live
}

/// What one [`Join`] adds to the line's `(joins, dry_joins)`: `chain`'s live
/// joins and `shadow`'s would-be joins of the encoder loop (`count`), never
/// the E5 prescan's, which the loop asks again.
pub(super) fn join_counts(mode: Mode, join: Join, count: bool) -> (u64, u64) {
    if !count {
        return (0, 0);
    }
    (u64::from(mode == Mode::Chain && join.live), u64::from(join.dry))
}

/// The parts of an encoder that took kept writes as
/// `ConcurrentCsConfig::choose_across_writes_with` asks them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ScopedParts<'a> {
    /// `(dispatches, head)` in order.
    pub(super) parts: Vec<(usize, &'a str)>,
    /// A one-dispatch part joins a hazard-ordered encoder.
    pub(super) single: bool,
}

/// The parts `(dispatches, head)` of an encoder that took kept writes, as
/// `ConcurrentCsConfig::choose_across_writes_with` asks them. Under `chain`:
/// - a `taken` encoder (U2): each part inherits the RT scope, without
///   [`MIN_RESOLVE`] on the part, unless another hazard scope takes its head
///   (`own_hazards`, kept), and any one-dispatch part joins (`single`): the
///   fences around each write make every part a barrier interval, planned
///   by the encoder's one wave with its sole backing (Loopy, R1 SPEC §5.2);
/// - otherwise each head is its part's scope ([`decide`] with the part's
///   `resolves`, in order).
///
/// As given, no `single`, off and under `shadow`.
pub(super) fn scope_parts<'a>(
    mode: Mode, taken: bool, parts: Vec<(usize, &'a str)>, resolves: impl FnOnce() -> Vec<usize>, own_hazards: impl Fn(&str) -> bool,
) -> ScopedParts<'a> {
    if mode != Mode::Chain {
        return ScopedParts { parts, single: false };
    }
    if taken {
        let parts = parts.into_iter().map(|(count, head)| (count, if own_hazards(head) { head } else { RT_RESOLVE_BATCH_HEAD })).collect();
        return ScopedParts { parts, single: true };
    }
    let resolves = resolves();
    debug_assert_eq!(resolves.len(), parts.len());
    let parts = parts.into_iter().zip(resolves)
        .map(|((count, head), resolve)| (count, decide(mode, head, || resolve, || own_hazards(head)).head))
        .collect();
    ScopedParts { parts, single: false }
}

/// Where an encoder lists its ray-resolve dispatches through their
/// `resolve_slots`: its wave (`collect_planned`) and its forced hoist guard
/// (`mark_interval_early`'s `rt`). Both follow the wave's
/// `rt_resolve_batch_on`: a resolve translation hoisted past a resolve
/// dispatch the guard does not list would be a guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RtListing {
    pub(super) wave: bool,
    pub(super) hoist: bool,
}

pub(super) fn listing(rt_wave: bool) -> RtListing {
    RtListing { wave: rt_wave, hoist: rt_wave }
}

/// One encoder's dry plan under `chain` against its live one. Compare
/// `dry_steps` with `live_steps`: both count every native step (dispatch
/// records, translations, barriers). `dry_barriers` already holds both
/// fences of each translation kept in place (`dry_kept`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DryEncoder {
    pub(super) resolve: u64,
    pub(super) dispatches: u64,
    /// Barrier steps of the dry plan (title barriers, translation fences)
    /// and the barriers its wave places.
    pub(super) dry_barriers: u64,
    /// Native steps of the dry plan: dispatch records, translations, barriers.
    pub(super) dry_steps: u64,
    /// Barrier steps of the live plan; its serial encoder orders the rest.
    pub(super) live_barriers: u64,
    /// What a serial live encoder orders instead: the edges between its
    /// native steps ([`plan_counts`]); 0 for a concurrent one. Compare
    /// `dry_barriers` with `live_barriers + live_serial_edges` (Loopy, R1
    /// SPEC §5.2.3: a serial plan holds no barrier step).
    pub(super) live_serial_edges: u64,
    /// Native steps of the live plan: dispatch records, translations, barriers.
    pub(super) live_steps: u64,
    /// Hoisted translation sites of the dry plan.
    pub(super) dry_sites: u64,
    /// Translations the dry plan keeps in place, each fenced on both sides.
    pub(super) dry_kept: u64,
    /// Ray-resolve barriers the dry wave leaves out.
    pub(super) dry_elided: u64,
    /// Dispatches unknown only for `chain`'s sole backing ([`EncoderScope::sole`]).
    pub(super) sole_unknown: u64,
    /// Barriers kept before a ray-resolve dispatch, by [`RtRefusal`].
    pub(super) refusals: [u64; RtRefusal::COUNT],
}

impl DryEncoder {
    /// One dry wave decision: a barrier or not, and its ray-resolve outcome
    /// (`HazardWave::last_rt`).
    pub(super) fn decision(&mut self, barrier: bool, rt: Option<Result<(), RtRefusal>>) {
        self.dry_barriers += u64::from(barrier);
        self.dry_steps += u64::from(barrier);
        match rt {
            Some(Ok(())) => self.dry_elided += 1,
            Some(Err(why)) => self.refusals[why as usize] += 1,
            None => {}
        }
    }

    fn add(&mut self, other: &Self) {
        let Self {
            resolve, dispatches, dry_barriers, dry_steps, live_barriers, live_serial_edges, live_steps, dry_sites, dry_kept, dry_elided,
            sole_unknown, refusals,
        } = other;
        self.resolve += resolve;
        self.dispatches += dispatches;
        self.dry_barriers += dry_barriers;
        self.dry_steps += dry_steps;
        self.live_barriers += live_barriers;
        self.live_serial_edges += live_serial_edges;
        self.live_steps += live_steps;
        self.dry_sites += dry_sites;
        self.dry_kept += dry_kept;
        self.dry_elided += dry_elided;
        self.sole_unknown += sole_unknown;
        for (sum, n) in self.refusals.iter_mut().zip(refusals) {
            *sum += n;
        }
    }
}

/// Native steps and barrier steps of a compute `plan` on a `concurrent`
/// encoder or not: `records(n)` native records of dispatch `n`; a
/// `WriteBuffer` step one per kept op, fenced from the one before it on a
/// concurrent encoder as the encoder loop does (`k != 0 && concurrent`); a
/// skin fill none. A serial plan's edges between its steps are
/// `live_serial_edges`.
pub(super) fn plan_counts(plan: &[ComputeStep], concurrent: bool, records: impl Fn(usize) -> u64) -> PlanCounts {
    let mut counts = PlanCounts::default();
    for step in plan {
        match *step {
            ComputeStep::Barrier => (counts.steps, counts.barriers) = (counts.steps + 1, counts.barriers + 1),
            ComputeStep::Dispatch(n) => counts.steps += records(n),
            ComputeStep::Translate(_) | ComputeStep::TranslateSite { .. } => counts.steps += 1,
            ComputeStep::WriteBuffer { first, end } => {
                let helpers = (end - first) as u64;
                let fences = if concurrent { helpers.saturating_sub(1) } else { 0 };
                (counts.steps, counts.barriers) = (counts.steps + helpers + fences, counts.barriers + fences);
            }
            ComputeStep::SkinFill(_) => {}
        }
    }
    counts.serial_edges = if concurrent { 0 } else { counts.steps.saturating_sub(1) };
    counts
}

/// [`plan_counts`] of one plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PlanCounts {
    pub(super) steps: u64,
    pub(super) barriers: u64,
    pub(super) serial_edges: u64,
}

/// How many heads `heads=` names apart.
const HEADS: usize = 4;

/// Encoders a `[vm-rt-resolve-scope]` line covers: taken (`chain`),
/// dry-planned or skipped (`shadow`). The first line comes at the first.
const WINDOW: u64 = 64;

/// One window of `[vm-rt-resolve-scope]`: reset by each line, so a line
/// reads as the frames it covers, not the run since its start.
#[derive(Debug, Default)]
struct Totals {
    /// Lines logged so far.
    lines: u64,
    /// `chain`: encoders taken by content, and kept-write joins taken.
    taken: u64,
    joins: u64,
    /// `shadow`: encoders dry-planned, joins `chain` would take where the
    /// live rule splits, and encoders with ray-resolve dispatches skipped.
    dry_encoders: u64,
    dry_joins: u64,
    skips: [u64; Skip::COUNT],
    /// `chain`: taken encoders a part kept serial ([`note_live_choice`]).
    write_parts_serial: u64,
    /// `shadow`: the parts of encoders with kept writes ([`census`]).
    census: PartCensus,
    heads: Vec<String>,
    sum: DryEncoder,
}

static TOTALS: std::sync::Mutex<Totals> = std::sync::Mutex::new(Totals {
    lines: 0, taken: 0, joins: 0, dry_encoders: 0, dry_joins: 0, skips: [0; Skip::COUNT], write_parts_serial: 0,
    census: PartCensus {
        write_encoders: 0, write_parts: 0, part_small: 0, part_noresolve: 0, part_single: 0, part_foreign: 0, part_dispatches: 0,
    },
    heads: Vec::new(), sum: zero(),
});

const fn zero() -> DryEncoder {
    DryEncoder {
        resolve: 0, dispatches: 0, dry_barriers: 0, dry_steps: 0, live_barriers: 0, live_serial_edges: 0, live_steps: 0,
        dry_sites: 0, dry_kept: 0, dry_elided: 0, sole_unknown: 0, refusals: [0; RtRefusal::COUNT],
    }
}

impl Totals {
    fn head(&mut self, head: &str) {
        if self.heads.len() < HEADS && !self.heads.iter().any(|seen| seen.eq_ignore_ascii_case(head)) {
            self.heads.push(head.to_ascii_lowercase());
        }
    }

    fn add(&mut self, head: &str, encoder: &DryEncoder) {
        self.dry_encoders += 1;
        self.head(head);
        self.sum.add(encoder);
    }

    fn encoders(&self) -> u64 {
        self.taken + self.dry_encoders + self.skips.iter().sum::<u64>()
    }

    /// The first encoder, then every [`WINDOW`].
    fn due(&self) -> bool {
        let encoders = self.encoders();
        encoders != 0 && (self.lines == 0 || encoders >= WINDOW)
    }

    fn line(&self) -> String {
        let s = &self.sum;
        let refusals: Vec<String> = RtRefusal::KEYS.iter().zip(s.refusals)
            .map(|(key, n)| format!("refusals_{}={n}", key.replace('_', ""))).collect();
        let skips: Vec<String> = Skip::KEYS.iter().zip(self.skips).map(|(key, n)| format!("skip_{key}={n}")).collect();
        let PartCensus { write_encoders, write_parts, part_small, part_noresolve, part_single, part_foreign, part_dispatches } = self.census;
        format!(
            "[vm-rt-resolve-scope] line={} encoders={} taken={} joins={} write_parts_serial={} dry_encoders={} dry_joins={} {} \
             write_encoders={write_encoders} write_parts={write_parts} part_small={part_small} part_noresolve={part_noresolve} \
             part_single={part_single} part_foreign={part_foreign} part_dispatches={part_dispatches} heads={} resolve={} dispatches={} \
             dry_steps={} live_steps={} dry_barriers={} live_barriers={} live_serial_edges={} dry_sites={} dry_kept={} dry_elided={} \
             sole_unknown={} {}",
            self.lines + 1, self.encoders(), self.taken, self.joins, self.write_parts_serial, self.dry_encoders, self.dry_joins,
            skips.join(" "), self.heads.join(","), s.resolve, s.dispatches, s.dry_steps, s.live_steps, s.dry_barriers, s.live_barriers,
            s.live_serial_edges, s.dry_sites, s.dry_kept, s.dry_elided, s.sole_unknown, refusals.join(" "),
        )
    }

    /// The line of this window when one is due, the window then reset.
    fn take_line(&mut self) -> Option<String> {
        if !self.due() {
            return None;
        }
        let line = self.line();
        *self = Self { lines: self.lines + 1, ..Self::default() };
        Some(line)
    }
}

/// Updates the window (and names `head`), logging its line when due.
fn note(update: impl FnOnce(&mut Totals), head: Option<&str>) {
    let mut totals = TOTALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    update(&mut totals);
    if let Some(head) = head {
        totals.head(head);
    }
    if let Some(line) = totals.take_line() {
        tracing::info!("{line}");
    }
}

/// Adds one encoder's dry plan (`shadow`) headed by `head`.
pub(super) fn note_dry(head: &str, encoder: &DryEncoder) {
    note(|totals| totals.add(head, encoder), None);
}

#[cfg(test)]
mod tests {
    use super::super::metal_submit_plan::{DispatchGrid, PARTICLE_HEAD, fill_compute_pass_plan};
    use super::*;

    const CHAIN: &str = "aab1b3c7d0e1f203";

    fn no(_: &str) -> bool {
        false
    }

    #[test]
    fn switch_parses() {
        assert_eq!(Mode::parse(None), Mode::Off);
        for off in ["", "0", "1", "on", "CHAIN", "Shadow"] {
            assert_eq!(Mode::parse(Some(off)), Mode::Off, "{off}");
        }
        assert_eq!(Mode::parse(Some(" chain ")), Mode::Chain);
        assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
        // `1` and `on` read as off, with a warning.
        for misread in ["1", " ON ", "true", "all"] {
            assert!(Mode::misread(Some(misread)), "{misread}");
        }
        for value in [None, Some("0"), Some("chain"), Some("shadow"), Some("")] {
            assert!(!Mode::misread(value), "{value:?}");
        }
        // The run's switch, as the host tests run it (unset, `chain`, `shadow`).
        let mode = Mode::parse(victory_flags::flag_var!("VICTORY_METAL_RT_RESOLVE_SCOPE").as_deref());
        assert_eq!(Mode::get(), mode);
        assert_eq!(id_round(), mode == Mode::Chain);
        let own = plan(EncoderScope { head: CHAIN, dry: None, sole: false, skip: None }, RtResolveBatch::get(), false);
        if mode == Mode::Off {
            assert_eq!(plan_env(CHAIN, || unreachable!("off counts nothing"), || unreachable!(), false), own);
        }
    }

    #[test]
    fn chain_takes_encoders_by_their_ray_resolve_dispatches_alone() {
        let resolves = |n: usize, others: usize| move || resolve_count((0..n).map(|_| true).chain((0..others).map(|_| false)));
        fn own(head: &str) -> EncoderScope<'_> { EncoderScope { head, dry: None, sole: false, skip: None } }
        let taken = EncoderScope { head: RT_RESOLVE_BATCH_HEAD, dry: None, sole: true, skip: None };
        assert_eq!(decide(Mode::Chain, CHAIN, resolves(MIN_RESOLVE, 0), || false), taken);
        assert_eq!(decide(Mode::Chain, CHAIN, resolves(500, 300), || false), taken);
        // Below `K`, or many dispatches of which few resolve: its own head.
        assert_eq!(decide(Mode::Chain, CHAIN, resolves(MIN_RESOLVE - 1, 0), || false), own(CHAIN));
        assert_eq!(decide(Mode::Chain, CHAIN, resolves(3, 500), || false), own(CHAIN));
        // No ray-resolve dispatch: untouched, never asked of its own scope.
        for head in [PARTICLE_HEAD, "91b10a73aaaaaaaa", CHAIN] {
            for mode in [Mode::Chain, Mode::Shadow] {
                assert_eq!(decide(mode, head, resolves(0, 250), || unreachable!()), own(head), "{mode:?} {head}");
            }
        }
        // An encoder another hazard scope orders keeps its own plan (R1
        // review P2-2: a particle run that took a chain part).
        assert_eq!(decide(Mode::Chain, PARTICLE_HEAD, resolves(500, 0), || true), own(PARTICLE_HEAD));
        // The RT head keeps its scope whatever it holds, never counted; under
        // `chain` it requires sole backing as every encoder of the scope does.
        for mode in [Mode::Off, Mode::Shadow, Mode::Chain] {
            let head = RT_RESOLVE_BATCH_HEAD.to_ascii_uppercase();
            assert_eq!(decide(mode, &head, || unreachable!(), || unreachable!()), EncoderScope { sole: mode == Mode::Chain, ..own(&head) });
        }
        // `shadow` keeps the live head, names `chain`'s, and says why not.
        assert_eq!(decide(Mode::Shadow, CHAIN, resolves(500, 0), || false), EncoderScope { dry: Some(RT_RESOLVE_BATCH_HEAD), ..own(CHAIN) });
        assert_eq!(decide(Mode::Shadow, CHAIN, resolves(3, 0), || false), EncoderScope { skip: Some(Skip::Small), ..own(CHAIN) });
        assert_eq!(decide(Mode::Shadow, CHAIN, resolves(500, 0), || true), EncoderScope { skip: Some(Skip::Hazards), ..own(CHAIN) });
        assert_eq!(decide(Mode::Off, CHAIN, || unreachable!(), || unreachable!()), own(CHAIN));
    }

    /// The one value the encoder loop takes (R1 review P2-1): the chooser's
    /// and waves' head, the RT listing of the wave and the hoist guard, sole
    /// backing, the dry head.
    #[test]
    fn the_encoder_plan_is_one_decision() {
        let taken = decide(Mode::Chain, CHAIN, || 500, || false);
        assert_eq!(plan(taken, RtResolveBatch::On, false), EncoderPlan {
            head: RT_RESOLVE_BATCH_HEAD, rt_wave: true, rt_hoist: true, sole: true, taken: true, dry: None,
        });
        // Without `VICTORY_METAL_RT_RESOLVE_BATCH=1` the RT wave lists nothing.
        for batch in [RtResolveBatch::Off, RtResolveBatch::Shadow] {
            assert_eq!(plan(taken, batch, false), EncoderPlan {
                head: RT_RESOLVE_BATCH_HEAD, rt_wave: false, rt_hoist: false, sole: true, taken: true, dry: None,
            });
        }
        // Off it is the base's: own head, its own sole rule, no RT listing.
        for own_sole in [false, true] {
            let own = decide(Mode::Off, CHAIN, || unreachable!(), || unreachable!());
            assert_eq!(plan(own, RtResolveBatch::On, own_sole), EncoderPlan {
                head: CHAIN, rt_wave: false, rt_hoist: false, sole: own_sole, taken: false, dry: None,
            });
        }
        let rt = decide(Mode::Off, RT_RESOLVE_BATCH_HEAD, || unreachable!(), || unreachable!());
        assert_eq!(plan(rt, RtResolveBatch::On, false), EncoderPlan {
            head: RT_RESOLVE_BATCH_HEAD, rt_wave: true, rt_hoist: true, sole: false, taken: false, dry: None,
        });
        // Under `chain` the RT head's own encoder is taken as well.
        let rt = decide(Mode::Chain, RT_RESOLVE_BATCH_HEAD, || unreachable!(), || unreachable!());
        assert!(plan(rt, RtResolveBatch::On, false).taken);
        let shadow = decide(Mode::Shadow, CHAIN, || 500, || false);
        assert_eq!(plan(shadow, RtResolveBatch::On, false), EncoderPlan {
            head: CHAIN, rt_wave: false, rt_hoist: false, sole: false, taken: false, dry: Some(RT_RESOLVE_BATCH_HEAD),
        });
        assert!(rt_takes(RtResolveBatch::Shadow, RT_RESOLVE_BATCH_HEAD, true) && !rt_takes(RtResolveBatch::Shadow, RT_RESOLVE_BATCH_HEAD, false));
        assert!(!rt_takes(RtResolveBatch::On, CHAIN, false) && !rt_takes(RtResolveBatch::Off, RT_RESOLVE_BATCH_HEAD, true));
    }

    #[test]
    fn the_dry_gate_names_why_not() {
        let rt = Some(RT_RESOLVE_BATCH_HEAD);
        assert_eq!(dry_gate(rt, false, true, || Ok(ConcurrentCs::Hazards)), Ok(rt));
        assert_eq!(dry_gate(rt, true, true, || unreachable!()), Err(Skip::Hazards));
        // Only a part that would not join is a write skip (U1).
        assert_eq!(dry_gate(rt, false, true, || Err(SerialCs::WriteParts)), Err(Skip::Write));
        for other in [Ok(ConcurrentCs::Markers), Err(SerialCs::NotOnly), Err(SerialCs::Off), Err(SerialCs::Single)] {
            assert_eq!(dry_gate(rt, false, true, || other), Err(Skip::Batch), "{other:?}");
        }
        assert_eq!(dry_gate(None, true, true, || unreachable!()), Ok(None));
    }

    /// Loopy R1 SPEC §5.2.4 / §5.5.6: the dry wave lists ray-resolve
    /// dispatches whenever `VICTORY_METAL_RT_RESOLVE_BATCH` is not off, the
    /// live `chain` wave only under `1`; any other value plans nothing dry.
    #[test]
    fn no_dry_plan_unless_the_batch_switch_is_on() {
        let rt = Some(RT_RESOLVE_BATCH_HEAD);
        assert_eq!(dry_gate(rt, false, false, || unreachable!("asked under `shadow` batching")), Err(Skip::Batch));
        assert_eq!(dry_gate(None, false, false, || unreachable!()), Ok(None));
        // The wave a dry plan would build does list them: the pin is needed.
        assert!(rt_takes(RtResolveBatch::Shadow, RT_RESOLVE_BATCH_HEAD, true));
        assert!(!rt_takes(RtResolveBatch::Shadow, RT_RESOLVE_BATCH_HEAD, false));
    }

    /// R1 review P1-1: IdRound keys on the title's argument resource, and an
    /// unknown one batches with none.
    #[test]
    fn rounds_key_on_the_argument_resource() {
        assert_eq!(round_key(false, 0x4000_0000), 0);
        assert_eq!(round_key(false, 0), 0);
        assert_eq!(round_key(true, 0x4000_0000), 0x4000_0000);
        assert_eq!(round_key(true, 0), ROUND_UNKNOWN);
        assert_eq!(round_key(true, ROUND_UNKNOWN), ROUND_UNKNOWN);
    }

    #[test]
    fn the_queue_list_edge_sees_the_scope() {
        assert!(may_head_concurrent(Mode::Off, true, || unreachable!()));
        assert!(!may_head_concurrent(Mode::Off, false, || unreachable!()));
        assert!(!may_head_concurrent(Mode::Shadow, false, || unreachable!()));
        assert!(may_head_concurrent(Mode::Chain, false, || true));
        assert!(!may_head_concurrent(Mode::Chain, false, || false));
    }

    /// Resy's audit §2: `11eeb27c` (15 dispatches), a title value write,
    /// then the chain (`aab1b3c7`, 500). Off, the write splits them into two
    /// encoders (the RT head is ordered by hazards, the chain serial); under
    /// `chain` both sides take the RT scope and join into one hazard-ordered
    /// encoder.
    #[test]
    fn chain_joins_the_rt_head_and_the_chain_across_a_title_write() {
        let config = ConcurrentCsConfig::rt_cull_for_tests();
        let join = |a: &str, b: &str| config.joins_across_write_as_live(a, b);
        let ops: Vec<PartOp> = std::iter::repeat_n(PartOp::Dispatch { resolve: true }, 15)
            .chain([PartOp::Through, PartOp::Kept, PartOp::Through])
            .chain(std::iter::repeat_n(PartOp::Dispatch { resolve: true }, 500))
            .chain([PartOp::End, PartOp::Dispatch { resolve: true }])
            .collect();
        let (head, next) = ((RT_RESOLVE_BATCH_HEAD, part_resolves(ops.iter().copied())), (CHAIN, part_resolves(ops[16..].iter().copied())));
        assert_eq!((head.1, next.1), (15, 500));
        assert_eq!(joins(Mode::Off, join, no, head, next), Join { live: false, dry: false });
        assert_eq!(joins(Mode::Shadow, join, no, head, next), Join { live: false, dry: true });
        assert_eq!(joins(Mode::Chain, join, no, head, next), Join { live: true, dry: false });
        // A chain too short to be taken keeps the base split.
        assert_eq!(joins(Mode::Chain, join, no, head, (CHAIN, MIN_RESOLVE - 1)), Join { live: false, dry: false });
        // The joined encoder: one hazard-ordered encoder under `chain`, its
        // parts asked as the join asked them; off, its parts disagree.
        let parts = vec![(15, RT_RESOLVE_BATCH_HEAD), (500, CHAIN)];
        let resolves = || parts_resolves(ops[..ops.len() - 2].iter().copied());
        assert_eq!(resolves(), [15, 500]);
        let scoped = |mode| scope_parts(mode, false, parts.clone(), resolves, no).parts;
        assert!(config.hazards_shadow_across_writes(RT_RESOLVE_BATCH_HEAD, scoped(Mode::Chain)));
        let each_hazards = |mode| scoped(mode).into_iter().all(|(count, head)| config.hazards_shadow(count, head));
        assert!(each_hazards(Mode::Chain));
        assert!(!each_hazards(Mode::Off) && !each_hazards(Mode::Shadow));
    }

    /// R1 review control: a run headed by a chain part joins a later chain
    /// part across a kept write (both sides take the RT scope).
    #[test]
    fn control_two_chain_parts_join() {
        let config = ConcurrentCsConfig::rt_cull_for_tests();
        let join = |a: &str, b: &str| config.joins_across_write_as_live(a, b);
        assert_eq!(joins(Mode::Chain, join, no, (CHAIN, 500), ("0123456789abcdef", MIN_RESOLVE)), Join { live: true, dry: false });
        // Where the live rule joins already, `shadow` counts no would-be join.
        assert_eq!(joins(Mode::Shadow, |_, _| true, no, (CHAIN, 500), ("0123456789abcdef", MIN_RESOLVE)), Join { live: true, dry: false });
    }

    /// R1 review P2-2: only two RT-scoped sides join by their scope. A
    /// particle run never takes a chain part, and a hop head's part (its
    /// own hazard scope) splits from another head's run as in the base.
    #[test]
    fn only_the_encoder_loop_counts_joins() {
        let (live, dry) = (Join { live: true, dry: false }, Join { live: false, dry: true });
        assert_eq!(join_counts(Mode::Chain, live, true), (1, 0));
        assert_eq!(join_counts(Mode::Shadow, dry, true), (0, 1));
        // `shadow`'s live joins are the base's, not counted.
        assert_eq!(join_counts(Mode::Shadow, live, true), (0, 0));
        // The E5 prescan's ask (R1 review P3: no doubled `dry_joins` under E5 V2).
        for mode in [Mode::Chain, Mode::Shadow] {
            assert_eq!(join_counts(mode, live, false), (0, 0));
            assert_eq!(join_counts(mode, dry, false), (0, 0));
        }
    }

    #[test]
    fn chain_joins_no_other_hazard_scope() {
        let config = ConcurrentCsConfig::rt_cull_for_tests();
        let join = |a: &str, b: &str| config.joins_across_write_as_live(a, b);
        for mode in [Mode::Off, Mode::Shadow, Mode::Chain] {
            assert_eq!(joins(mode, join, no, (PARTICLE_HEAD, 0), (CHAIN, 500)), Join { live: false, dry: false }, "{mode:?}");
        }
        // A head that another scope orders (`own_hazards`) is never re-scoped.
        const HOP: &str = "b7de1a805fbbac3c";
        let hop = |head: &str| head == HOP;
        let splits = |a: &str, b: &str| a == b;
        assert_eq!(joins(Mode::Chain, splits, hop, (CHAIN, 500), (HOP, MIN_RESOLVE)), Join { live: false, dry: false });
        assert_eq!(joins(Mode::Chain, splits, hop, (HOP, 500), (CHAIN, 500)), Join { live: false, dry: false });
        assert_eq!(scope_parts(Mode::Chain, false, vec![(500, HOP), (500, CHAIN)], || vec![500, 500], hop).parts, [(500, HOP), (500, RT_RESOLVE_BATCH_HEAD)]);
    }

    #[test]
    fn parts_follow_kept_writes() {
        use PartOp::{Dispatch, End, Kept, Through};
        let (r, d) = (Dispatch { resolve: true }, Dispatch { resolve: false });
        assert_eq!(part_resolves([Kept, Through, r, d, r, Through, r, Kept, r]), 3);
        assert_eq!(part_resolves([r, r, End, r]), 2);
        assert_eq!(part_resolves([Kept, End, r]), 0);
        assert_eq!(parts_resolves([Kept, r, d, Kept, d, Kept, Kept, r, End, r]), [1, 0, 2]);
        let parts = vec![(3, CHAIN), (20, CHAIN)];
        // An encoder `chain` did not take: each part by its own resolves.
        assert_eq!(scope_parts(Mode::Chain, false, parts.clone(), || vec![3, 20], no), ScopedParts {
            parts: vec![(3, CHAIN), (20, RT_RESOLVE_BATCH_HEAD)], single: false,
        });
        for mode in [Mode::Off, Mode::Shadow] {
            for taken in [false, true] {
                assert_eq!(scope_parts(mode, taken, parts.clone(), || unreachable!(), no), ScopedParts { parts: parts.clone(), single: false });
            }
        }
    }

    /// A head the live chooser keeps off hazards on its own (as `aab1b3c7`
    /// in the run): [`ConcurrentCsConfig::all_for_tests`] orders every other
    /// head, the RT head too, by hazards and this one by markers.
    const SERIAL: &str = "6a04b371a8e26853";
    /// A head no scope names, and one another hazard scope takes.
    const OTHER: &str = "0123456789abcdef";
    const HOP: &str = "b7de1a805fbbac3c";

    fn hop(head: &str) -> bool {
        head == HOP
    }

    /// One op of an encoder: a dispatch (head, ray-resolve), a kept write,
    /// a title barrier.
    #[derive(Clone, Copy)]
    enum Op {
        D(&'static str, bool),
        W,
        B,
    }

    fn run(head: &'static str, n: usize, resolve: bool) -> impl Iterator<Item = Op> {
        std::iter::repeat_n(Op::D(head, resolve), n)
    }

    /// An encoder of `ops` as the encoder loop sees it.
    struct Encoder {
        head: &'static str,
        resolve: usize,
        encoded: usize,
        writes: Option<Vec<(usize, &'static str)>>,
        resolves: Vec<usize>,
        grids: Vec<DispatchGrid>,
    }

    fn encoder(ops: impl IntoIterator<Item = Op>) -> Encoder {
        let ops: Vec<Op> = ops.into_iter().collect();
        let part_ops = || ops.iter().map(|op| match *op {
            Op::D(_, resolve) => PartOp::Dispatch { resolve },
            Op::W => PartOp::Kept,
            Op::B => PartOp::Through,
        });
        let mut parts = Vec::new();
        let mut part: Option<(usize, &'static str)> = None;
        for op in &ops {
            match *op {
                Op::D(head, _) => part.get_or_insert((0, head)).0 += 1,
                Op::W => parts.extend(part.take()),
                Op::B => {}
            }
        }
        parts.extend(part);
        let kept = ops.iter().any(|op| matches!(op, Op::W));
        Encoder {
            head: parts[0].1,
            resolve: resolve_count(ops.iter().map(|op| matches!(op, Op::D(_, true)))),
            encoded: parts.iter().map(|(count, _)| count).sum(),
            writes: kept.then_some(parts),
            resolves: parts_resolves(part_ops()),
            grids: ops.iter().enumerate().map(|(at, op)| match op {
                Op::D(..) => DispatchGrid::Direct,
                Op::W => DispatchGrid::WriteBuffer(at),
                Op::B => DispatchGrid::Barrier,
            }).collect(),
        }
    }

    impl Encoder {
        fn plan(&self, mode: Mode, own_hazards: fn(&str) -> bool) -> EncoderPlan<'static> {
            plan(decide(mode, self.head, || self.resolve, || own_hazards(self.head)), RtResolveBatch::On, false)
        }

        /// The live chooser of the encoder under `mode`.
        fn live(&self, mode: Mode, own_hazards: fn(&str) -> bool) -> Result<ConcurrentCs, SerialCs> {
            let plan = self.plan(mode, own_hazards);
            choose_live(&ConcurrentCsConfig::all_for_tests(), mode, plan.head, plan.taken, self.encoded, self.writes.clone(),
                || self.resolves.clone(), own_hazards)
        }

        /// `shadow`'s dry gate of the encoder with `batch_on`.
        fn dry(&self, batch_on: bool, own_hazards: fn(&str) -> bool) -> Result<Option<&'static str>, Skip> {
            let plan = self.plan(Mode::Shadow, own_hazards);
            let live_hazards = ConcurrentCs::hoists(self.live(Mode::Shadow, own_hazards));
            dry_gate(plan.dry, live_hazards, batch_on, || {
                choose_dry(&ConcurrentCsConfig::all_for_tests(), self.encoded, self.writes.clone(), || self.resolves.clone(), own_hazards)
            })
        }

        /// [`plan_counts`] of the plan of a `concurrent` encoder.
        fn counts(&self, concurrent: bool) -> PlanCounts {
            let mut plan = Vec::new();
            fill_compute_pass_plan(self.grids.iter().copied(), concurrent, concurrent, &mut plan);
            plan_counts(&plan, concurrent, |_| 1)
        }
    }

    /// Resy spec §5.3 / Loopy §5.5.1 (mutant: the per-part `MIN_RESOLVE`
    /// back): a taken encoder with kept writes, its parts of 20, 3, no and
    /// 10 ray-resolve dispatches (one a single dispatch of a third head), is
    /// one hazard-ordered encoder under `chain`; off it stays serial.
    #[test]
    fn a_taken_encoder_with_kept_writes_is_ordered_by_hazards() {
        let e = encoder(run(SERIAL, 20, true).chain([Op::W]).chain(run(SERIAL, 3, true)).chain([Op::W, Op::D(OTHER, false), Op::W])
            .chain(run(SERIAL, 10, true)));
        assert_eq!((e.resolve, e.encoded, e.resolves.as_slice()), (33, 34, &[20, 3, 0, 10][..]));
        assert!(e.plan(Mode::Chain, no).taken);
        assert_eq!(e.live(Mode::Chain, no), Ok(ConcurrentCs::Hazards));
        assert_eq!(scope_parts(Mode::Chain, true, e.writes.clone().unwrap(), || unreachable!("no part threshold"), no), ScopedParts {
            parts: vec![(20, RT_RESOLVE_BATCH_HEAD), (3, RT_RESOLVE_BATCH_HEAD), (1, RT_RESOLVE_BATCH_HEAD), (10, RT_RESOLVE_BATCH_HEAD)],
            single: true,
        });
        let base = ConcurrentCsConfig::all_for_tests().choose_across_writes(e.encoded, e.head, e.writes.clone().unwrap());
        assert_eq!(base, Err(SerialCs::WriteParts));
        for mode in [Mode::Off, Mode::Shadow] {
            assert_eq!(e.live(mode, no), base, "{mode:?}");
        }
    }

    /// Loopy §5.5.2 (mutant: inherit for a part another scope takes): a
    /// part headed by another hazard scope keeps its head, its decision the
    /// base's; a single dispatch of it joins the taken encoder (§5.2.2).
    #[test]
    fn a_part_of_another_scope_keeps_its_head() {
        let parts = vec![(20, SERIAL), (2, HOP), (1, HOP), (1, OTHER)];
        assert_eq!(scope_parts(Mode::Chain, true, parts.clone(), || unreachable!(), hop), ScopedParts {
            parts: vec![(20, RT_RESOLVE_BATCH_HEAD), (2, HOP), (1, HOP), (1, RT_RESOLVE_BATCH_HEAD)], single: true,
        });
        let e = encoder(run(SERIAL, 20, true).chain([Op::W]).chain(run(HOP, 2, true)).chain([Op::W, Op::D(HOP, false)]));
        assert_eq!(e.live(Mode::Chain, hop), Ok(ConcurrentCs::Hazards));
        // The part's own chooser is the base's for that part.
        let config = ConcurrentCsConfig::all_for_tests();
        assert_eq!(config.choose(2, HOP), Ok(ConcurrentCs::Hazards));
    }

    /// Loopy §5.5.3 (mutant: a one-dispatch part joins without `taken`): an
    /// encoder headed by another hazard scope with a single-dispatch part
    /// stays `WriteParts` in every mode, as in the base.
    #[test]
    fn a_single_part_joins_only_a_taken_encoder() {
        let e = encoder(run(HOP, 2, true).chain([Op::W, Op::D(HOP, true)]));
        for mode in [Mode::Off, Mode::Shadow, Mode::Chain] {
            assert!(!e.plan(mode, hop).taken, "{mode:?}");
            assert_eq!(e.live(mode, hop), Err(SerialCs::WriteParts), "{mode:?}");
        }
        // Below `K` the chain keeps its base split into parts (Resy §5.3).
        let small = encoder(run(SERIAL, 10, true).chain([Op::W, Op::D(OTHER, false), Op::W]).chain(run(SERIAL, 5, true)));
        assert_eq!(small.resolve, MIN_RESOLVE - 1);
        for mode in [Mode::Off, Mode::Shadow, Mode::Chain] {
            assert!(!small.plan(mode, no).taken);
            assert_eq!(small.live(mode, no), Err(SerialCs::WriteParts), "{mode:?}");
        }
    }

    /// Loopy §5.5.5 (mutant `SolePerPart`): sole backing is the taken
    /// encoder's, whatever heads its parts have; no part asks its own.
    #[test]
    fn a_taken_encoder_is_sole_whatever_its_parts() {
        for (head, own_hazards) in [(SERIAL, no as fn(&str) -> bool), (OTHER, no), (RT_RESOLVE_BATCH_HEAD, hop)] {
            let e = encoder(run(head, 20, true).chain([Op::W]).chain(run(HOP, 2, true)).chain([Op::W, Op::D(PARTICLE_HEAD, false)]));
            let plan = e.plan(Mode::Chain, own_hazards);
            assert!(plan.taken && plan.sole, "{head}");
            // The base's sole rule of no head asks for it here.
            for batch in [RtResolveBatch::Off, RtResolveBatch::Shadow, RtResolveBatch::On] {
                let scope = decide(Mode::Chain, head, || e.resolve, || own_hazards(head));
                assert!(super::plan(scope, batch, false).sole, "{head} {batch:?}");
            }
        }
        // Off, `shadow`, or not taken: the own rule alone.
        for mode in [Mode::Off, Mode::Shadow] {
            assert!(!encoder(run(SERIAL, 20, true)).plan(mode, no).sole);
        }
    }

    /// Loopy §5.5.7 (I7, `DrySkipWrite`, `DryPerPartK`): `shadow`'s dry
    /// plan of an encoder `chain` takes by content is `chain`'s live plan:
    /// planned exactly when `chain` orders it by hazards, with the same
    /// steps and barriers (kept writes' fences included). With
    /// `VICTORY_METAL_RT_RESOLVE_BATCH` not `1` nothing is planned dry.
    #[test]
    fn the_dry_plan_is_the_chain_plan() {
        let table: Vec<(&str, Encoder, fn(&str) -> bool)> = vec![
            ("no writes", encoder(run(SERIAL, 20, true).chain([Op::B]).chain(run(OTHER, 4, false))), no),
            ("parts 20 3 1 10", encoder(run(SERIAL, 20, true).chain([Op::W]).chain(run(SERIAL, 3, true))
                .chain([Op::W, Op::D(OTHER, false), Op::W]).chain(run(SERIAL, 10, true))), no),
            ("writes back to back", encoder(run(SERIAL, 16, true).chain([Op::W, Op::W, Op::B, Op::W]).chain(run(SERIAL, 2, false))), no),
            ("barriers in parts", encoder(run(SERIAL, 8, true).chain([Op::B]).chain(run(SERIAL, 8, true)).chain([Op::W, Op::B])
                .chain(run(OTHER, 1, false))), no),
            ("another scope's part", encoder(run(SERIAL, 20, true).chain([Op::W]).chain(run(HOP, 2, true))), hop),
            ("another scope's single part", encoder(run(SERIAL, 20, true).chain([Op::W, Op::D(HOP, false)])), hop),
            ("too few", encoder(run(SERIAL, 15, true).chain([Op::W]).chain(run(OTHER, 1, false))), no),
            ("another scope's encoder", encoder(run(HOP, 20, true).chain([Op::W]).chain(run(SERIAL, 2, true))), hop),
        ];
        let mut planned = 0;
        for (name, e, own_hazards) in &table {
            let chain = e.live(Mode::Chain, *own_hazards);
            let by_content = e.plan(Mode::Chain, *own_hazards).taken;
            match e.dry(true, *own_hazards) {
                Ok(Some(head)) => {
                    assert!(by_content && head == RT_RESOLVE_BATCH_HEAD, "{name}");
                    assert_eq!(chain, Ok(ConcurrentCs::Hazards), "{name}: planned dry, serial under `chain`");
                    assert_eq!(e.counts(true), e.counts(chain.is_ok()), "{name}");
                    planned += 1;
                }
                skip => assert!(!(by_content && ConcurrentCs::hoists(chain)), "{name}: {skip:?} where `chain` orders it by hazards"),
            }
            assert!(matches!(e.dry(false, *own_hazards), Err(Skip::Batch) | Ok(None)), "{name}");
        }
        assert_eq!(planned, 6);
        // A taken encoder's kept writes are fenced on both sides, each kept op
        // one native step, consecutive ones fenced apart:
        // 16 dispatches | B | W W (B between) | B | W | B | 2 dispatches.
        let e = &table[2].1;
        assert_eq!(e.counts(true), PlanCounts { steps: 25, barriers: 4, serial_edges: 0 });
        // Serial: no barrier step, 21 native steps in order.
        assert_eq!(e.counts(false), PlanCounts { steps: 21, barriers: 0, serial_edges: 20 });
    }

    /// Loopy R1 SPEC §3: the shadow pass collects anew unless it lists as the
    /// live encoder did, `rt` above all (a guard fed `add` for `add_rt`
    /// hoists a translation past a second mapping's store).
    #[test]
    fn shadow_pass_shares_the_memo_only_when_it_lists_alike() {
        let live = (false, false, false);
        assert!(shares_memo(live, live));
        for pass in [(true, false, false), (false, true, false), (false, false, true)] {
            assert!(!shares_memo(pass, live) && !shares_memo(live, pass), "{pass:?}");
        }
    }

    #[test]
    fn the_hoist_guard_lists_resolves_as_the_wave_does() {
        for rt in [false, true] {
            assert_eq!(listing(rt), RtListing { wave: rt, hoist: rt });
        }
    }

    /// Every field of one window, `dry_joins` and `sole_unknown` summed; the
    /// line resets the window (R1 review P2-3, P2-4).
    #[test]
    fn shadow_line_names_every_field_and_resets_its_window() {
        let mut totals = Totals::default();
        let mut encoder = DryEncoder {
            resolve: 500, dispatches: 512, dry_steps: 700, live_barriers: 2, live_serial_edges: 9, live_steps: 824, dry_sites: 3, dry_kept: 1, sole_unknown: 2,
            ..DryEncoder::default()
        };
        encoder.decision(true, Some(Err(RtRefusal::Unbacked)));
        encoder.decision(false, Some(Ok(())));
        encoder.decision(true, Some(Err(RtRefusal::NotBin)));
        encoder.decision(false, None);
        totals.add(CHAIN, &encoder);
        totals.add(&CHAIN.to_ascii_uppercase(), &DryEncoder { sole_unknown: 3, refusals: { let mut r = [0; RtRefusal::COUNT]; r[RtRefusal::Round as usize] = 4; r }, ..DryEncoder::default() });
        totals.dry_joins = 3;
        totals.taken = 5;
        totals.joins = 6;
        totals.skips[Skip::Batch as usize] = 7;
        totals.write_parts_serial = 1;
        totals.census.add(&census(&[(20, CHAIN), (1, "91b10a73aaaaaaaa"), (0, CHAIN), (3, RT_RESOLVE_BATCH_HEAD), (2, CHAIN)], &[20, 0, 1, 3, 0],
            // The RT head is hazard-ordered by its own scope under `RT_RESOLVE_BATCH=1`: not foreign.
            |head| head == "91b10a73aaaaaaaa" || head == RT_RESOLVE_BATCH_HEAD));
        assert!(totals.due());
        assert_eq!(
            totals.take_line().as_deref(),
            Some("[vm-rt-resolve-scope] line=1 encoders=14 taken=5 joins=6 write_parts_serial=1 dry_encoders=2 dry_joins=3 skip_small=0 \
             skip_hazards=0 skip_write=0 skip_batch=7 write_encoders=1 write_parts=4 part_small=1 part_noresolve=2 part_single=1 \
             part_foreign=1 part_dispatches=26 heads=aab1b3c7d0e1f203 resolve=500 dispatches=512 dry_steps=702 live_steps=824 \
             dry_barriers=2 live_barriers=2 live_serial_edges=9 dry_sites=3 dry_kept=1 dry_elided=1 sole_unknown=5 refusals_unqualified=0 refusals_notbin=1 \
             refusals_unbacked=1 refusals_reason=0 refusals_identity=0 refusals_before=0 refusals_pair=0 refusals_narrowed=0 \
             refusals_round=4"),
        );
        // The next window starts empty and logs after `WINDOW` encoders.
        assert_eq!((totals.lines, totals.encoders(), totals.dry_joins, totals.sum), (1, 0, 0, DryEncoder::default()));
        assert_eq!((totals.write_parts_serial, totals.census), (0, PartCensus::default()));
        for _ in 1..WINDOW {
            totals.skips[Skip::Small as usize] += 1;
            assert!(totals.take_line().is_none());
        }
        totals.taken += 1;
        assert!(totals.take_line().is_some_and(|line| line.starts_with("[vm-rt-resolve-scope] line=2 encoders=64 taken=1 ")));
    }
}
