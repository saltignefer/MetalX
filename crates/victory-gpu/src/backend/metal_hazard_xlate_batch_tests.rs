//! G2 (`VICTORY_METAL_HAZARD_XLATE_BATCH`): the dry plan, the batched plan
//! and the live fallback on the production `HazardWave` and
//! `fill_compute_pass_plan`, against an oracle of Loopy's invariants X1
//! (a translation reads its arguments after every earlier write of them and
//! before every later one) and X2 (a barrier between a dispatch's last
//! translation and the dispatch). The encoder loop is simulated as
//! `metal_render` wires it ([`encode`]); `wiring_*` pin that wiring in the
//! source. Each SPEC §3 mutant M1..M10, H1..H3 is named where a test kills it.

use proptest::prelude::*;

use super::super::metal_ccs_hazards::{Backing, DispatchAccess, HazardWave, Unknown, WaveDecision};
use super::super::metal_ccs_summary::BindingAccess;
use super::super::metal_submit_plan::{ComputeStep, DispatchGrid, GpuRange, fill_compute_pass_plan};
use super::*;

/// A title region: 0x40 bytes at `0x10_000 + 0x100 · r` (the same Metal address).
fn at(region: u8) -> u64 {
    0x10_000 + 0x100 * u64::from(region)
}

const SHADER: &str = "0123456789abcdef";

/// One title dispatch of a test encoder.
#[derive(Clone, Debug, Default)]
struct D {
    /// An indirect dispatch whose arguments are translated, at this region.
    args: Option<u8>,
    /// Its count buffer region.
    count: Option<u8>,
    /// Native records (an indirect dispatch's `max_count`).
    records: usize,
    reads: Vec<u8>,
    writes: Vec<u8>,
    unknown: bool,
    /// It reads, writes a texture (one, which the collector names by none).
    tex_read: bool,
    tex_write: bool,
    ambient: bool,
    /// Its ambient replacement kernels append nothing: the live loop adds
    /// no fence and leaves its wave (the dry plan clears its own).
    helper_empty: bool,
    /// What the dry plan collects instead (a drifted memo or cache, SPEC
    /// `Dev`): `None` collects as live.
    dry: Option<Box<D>>,
}

impl D {
    fn grid() -> Self {
        Self { records: 1, ..Self::default() }
    }

    fn indirect(args: u8) -> Self {
        Self { args: Some(args), records: 1, ..Self::default() }
    }

    fn writes(mut self, regions: &[u8]) -> Self {
        self.writes.extend_from_slice(regions);
        self
    }

    fn reads(mut self, regions: &[u8]) -> Self {
        self.reads.extend_from_slice(regions);
        self
    }

    fn tex_read(mut self) -> Self {
        self.tex_read = true;
        self
    }

    fn tex_write(mut self) -> Self {
        self.tex_write = true;
        self
    }

    fn unknown(mut self) -> Self {
        self.unknown = true;
        self
    }

    fn records(mut self, records: usize) -> Self {
        self.records = records;
        self
    }

    fn dry(mut self, dry: D) -> Self {
        self.dry = Some(Box::new(dry));
        self
    }

    /// The access the collector lists: reads, writes, and the argument and
    /// count bytes as `DispatchAccess::indirect` reads them.
    fn access(&self) -> DispatchAccess {
        let mut access = DispatchAccess::default();
        for &region in &self.reads {
            access.test_push(at(region), 0x40, at(region), 0x40, false, false);
        }
        for &region in &self.writes {
            access.test_push(at(region), 0x40, at(region), 0x40, true, false);
        }
        for &region in self.args.iter().chain(&self.count) {
            access.test_push(at(region), 0x40, at(region), 0x40, false, true);
        }
        if self.tex_read {
            access.texture(None, &BindingAccess::Read);
        }
        if self.tex_write {
            access.texture(Some(None), &BindingAccess::Write);
        }
        if self.unknown {
            access.mark(Unknown::NoSummary);
        }
        access
    }

    /// Whether it may write `region` (an unknown dispatch writes anything).
    fn may_write(&self, region: u8) -> bool {
        self.unknown || self.writes.contains(&region)
    }
}

/// One op of a test encoder.
#[derive(Clone, Debug)]
enum Op {
    D(D),
    /// A title UAV barrier.
    Barrier,
    /// A kept value write (`WriteBuffer`) into these regions.
    Write(Vec<u8>),
    /// A skin fill (writes nothing the dispatches name).
    Skin,
}

/// A test encoder: its ops, dispatch `n` of which is `dispatches[n]`.
struct Enc {
    ops: Vec<Op>,
    dispatches: Vec<D>,
    /// Op index of each dispatch.
    op_of: Vec<usize>,
}

impl Enc {
    fn new(ops: Vec<Op>) -> Self {
        let mut dispatches = Vec::new();
        let mut op_of = Vec::new();
        for (index, op) in ops.iter().enumerate() {
            if let Op::D(d) = op {
                dispatches.push(d.clone());
                op_of.push(index);
            }
        }
        Self { ops, dispatches, op_of }
    }

    fn grids(&self) -> Vec<DispatchGrid> {
        self.ops.iter().enumerate().map(|(index, op)| match op {
            Op::D(d) if d.args.is_some() => DispatchGrid::Indirect,
            Op::D(_) => DispatchGrid::Direct,
            Op::Barrier => DispatchGrid::Barrier,
            Op::Write(_) => DispatchGrid::WriteBuffer(index),
            Op::Skin => DispatchGrid::SkinFill(index),
        }).collect()
    }

    /// The plan off encodes (`fill_title_pass_plan` of a hazard-ordered encoder).
    fn base_plan(&self) -> Vec<ComputeStep> {
        let mut plan = Vec::new();
        fill_compute_pass_plan(self.grids(), true, true, &mut plan);
        plan
    }

    /// The dry plan's steps, as `hazard_xlate_plan` makes them.
    fn stripped_plan(&self) -> Vec<ComputeStep> {
        let mut plan = Vec::new();
        fill_compute_pass_plan(self.grids().into_iter().map(stripped), true, true, &mut plan);
        plan
    }
}

/// The dry plan's view of a test encoder (`metal_render`'s `Feed`).
struct Feed<'a> {
    enc: &'a Enc,
    /// Mutant M1/M2: the collector drops the argument (and count) reads.
    drop_args: bool,
}

impl Dispatches for Feed<'_> {
    fn records(&self, n: usize) -> usize {
        self.enc.dispatches[n].records
    }

    fn translated(&self, n: usize) -> bool {
        self.enc.dispatches[n].args.is_some()
    }

    fn ambient(&self, n: usize) -> bool {
        self.enc.dispatches[n].ambient
    }

    fn with_access(&mut self, n: usize, decide: &mut dyn FnMut(&DispatchAccess, &str, bool)) {
        let live = &self.enc.dispatches[n];
        let mut d = live.dry.as_deref().unwrap_or(live).clone();
        if self.drop_args {
            (d.args, d.count) = (None, None);
        }
        decide(&d.access(), SHADER, live.args.is_some());
    }
}

/// A wave as `HazardWave::for_head` makes one with every switch off.
fn wave() -> HazardWave {
    HazardWave::with_rules_for_test(false, false, false)
}

/// The rule sets a hazard wave may run under: every switch off; the
/// narrow, particle and ray-resolve batch rules in each combination; the
/// live base (`HazardWave::base_rules_for_test`, the batch rules on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rules {
    Plain,
    Set { narrow: bool, particle: bool, rt: bool },
    Base,
}

impl Rules {
    const ALL: [Self; 9] = [
        Self::Plain,
        Self::Set { narrow: true, particle: false, rt: false },
        Self::Set { narrow: true, particle: true, rt: false },
        Self::Set { narrow: true, particle: false, rt: true },
        Self::Set { narrow: true, particle: true, rt: true },
        Self::Set { narrow: false, particle: true, rt: false },
        Self::Set { narrow: false, particle: false, rt: true },
        Self::Set { narrow: false, particle: true, rt: true },
        Self::Base,
    ];

    fn wave(self) -> HazardWave {
        match self {
            Self::Plain => wave(),
            Self::Set { narrow, particle, rt } => HazardWave::with_rules_for_test(particle, rt, false).narrowed(narrow),
            Self::Base => HazardWave::base_rules_for_test(true, true),
        }
    }
}

/// What the GPU runs, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ev {
    Barrier,
    /// The translation of dispatch `n`.
    T(usize),
    /// A record of dispatch `n`.
    D(usize),
    /// The helper at op index `op`.
    Helper(usize),
}

/// One encoder's run under G2 `1` (or off).
#[derive(Debug)]
struct Run {
    events: Vec<Ev>,
    plan: Vec<ComputeStep>,
    dry: DryPlan,
    live: Option<Live>,
}

/// Knobs that turn the code under test into a mutant.
#[derive(Clone, Copy, Debug, Default)]
struct Mutant {
    /// M1/M2/M8: the dry and live collects drop the argument reads.
    drop_args: bool,
    /// M3: no barrier after a site.
    no_post_barrier: bool,
    /// H2: the barrier before a site only where the live wave wants one.
    pre_barrier_by_decision: bool,
    /// M5: a mismatch changes nothing.
    no_fallback: bool,
    /// A later record's mismatch changes nothing (P2-2).
    no_later_fallback: bool,
    /// H1: a mismatch translates the mismatching dispatch again only.
    only_mismatching: bool,
    /// M4: one site per title barrier interval, not per wave.
    interval_sites: bool,
}

/// The encoder loop as `metal_render` wires it: plan steps, `Live::site`
/// on a site, `Live::first_record` before the bindings, `Live::decided` on
/// every later record.
fn encode(enc: &Enc, g2: bool, mutant: Mutant) -> Run {
    encode_in(enc, g2.then_some(Mode::On), mutant, Rules::Plain)
}

/// `mismatch`'s run.
fn encode_forced(enc: &Enc) -> Run {
    encode_in(enc, Some(Mode::Mismatch), Mutant::default(), Rules::Plain)
}

/// The simulated live loop on one dispatch's first record.
struct Sim<'r> {
    n: usize,
    events: &'r mut Vec<Ev>,
    wave: &'r mut HazardWave,
    access: &'r DispatchAccess,
    indirect: bool,
}

impl LiveLoop for Sim<'_> {
    fn barrier(&mut self, clear: bool) -> bool {
        let added = self.events.last() != Some(&Ev::Barrier);
        if added {
            self.events.push(Ev::Barrier);
        }
        if clear {
            self.wave.clear();
        }
        added
    }

    fn translate(&mut self) {
        self.events.push(Ev::T(self.n));
    }

    fn decide(&mut self) -> WaveDecision {
        let (decision, _) = self.wave.decide_record(self.access, SHADER, self.indirect, false, None);
        if decision == WaveDecision::Barrier {
            self.events.push(Ev::Barrier);
        }
        decision
    }
}

/// `Live::first_record` with a live-side mutant's change.
fn mutant_first_record(side: &mut Live, n: usize, sim: &mut Sim<'_>, mutant: Mutant) -> WaveDecision {
    if !mutant.only_mismatching && side.fallback && side.take_in_place(n) {
        sim.barrier(true);
        sim.translate();
        sim.barrier(true);
    } else if side.flags[n] & FENCE != 0 {
        side.fences += u64::from(sim.barrier(true));
    }
    let decision = sim.decide();
    if !mutant.no_fallback && side.decided(n, 0, decision) {
        sim.barrier(false);
        sim.translate();
        sim.barrier(false);
    }
    decision
}

fn encode_in(enc: &Enc, mode: Option<Mode>, mutant: Mutant, rules: Rules) -> Run {
    let stripped = enc.stripped_plan();
    let mut dry_wave = rules.wave();
    let mut feed = Feed { enc, drop_args: mutant.drop_args };
    let mut dry = dry_plan(&stripped, enc.dispatches.len(), &mut dry_wave, &mut feed);
    if mutant.interval_sites {
        dry = interval_mutant(enc, &stripped, &dry);
    }
    let plan = if mode.is_some() {
        let mut plan = Vec::new();
        batched_plan(&stripped, &dry.sites, &mut plan);
        if mutant.no_post_barrier {
            plan = plan.iter().enumerate()
                .filter(|&(k, step)| !(k > 0 && *step == ComputeStep::Barrier && matches!(plan[k - 1], ComputeStep::TranslateSite { .. })))
                .map(|(_, step)| *step).collect();
        }
        if mutant.pre_barrier_by_decision {
            plan = pre_barrier_mutant(enc, &plan);
        }
        plan
    } else {
        enc.base_plan()
    };
    let mut live = mode.map(|mode| Live::new(&dry, mode));
    let live_mutant = mutant.only_mismatching || mutant.no_fallback;
    let mut wave = rules.wave();
    let mut events = Vec::new();
    let collect = |n: usize| {
        let mut d = enc.dispatches[n].clone();
        if mutant.drop_args {
            (d.args, d.count) = (None, None);
        }
        d.access()
    };
    for &step in &plan {
        match step {
            ComputeStep::Barrier => {
                events.push(Ev::Barrier);
                wave.clear();
            }
            ComputeStep::Translate(n) => events.push(Ev::T(n)),
            ComputeStep::TranslateSite { first, end } => {
                if live.as_mut().is_some_and(|live| !live.site(first, end)) {
                    continue;
                }
                events.extend((first..end).filter(|&m| enc.dispatches[m].args.is_some()).map(Ev::T));
            }
            ComputeStep::WriteBuffer { first, .. } => {
                events.push(Ev::Helper(first));
                wave.clear();
            }
            ComputeStep::SkinFill(op) => events.push(Ev::Helper(op)),
            ComputeStep::Dispatch(n) => {
                let d = &enc.dispatches[n];
                let access = collect(n);
                for record in 0..d.records {
                    if record == 0 && let Some(side) = &mut live {
                        let mut sim = Sim { n, events: &mut events, wave: &mut wave, access: &access, indirect: d.args.is_some() };
                        if live_mutant { mutant_first_record(side, n, &mut sim, mutant) } else { side.first_record(n, &mut sim) };
                    } else {
                        let (decision, _) = wave.decide_record(&access, SHADER, d.args.is_some(), record > 0, None);
                        if decision == WaveDecision::Barrier {
                            events.push(Ev::Barrier);
                        }
                        if !mutant.no_later_fallback && !mutant.no_fallback && let Some(side) = &mut live {
                            side.decided(n, record, decision);
                        }
                    }
                    events.push(Ev::D(n));
                }
                if d.ambient && !d.helper_empty {
                    events.extend([Ev::Barrier, Ev::Helper(enc.op_of[n]), Ev::Barrier]);
                    wave.clear();
                }
            }
        }
    }
    Run { events, plan, dry, live }
}

/// M4: the dry plan's groups by title barrier interval (between title
/// barriers and helpers) instead of by wave.
fn interval_mutant(enc: &Enc, stripped: &[ComputeStep], dry: &DryPlan) -> DryPlan {
    let mut plan = DryPlan { flags: vec![0; enc.dispatches.len()], sites: Vec::new(), ..dry.clone() };
    let mut cut = true;
    let mut group: Option<Site> = None;
    for &step in stripped {
        match step {
            ComputeStep::Dispatch(n) => {
                if cut {
                    plan.sites.extend(group.take().filter(|site| site.members > 0));
                    group = Some(Site { at: n, first: n, end: n, members: 0 });
                    plan.flags[n] |= START;
                    cut = false;
                }
                if enc.dispatches[n].args.is_some() {
                    plan.flags[n] |= MEMBER;
                    let site = group.as_mut().expect("a group");
                    if site.members == 0 {
                        site.first = n;
                    }
                    site.end = n + 1;
                    site.members += 1;
                }
            }
            _ => cut = true,
        }
    }
    plan.sites.extend(group.filter(|site| site.members > 0));
    plan
}

/// H2: the barrier before a site only where the live wave (with the plan's
/// other fences) wants a barrier on the site's dispatch, or one is there.
fn pre_barrier_mutant(enc: &Enc, plan: &[ComputeStep]) -> Vec<ComputeStep> {
    let mut out: Vec<ComputeStep> = Vec::new();
    for (k, &step) in plan.iter().enumerate() {
        if step == ComputeStep::Barrier && matches!(plan.get(k + 1), Some(ComputeStep::TranslateSite { .. })) {
            let at = plan[k + 2..].iter().find_map(|step| match step { ComputeStep::Dispatch(n) => Some(*n), _ => None }).expect("a dispatch after a site");
            let after_fence = k > 0 && matches!(plan[k - 1], ComputeStep::Barrier | ComputeStep::WriteBuffer { .. } | ComputeStep::SkinFill(_));
            if k > 0 && !after_fence && !live_wants_barrier(enc, plan, at) {
                continue;
            }
        }
        out.push(step);
    }
    out
}

/// Whether the live wave decides a barrier on dispatch `at` with the
/// plan's fences before it other than site fences.
fn live_wants_barrier(enc: &Enc, plan: &[ComputeStep], at: usize) -> bool {
    let mut wave = wave();
    for (k, &step) in plan.iter().enumerate() {
        match step {
            ComputeStep::Barrier
                if !matches!(plan.get(k + 1), Some(ComputeStep::TranslateSite { .. }))
                    && !(k > 0 && matches!(plan[k - 1], ComputeStep::TranslateSite { .. })) => wave.clear(),
            ComputeStep::WriteBuffer { .. } => wave.clear(),
            ComputeStep::Dispatch(n) => {
                let d = &enc.dispatches[n];
                let access = d.access();
                let (decision, _) = wave.decide_record(&access, SHADER, d.args.is_some(), false, None);
                if n == at {
                    return decision == WaveDecision::Barrier;
                }
                for record in 1..d.records {
                    wave.decide_record(&access, SHADER, d.args.is_some(), record > 0, None);
                }
            }
            _ => {}
        }
    }
    false
}

/// X1 and X2 over `events`: for each translated dispatch with a record,
/// its last translation before its first record is fenced from it, comes
/// after every earlier writer of its argument or count bytes (fenced) and
/// before every later one (fenced).
fn oracle(enc: &Enc, events: &[Ev]) -> Result<(), String> {
    let writer_op = |ev: &Ev| match *ev {
        Ev::D(n) => Some(enc.op_of[n]),
        Ev::Helper(op) => Some(op),
        Ev::Barrier | Ev::T(_) => None,
    };
    let writes = |op: usize, region: u8| match &enc.ops[op] {
        Op::D(d) => d.may_write(region),
        Op::Write(regions) => regions.contains(&region),
        Op::Barrier | Op::Skin => false,
    };
    let fenced = |from: usize, to: usize| events[from + 1..to].contains(&Ev::Barrier);
    for (n, d) in enc.dispatches.iter().enumerate() {
        if d.args.is_none() || d.records == 0 {
            continue;
        }
        let Some(q) = events.iter().position(|ev| *ev == Ev::D(n)) else { return Err(format!("D{n} never runs")) };
        let Some(p) = events[..q].iter().rposition(|ev| *ev == Ev::T(n)) else { return Err(format!("X2: no T{n} before D{n}")) };
        if !fenced(p, q) {
            return Err(format!("X2: T{n} unfenced from D{n}"));
        }
        let own = enc.op_of[n];
        for region in d.args.iter().chain(&d.count) {
            for (k, ev) in events.iter().enumerate() {
                let Some(op) = writer_op(ev) else { continue };
                if op == own || !writes(op, *region) {
                    continue;
                }
                let ok = if op < own { k < p && fenced(k, p) } else { k > p && fenced(p, k) };
                if !ok {
                    return Err(format!("X1: T{n} at {p} against writer op {op} at {k} of region {region}: {events:?}"));
                }
            }
        }
    }
    Ok(())
}

fn sites_of(plan: &[ComputeStep]) -> Vec<(usize, usize)> {
    plan.iter().filter_map(|step| match *step { ComputeStep::TranslateSite { first, end } => Some((first, end)), _ => None }).collect()
}

fn live(run: &Run) -> &Live {
    run.live.as_ref().expect("a live run")
}

// ---- switch, gate, routes.

#[test]
fn switch_parses_and_unknown_values_warn_off() {
    assert_eq!(Mode::parse(None), (Mode::Off, false));
    assert_eq!(Mode::parse(Some("0")), (Mode::Off, false));
    assert_eq!(Mode::parse(Some("")), (Mode::Off, false));
    assert_eq!(Mode::parse(Some(" 1 ")), (Mode::On, false));
    assert_eq!(Mode::parse(Some("shadow")), (Mode::Shadow, false));
    assert_eq!(Mode::parse(Some("mismatch")), (Mode::Mismatch, false));
    assert!(Mode::On.encodes() && Mode::Mismatch.encodes() && !Mode::Shadow.encodes() && !Mode::Off.encodes());
    for unknown in ["on", "true", "2", "SHADOW", "chain"] {
        assert_eq!(Mode::parse(Some(unknown)), (Mode::Off, true), "{unknown}");
    }
    // The start line: `xlate_batch_active=<integer>` on every mode but off,
    // and printed by this module alone (Benchy's `lever_counter`, gpuq-env-lint k, m).
    assert_eq!(Mode::Off.start_line(), None);
    for mode in [Mode::Shadow, Mode::On, Mode::Mismatch] {
        let line = mode.start_line().expect("a start line");
        assert!(line.starts_with(&format!("[vm-hazard-xlate] xlate_batch_active=1 mode={mode:?} ")), "{line}");
    }
    let mut printers = Vec::new();
    let mut dirs = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("src").flatten() {
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
            } else if !path.file_name().is_some_and(|name| name.to_string_lossy().contains("test"))
                && std::fs::read_to_string(&path).is_ok_and(|text| text.contains("xlate_batch_active"))
            {
                printers.push(path);
            }
        }
    }
    assert_eq!(printers, [backend_path().join("metal_hazard_xlate_batch.rs")]);
    // The run's switch, as the host suite runs it (unset, `1`, `shadow`).
    let value = victory_flags::flag_var!("VICTORY_METAL_HAZARD_XLATE_BATCH");
    assert_eq!(Mode::get(), Mode::parse(value.as_deref()).0);
}

/// Off is the base: no plan, the encoder's interval sites, no memo, no
/// skip; a serial or translation-free encoder is never taken (R6, R11).
#[test]
fn gate_takes_only_backed_hazard_encoders_with_translations() {
    let old = EncoderGate { mode: None, interval: true, memo: false, skip: None };
    for (hazards, backed, translated) in [(true, true, true), (false, true, true), (true, true, false)] {
        assert_eq!(gate(Mode::Off, hazards, backed, translated), old);
    }
    for mode in [Mode::Shadow, Mode::On, Mode::Mismatch] {
        assert_eq!(gate(mode, false, true, true), old);
        assert_eq!(gate(mode, true, true, false), old);
        // M9: an unbacked plan keeps the old path (SPEC hole F).
        assert_eq!(gate(mode, true, false, true), EncoderGate { skip: Some(Skip::Unbacked), ..old });
    }
    for mode in [Mode::On, Mode::Mismatch] {
        assert_eq!(gate(mode, true, true, true), EncoderGate { mode: Some(mode), interval: false, memo: true, skip: None });
    }
    // `shadow` encodes as off: its interval sites stay, and no memo it lacks.
    assert_eq!(gate(Mode::Shadow, true, true, true), EncoderGate { mode: Some(Mode::Shadow), interval: true, memo: false, skip: None });
    if Mode::get() == Mode::Off {
        assert_eq!(gate_env(true, true, || unreachable!("off reads nothing else")), old);
        assert_eq!(gate_env(true, false, || unreachable!("off reads nothing else")), old);
    } else {
        assert_eq!(gate_env(false, true, || unreachable!("a serial encoder reads nothing else")), old);
        assert_eq!(gate_env(true, true, || true).mode, Some(Mode::get()));
    }
}

/// M9: two Metal names of the same title bytes. Named by backing, the
/// argument write conflicts with the indirect read; G2 relies on that
/// (R6: backed plans only).
#[test]
fn an_argument_alias_conflicts_only_by_backing() {
    let mut writer = DispatchAccess::default();
    writer.test_push(0x1000_0000, 0x40, 0x9000, 0x40, true, false);
    let mut reader = DispatchAccess::default();
    reader.test_push(0x2000_0000, 0x40, 0x7000, 0x40, false, true);
    let mut unbacked = wave();
    assert_eq!(unbacked.decide_record(&writer, SHADER, false, false, None).0, WaveDecision::First);
    assert_eq!(unbacked.decide_record(&reader, SHADER, true, false, None).0, WaveDecision::Concurrent, "unbacked, the alias is invisible");
    let section = |range: GpuRange| Backing::Section(GpuRange::new(0x5000_0000, range.end - range.start).expect("a range"));
    writer.prove_backing(section);
    reader.prove_backing(section);
    let mut backed = wave();
    backed.decide_record(&writer, SHADER, false, false, None);
    assert_eq!(backed.decide_record(&reader, SHADER, true, false, None).0, WaveDecision::Barrier);
}

/// H3 (R3): a direct route in a hazard-ordered encoder is a bug.
#[test]
#[should_panic(expected = "direct indirect route")]
fn a_direct_route_is_refused() {
    let _ = routes_allow(true);
}

#[test]
fn no_direct_route_is_allowed() {
    assert_eq!(routes_allow(false), Ok(()));
}

#[test]
fn the_dry_plan_places_no_translation() {
    for (grid, dry) in [
        (DispatchGrid::Indirect, DispatchGrid::Direct),
        (DispatchGrid::IndirectEarly, DispatchGrid::Direct),
        (DispatchGrid::IndirectSite, DispatchGrid::Direct),
        (DispatchGrid::Direct, DispatchGrid::Direct),
        (DispatchGrid::Dropped, DispatchGrid::Dropped),
        (DispatchGrid::Barrier, DispatchGrid::Barrier),
        (DispatchGrid::SkinFill(3), DispatchGrid::SkinFill(3)),
        (DispatchGrid::WriteBuffer(4), DispatchGrid::WriteBuffer(4)),
    ] {
        assert_eq!(stripped(grid), dry);
    }
}

// ---- plans.

/// Three indirect dispatches with disjoint arguments and writes: one wave,
/// one site of three, one barrier after it; off fences each.
#[test]
fn a_wave_of_indirect_dispatches_takes_one_site() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[10])),
        Op::D(D::indirect(1).writes(&[11])),
        Op::D(D::indirect(2).writes(&[12])),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(run.plan, [
        ComputeStep::Barrier, ComputeStep::TranslateSite { first: 0, end: 3 }, ComputeStep::Barrier,
        ComputeStep::Dispatch(0), ComputeStep::Dispatch(1), ComputeStep::Dispatch(2),
    ]);
    assert_eq!(run.events, [Ev::Barrier, Ev::T(0), Ev::T(1), Ev::T(2), Ev::Barrier, Ev::D(0), Ev::D(1), Ev::D(2)]);
    assert_eq!((run.dry.waves, run.dry.hazard_barriers, run.dry.members, run.dry.dispatches), (1, 0, 3, 3));
    assert!(!live(&run).mismatch);
    oracle(&enc, &run.events).unwrap();
    let note = EncoderNote::of(&run.dry, &enc.base_plan(), &run.plan);
    assert_eq!((note.sites_now, note.sites, note.barriers_now, note.barriers), (3, 1, 6, 2));
    assert_eq!((note.merged(), note.barriers_saved()), (2, 4));
    // Off: each translation fenced on both sides.
    let off = encode(&enc, false, Mutant::default());
    oracle(&enc, &off.events).unwrap();
    assert_eq!(off.events.iter().filter(|ev| **ev == Ev::Barrier).count(), 6);
}

/// M4 (Loopy: only a counter kills it): two waves in one title interval
/// (the first writes the second's arguments) take two sites, with no
/// mismatch and nothing translated again.
#[test]
fn two_waves_take_two_sites() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[1])),
        Op::D(D::indirect(1).writes(&[11])),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2)]);
    let live = live(&run);
    assert!(!live.mismatch);
    assert_eq!((live.retranslated, live.in_place), (0, 0));
    oracle(&enc, &run.events).unwrap();
    // The interval mutant: one site, a mismatch, D1 translated again.
    let m4 = encode(&enc, true, Mutant { interval_sites: true, ..Mutant::default() });
    assert_eq!(sites_of(&m4.plan), [(0, 2)]);
    let m4_live = m4.live.as_ref().expect("live");
    assert!(m4_live.mismatch);
    assert_eq!(m4_live.retranslated, 1);
    oracle(&enc, &m4.events).unwrap();
}

/// M3: a site's translations are fenced from the wave (X2).
#[test]
fn a_site_is_followed_by_a_barrier() {
    let enc = Enc::new(vec![Op::D(D::indirect(0).writes(&[5])), Op::D(D::indirect(1))]);
    let run = encode(&enc, true, Mutant::default());
    for (k, step) in run.plan.iter().enumerate() {
        if matches!(step, ComputeStep::TranslateSite { .. }) {
            assert_eq!(run.plan[k - 1], ComputeStep::Barrier);
            assert_eq!(run.plan[k + 1], ComputeStep::Barrier);
        }
    }
    oracle(&enc, &run.events).unwrap();
    let m3 = encode(&enc, true, Mutant { no_post_barrier: true, ..Mutant::default() });
    assert!(oracle(&enc, &m3.events).unwrap_err().starts_with("X2"));
}

/// M1, M2, M8: without the argument (and count) reads in the access, a
/// writer of the arguments shares the reader's wave and the site
/// translates them before the write.
#[test]
fn the_argument_reads_split_the_wave() {
    for count in [false, true] {
        let mut reader = D::indirect(1);
        if count {
            reader.count = Some(2);
        }
        let written = if count { 2 } else { 1 };
        let enc = Enc::new(vec![Op::D(D::indirect(0).writes(&[written])), Op::D(reader)]);
        let run = encode(&enc, true, Mutant::default());
        assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2)], "count={count}");
        oracle(&enc, &run.events).unwrap();
        let mutant = encode(&enc, true, Mutant { drop_args: true, ..Mutant::default() });
        assert!(oracle(&enc, &mutant.events).is_err(), "count={count}: {:?}", mutant.events);
    }
}

/// M6 (X8): an unknown dispatch is alone in its wave, so its site holds
/// its own translation only.
#[test]
fn an_unknown_dispatch_gets_its_own_site() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0)),
        Op::D(D::indirect(1).unknown()),
        Op::D(D::indirect(2)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2), (2, 3)]);
    assert!(!live(&run).mismatch);
    oracle(&enc, &run.events).unwrap();
}

/// M7 (X4): a helper between two dispatches ends the group; the second
/// site comes after the helper (which writes its arguments).
#[test]
fn a_helper_ends_the_group() {
    for helper in [Op::Write(vec![1]), Op::Skin] {
        let enc = Enc::new(vec![Op::D(D::indirect(0)), helper.clone(), Op::D(D::indirect(1))]);
        let run = encode(&enc, true, Mutant::default());
        assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2)], "{helper:?}");
        let site = run.plan.iter().rposition(|step| matches!(step, ComputeStep::TranslateSite { .. })).expect("a site");
        let fill = run.plan.iter().position(|step| matches!(step, ComputeStep::WriteBuffer { .. } | ComputeStep::SkinFill(_))).expect("a helper");
        assert!(fill < site);
        oracle(&enc, &run.events).unwrap();
    }
}

/// M7: the dry plan ends a group at a helper by itself, even where no
/// fence surrounds it (the plan's fences do on a hazard-ordered encoder).
#[test]
fn a_helper_ends_the_group_without_fences() {
    let enc = Enc::new(vec![Op::D(D::indirect(0)), Op::D(D::indirect(1))]);
    for helper in [ComputeStep::WriteBuffer { first: 5, end: 6 }, ComputeStep::SkinFill(5)] {
        let stripped = [ComputeStep::Dispatch(0), helper, ComputeStep::Dispatch(1)];
        let dry = dry_plan(&stripped, 2, &mut wave(), &mut Feed { enc: &enc, drop_args: false });
        assert_eq!(dry.sites, [Site { at: 0, first: 0, end: 1, members: 1 }, Site { at: 1, first: 1, end: 2, members: 1 }], "{helper:?}");
        let mut plan = Vec::new();
        batched_plan(&stripped, &dry.sites, &mut plan);
        let site = plan.iter().rposition(|step| matches!(step, ComputeStep::TranslateSite { .. })).expect("a site");
        assert!(plan.iter().position(|step| *step == helper).expect("the helper") < site);
    }
    // A member with no record after an unfenced skin fill or an ambient
    // dispatch decides nothing, and still takes a site of its own (M7, F12).
    let mut ambient = D::indirect(0);
    ambient.ambient = true;
    for (first, helper) in [(D::indirect(0), Some(ComputeStep::SkinFill(5))), (ambient, None)] {
        let enc = Enc::new(vec![Op::D(first), Op::D(D::indirect(1).records(0))]);
        let stripped: Vec<ComputeStep> = [Some(ComputeStep::Dispatch(0)), helper, Some(ComputeStep::Dispatch(1))].into_iter().flatten().collect();
        let dry = dry_plan(&stripped, 2, &mut wave(), &mut Feed { enc: &enc, drop_args: false });
        assert_eq!(sites_of_dry(&dry), [(0, 1), (1, 2)], "{helper:?}");
    }
    // F2b: past an unfenced skin fill the dry wave starts over, as the live
    // loop's fence makes its own: D1 begins a dry wave though nothing conflicts.
    let enc = Enc::new(vec![Op::D(D::grid().writes(&[3])), Op::D(D::grid().reads(&[4]))]);
    let stripped = [ComputeStep::Dispatch(0), ComputeStep::SkinFill(5), ComputeStep::Dispatch(1)];
    let dry = dry_plan(&stripped, 2, &mut wave(), &mut Feed { enc: &enc, drop_args: false });
    assert!(dry.starts(1));
}

fn sites_of_dry(dry: &DryPlan) -> Vec<(usize, usize)> {
    dry.sites.iter().map(|site| (site.first, site.end)).collect()
}

/// F5: an ambient dispatch whose helper appended nothing, then a dispatch
/// with no record and no site (a member would open one, clearing both
/// waves): the fence waits for the next dispatch that decides, or the live
/// wave (still holding D0) joins where the dry one started over.
#[test]
fn a_dispatch_with_no_record_passes_the_fence_on() {
    let mut first = D::grid().writes(&[3]);
    (first.ambient, first.helper_empty) = (true, true);
    let enc = Enc::new(vec![Op::D(first), Op::D(D::grid().records(0)), Op::D(D::grid().reads(&[4]))]);
    let run = encode(&enc, true, Mutant::default());
    let live = live(&run);
    assert!(!live.mismatch);
    assert_eq!((live.dry_stricter, live.fences), (0, 1), "{:?}\n{:?}", run.plan, run.events);
}

/// A title barrier ends the group; its barrier is the site's barrier.
#[test]
fn a_title_barrier_is_the_sites_fence() {
    let enc = Enc::new(vec![Op::D(D::indirect(0)), Op::Barrier, Op::D(D::indirect(1)), Op::D(D::indirect(2))]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(run.plan, [
        ComputeStep::Barrier, ComputeStep::TranslateSite { first: 0, end: 1 }, ComputeStep::Barrier, ComputeStep::Dispatch(0),
        ComputeStep::Barrier, ComputeStep::TranslateSite { first: 1, end: 3 }, ComputeStep::Barrier,
        ComputeStep::Dispatch(1), ComputeStep::Dispatch(2),
    ]);
    oracle(&enc, &run.events).unwrap();
}

/// Direct dispatches between members: the site goes before its first
/// member and covers the members only; a wave without a member has none.
#[test]
fn sites_cover_members_from_the_wave_start() {
    let enc = Enc::new(vec![
        Op::D(D::grid().writes(&[9])),
        Op::D(D::indirect(1)),
        Op::D(D::grid()),
        Op::D(D::indirect(2)),
        Op::Barrier,
        Op::D(D::grid()),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(run.dry.sites, [Site { at: 1, first: 1, end: 4, members: 2 }]);
    assert_eq!(&run.plan[..5], [
        ComputeStep::Dispatch(0), ComputeStep::Barrier, ComputeStep::TranslateSite { first: 1, end: 4 }, ComputeStep::Barrier,
        ComputeStep::Dispatch(1),
    ]);
    oracle(&enc, &run.events).unwrap();
}

/// M10 (X6): every member is in exactly one site and sites do not overlap;
/// each member's translation writes its own batch's records.
#[test]
fn sites_are_disjoint_and_cover_each_member_once() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[1])),
        Op::D(D::indirect(1)),
        Op::D(D::indirect(2).unknown()),
        Op::Barrier,
        Op::D(D::indirect(3)),
        Op::D(D::grid()),
        Op::D(D::indirect(4)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    let mut seen = vec![0; enc.dispatches.len()];
    let mut last_end = 0;
    for site in &run.dry.sites {
        assert!(site.first >= last_end && site.at <= site.first && site.first < site.end, "{site:?}");
        last_end = site.end;
        for (m, count) in seen.iter_mut().enumerate().take(site.end).skip(site.first) {
            *count += usize::from(enc.dispatches[m].args.is_some());
        }
    }
    for (n, d) in enc.dispatches.iter().enumerate() {
        assert_eq!(seen[n], usize::from(d.args.is_some()), "D{n}");
    }
    assert_eq!(run.events.iter().filter(|ev| matches!(ev, Ev::T(_))).count(), 5);
    oracle(&enc, &run.events).unwrap();
}

/// R10: a later record that begins a wave ends the group after its
/// dispatch; the next site comes after it, fenced.
#[test]
fn a_later_record_wave_ends_the_group() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[5]).records(3)),
        Op::D(D::indirect(1)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2)]);
    assert!(!live(&run).mismatch);
    oracle(&enc, &run.events).unwrap();
}

/// An ambient dispatch's replacement kernels end the group.
#[test]
fn an_ambient_dispatch_ends_the_group() {
    let mut first = D::indirect(0);
    first.ambient = true;
    let enc = Enc::new(vec![Op::D(first), Op::D(D::indirect(1))]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2)]);
    oracle(&enc, &run.events).unwrap();
}

// ---- the live side (SPEC holes A, B; R1, R2, R9).

/// H1 (hole A, Loopy's N=3 counterexample): D2 is unknown live, the dry
/// plan missed it. The mismatch on D2 translates D2 again and every later
/// translation in place: T3 runs after D2, though D3's own decision
/// agrees with the dry plan.
#[test]
fn a_mismatch_sends_the_whole_tail_in_place() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0)),
        Op::D(D::indirect(1).unknown().dry(D::indirect(1))),
        Op::D(D::indirect(2).writes(&[1])),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 2), (2, 3)]);
    let live = live(&run);
    assert!(live.mismatch);
    assert_eq!((live.retranslated, live.in_place), (1, 1));
    oracle(&enc, &run.events).unwrap();
    let t2 = run.events.iter().rposition(|ev| *ev == Ev::T(2)).expect("T2");
    let d1 = run.events.iter().position(|ev| *ev == Ev::D(1)).expect("D1");
    assert!(d1 < t2);
    // H1: only the mismatching dispatch again.
    let h1 = encode(&enc, true, Mutant { only_mismatching: true, ..Mutant::default() });
    assert!(oracle(&enc, &h1.events).is_err(), "{:?}", h1.events);
    // M5: a mismatch without the fallback. D3 shares the dry wave of the
    // unknown D2, which writes its arguments: its site's translation is stale.
    let enc = Enc::new(vec![
        Op::D(D::indirect(0)),
        Op::D(D::indirect(1).unknown().dry(D::indirect(1))),
        Op::D(D::indirect(2)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 3)]);
    let side = run.live.as_ref().expect("live");
    assert_eq!((side.retranslated, side.in_place), (2, 0));
    oracle(&enc, &run.events).unwrap();
    let m5 = encode(&enc, true, Mutant { no_fallback: true, ..Mutant::default() });
    assert!(oracle(&enc, &m5.events).is_err(), "{:?}", m5.events);
}

/// A later record's live wave start the dry plan lacks falls back after
/// its dispatch; the dispatch's own translation stays.
#[test]
fn a_later_record_mismatch_falls_back_after_the_dispatch() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[1]).records(2).dry(D::indirect(0).records(2))),
        Op::D(D::indirect(1)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 2)]);
    let live = live(&run);
    assert!(live.mismatch);
    assert_eq!((live.retranslated, live.in_place), (1, 0));
    oracle(&enc, &run.events).unwrap();
}

/// P1 (Fable's review): D0's second record conflicts with its first, so the
/// dry plan ends the group after D0 (R10). D1's site clears the live wave
/// only; D2 reads what D0 wrote. Before the fix the dry wave kept D0, started
/// a wave at D2 that the live wave joined, and missed D1 on D3, which writes
/// D1's arguments: a mismatch with nothing drifted. The group start after a
/// split now clears both waves, so they agree by construction.
#[test]
fn a_group_start_clears_both_waves() {
    let enc = Enc::new(vec![
        Op::D(D::grid().writes(&[3]).records(2)),
        Op::D(D::indirect(1)),
        Op::D(D::grid().reads(&[3])),
        Op::D(D::grid().writes(&[1])),
    ]);
    let run = encode(&enc, true, Mutant::default());
    let live = live(&run);
    assert!(!live.mismatch, "{:?}\n{:?}", run.plan, run.events);
    assert_eq!((live.retranslated, live.in_place, live.dry_stricter), (0, 0, 0));
    oracle(&enc, &run.events).unwrap();
}

/// P1's second source: an ambient dispatch whose replacement kernels append
/// nothing leaves the live wave as it is, while the dry plan clears its own.
/// The next dispatch starts a group with a fence in both.
#[test]
fn an_empty_ambient_helper_still_starts_a_group() {
    let mut first = D::grid().writes(&[3]);
    (first.ambient, first.helper_empty) = (true, true);
    let enc = Enc::new(vec![
        Op::D(first),
        Op::D(D::grid().reads(&[4])),
        Op::D(D::grid().writes(&[3])),
        Op::Barrier,
        Op::D(D::indirect(1)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    let live = live(&run);
    assert!(!live.mismatch, "{:?}\n{:?}", run.plan, run.events);
    assert_eq!(live.fences, 1);
    oracle(&enc, &run.events).unwrap();
}

/// Fable's delta (4aedf29d): under `NARROW_CS_BARRIER=1` the dry barrier
/// before D1 (a buffer conflict) fenced buffers alone, so D0's texture read
/// stayed in the dry wave; D1's site cleared the live wave. D2, which writes
/// the texture, began a dry wave the live one joined, and D3, which writes
/// D1's count, then missed D1 in the dry wave: a mismatch with nothing
/// drifted. The site now goes before its first member, where both waves
/// start over.
#[test]
fn a_narrowed_barrier_keeps_the_waves_together() {
    let mut reader = D::indirect(1).reads(&[3]);
    reader.count = Some(2);
    let enc = Enc::new(vec![
        Op::D(D::grid().writes(&[3]).tex_read()),
        Op::D(reader),
        Op::D(D::grid().tex_write()),
        Op::D(D::grid().writes(&[2])),
    ]);
    for rules in [Rules::Set { narrow: true, particle: false, rt: false }, Rules::Base] {
        let run = encode_in(&enc, Some(Mode::On), Mutant::default(), rules);
        let live = live(&run);
        assert!(!live.mismatch, "{rules:?}: {:?}\n{:?}", run.plan, run.events);
        assert_eq!((live.dry_stricter, live.retranslated, live.in_place), (0, 0, 0), "{rules:?}");
        oracle(&enc, &run.events).unwrap();
    }
}

/// P2-2: a later record's live wave start the dry plan lacks (D1's second
/// record, which writes what its first wrote, live only) falls back. The
/// barrier it takes clears D0 from the live wave, so D2, whose arguments D0
/// wrote live, would join the wave and keep its stale site translation.
#[test]
fn a_later_record_mismatch_sends_the_next_dispatch_in_place() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[2]).dry(D::indirect(0))),
        Op::D(D::indirect(1).writes(&[4]).records(2).dry(D::indirect(1).records(2))),
        Op::D(D::indirect(2)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(0, 3)]);
    let live = live(&run);
    assert!(live.mismatch);
    assert_eq!((live.retranslated, live.in_place), (1, 0));
    oracle(&enc, &run.events).unwrap();
    let mutant = encode(&enc, true, Mutant { no_later_fallback: true, ..Mutant::default() });
    assert!(oracle(&enc, &mutant.events).unwrap_err().starts_with("X1"), "{:?}", mutant.events);
}

/// P2-1: `mismatch` (the Mac smoke of the fallback) forces one on the first
/// dispatch that joins its group: it and every later translation go in
/// place, and X1, X2 hold.
#[test]
fn a_forced_mismatch_sends_the_tail_in_place() {
    let enc = Enc::new(vec![
        Op::D(D::indirect(0)),
        Op::D(D::indirect(1)),
        Op::D(D::indirect(2)),
    ]);
    let run = encode_forced(&enc);
    let live = live(&run);
    assert!(live.mismatch);
    assert_eq!((live.retranslated, live.in_place), (2, 0));
    oracle(&enc, &run.events).unwrap();
    assert_eq!(run.events.iter().filter(|ev| matches!(ev, Ev::T(_))).count(), 5);
}

/// H2 (hole B, after Loopy's counterexample): D0 writes D2's arguments,
/// live only. D1, the site's first member, conflicts with nothing, so the
/// live wave wants no barrier there; the barrier before the site is there
/// anyway, so T2 does not run beside D0.
#[test]
fn the_barrier_before_a_site_is_unconditional() {
    let enc = Enc::new(vec![
        Op::D(D::grid().writes(&[2]).dry(D::grid())),
        Op::D(D::indirect(1)),
        Op::D(D::indirect(2)),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert_eq!(sites_of(&run.plan), [(1, 3)]);
    assert_eq!(run.dry.sites[0].at, 1);
    assert!(!live(&run).mismatch);
    oracle(&enc, &run.events).unwrap();
    let h2 = encode(&enc, true, Mutant { pre_barrier_by_decision: true, ..Mutant::default() });
    assert!(oracle(&enc, &h2.events).is_err(), "{:?}", h2.events);
}

/// R9: a dry plan stricter than live (a group start with no site the live
/// wave joins) is counted apart, never a mismatch.
#[test]
fn a_stricter_dry_plan_is_no_mismatch() {
    let enc = Enc::new(vec![
        Op::D(D::grid().writes(&[3])),
        Op::D(D::grid().dry(D::grid().reads(&[3]))),
    ]);
    let run = encode(&enc, true, Mutant::default());
    assert!(run.dry.sites.is_empty());
    let live = live(&run);
    assert!(!live.mismatch);
    assert_eq!(live.dry_stricter, 1);
}

/// SPEC hole D (R4): a dry wave built as `dry_for_head` (the ray-resolve
/// batch rule taken as on, as under `RT_RESOLVE_BATCH=shadow`) where the
/// live wave has it off mismatches on an RT encoder; G2's dry wave, the
/// live constructor, never does.
#[test]
fn the_dry_wave_is_the_live_constructor() {
    const RT: &str = "a5e1000000000000";
    struct Bins(Vec<DispatchAccess>);
    impl Dispatches for Bins {
        fn records(&self, _: usize) -> usize {
            1
        }
        fn translated(&self, _: usize) -> bool {
            true
        }
        fn ambient(&self, _: usize) -> bool {
            false
        }
        fn with_access(&mut self, n: usize, decide: &mut dyn FnMut(&DispatchAccess, &str, bool)) {
            decide(&self.0[n], RT, true)
        }
    }
    let store = || {
        let mut access = DispatchAccess::default();
        access.test_store((at(4), 0x40), (at(4), 0x40));
        access.qualify_rt(true, |_, _| true);
        access
    };
    let mut bins = Bins(vec![store(), store()]);
    let mut plan = Vec::new();
    fill_compute_pass_plan([DispatchGrid::Direct, DispatchGrid::Direct], true, true, &mut plan);
    for (mut dry_wave, mismatch) in [(wave(), false), (HazardWave::with_rules_for_test(false, true, true), true)] {
        let dry = dry_plan(&plan, 2, &mut dry_wave, &mut bins);
        let mut side = Live::new(&dry, Mode::On);
        let mut live_wave = wave();
        let mut again = false;
        for (n, access) in bins.0.iter().enumerate() {
            // A site's fences clear the live wave at each group start.
            if dry.starts(n) {
                live_wave.clear();
            }
            let decision = live_wave.decide_record(access, RT, true, false, None).0;
            again |= side.decided(n, 0, decision);
        }
        assert_eq!((side.mismatch, again), (mismatch, mismatch));
        assert_eq!(dry.sites.len(), if mismatch { 1 } else { 2 });
    }
}

/// R8: neither the ray-resolve batch rule nor the particle batch elides
/// the barrier between an argument writer and the indirect dispatch that
/// reads the arguments; both elide without the argument read.
#[test]
fn batch_rules_keep_the_argument_barrier() {
    const RT: &str = "a5e1000000000000";
    const SPRITE: &str = "c9da71da01234567";
    let dispatch = |rt: bool, args: bool| {
        let mut access = DispatchAccess::default();
        access.test_store((at(4), 0x40), (at(4), 0x40));
        if args {
            access.test_push(at(4), 0x40, at(4), 0x40, false, true);
        }
        if rt {
            access.qualify_rt(true, |_, _| true);
        }
        access
    };
    for (rt, particle, shader, elided) in [
        (true, false, RT, WaveDecision::RtResolveBatchElided),
        (false, true, SPRITE, WaveDecision::ParticleBatchElided),
    ] {
        let mut wave = HazardWave::with_rules_for_test(particle, rt, false);
        assert_eq!(wave.decide_record(&dispatch(rt, false), shader, true, false, None).0, WaveDecision::First);
        assert_eq!(wave.decide_record(&dispatch(rt, false), shader, true, false, None).0, elided, "{shader}: the rule is live");
        let mut wave = HazardWave::with_rules_for_test(particle, rt, false);
        wave.decide_record(&dispatch(rt, false), shader, true, false, None);
        assert_eq!(wave.decide_record(&dispatch(rt, true), shader, true, false, None).0, WaveDecision::Barrier, "{shader}");
    }
}

// ---- random encoders (the model's `Dev` runs, past N = 3).

fn d_strategy() -> impl Strategy<Value = D> {
    let regions = || proptest::collection::vec(0u8..5, 0..3);
    (
        proptest::option::of(0u8..5),
        proptest::option::weighted(0.3, 0u8..5),
        // 0: an indirect dispatch with no native record decides nothing.
        prop_oneof![1 => Just(0usize), 9 => 1usize..=3],
        regions(),
        regions(),
        (proptest::bool::weighted(0.15), proptest::bool::weighted(0.2), proptest::bool::weighted(0.15)),
        proptest::option::weighted(0.1, proptest::bool::weighted(0.3)),
        proptest::option::weighted(0.3, (regions(), regions(), proptest::bool::weighted(0.2))),
    )
        .prop_map(|(args, count, records, reads, writes, (unknown, tex_read, tex_write), ambient, drift)| {
            let count = args.and(count);
            let records = if args.is_some() { records } else { records.max(1) };
            let (ambient, helper_empty) = (ambient.is_some(), ambient.unwrap_or(false));
            let base = D { args, count, records, reads, writes, unknown, tex_read, tex_write, ambient, helper_empty, dry: None };
            let dry = drift.map(|(reads, writes, unknown)| Box::new(D { reads, writes, unknown, ..base.clone() }));
            D { dry, ..base }
        })
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        8 => d_strategy().prop_map(Op::D),
        1 => Just(Op::Barrier),
        1 => proptest::collection::vec(0u8..5, 1..2).prop_map(Op::Write),
        1 => Just(Op::Skin),
    ]
}

/// Any encoder of up to seven ops under `rules`, the dry collect drifted
/// or not: the live run keeps X1 and X2, under `1` and `mismatch`; with no
/// drift nothing mismatches and the dry plan is never stricter (the waves
/// agree by construction). `Err`: the first failing encoder.
fn keeps_x1_and_x2(rules: Rules, seed: u8, cases: u32) -> Result<(), String> {
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
    let config = Config { cases, failure_persistence: None, ..Config::default() };
    let mut runner = TestRunner::new_with_rng(config, TestRng::from_seed(RngAlgorithm::ChaCha, &[seed; 32]));
    runner.run(&proptest::collection::vec(op_strategy(), 1..8), |ops| {
        let enc = Enc::new(ops);
        let run = encode_in(&enc, Some(Mode::On), Mutant::default(), rules);
        prop_assert!(oracle(&enc, &run.events).is_ok(), "{:?}\n{:?}", oracle(&enc, &run.events), run.plan);
        let off = encode_in(&enc, None, Mutant::default(), rules);
        prop_assert!(oracle(&enc, &off.events).is_ok(), "{:?}", oracle(&enc, &off.events));
        let forced = encode_in(&enc, Some(Mode::Mismatch), Mutant::default(), rules);
        prop_assert!(oracle(&enc, &forced.events).is_ok(), "mismatch: {:?}", oracle(&enc, &forced.events));
        if enc.dispatches.iter().all(|d| d.dry.is_none()) {
            let side = live(&run);
            prop_assert!(!side.mismatch && side.dry_stricter == 0, "{:?}\n{:?}", run.plan, run.events);
        }
        Ok(())
    }).map_err(|error| format!("{rules:?}: {error}"))
}

/// P1: every rule set (the live base's among them), 16 fixed seeds of 4096
/// encoders each (a red run is a red run on every machine). Fable's
/// narrowed-barrier mismatch at 4aedf29d takes about 50 000 encoders.
#[test]
fn every_encoder_keeps_x1_and_x2() {
    for rules in Rules::ALL {
        for seed in 0..16 {
            keeps_x1_and_x2(rules, seed, 4096).unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        }
    }
}

/// The same on 256 more seeds (`cargo test -- --ignored`).
#[test]
#[ignore = "about five minutes; run by hand after a change to the plan or the live side"]
fn every_encoder_keeps_x1_and_x2_on_many_seeds() {
    for rules in Rules::ALL {
        for seed in 16..=255 {
            keeps_x1_and_x2(rules, seed, 4096).unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        }
    }
}

/// The random encoders find each live-side mutant.
#[test]
fn random_encoders_kill_the_live_mutants() {
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
    for (name, mutant) in [
        ("M1", Mutant { drop_args: true, ..Mutant::default() }),
        ("M3", Mutant { no_post_barrier: true, ..Mutant::default() }),
        ("M5", Mutant { no_fallback: true, ..Mutant::default() }),
        ("H1", Mutant { only_mismatching: true, ..Mutant::default() }),
        ("H2", Mutant { pre_barrier_by_decision: true, ..Mutant::default() }),
    ] {
        let config = Config { cases: 8192, failure_persistence: None, ..Config::default() };
        let mut runner = TestRunner::new_with_rng(config, TestRng::from_seed(RngAlgorithm::ChaCha, &[0x48; 32]));
        let found = runner.run(&proptest::collection::vec(op_strategy(), 1..8), |ops| {
            let enc = Enc::new(ops);
            let run = encode(&enc, true, mutant);
            prop_assert!(oracle(&enc, &run.events).is_ok());
            Ok(())
        });
        assert!(found.is_err(), "{name} survived");
    }
}

// ---- the line.

#[test]
fn the_line_covers_a_window_by_head() {
    let mut totals = Totals::default();
    let note = EncoderNote {
        dispatches: 4, members: 3, sites_now: 3, barriers_now: 6, sites: 1, barriers: 2, waves: 1, waves_now: 3, live_hazard: 1,
        fences: 1, ..EncoderNote::default()
    };
    totals.add(head_index("914E8614aaaaaaaa"), Mode::Shadow, &note);
    let line = totals.take_line().expect("the first encoder logs");
    // Net, by what off encoded: 6 + 1 barriers against 2 + 0 + 1.
    assert!(line.contains(" base=off encoders=1 skip_unbacked=0 skip_direct=0 dispatches=4 members=3 sites_now=3 sites=1 merged=2 \
        waves_now=3 waves=1 barriers_now=6 barriers=2 hazard_now=1 hazard_barriers=0 fences=1 barriers_saved=4 "), "{line}");
    assert!(line.contains("heads=914e8614:1/1/2/4/0,9146291b:0/0/0/0/0,4e7bba07:0/0/0/0/0,91b10a73:0/0/0/0/0,other:0/0/0/0/0"), "{line}");
    // The next window starts empty and logs after `WINDOW` encoders. Under
    // `1` the base is the plan in place: no saving to claim.
    for _ in 1..WINDOW {
        totals.add(head_index("ffffffff"), Mode::On, &EncoderNote { mismatch: 1, retranslated: 2, ..EncoderNote::default() });
        assert!(totals.take_line().is_none());
    }
    totals.skip(Skip::Unbacked);
    let line = totals.take_line().expect("a full window");
    assert!(line.starts_with("[vm-hazard-xlate] line=2 "), "{line}");
    assert!(line.contains(&format!(" base=in_place encoders={} skip_unbacked=1 ", WINDOW - 1)), "{line}");
    assert!(line.contains(" barriers_saved=n/a "), "{line}");
    assert!(line.contains(&format!("mismatch={} retranslated={} ", WINDOW - 1, 2 * (WINDOW - 1))), "{line}");
    assert!(line.contains(&format!("other:{}/0/0/n/a/{}", WINDOW - 1, WINDOW - 1)), "{line}");
}

#[test]
fn an_encoder_takes_its_head_and_live_side() {
    let enc = Enc::new(vec![Op::D(D::indirect(0)), Op::D(D::indirect(1))]);
    let run = encode(&enc, true, Mutant::default());
    let mut on = Encoder::new(Mode::On, "4e7bba07ffbe5625", &run.dry, &enc.base_plan(), &run.plan);
    assert_eq!(on.head, 2);
    assert_eq!(on.live().cloned(), Some(Live::new(&run.dry, Mode::On)));
    assert_eq!((on.note.sites_now, on.note.sites, on.note.members), (2, 1, 2));
    let mut shadow = Encoder::new(Mode::Shadow, "x", &run.dry, &enc.base_plan(), &run.plan);
    assert!(shadow.live().is_none());
    assert_eq!(shadow.head, HEADS.len());
}

// ---- pins of what the host cannot run.

fn backend_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend")
}

fn source(path: &str) -> String {
    std::fs::read_to_string(backend_path().join(path)).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// Every source of `metal_ccs_hazards` (one file, or its split folder).
fn hazards_source() -> String {
    let mut text = std::fs::read_to_string(backend_path().join("metal_ccs_hazards.rs")).unwrap_or_default();
    if let Ok(dir) = std::fs::read_dir(backend_path().join("metal_ccs_hazards")) {
        let mut paths: Vec<_> = dir.flatten().map(|entry| entry.path()).collect();
        paths.sort();
        for path in paths {
            text += &std::fs::read_to_string(path).unwrap_or_default();
        }
    }
    text
}

/// R7 (M1, M2, M8): the collector reads `(max_count − 1) · stride + 12`
/// argument bytes and 4 count bytes, as an `Origin::Indirect` read, for
/// every collected indirect dispatch: the translator's input
/// (`Layout::input_bytes` with a dispatch's 3 record words) and count.
#[test]
fn the_argument_read_is_the_translators_input() {
    let hazards = hazards_source();
    let body = hazards.split("fn indirect(&mut self, args: &MetalIndirectArgs)").nth(1).expect("DispatchAccess::indirect");
    let body = &body[..body.find("\n        }\n").expect("its end")];
    assert!(body.contains("let bytes = u64::from(last) * u64::from(args.stride) + 12;"), "{body}");
    assert!(body.contains("self.buffer(Origin::Indirect, &args.buffer, args.offset, bytes, Kind::Read"), "{body}");
    assert!(body.contains("self.buffer(Origin::Indirect, buffer, *offset, 4, Kind::Read"), "{body}");
    // The collect path and `indirect_reads` both list it.
    assert!(hazards.matches("access.indirect(args);").count() >= 2);
    let indirect = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../victory-metal/src/indirect.rs"))
        .expect("victory-metal's indirect.rs");
    assert!(indirect.contains("IndirectKind::Dispatch => (2, 3, None, None),"));
    assert!(indirect.contains("u64::from(count.saturating_sub(1)) * u64::from(stride) + u64::from(record_bytes)"));
    let record_bytes: u32 = 3 * 4;
    for max_count in [1u32, 3] {
        for stride in [12u32, 16] {
            let collected = u64::from(max_count - 1) * u64::from(stride) + 12;
            let input = u64::from(max_count.saturating_sub(1)) * u64::from(stride) + u64::from(record_bytes);
            assert_eq!(collected, input, "max_count={max_count} stride={stride}");
        }
    }
}

/// The encoder loop's wiring (Windows only, so no host test runs it).
#[test]
fn wiring_metal_render_calls_the_lever() {
    let render = source("metal_render.rs");
    for call in [
        "xlate_wave::EncoderGate { mode: xlate_mode, interval: xlate_interval, memo: xlate_memo, skip: _ } =",
        "xlate_wave::gate_env(forced, backed, || translated.iter().any(Option::is_some));",
        "let interval = if !xlate_interval { IndirectInterval::Off } else if forced { IndirectInterval::On } else { indirect_interval };",
        "if xlate_memo && access_memo.is_none() {",
        "let mut xlate_waves = xlate_mode.and_then(|mode| self.hazard_xlate_plan(mode, &first.shader.hash, scope_head, &ops[start..i], start,",
        "&cmds, &grids, &translated, &direct_routes, access_memo.as_mut(), &window_entries, xlate_wave::Collects { backed, rt: rt_wave, sole }, &mut plan));",
        "if xlate_waves.as_mut().and_then(xlate_wave::Encoder::live).is_some_and(|live| !live.site(first, end)) {",
        "let early = if let Some(live) = xlate_waves.as_mut().and_then(xlate_wave::Encoder::live)",
        "&& let Some((wave, access)) = hazards.as_mut().zip(access)",
        "&& (matches!(c.grid, ComputeGrid::Direct(_)) || translated[n].as_ref().is_some_and(|batch| batch.records().next().is_some()))",
        "live.first_record(n, &mut hazard_xlate_batch::FirstRecord { n, cmd: c, access, steps: &mut steps, wave,",
        "twins: (&mut heap_dry, &mut heap_v2), hazards: &mut hazard_tally, state: &mut state,",
        "census: census_on.then_some(&mut tally), translator, translated: &translated, counter: clamps.as_ref(),",
        "counts: (&mut xlate_passes, &mut xlate_sites) });",
        "if !(early && k == 0) {",
        "live.decided(n, k, decision);",
        "encoder.finish(hazard_tally.dispatches, hazard_tally.concurrent, hazard_tally.barriers);",
    ] {
        assert_eq!(render.matches(call).count(), 1, "{call}");
    }
    // The memo G2 asks for (Y1); a site skipped after a mismatch is not
    // encoded (Y2); a later record is decided as a repeat (Y5).
    for block in [
        "if xlate_memo && access_memo.is_none() {\n                        access_memo = Some(fast_compute_plan::AccessMemo::default());\n                    }",
        ".is_some_and(|live| !live.site(first, end)) {\n                                    continue;\n                                }",
        "let decision = hazard_dispatch(Some(&mut steps), wave, access, &mut hazard_tally, k > 0, &c.shader.hash, true);",
    ] {
        assert_eq!(render.matches(block).count(), 1, "{block}");
    }
    // The first record decided early is marked so: no arm decides it again (V15).
    assert!(render.contains(
        "counts: (&mut xlate_passes, &mut xlate_sites) });\n                            true\n                        } else { false };"
    ));
    // The grid arm decides only when its record was not decided early.
    assert!(render.contains(
        "if !early {\n                                        hazard_dispatch(Some(&mut steps), wave, access, &mut hazard_tally, false, &c.shader.hash, false);"
    ));
    // The site arm takes its plan before it may skip (positional, R11).
    let site_arm = render.split("ComputeStep::TranslateSite { first, end } => {\n").nth(1).expect("the site arm");
    let take = site_arm.find("site_plans.next()").expect("the plan taken");
    let skip = site_arm.find("live.site(first, end)").expect("the skip");
    assert!(take < skip);
}

/// P2-1: the steps `Live::first_record` drives, as the encoder loop encodes
/// them: a barrier only where the last step is none, the wave and its dry
/// twins cleared on `clear`; the translation as `ComputeStep::Translate`
/// encodes one (helpers compacted, counted); the decision with its barrier.
/// The whole text: any edit is a change to review here.
#[test]
fn wiring_the_first_record_steps() {
    let feed = source("metal_render/hazard_xlate_batch.rs");
    assert!(feed.contains(r#"impl xb::LiveLoop for FirstRecord<'_, '_> {
    fn barrier(&mut self, clear: bool) -> bool {
        let added = !matches!(self.steps.last(), Some(Compute::Barrier));
        if added {
            self.steps.push(Compute::Barrier);
        }
        if clear {
            self.wave.clear();
            if let Some(dry) = self.twins.0.as_mut() { dry.clear(); }
            if let Some(v2) = self.twins.1.as_mut() { v2.clear(); }
        }
        added
    }

    fn translate(&mut self) {
        let batch = self.translated[self.n].as_ref().expect("G2 translates a translated dispatch");
        let start = self.steps.len();
        self.translator.expect("translated").append_steps(batch, self.counter.expect("prepared with the translations"), self.steps);
        let stats = batch.dispatch_stats();
        frame_profile::note_indirect(&stats);
        self.state.compact_helper_steps(self.steps, start, true);
        if let Some(tally) = self.census.as_deref_mut() {
            tally.helper(dispatch_census::Helper::IndirectArgs, native_dispatches(&self.steps[start..]));
        }
        *self.counts.0 += stats.helpers;
        *self.counts.1 += 1;
    }

    fn decide(&mut self) -> WaveDecision {
        hazard_dispatch(Some(self.steps), self.wave, self.access, self.hazards, false, &self.cmd.shader.hash,
            matches!(self.cmd.grid, ComputeGrid::Indirect(_)))
    }
}
"#));
}

/// SPEC holes D, E: the dry plan's wave is the live constructor of the
/// scope head, quiet; its collects are the live loop's (memo, `Collects`);
/// its steps are the live plan's without translations; its dispatches'
/// records, members and ambient fences are the live loop's.
#[test]
fn wiring_the_dry_plan_is_the_live_one() {
    let feed = source("metal_render/hazard_xlate_batch.rs");
    assert!(!feed.contains("dry_for_head"));
    assert!(feed.contains(r#"    ) -> Option<xb::Encoder> {
        xb::routes_allow(routes.iter().any(|route| matches!(route, direct_indirect::Route::Direct { .. }))).ok()?;
        let stripped_grids: Vec<DispatchGrid> = grids.iter().copied().map(xb::stripped).collect();
        let mut stripped = Vec::new();
        // As the live loop plans a hazard-ordered encoder: concurrent, helpers fenced.
        fill_title_pass_plan(ops, start, cmds.len(), &stripped_grids, true, true, &mut stripped);
        // The live wave's constructor (SPEC hole D), quiet: no `[vm-rt-resolve-batch]` count.
        let mut wave = HazardWave::for_head(scope_head).quiet();
        let mut feed = Feed { backend: self, cmds, translated, memo, windows, collects };
        let dry = xb::dry_plan(&stripped, cmds.len(), &mut wave, &mut feed);
        let mut batched = Vec::new();
        xb::batched_plan(&stripped, &dry.sites, &mut batched);
        let encoder = xb::Encoder::new(mode, head, &dry, plan, &batched);
        if mode.encodes() {
            *plan = batched;
        }
        Some(encoder)
    }
"#));
    assert!(feed.contains(r#"impl Dispatches for Feed<'_, '_> {
    fn records(&self, n: usize) -> usize {
        match &self.cmds[n].grid {
            ComputeGrid::Direct(_) => 1,
            ComputeGrid::Indirect(_) => self.translated.get(n).and_then(Option::as_ref).map_or(0, |batch| batch.records().count()),
        }
    }

    fn translated(&self, n: usize) -> bool {
        self.translated.get(n).is_some_and(Option::is_some)
    }

    fn ambient(&self, n: usize) -> bool {
        self.cmds[n].ambient.is_some()
    }

    fn with_access(&mut self, n: usize, decide: &mut dyn FnMut(&DispatchAccess, &str, bool)) {
        let cmd = self.cmds[n];
        let mut fresh = None;
        let xb::Collects { backed, rt, sole } = self.collects;
        let access = self.backend.collect_planned(self.memo.as_deref_mut(), &mut fresh, cmd, self.windows, backed, rt, sole);
        decide(access, &cmd.shader.hash, matches!(cmd.grid, ComputeGrid::Indirect(_)));
        if let Some(access) = fresh.take() {
            access.recycle();
        }
    }
}
"#));
    // The live loop collects with the same memo and parameters, on the same head.
    let render = source("metal_render.rs");
    assert!(render.contains("Some(self.collect_planned(access_memo.as_mut(), &mut fresh, c, &window_entries, backed, rt_wave, sole))"));
    assert!(render.contains("let mut hazards = (concurrent_mode == Some(ConcurrentCs::Hazards)).then(|| HazardWave::for_head(scope_head));"));
}


/// The narrowed barrier on a member that has an open site.
/// D0, a member, opens a site, stores X and reads a texture. D1, a member, reads X: its dry
/// decision is a barrier of buffers alone (the site is open), so it takes a site of its own and
/// both waves start over there. Without that clear the dry wave keeps D0's texture read: D2,
/// which writes the texture, begins a dry wave the live one joins, and D3, which writes D1's
/// count, mismatches with nothing drifted.
#[test]
fn a_narrowed_barrier_on_a_member_of_an_open_site_keeps_the_waves_together() {
    let mut reader = D::indirect(1).reads(&[3]);
    reader.count = Some(2);
    let enc = Enc::new(vec![
        Op::D(D::indirect(0).writes(&[3]).tex_read()),
        Op::D(reader),
        Op::D(D::grid().tex_write()),
        Op::D(D::grid().writes(&[2])),
    ]);
    for rules in [Rules::Set { narrow: true, particle: false, rt: false }, Rules::Base] {
        let run = encode_in(&enc, Some(Mode::On), Mutant::default(), rules);
        assert_eq!(sites_of(&run.plan), [(0, 1), (1, 2)], "{rules:?}");
        let live = live(&run);
        assert!(!live.mismatch, "{rules:?}: {:?}\n{:?}", run.plan, run.events);
        assert_eq!((live.dry_stricter, live.retranslated, live.in_place), (0, 0, 0), "{rules:?}");
        oracle(&enc, &run.events).unwrap();
    }
}
