//! The encoder loop's side of `VICTORY_METAL_HAZARD_XLATE_BATCH` (G2): the
//! encoder's dispatches as the host-tested `metal_hazard_xlate_batch` reads
//! them, its dry plan, and the steps `Live::first_record` drives on a
//! dispatch's first record. Every decision is that module's; this file only
//! feeds it. The host cannot build it: `wiring_*` pin its text.

use victory_metal::Compute;
use victory_metal::indirect::{ClampCounter, IndirectBatch, IndirectTranslator};

use super::super::metal_ccs_hazards::{EncoderHazards, HeapResolveDry, HeapResolveV2Plan, WaveDecision};
use super::super::metal_const_window::Entries;
use super::super::metal_hazard_xlate_batch::{self as xb, Dispatches};
use super::fast_compute_plan::AccessMemo;
use super::pass_state::ComputePassState;
use super::{
    ComputeGrid, ComputeStep, DispatchAccess, DispatchGrid, HazardWave, MetalBackend, MetalCmd, MetalOp, direct_indirect,
    dispatch_census, fill_title_pass_plan, frame_profile, hazard_dispatch, native_dispatches,
};

/// The encoder's dispatches, collected as its live loop collects them.
struct Feed<'a, 'm> {
    backend: &'a MetalBackend,
    cmds: &'a [&'a MetalCmd],
    translated: &'a [Option<IndirectBatch<'a>>],
    memo: Option<&'m mut AccessMemo>,
    windows: &'a Entries,
    collects: xb::Collects,
}

impl Dispatches for Feed<'_, '_> {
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

impl MetalBackend {
    /// G2's plan of a hazard-ordered encoder its gate took (`mode`): the
    /// encoder of `cmds` (ops `ops`, from op index `start`), headed by
    /// `head`, its waves decided under `scope_head` (R1's `EncoderPlan`)
    /// with the live loop's `memo` and `collects` (SPEC holes D, E). `plan`
    /// is the encoder's plan (under `1` its interval off), which the batched
    /// plan replaces under `1`. `None`: the encoder keeps its plan (a direct
    /// route, R3).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hazard_xlate_plan(
        &self, mode: xb::Mode, head: &str, scope_head: &str, ops: &[&MetalOp], start: usize, cmds: &[&MetalCmd],
        grids: &[DispatchGrid], translated: &[Option<IndirectBatch<'_>>], routes: &[direct_indirect::Route],
        memo: Option<&mut AccessMemo>, windows: &Entries, collects: xb::Collects, plan: &mut Vec<ComputeStep>,
    ) -> Option<xb::Encoder> {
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
}

/// The live loop on dispatch `n`'s first record (`xb::LiveLoop`): its
/// steps, its wave and the wave's dry twins, the translation's inputs, and
/// the counts the loop keeps.
pub(super) struct FirstRecord<'s, 'a> {
    pub(super) n: usize,
    pub(super) cmd: &'s MetalCmd,
    pub(super) access: &'s DispatchAccess,
    pub(super) steps: &'s mut Vec<Compute<'a>>,
    pub(super) wave: &'s mut HazardWave,
    pub(super) twins: (&'s mut Option<HeapResolveDry>, &'s mut Option<HeapResolveV2Plan>),
    pub(super) hazards: &'s mut EncoderHazards,
    pub(super) state: &'s mut ComputePassState,
    pub(super) census: Option<&'s mut dispatch_census::EncoderTally>,
    pub(super) translator: Option<&'a IndirectTranslator>,
    pub(super) translated: &'a [Option<IndirectBatch<'a>>],
    pub(super) counter: Option<&'a ClampCounter>,
    /// `xlate_passes`, `xlate_sites`.
    pub(super) counts: (&'s mut u64, &'s mut u64),
}

impl xb::LiveLoop for FirstRecord<'_, '_> {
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
