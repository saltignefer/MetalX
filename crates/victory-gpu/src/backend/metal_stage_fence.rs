//! `VICTORY_METAL_STAGE_FENCE_FRAGMENT` (#5924 L4-2): a render encoder's
//! wait on the intra-buffer fence chain blocks only the fragment and tile
//! stages when nothing its pre-fragment stages touch can be written by an
//! earlier encoder of the buffer. Vertex, object and mesh work of the pass
//! then runs beside the compute before it (`waitForFence:beforeStages:`).
//!
//! - `0` (default, and any other value): every wait blocks every stage.
//! - `shadow`: waits stay whole; each pass the [`decide`] solver would narrow
//!   is checked by [`oracle`] against the pass's encoded steps. A narrowing
//!   the oracle finds a dependency for counts as a mismatch and warns.
//! - `1`: a pass is narrowed only when [`decide`] narrows it and the oracle
//!   finds no dependency on its steps.
//!
//! Indirect arguments, alias or unknown footprints and every merged subpass
//! keep the whole wait. Earlier encoders' footprints are unknown at the
//! render site ([`choose`] plans against [`Writers::Any`]): only a pass
//! whose pre-fragment stages touch no GPU-writable memory narrows.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    /// `1` and `shadow` exactly; everything else, unset included, is off.
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(victory_flags::flag_var!("VICTORY_METAL_STAGE_FENCE_FRAGMENT").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal render waits may skip pre-fragment stages (VICTORY_METAL_STAGE_FENCE_FRAGMENT)");
        }
        mode
    })
}

// MTLRenderStages bits (as `victory_metal::intra_fence`).
pub(crate) const VERTEX: u8 = 1;
pub(crate) const FRAGMENT: u8 = 2;
pub(crate) const TILE: u8 = 4;
pub(crate) const OBJECT: u8 = 8;
pub(crate) const MESH: u8 = 16;
pub(crate) const ALL_STAGES: u8 = VERTEX | FRAGMENT | TILE | OBJECT | MESH;
pub(crate) const PRE_FRAGMENT: u8 = VERTEX | OBJECT | MESH;
/// The stages a narrowed wait blocks.
pub(crate) const NARROW_WAIT: u8 = FRAGMENT | TILE;

/// What the earlier encoders of the buffer may have written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Writers {
    /// Unknown footprints: any GPU-writable memory.
    Any,
    /// Exactly these buffers (the model's known footprints; production has
    /// none yet).
    #[cfg_attr(not(test), allow(dead_code))]
    Only(Vec<u64>),
}

impl Writers {
    fn may_write(&self, buffer: u64) -> bool {
        match self {
            Self::Any => true,
            Self::Only(set) => set.contains(&buffer),
        }
    }
}

// ---------------------------------------------------------------- solver

/// What one draw's pre-fragment stages read, from its recorded command
/// (pipeline reflection and bindings), not from the encoded steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrawFacts {
    pub(crate) fetch: Fetch,
    /// Vertex buffers the input assembler fetches.
    pub(crate) vertex_buffers: Vec<u64>,
    /// The vertex or mesh shader reads memory through bindings (tables,
    /// root descriptors, the heap, constant windows, guest roots).
    pub(crate) shader_reads: bool,
    /// The vertex or mesh shader stores to memory.
    pub(crate) shader_writes: bool,
    /// Merged subpass of the encoder the draw belongs to (0 = first).
    pub(crate) subpass: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Fetch {
    /// No index buffer and no indirect arguments (indices staged by the CPU too).
    Direct,
    Indexed { index_buffer: u64 },
    Indirect { args: u64, index_buffer: Option<u64> },
    /// Drawn some other way (rectangles, geometry emulation): its
    /// pre-fragment footprint is not known.
    Unknown,
}

/// Why a wait keeps every stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Indirect arguments an earlier encoder may have written.
    Indirect,
    /// A pre-fragment read or write of unknown footprint (bindless, alias).
    Alias,
    /// Only a later merged subpass reads an earlier encoder's output before
    /// its fragment stage.
    Merge,
    /// Vertex or index fetch of a buffer an earlier encoder may have written.
    VertexRead,
}

/// The production solver: `Ok` when the pass's waits may skip its
/// pre-fragment stages, else the strongest reason to keep them. An empty
/// pass is unknown and refused.
pub(crate) fn decide(writers: &Writers, draws: &[DrawFacts]) -> Result<(), Refusal> {
    if draws.is_empty() {
        return Err(Refusal::Alias);
    }
    let (mut indirect, mut alias, mut later, mut first) = (false, false, false, false);
    for draw in draws {
        let mut hit = false;
        match &draw.fetch {
            Fetch::Direct => {}
            Fetch::Indexed { index_buffer } => hit |= writers.may_write(*index_buffer),
            Fetch::Indirect { args, index_buffer } => {
                indirect |= writers.may_write(*args);
                hit |= index_buffer.is_some_and(|b| writers.may_write(b));
            }
            Fetch::Unknown => alias = true,
        }
        if draw.shader_reads || draw.shader_writes {
            alias = true;
        }
        hit |= draw.vertex_buffers.iter().any(|&b| writers.may_write(b));
        if hit {
            if draw.subpass == 0 { first = true } else { later = true }
        }
    }
    if indirect {
        Err(Refusal::Indirect)
    } else if alias {
        Err(Refusal::Alias)
    } else if first {
        Err(Refusal::VertexRead)
    } else if later {
        Err(Refusal::Merge)
    } else {
        Ok(())
    }
}

/// The stages the pass's waits block.
#[cfg(test)]
fn wait_stages(decision: Result<(), Refusal>) -> u8 {
    if decision.is_ok() { NARROW_WAIT } else { ALL_STAGES }
}

// ---------------------------------------------------------------- oracle

/// One encoded render step as the oracle sees it: what it binds or fetches
/// before the fragment stage, from the command stream itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// A pipeline whose pre-fragment shader, by its reflection, reads
    /// (`reads`) or stores (`writes`) memory through its bindings.
    Pipeline { stage: u8, reads: bool, writes: bool },
    /// A buffer bound to a pre-fragment stage (`stage`).
    Bind { stage: u8, buffer: u64 },
    /// A draw: its index buffer and indirect arguments.
    Draw { stage: u8, index_buffer: Option<u64>, args: Option<u64> },
    /// A draw whose pre-fragment accesses the steps do not show (the
    /// encoder's steps always show them; kept for the model's opaque draws).
    #[cfg_attr(not(test), allow(dead_code))]
    Opaque,
}

/// A dependency of a pre-fragment access on the earlier encoders that the
/// wait (`wait`) does not cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Violation {
    pub(crate) stage: u8,
    /// The buffer, or `None` for a shader access of unknown footprint.
    pub(crate) buffer: Option<u64>,
}

/// The full dependency graph of the pass against its predecessors: every
/// pre-fragment access each draw makes with the bindings live at that draw,
/// joined with what the earlier encoders may have written. `cpu_only` are
/// buffers no GPU encoder writes (the staging ring, descriptor heaps). An
/// edge whose stage `wait` leaves unblocked is a violation.
pub(crate) fn oracle(writers: &Writers, cpu_only: &[u64], steps: &[Step], wait: u8) -> Vec<Violation> {
    let mut out = Vec::new();
    let mut bound: Vec<(u8, u64)> = Vec::new();
    let mut shader: Option<(u8, bool)> = None;
    let edge = |stage: u8, buffer: Option<u64>, out: &mut Vec<Violation>| {
        let dependent = match buffer {
            None => true,
            Some(b) => !cpu_only.contains(&b) && writers.may_write(b),
        };
        if dependent && stage & !wait != 0 {
            out.push(Violation { stage, buffer });
        }
    };
    for step in steps {
        match *step {
            Step::Pipeline { stage, reads, writes } => shader = Some((stage, reads || writes)),
            // A rebound slot keeps the earlier buffer too: over-approximate.
            Step::Bind { stage, buffer } => {
                if !bound.contains(&(stage, buffer)) {
                    bound.push((stage, buffer));
                }
            }
            Step::Draw { stage, index_buffer, args } => {
                // Indirect arguments are read before any shader stage runs.
                if let Some(args) = args {
                    edge(PRE_FRAGMENT, Some(args), &mut out);
                }
                if let Some(index) = index_buffer {
                    edge(stage, Some(index), &mut out);
                }
                for &(s, b) in &bound {
                    edge(s, Some(b), &mut out);
                }
                match shader {
                    Some((s, true)) => edge(s, None, &mut out),
                    Some((_, false)) => {}
                    None => edge(stage, None, &mut out),
                }
            }
            Step::Opaque => edge(PRE_FRAGMENT, None, &mut out),
        }
    }
    out
}

// ---------------------------------------------------------------- census

/// Per-pass outcome, for the profile line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Narrowed (`1`), or would be (`shadow`), with the oracle's assent.
    Narrowed,
    Refused(Refusal),
    /// The solver narrowed and the oracle found a dependency.
    Mismatch,
}

/// The solver's decision checked by the oracle: what the pass's waits block
/// and how to count it. With `apply` off (`shadow`) the waits stay whole.
pub(crate) fn plan(writers: &Writers, cpu_only: &[u64], draws: &[DrawFacts], steps: &[Step], apply: bool) -> (u8, Outcome) {
    match decide(writers, draws) {
        Err(why) => (ALL_STAGES, Outcome::Refused(why)),
        Ok(()) => {
            let violations = oracle(writers, cpu_only, steps, NARROW_WAIT);
            if !violations.is_empty() {
                static MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(?violations, mismatches = n, "VICTORY_METAL_STAGE_FENCE_FRAGMENT: the solver narrowed a render wait the dependency graph needs whole");
                }
                (ALL_STAGES, Outcome::Mismatch)
            } else {
                (if apply { NARROW_WAIT } else { ALL_STAGES }, Outcome::Narrowed)
            }
        }
    }
}

/// One pass's outcome on the profile line (`stages`: what its waits block).
#[cfg(windows)]
pub(crate) fn count(outcome: Outcome, stages: u8) {
    use crate::backend::metal_frame_profile::{Counter, count};
    count(Counter::StageFenceFencedPasses, 1);
    count(match outcome {
        Outcome::Narrowed => Counter::StageFenceEligible,
        Outcome::Mismatch => Counter::StageFenceMismatch,
        Outcome::Refused(Refusal::Indirect) => Counter::StageFenceRefusedIndirect,
        Outcome::Refused(Refusal::Alias) => Counter::StageFenceRefusedAlias,
        Outcome::Refused(Refusal::Merge) => Counter::StageFenceRefusedMerge,
        Outcome::Refused(Refusal::VertexRead) => Counter::StageFenceRefusedVertexRead,
    }, 1);
    if stages == NARROW_WAIT {
        count(Counter::StageFenceNarrowed, 1);
    }
}

// ---------------------------------------------------------------- wiring

/// What a fenced render encoder's waits block under `mode`, and the outcome
/// to count (`None`: nothing was planned). `fenced`: the buffer has a fence
/// chain. `draws` and `graph` (the CPU-only buffers and the oracle's steps)
/// are built only when needed: nothing at `0` or without a chain, no graph
/// for a pass the solver refuses. Earlier encoders' footprints are unknown
/// here, so the solver plans against [`Writers::Any`].
pub(crate) fn choose(
    mode: Mode,
    fenced: bool,
    draws: impl FnOnce() -> Vec<DrawFacts>,
    graph: impl FnOnce() -> (Vec<u64>, Vec<Step>),
) -> (u8, Option<Outcome>) {
    if mode == Mode::Off || !fenced {
        return (ALL_STAGES, None);
    }
    let writers = Writers::Any;
    let draws = draws();
    if let Err(why) = decide(&writers, &draws) {
        return (ALL_STAGES, Some(Outcome::Refused(why)));
    }
    let (cpu_only, steps) = graph();
    let (stages, outcome) = plan(&writers, &cpu_only, &draws, &steps, mode == Mode::On);
    (stages, Some(outcome))
}

/// How a draw is called, as plain data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    /// No index buffer and no arguments buffer (CPU-staged indices too).
    Direct,
    Indexed { index_buffer: u64 },
    Indirect { args: u64 },
    IndexedIndirect { args: u64, index_buffer: u64 },
}

/// A recorded draw as plain data: what the solver's rule reads of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrawRecord {
    pub(crate) call: Call,
    /// Geometry emulation (object stage) or rectangles.
    pub(crate) geometry: bool,
    pub(crate) vertex_buffers: Vec<u64>,
    /// The primary (vertex or mesh) stage's translation lists resources it uses.
    pub(crate) uses_resources: bool,
    /// The draw binds descriptor tables, guest roots or constant windows
    /// to the primary stage.
    pub(crate) binds_memory: bool,
    /// The primary stage stores to buffers or images.
    pub(crate) stores: bool,
}

/// The solver's facts of one draw.
pub(crate) fn facts(draw: &DrawRecord, subpass: u16) -> DrawFacts {
    let fetch = if draw.geometry {
        Fetch::Unknown
    } else {
        match draw.call {
            Call::Direct => Fetch::Direct,
            Call::Indexed { index_buffer } => Fetch::Indexed { index_buffer },
            Call::Indirect { args } => Fetch::Indirect { args, index_buffer: None },
            Call::IndexedIndirect { args, index_buffer } => Fetch::Indirect { args, index_buffer: Some(index_buffer) },
        }
    };
    DrawFacts {
        fetch,
        vertex_buffers: draw.vertex_buffers.clone(),
        shader_reads: draw.uses_resources || draw.binds_memory,
        shader_writes: draw.stores,
        subpass,
    }
}

/// The merged subpass of each encoded draw. `ops` are the encoder's ops in
/// order, `Some(draw)` for a draw; `encoded` are the draws that made it into
/// the encoder, a subsequence of them. A non-draw op after a draw opens the
/// next subpass. One pass over both.
pub(crate) fn subpasses<T: PartialEq>(ops: impl IntoIterator<Item = Option<T>>, encoded: &[T]) -> Vec<u16> {
    let mut out = Vec::with_capacity(encoded.len());
    let (mut subpass, mut seen_draw) = (0u16, false);
    for op in ops {
        if out.len() == encoded.len() {
            break;
        }
        match op {
            Some(draw) => {
                seen_draw = true;
                if draw == encoded[out.len()] {
                    out.push(subpass);
                }
            }
            None if seen_draw => {
                subpass = subpass.saturating_add(1);
                seen_draw = false;
            }
            None => {}
        }
    }
    // Draws not found among the ops (none in practice) count as the first.
    out.resize(encoded.len(), 0);
    out
}

/// Whether a pre-fragment shader reaches memory, by its reflection: any
/// root binding (`root_bindings`: root CBVs, SRVs, UAVs, root-indexed
/// views, constant windows) or a user-data word that is not a root
/// constant or a sampler.
pub(crate) fn reaches_memory(user_roots: impl IntoIterator<Item = victory_shader::RootType>, root_bindings: usize) -> bool {
    use victory_shader::RootType;
    root_bindings != 0
        || user_roots.into_iter().any(|root| !matches!(root, RootType::Constants | RootType::ImmediateSampler | RootType::SamplerHeap))
}

/// An encoded render step as plain data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoded {
    Pipeline(u64),
    VertexBuffer(u64),
    MeshBuffer(u64),
    ObjectBuffer(u64),
    UseBuffer { buffer: u64, stages: u8 },
    Draw,
    DrawIndexed { index_buffer: u64 },
    DrawIndirect { args: u64 },
    DrawIndexedIndirect { index_buffer: u64, args: u64 },
    /// Anything that neither binds for nor starts pre-fragment work.
    Other,
}

/// The oracle's steps. `pipelines` maps each pipeline handle of the pass
/// to its `Step::Pipeline` (sorted by handle); a pipeline not in it (a
/// helper's) is an unknown shader that reads and stores.
pub(crate) fn steps(encoded: impl IntoIterator<Item = Encoded>, pipelines: &[(u64, Step)]) -> Vec<Step> {
    let mut stage = PRE_FRAGMENT;
    let mut out = Vec::new();
    for e in encoded {
        out.push(match e {
            Encoded::Pipeline(handle) => {
                let step = pipelines.binary_search_by_key(&handle, |&(h, _)| h)
                    .map_or(Step::Pipeline { stage: PRE_FRAGMENT, reads: true, writes: true }, |i| pipelines[i].1.clone());
                if let Step::Pipeline { stage: s, .. } = step { stage = s; }
                step
            }
            Encoded::VertexBuffer(buffer) => Step::Bind { stage: VERTEX, buffer },
            Encoded::MeshBuffer(buffer) => Step::Bind { stage: MESH, buffer },
            Encoded::ObjectBuffer(buffer) => Step::Bind { stage: OBJECT, buffer },
            Encoded::UseBuffer { buffer, stages } if stages & PRE_FRAGMENT != 0 => Step::Bind { stage: stages & PRE_FRAGMENT, buffer },
            Encoded::Draw => Step::Draw { stage, index_buffer: None, args: None },
            Encoded::DrawIndexed { index_buffer } => Step::Draw { stage, index_buffer: Some(index_buffer), args: None },
            Encoded::DrawIndirect { args } => Step::Draw { stage, index_buffer: None, args: Some(args) },
            Encoded::DrawIndexedIndirect { index_buffer, args } => Step::Draw { stage, index_buffer: Some(index_buffer), args: Some(args) },
            Encoded::UseBuffer { .. } | Encoded::Other => continue,
        });
    }
    out
}

/// The Windows wiring: plain records from `MetalDrawCmd` and `Render`
/// steps, one field or variant each; the rules are the functions above.
#[cfg(windows)]
pub(crate) mod wire {
    use super::*;
    use crate::backend::metal_render::{MetalDrawCall, MetalDrawCmd, MetalOp};
    use std::sync::Arc;
    use victory_metal::render::Render;

    pub(crate) fn draw_facts(ops: &[&MetalOp], encoded: &[&Arc<MetalDrawCmd>]) -> Vec<DrawFacts> {
        let ops = ops.iter().map(|op| match op {
            MetalOp::Draw(d) => Some(Arc::as_ptr(d)),
            _ => None,
        });
        let pointers: Vec<_> = encoded.iter().map(|d| Arc::as_ptr(d)).collect();
        let subpasses = subpasses(ops, &pointers);
        encoded.iter().zip(subpasses).map(|(d, subpass)| facts(&record(d), subpass)).collect()
    }

    fn record(d: &MetalDrawCmd) -> DrawRecord {
        let call = match &d.call {
            MetalDrawCall::Draw { .. } | MetalDrawCall::DrawGenerated { .. } | MetalDrawCall::DrawMesh { .. } => Call::Direct,
            MetalDrawCall::DrawIndexed { index_buffer, .. } => Call::Indexed { index_buffer: index_buffer.handle() },
            MetalDrawCall::DrawIndirect { args, .. } | MetalDrawCall::DrawExpandedIndirect { args, .. }
            | MetalDrawCall::DrawMeshIndirect { args } => Call::Indirect { args: args.buffer.handle() },
            MetalDrawCall::DrawIndexedIndirect { args, index_buffer, .. } => {
                Call::IndexedIndirect { args: args.buffer.handle(), index_buffer: index_buffer.handle() }
            }
        };
        let primary = &d.pso.primary_translation;
        DrawRecord {
            call,
            geometry: d.pso.geometry.is_some(),
            vertex_buffers: d.vertex_buffers.iter().map(|(_, b, _)| b.handle()).collect(),
            uses_resources: !primary.used.is_empty(),
            binds_memory: !d.primary_tables.is_empty() || !d.primary_guest_roots.is_empty() || !d.primary_windows.is_empty(),
            stores: primary.stores || primary.image_stores,
        }
    }

    /// The pass's CPU-only buffers (staging ring, descriptor and sampler
    /// heaps: what a shader reaches through a heap is its reflection, not
    /// the heap buffer) and the oracle's steps.
    pub(crate) fn graph(ring: Option<&victory_metal::Buffer>, steps: &[Render<'_>], encoded: &[&Arc<MetalDrawCmd>]) -> (Vec<u64>, Vec<Step>) {
        let mut cpu_only: Vec<u64> = ring.map(victory_metal::Buffer::handle).into_iter().collect();
        let mut pipelines = Vec::new();
        for d in encoded {
            cpu_only.extend([&d.heap, &d.sampler_heap].into_iter().flatten().map(|heap| heap.handle()));
            let host = &d.pso.primary_translation.host;
            let info = Step::Pipeline {
                stage: if d.pso.geometry.is_some() { OBJECT | MESH } else if d.pso.mesh { MESH } else { VERTEX },
                reads: reaches_memory(host.user_data.iter().map(|u| u.root), host.root_cbvs.len() + host.root_srvs.len()
                    + host.root_uavs.len() + host.root_indexed_views.len() + host.constant_windows.len()),
                writes: d.pso.primary_translation.stores || d.pso.primary_translation.image_stores,
            };
            pipelines.push((d.pso.pso.handle(), info.clone()));
            for twin in d.pso.depthless.get().into_iter().chain(d.pso.trim_twins.all()) {
                pipelines.push((twin.pso.handle(), info.clone()));
            }
        }
        cpu_only.sort_unstable();
        cpu_only.dedup();
        pipelines.sort_by_key(|&(h, _)| h);
        pipelines.dedup_by_key(|(h, _)| *h);
        let encoded = steps.iter().map(|step| match step {
            Render::Pipeline { pipeline } => Encoded::Pipeline(pipeline.handle()),
            Render::VertexBuffer { buffer, .. } => Encoded::VertexBuffer(buffer.handle()),
            Render::MeshBuffer { buffer, .. } => Encoded::MeshBuffer(buffer.handle()),
            Render::ObjectBuffer { buffer, .. } => Encoded::ObjectBuffer(buffer.handle()),
            Render::UseBuffer { buffer, stages } => Encoded::UseBuffer { buffer: buffer.handle(), stages: stages.0 },
            Render::Draw { .. } | Render::DrawMesh { .. } => Encoded::Draw,
            Render::DrawIndexed { index_buffer, .. } => Encoded::DrawIndexed { index_buffer: index_buffer.handle() },
            Render::DrawIndirect { args_buffer, .. } | Render::DrawMeshIndirect { args_buffer, .. } => {
                Encoded::DrawIndirect { args: args_buffer.handle() }
            }
            Render::DrawIndexedIndirect { index_buffer, args_buffer, .. } => {
                Encoded::DrawIndexedIndirect { index_buffer: index_buffer.handle(), args: args_buffer.handle() }
            }
            _ => Encoded::Other,
        });
        (cpu_only, super::steps(encoded, &pipelines))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u64 = 0xb0;
    const T: u64 = 0x70;
    const RING: u64 = 0x99;

    fn plain(subpass: u16) -> DrawFacts {
        DrawFacts { fetch: Fetch::Direct, vertex_buffers: Vec::new(), shader_reads: false, shader_writes: false, subpass }
    }

    fn fullscreen() -> Vec<Step> {
        vec![
            Step::Pipeline { stage: VERTEX, reads: false, writes: false },
            Step::Bind { stage: VERTEX, buffer: RING },
            Step::Draw { stage: VERTEX, index_buffer: None, args: None },
        ]
    }

    #[test]
    fn mode_reads_only_exact_spellings() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
        for other in ["on", "true", " 1", "Shadow", "2", ""] {
            assert_eq!(Mode::parse(Some(other)), Mode::Off, "{other:?}");
        }
        assert!(victory_flags::lookup("VICTORY_METAL_STAGE_FENCE_FRAGMENT").is_some());
    }

    #[test]
    fn a_fullscreen_pass_after_compute_narrows() {
        let draws = [plain(0)];
        assert_eq!(decide(&Writers::Any, &draws), Ok(()));
        assert!(oracle(&Writers::Any, &[RING], &fullscreen(), NARROW_WAIT).is_empty());
        assert_eq!(plan(&Writers::Any, &[RING], &draws, &fullscreen(), true), (NARROW_WAIT, Outcome::Narrowed));
        // `shadow` keeps the wait whole and counts the same outcome.
        assert_eq!(plan(&Writers::Any, &[RING], &draws, &fullscreen(), false), (ALL_STAGES, Outcome::Narrowed));
    }

    /// Loopy's L4-2 mutant `stage_narrow_keeps_all_for_indirect_args`
    /// (`bug_indirect`): compute writes B, the pass takes indirect draw
    /// arguments from B and only its fragment shader reads compute output.
    #[test]
    fn stage_narrow_keeps_all_for_indirect_args() {
        let draws = [DrawFacts { fetch: Fetch::Indirect { args: B, index_buffer: None }, ..plain(0) }];
        let writers = Writers::Only(vec![B]);
        assert_eq!(decide(&writers, &draws), Err(Refusal::Indirect));
        assert_eq!(wait_stages(decide(&writers, &draws)), ALL_STAGES);
        let steps = [Step::Pipeline { stage: VERTEX, reads: false, writes: false },
            Step::Draw { stage: VERTEX, index_buffer: None, args: Some(B) }];
        assert!(!oracle(&writers, &[], &steps, NARROW_WAIT).is_empty());
        assert!(oracle(&writers, &[], &steps, ALL_STAGES).is_empty());
        // Arguments in a buffer nothing wrote do not hold the wait.
        let other = [DrawFacts { fetch: Fetch::Indirect { args: T, index_buffer: None }, ..plain(0) }];
        assert_eq!(decide(&writers, &other), Ok(()));
    }

    /// `bug_alias`: a vertex read of unknown footprint (bindless, an alias)
    /// overlaps whatever compute wrote.
    #[test]
    fn stage_narrow_keeps_all_for_alias_or_unknown_footprint() {
        let writers = Writers::Only(vec![B]);
        let bindless = [DrawFacts { shader_reads: true, ..plain(0) }];
        assert_eq!(decide(&writers, &bindless), Err(Refusal::Alias));
        let opaque = [DrawFacts { fetch: Fetch::Unknown, ..plain(0) }];
        assert_eq!(decide(&writers, &opaque), Err(Refusal::Alias));
        let stores = [DrawFacts { shader_writes: true, ..plain(0) }];
        assert_eq!(decide(&Writers::Only(Vec::new()), &stores), Err(Refusal::Alias));
        assert_eq!(decide(&writers, &[]), Err(Refusal::Alias));
        let steps = [Step::Pipeline { stage: VERTEX, reads: true, writes: false },
            Step::Draw { stage: VERTEX, index_buffer: None, args: None }];
        assert_eq!(oracle(&writers, &[], &steps, NARROW_WAIT), [Violation { stage: VERTEX, buffer: None }]);
    }

    /// `bug_merge`: subpass 1 reads compute output only in its fragment
    /// shader, subpass 2's vertex stage reads it. The merged encoder keeps
    /// the whole wait.
    #[test]
    fn stage_narrow_keeps_all_for_a_later_merged_subpass() {
        let writers = Writers::Only(vec![B]);
        let draws = [plain(0), DrawFacts { vertex_buffers: vec![B], ..plain(1) }];
        assert_eq!(decide(&writers, &draws), Err(Refusal::Merge));
        let first = [DrawFacts { vertex_buffers: vec![B], ..plain(0) }, plain(1)];
        assert_eq!(decide(&writers, &first), Err(Refusal::VertexRead));
        let steps = [Step::Pipeline { stage: VERTEX, reads: false, writes: false },
            Step::Draw { stage: VERTEX, index_buffer: None, args: None },
            Step::Bind { stage: VERTEX, buffer: B },
            Step::Draw { stage: VERTEX, index_buffer: None, args: None }];
        assert_eq!(oracle(&writers, &[], &steps, NARROW_WAIT), [Violation { stage: VERTEX, buffer: Some(B) }]);
    }

    #[test]
    fn vertex_and_index_fetch_of_written_buffers_keep_all() {
        let writers = Writers::Any;
        let indexed = [DrawFacts { fetch: Fetch::Indexed { index_buffer: B }, ..plain(0) }];
        assert_eq!(decide(&writers, &indexed), Err(Refusal::VertexRead));
        let skinned = [DrawFacts { vertex_buffers: vec![T], ..plain(0) }];
        assert_eq!(decide(&writers, &skinned), Err(Refusal::VertexRead));
        // Indirect beats every other reason.
        let both = [DrawFacts { fetch: Fetch::Indirect { args: B, index_buffer: Some(T) }, shader_reads: true, ..plain(1) }];
        assert_eq!(decide(&writers, &both), Err(Refusal::Indirect));
    }

    /// The oracle can fail: the "narrow everything" solver is caught on a
    /// skinned pass, a mesh pass and an opaque draw.
    #[test]
    fn the_oracle_catches_a_solver_that_narrows_everything() {
        let writers = Writers::Any;
        let skinned = [Step::Pipeline { stage: VERTEX, reads: false, writes: false },
            Step::Bind { stage: VERTEX, buffer: T },
            Step::Draw { stage: VERTEX, index_buffer: Some(B), args: None }];
        assert_eq!(oracle(&writers, &[], &skinned, NARROW_WAIT).len(), 2);
        let mesh = [Step::Pipeline { stage: MESH, reads: true, writes: false },
            Step::Draw { stage: MESH, index_buffer: None, args: None }];
        assert_eq!(oracle(&writers, &[], &mesh, NARROW_WAIT), [Violation { stage: MESH, buffer: None }]);
        assert_eq!(oracle(&writers, &[], &[Step::Opaque], NARROW_WAIT).len(), 1);
        // A draw before any pipeline step is an unknown shader.
        let bare = [Step::Draw { stage: VERTEX, index_buffer: None, args: None }];
        assert_eq!(oracle(&writers, &[], &bare, NARROW_WAIT).len(), 1);
        // Nothing is a violation under the whole wait.
        for steps in [&skinned[..], &mesh[..], &[Step::Opaque][..]] {
            assert!(oracle(&writers, &[], steps, ALL_STAGES).is_empty());
        }
    }

    #[test]
    fn a_solver_narrowing_against_the_graph_is_a_mismatch_kept_whole() {
        // Facts that miss the vertex buffer the steps bind.
        let draws = [plain(0)];
        let steps = [Step::Pipeline { stage: VERTEX, reads: false, writes: false },
            Step::Bind { stage: VERTEX, buffer: T },
            Step::Draw { stage: VERTEX, index_buffer: None, args: None }];
        for apply in [false, true] {
            assert_eq!(plan(&Writers::Any, &[], &draws, &steps, apply), (ALL_STAGES, Outcome::Mismatch));
        }
    }
}

/// The wiring's rules on plain data: the wait choice per mode and the
/// fact, subpass and step builders the Windows adapters feed.
#[cfg(test)]
mod wiring_tests {
    use super::*;
    use victory_shader::RootType;

    const RING: u64 = 0x99;
    const VB: u64 = 0x51;
    const ARGS: u64 = 0xa7;
    const PSO: u64 = 0x1000;

    fn record(call: Call) -> DrawRecord {
        DrawRecord { call, geometry: false, vertex_buffers: Vec::new(), uses_resources: false, binds_memory: false, stores: false }
    }

    fn fullscreen_graph() -> (Vec<u64>, Vec<Step>) {
        let pipelines = [(PSO, Step::Pipeline { stage: VERTEX, reads: false, writes: false })];
        (vec![RING], steps([Encoded::Pipeline(PSO), Encoded::VertexBuffer(RING), Encoded::Draw], &pipelines))
    }

    fn unused<T>() -> T {
        panic!("built for a pass that needs no plan")
    }

    #[test]
    fn off_and_unfenced_passes_build_nothing_and_keep_every_stage() {
        for mode in [Mode::Off, Mode::Shadow, Mode::On] {
            let fenced = mode != Mode::Off;
            assert_eq!(choose(mode, !fenced, unused, unused), (ALL_STAGES, None), "{mode:?}");
        }
        assert_eq!(choose(Mode::Off, true, unused, unused), (ALL_STAGES, None));
    }

    #[test]
    fn shadow_plans_but_keeps_the_wait_and_one_narrows() {
        let draws = || vec![facts(&record(Call::Direct), 0)];
        assert_eq!(choose(Mode::Shadow, true, draws, fullscreen_graph), (ALL_STAGES, Some(Outcome::Narrowed)));
        assert_eq!(choose(Mode::On, true, draws, fullscreen_graph), (NARROW_WAIT, Some(Outcome::Narrowed)));
    }

    /// Production writers are unknown: any fetched buffer may hold compute
    /// output, and a refused pass builds no graph.
    #[test]
    fn production_plans_against_unknown_writers() {
        let skinned = DrawRecord { vertex_buffers: vec![VB], ..record(Call::Direct) };
        for mode in [Mode::Shadow, Mode::On] {
            assert_eq!(choose(mode, true, || vec![facts(&skinned, 0)], unused),
                (ALL_STAGES, Some(Outcome::Refused(Refusal::VertexRead))));
            let indexed = record(Call::Indexed { index_buffer: VB });
            assert_eq!(choose(mode, true, || vec![facts(&indexed, 0)], unused),
                (ALL_STAGES, Some(Outcome::Refused(Refusal::VertexRead))));
        }
    }

    #[test]
    fn a_graph_the_facts_miss_is_a_mismatch_in_both_modes() {
        let graph = || {
            let pipelines = [(PSO, Step::Pipeline { stage: VERTEX, reads: false, writes: false })];
            (vec![RING], steps([Encoded::Pipeline(PSO), Encoded::VertexBuffer(VB), Encoded::Draw], &pipelines))
        };
        for mode in [Mode::Shadow, Mode::On] {
            assert_eq!(choose(mode, true, || vec![facts(&record(Call::Direct), 0)], graph), (ALL_STAGES, Some(Outcome::Mismatch)));
        }
    }

    #[test]
    fn facts_follow_the_record() {
        let f = |r: DrawRecord| facts(&r, 0);
        assert_eq!(f(record(Call::Direct)).fetch, Fetch::Direct);
        assert_eq!(f(record(Call::Indexed { index_buffer: VB })).fetch, Fetch::Indexed { index_buffer: VB });
        assert_eq!(f(record(Call::Indirect { args: ARGS })).fetch, Fetch::Indirect { args: ARGS, index_buffer: None });
        assert_eq!(f(record(Call::IndexedIndirect { args: ARGS, index_buffer: VB })).fetch,
            Fetch::Indirect { args: ARGS, index_buffer: Some(VB) });
        assert_eq!(f(DrawRecord { geometry: true, ..record(Call::Direct) }).fetch, Fetch::Unknown);
        assert!(f(DrawRecord { uses_resources: true, ..record(Call::Direct) }).shader_reads);
        assert!(f(DrawRecord { binds_memory: true, ..record(Call::Direct) }).shader_reads);
        assert!(!f(record(Call::Direct)).shader_reads);
        assert!(f(DrawRecord { stores: true, ..record(Call::Direct) }).shader_writes);
        assert_eq!(f(DrawRecord { vertex_buffers: vec![VB], ..record(Call::Direct) }).vertex_buffers, [VB]);
        assert_eq!(facts(&record(Call::Direct), 3).subpass, 3);
        // An indirect draw refuses through its facts.
        assert_eq!(decide(&Writers::Any, &[f(record(Call::Indirect { args: ARGS }))]), Err(Refusal::Indirect));
    }

    #[test]
    fn subpasses_number_every_encoded_draw_in_one_pass() {
        // a b | c | | d, with b dropped before encoding.
        let ops = [Some(1), Some(2), None, Some(3), None, None, Some(4)];
        assert_eq!(subpasses(ops, &[1, 3, 4]), [0, 1, 2]);
        assert_eq!(subpasses([None, Some(1), Some(2)], &[1, 2]), [0, 0]);
        assert_eq!(subpasses([Some(1)], &[1, 9]), [0, 0]);
        assert!(subpasses::<u8>([], &[]).is_empty());
    }

    #[test]
    fn steps_follow_the_encoded_stream() {
        let known = Step::Pipeline { stage: MESH, reads: false, writes: false };
        let pipelines = [(PSO, known.clone())];
        let got = steps([
            Encoded::Pipeline(PSO), Encoded::MeshBuffer(1), Encoded::ObjectBuffer(2), Encoded::VertexBuffer(3),
            Encoded::UseBuffer { buffer: 4, stages: FRAGMENT }, Encoded::UseBuffer { buffer: 5, stages: MESH | FRAGMENT },
            Encoded::Other, Encoded::Draw, Encoded::DrawIndexed { index_buffer: 6 }, Encoded::DrawIndirect { args: 7 },
            Encoded::DrawIndexedIndirect { index_buffer: 8, args: 9 }, Encoded::Pipeline(PSO + 1), Encoded::Draw,
        ], &pipelines);
        assert_eq!(got, [
            known, Step::Bind { stage: MESH, buffer: 1 }, Step::Bind { stage: OBJECT, buffer: 2 }, Step::Bind { stage: VERTEX, buffer: 3 },
            Step::Bind { stage: MESH, buffer: 5 },
            Step::Draw { stage: MESH, index_buffer: None, args: None },
            Step::Draw { stage: MESH, index_buffer: Some(6), args: None },
            Step::Draw { stage: MESH, index_buffer: None, args: Some(7) },
            Step::Draw { stage: MESH, index_buffer: Some(8), args: Some(9) },
            Step::Pipeline { stage: PRE_FRAGMENT, reads: true, writes: true },
            Step::Draw { stage: PRE_FRAGMENT, index_buffer: None, args: None },
        ]);
    }

    #[test]
    fn reaches_memory_through_anything_but_constants_and_samplers() {
        assert!(!reaches_memory([], 0));
        assert!(!reaches_memory([RootType::Constants, RootType::ImmediateSampler, RootType::SamplerHeap], 0));
        for root in [RootType::Table, RootType::Descriptor, RootType::ResourceHeap, RootType::Other(7)] {
            assert!(reaches_memory([RootType::Constants, root], 0), "{root:?}");
        }
        assert!(reaches_memory([], 1));
    }
}

/// Random passes against the oracle: the production solver ([`decide`],
/// [`plan`]) never narrows a pass whose full dependency graph has an
/// unblocked pre-fragment edge, and (no CPU-only buffers) narrows every
/// pass whose graph has none.
#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    /// One draw as it really is; the solver's facts and the oracle's steps
    /// are both derived from it.
    #[derive(Clone, Debug)]
    struct Truth {
        call: u8,
        mesh: bool,
        vertex_buffers: Vec<u64>,
        index: u64,
        args: u64,
        reads: bool,
        writes: bool,
        subpass: u16,
    }

    fn truth() -> impl Strategy<Value = Truth> {
        (0u8..6, any::<bool>(), proptest::collection::vec(0u64..6, 0..3), 0u64..6, 0u64..6,
            proptest::bool::weighted(0.2), proptest::bool::weighted(0.1), 0u16..3)
            .prop_map(|(call, mesh, vertex_buffers, index, args, reads, writes, subpass)| Truth {
                call, mesh, vertex_buffers: if mesh { Vec::new() } else { vertex_buffers }, index, args, reads, writes, subpass,
            })
    }

    fn writers() -> impl Strategy<Value = Writers> {
        prop_oneof![
            Just(Writers::Any),
            proptest::collection::vec(0u64..6, 0..4).prop_map(Writers::Only),
        ]
    }

    fn facts(t: &Truth) -> DrawFacts {
        let fetch = match t.call {
            0 | 1 => Fetch::Direct,
            2 if !t.mesh => Fetch::Indexed { index_buffer: t.index },
            2 => Fetch::Direct,
            3 => Fetch::Indirect { args: t.args, index_buffer: None },
            4 if !t.mesh => Fetch::Indirect { args: t.args, index_buffer: Some(t.index) },
            4 => Fetch::Indirect { args: t.args, index_buffer: None },
            _ => Fetch::Unknown,
        };
        DrawFacts { fetch, vertex_buffers: t.vertex_buffers.clone(), shader_reads: t.reads, shader_writes: t.writes, subpass: t.subpass }
    }

    const RING: u64 = 100;

    fn steps(draws: &[Truth]) -> Vec<Step> {
        let mut out = vec![Step::Bind { stage: VERTEX, buffer: RING }];
        for t in draws {
            let stage = if t.mesh { MESH } else { VERTEX };
            out.push(Step::Pipeline { stage, reads: t.reads, writes: t.writes });
            for &b in &t.vertex_buffers {
                out.push(Step::Bind { stage: VERTEX, buffer: b });
            }
            out.push(match facts(t).fetch {
                Fetch::Direct => Step::Draw { stage, index_buffer: None, args: None },
                Fetch::Indexed { index_buffer } => Step::Draw { stage, index_buffer: Some(index_buffer), args: None },
                Fetch::Indirect { args, index_buffer } => Step::Draw { stage, index_buffer, args: Some(args) },
                Fetch::Unknown => Step::Opaque,
            });
        }
        out
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 4096, failure_persistence: None, ..ProptestConfig::default() })]

        #[test]
        fn the_solver_never_narrows_against_the_graph(w in writers(), draws in proptest::collection::vec(truth(), 0..6)) {
            let f: Vec<DrawFacts> = draws.iter().map(facts).collect();
            let s = steps(&draws);
            let decision = decide(&w, &f);
            let violations = oracle(&w, &[RING], &s, wait_stages(decision));
            prop_assert!(violations.is_empty(), "{decision:?} {violations:?}");
            // Exact against the graph when nothing is CPU-only but the ring.
            let narrowable = !draws.is_empty() && oracle(&w, &[RING], &s, NARROW_WAIT).is_empty();
            prop_assert_eq!(decision.is_ok(), narrowable);
            for apply in [false, true] {
                let (stages, outcome) = plan(&w, &[RING], &f, &s, apply);
                prop_assert!(oracle(&w, &[RING], &s, stages).is_empty());
                prop_assert_ne!(outcome, Outcome::Mismatch);
                prop_assert_eq!(stages == NARROW_WAIT, apply && narrowable);
            }
        }

        /// The code's rule: unknown writers may have written anything. A
        /// narrowed pass has no pre-fragment shader read or store, no opaque
        /// draw, and no pre-fragment fetch (vertex, index, indirect) of a
        /// buffer the writers may hold, in any merged subpass. Under
        /// `Writers::Any`, as production plans, that is no pre-fragment
        /// fetch at all. (The model's `NarrowOnlyFragmentOnly` also asks
        /// `known`, which production never has: every real narrowing has
        /// unknown writers. Its `NeedAll` with `~known` inside the
        /// existential is this rule.)
        #[test]
        fn a_narrowed_pass_fetches_nothing_the_writers_may_hold(w in writers(), draws in proptest::collection::vec(truth(), 1..6)) {
            let f: Vec<DrawFacts> = draws.iter().map(facts).collect();
            if decide(&w, &f).is_ok() {
                for (t, f) in draws.iter().zip(&f) {
                    prop_assert!(!t.reads && !t.writes && f.fetch != Fetch::Unknown);
                    let mut fetched = t.vertex_buffers.clone();
                    match f.fetch {
                        Fetch::Indexed { index_buffer } => fetched.push(index_buffer),
                        Fetch::Indirect { args, index_buffer } => fetched.extend([Some(args), index_buffer].into_iter().flatten()),
                        _ => {}
                    }
                    prop_assert!(fetched.iter().all(|&b| !w.may_write(b)), "{t:?}");
                    if w == Writers::Any {
                        prop_assert!(fetched.is_empty(), "{t:?}");
                    }
                }
            }
        }
    }
}
