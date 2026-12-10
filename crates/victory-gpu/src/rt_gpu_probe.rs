//! `VICTORY_RT_GPU_PROBE` (`0 | 1`, unset `0`): a diagnostic GPU probe of
//! the native top levels, run where a lifted ray query runs.
//!
//! Under `1`, every [`EVERY`] frames, the first lifted dispatch recorded
//! (one that takes `USER_RT_BASE` and reads title memory by address) takes
//! one probe dispatch per occupied top-level slot, encoded in its compute
//! encoder right after it ([`MSL`]): the same view heap (bound at the same
//! slot), the same memory directory and the same queue residency sets. Per
//! slot it reads `Dest + STUB` and `Dest + STUB_SLOT` through the directory
//! as the lifted program does, then `heap[rt_base + slot]` (the C4 slot
//! header: resource id and acceleration structure), and traces six rays
//! (±X, ±Y, ±Z, mask `0xFF`) from the origins of [`SAMPLES`] instances of the
//! structure (live ones: mask not 0, a built bottom level of ours; all when
//! none is), twice: an `intersection_query` that takes every triangle as a
//! candidate (`FORCE_NON_OPAQUE`, as the lifted loop with no site flags) and
//! commits each, and an opaque `intersector`. The counts land in a buffer of
//! the probe's own ([`RECORDS`] records, one per probe); title memory and
//! frame state are never written.
//!
//! The host reads a record back at a later probe turn (two turns at most:
//! a command buffer is long done [`EVERY`] frames on) and logs
//! `[vm-rt-gpu-probe]`, at most [`LINES`] lines. Each turn also logs a
//! `[vm-rt-blas-summary]` line per slot: which bottom levels the slot's
//! instances name ([`BlasSummary`]).
//!
//! Off: nothing but the switch's read ([`on`]).

// The host side is Windows-only; other targets build this for its tests.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Unset, empty and `0` are off, `1` on; `Err` carries a value it does not know.
pub(crate) fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// The run's switch, read once (a value it does not know: off, with a warning).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_RT_GPU_PROBE").as_deref()).unwrap_or_else(|value| {
            tracing::warn!(value, "VICTORY_RT_GPU_PROBE not understood (0, 1): off");
            false
        });
        if on {
            tracing::info!("[vm-rt-gpu-probe] on: every {EVERY} frames a probe of each top-level slot after a lifted dispatch");
        }
        on
    })
}

/// Frames between two probe turns.
pub(crate) const EVERY: u64 = 60;
/// `[vm-rt-gpu-probe]` lines a run logs at most.
pub(crate) const LINES: u64 = 256;
/// Lines of turns with nothing to probe (no slot, no heap), apart from [`LINES`].
pub(crate) const IDLE_TURN_LINES: u64 = 8;
/// `[vm-rt-blas-summary]` lines a run logs at most.
pub(crate) const SUMMARY_LINES: u64 = 256;
/// Probes (one per slot and turn) a run makes at most: one record each, never reused.
pub(crate) const RECORDS: usize = 256;
/// Instances a probe traces from.
pub(crate) const SAMPLES: usize = 16;
/// Rays per instance: ±X, ±Y, ±Z.
pub(crate) const RAYS_PER_INSTANCE: usize = 6;
/// The probe's one threadgroup: a thread per ray.
pub(crate) const THREADS: u64 = (SAMPLES * RAYS_PER_INSTANCE) as u64;
/// Words of one record ([`Outcome`]).
pub(crate) const RECORD_WORDS: usize = 16;
pub(crate) const RECORD_BYTES: usize = RECORD_WORDS * 4;
/// The kernel's buffer slots: the view heap where title dispatches bind it
/// (`msc::DESCRIPTOR_HEAP_BIND_POINT`), the records, the `setBytes` params.
pub(crate) const HEAP_INDEX: u8 = 0;
pub(crate) const OUT_INDEX: u8 = 3;
pub(crate) const PARAMS_INDEX: u8 = 4;
// The probe binds the view heap where the title's dispatch has it.
#[cfg(windows)]
const _: () = assert!(HEAP_INDEX == victory_metal::msc::DESCRIPTOR_HEAP_BIND_POINT);

/// Whether a turn is due at `frame` after the one at `last` (`u64::MAX`: none yet).
fn due(last: u64, frame: u64) -> bool {
    last == u64::MAX || frame >= last.saturating_add(EVERY)
}

static LAST: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether this caller takes the probe turn of `frame` (one caller per
/// [`EVERY`] frames). Callers check [`on`] first.
pub(crate) fn turn(frame: u64) -> bool {
    let last = LAST.load(Relaxed);
    due(last, frame) && LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_ok()
}

/// The instances a probe traces from, of `n`: `0, n/16, 2n/16, …`, each once.
pub(crate) fn sample_indices(n: u32) -> Vec<u32> {
    let mut out: Vec<u32> = (0..SAMPLES as u64).map(|k| (k * u64::from(n) / SAMPLES as u64) as u32).collect();
    out.dedup();
    if n == 0 {
        out.clear();
    }
    out
}

/// The world position of an instance's origin: the translation column of
/// its object-to-world 3x4 (rows of `[R | t]`).
pub(crate) fn translation(object_to_world: &[[f32; 4]; 3]) -> [f32; 3] {
    [object_to_world[0][3], object_to_world[1][3], object_to_world[2][3]]
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

/// An instance node's world origin: its world-to-object 3x4
/// ([`crate::rt::node_w2o`], the console's layout) inverted, then
/// [`translation`].
pub(crate) fn node_translation(node: &[u8]) -> [f32; 3] {
    translation(&crate::rt::inverse_3x4(&crate::rt::node_w2o(node)))
}

/// An instance node's title mask (+48 high byte) and bottom level (+60: base >> 8).
fn node_blas(node: &[u8]) -> (u8, u64) {
    ((word(node, 48) >> 24) as u8, u64::from(word(node, 60)) << 8)
}

/// Bottom levels most instances name, kept in the summary line.
const TOP_BLAS: usize = 3;
/// Suspect bottom levels kept in the summary line.
const SUSPECTS: usize = 8;

/// A bottom level holds a geometry the decoder refused (kept empty).
pub(crate) const EMPTIED: u8 = 1;
/// A bottom level holds a Float3 geometry with a NaN, infinite or huge vertex.
pub(crate) const POISON: u8 = 2;

static MARKS: std::sync::Mutex<Option<std::collections::HashMap<u64, u8>>> = std::sync::Mutex::new(None);

/// What the plan saw of the bottom level built at `dest` ([`EMPTIED`],
/// [`POISON`]; 0 forgets it): its last build's. Callers check [`on`] first.
pub(crate) fn mark(dest: u64, flags: u8) {
    let mut marks = MARKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let marks = marks.get_or_insert_default();
    if flags == 0 {
        marks.remove(&dest);
    } else {
        marks.insert(dest, flags);
    }
}

/// The [`mark`] of the bottom level at `dest` (0: none).
pub(crate) fn suspect(dest: u64) -> u8 {
    MARKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().and_then(|m| m.get(&dest).copied()).unwrap_or(0)
}

fn suspect_name(flags: u8) -> &'static str {
    match flags & (EMPTIED | POISON) {
        EMPTIED => "emptied",
        POISON => "poison",
        _ => "emptied+poison",
    }
}

/// Which bottom levels a top level's instances name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlasSummary {
    /// Instance nodes read.
    pub(crate) instances: u32,
    /// Distinct bottom levels of ours named.
    pub(crate) unique_blas: u32,
    /// Instances naming no built bottom level of ours (their node points at
    /// the top level's own empty root; Metal's mask is 0 for them).
    pub(crate) missing_bottom: u32,
    /// Instances whose title mask is 0.
    pub(crate) mask0: u32,
    /// The instances' title masks ORed and ANDed (both 0 with no instance).
    pub(crate) mask_or: u8,
    pub(crate) mask_and: u8,
    /// Distinct 16 MiB windows the named bottom levels lie in.
    pub(crate) windows: u32,
    /// Lowest and highest bottom-level address named (0: none).
    pub(crate) lo: u64,
    pub(crate) hi: u64,
    /// The bottom levels most instances name: (address, instances).
    pub(crate) top: Vec<(u64, u32)>,
    /// Instances whose bottom level holds a geometry the decoder refused.
    pub(crate) emptied_inst: u32,
    /// Bottom levels named with a [`mark`] (most instances first, at most
    /// [`SUSPECTS`]): (address, flags).
    pub(crate) suspects: Vec<(u64, u8)>,
    /// The refit history of `top`'s and `suspects`' bottom levels, each
    /// once, in that order ([`BlasSummary::with_history`]).
    pub(crate) history: Vec<(u64, History)>,
}

/// A bottom level's refits since its last full build, its last refit's
/// box ratio (×100, 0: none measured) and that build's plan frame
/// (`rt::BuildNote`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct History {
    pub(crate) chain: u32,
    pub(crate) ratio: u32,
    pub(crate) build_frame: u64,
}

/// The [`BlasSummary`] of instance `nodes` of the top level at `dest`:
/// `is_bottom` tells a built bottom level of ours, `marks` its [`mark`].
pub(crate) fn summarize(dest: u64, nodes: &[u8], is_bottom: impl Fn(u64) -> bool, marks: impl Fn(u64) -> u8) -> BlasSummary {
    use std::collections::{BTreeMap, BTreeSet};
    let mut summary = BlasSummary::default();
    let mut named: BTreeMap<u64, u32> = BTreeMap::new();
    summary.mask_and = 0xff;
    for node in nodes.chunks_exact(crate::rt::INSTANCE_STRIDE) {
        summary.instances += 1;
        let (mask, blas) = node_blas(node);
        summary.mask0 += u32::from(mask == 0);
        summary.mask_or |= mask;
        summary.mask_and &= mask;
        if blas == dest || !is_bottom(blas) {
            summary.missing_bottom += 1;
        } else {
            *named.entry(blas).or_default() += 1;
        }
    }
    if summary.instances == 0 {
        summary.mask_and = 0;
    }
    summary.unique_blas = named.len() as u32;
    summary.windows = named.keys().map(|va| va >> 24).collect::<BTreeSet<_>>().len() as u32;
    summary.lo = named.keys().next().copied().unwrap_or(0);
    summary.hi = named.keys().next_back().copied().unwrap_or(0);
    let mut top: Vec<(u64, u32)> = named.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for &(va, n) in &top {
        let flags = marks(va);
        if flags & EMPTIED != 0 {
            summary.emptied_inst += n;
        }
        if flags != 0 && summary.suspects.len() < SUSPECTS {
            summary.suspects.push((va, flags));
        }
    }
    top.truncate(TOP_BLAS);
    summary.top = top;
    summary
}

impl BlasSummary {
    /// Fills [`Self::history`] for the bottom levels named in `top` and
    /// `suspects` that `history` knows.
    pub(crate) fn with_history(mut self, history: impl Fn(u64) -> Option<History>) -> Self {
        let named = self.top.iter().map(|&(va, _)| va).chain(self.suspects.iter().map(|&(va, _)| va));
        for va in named {
            if !self.history.iter().any(|&(seen, _)| seen == va)
                && let Some(h) = history(va)
            {
                self.history.push((va, h));
            }
        }
        self
    }

    /// The summary line (after the tag).
    pub(crate) fn line(&self, frame: u64, slot: u8, dest: u64, elements: u32) -> String {
        let top = if self.top.is_empty() {
            "none".to_owned()
        } else {
            self.top.iter().map(|(va, n)| format!("{va:#x}:{n}")).collect::<Vec<_>>().join(",")
        };
        let suspects = self.suspects.iter().map(|&(va, f)| format!("{va:#x}:{}", suspect_name(f))).collect::<Vec<_>>().join(",");
        let history = self
            .history
            .iter()
            .map(|(va, h)| format!("{va:#x}:chain={}/ratio={}/build_frame={}", h.chain, h.ratio, h.build_frame))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "frame={frame} slot={slot} dest={dest:#x} elements={elements} nodes={} unique_blas={} missing_bottom={} mask0={} mask_or={:#x} mask_and={:#x} windows={} blas_lo={:#x} blas_hi={:#x} top_blas={top} emptied_inst={} suspects=[{suspects}] history=[{history}]",
            self.instances, self.unique_blas, self.missing_bottom, self.mask0, self.mask_or, self.mask_and, self.windows, self.lo, self.hi, self.emptied_inst
        )
    }
}

/// What the host knows of one occupied slot at a probe turn.
#[derive(Clone, Debug, Default)]
pub(crate) struct SlotSample {
    pub(crate) slot: u8,
    pub(crate) dest: u64,
    /// The registry's instances of the last build (0: none known).
    pub(crate) elements: u32,
    pub(crate) registry_rid: u64,
    /// The instances traced from: (instance index, world origin).
    pub(crate) samples: Vec<(u32, [f32; 3])>,
    /// Instances Metal can hit (mask not 0, a built bottom level of ours):
    /// the samples come from them, or from all when there is none.
    pub(crate) live: u32,
    pub(crate) blas: BlasSummary,
    /// Its instances by opacity (`[vm-rt-ray-flags]`).
    pub(crate) opacity: crate::rt_ray_flags::Opacity,
}

/// The [`SlotSample`] of the top level at `dest` from its host instance
/// `nodes` (none: not built here).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_slot(
    slot: u8,
    dest: u64,
    elements: u32,
    registry_rid: u64,
    nodes: Option<&[u8]>,
    is_bottom: impl Fn(u64) -> bool,
    geometry: impl Fn(u64) -> Option<crate::rt_ray_flags::Geometry>,
    marks: impl Fn(u64) -> u8,
    history: impl Fn(u64) -> Option<History>,
) -> SlotSample {
    let nodes = nodes.unwrap_or(&[]);
    let stride = crate::rt::INSTANCE_STRIDE;
    let count = (nodes.len() / stride) as u32;
    let node = |i: u32| &nodes[i as usize * stride..][..stride];
    // Metal gives the others mask 0: no ray of theirs can hit itself.
    let live: Vec<u32> = (0..count)
        .filter(|&i| {
            let (mask, blas) = node_blas(node(i));
            mask != 0 && blas != dest && is_bottom(blas)
        })
        .collect();
    let pool = if live.is_empty() { count } else { live.len() as u32 };
    let samples = sample_indices(pool)
        .into_iter()
        .map(|k| {
            let i = live.get(k as usize).copied().unwrap_or(k);
            (i, node_translation(node(i)))
        })
        .collect();
    SlotSample {
        slot,
        dest,
        elements,
        registry_rid,
        samples,
        live: live.len() as u32,
        blas: summarize(dest, nodes, &is_bottom, marks).with_history(history),
        opacity: crate::rt_ray_flags::opacity(nodes, geometry),
    }
}

/// Bytes of the kernel's `Params` ([`MSL`]).
pub(crate) const PARAMS_BYTES: usize = 368;
/// Where `origins` (16 `float4`) and `indices` (16 `uint`) start.
const ORIGINS_AT: usize = 48;
const INDICES_AT: usize = ORIGINS_AT + 16 * SAMPLES;
const _: () = assert!(INDICES_AT + 4 * SAMPLES == PARAMS_BYTES);

/// One probe's inputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params<'a> {
    /// GPU address of the memory directory (`Ready::directory`).
    pub(crate) directory: u64,
    pub(crate) dest: u64,
    /// The view-heap slot of the memory run's null view (`USER_MEMORY_BASE`).
    pub(crate) memory_base: u32,
    /// The view-heap slot of ray-tracing slot 0 (`USER_RT_BASE`).
    pub(crate) rt_base: u32,
    pub(crate) slot: u8,
    pub(crate) record: u32,
    /// Nonzero: the record is done when its first word reads it.
    pub(crate) seq: u32,
    pub(crate) samples: &'a [(u32, [f32; 3])],
}

/// The `setBytes` of a probe: `Params` of [`MSL`], little endian.
pub(crate) fn params_bytes(p: &Params<'_>) -> [u8; PARAMS_BYTES] {
    let mut b = [0u8; PARAMS_BYTES];
    let put = |b: &mut [u8; PARAMS_BYTES], at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
    put(&mut b, 0, &p.directory.to_le_bytes());
    put(&mut b, 8, &p.dest.to_le_bytes());
    put(&mut b, 16, &p.memory_base.to_le_bytes());
    put(&mut b, 20, &p.rt_base.to_le_bytes());
    put(&mut b, 24, &u32::from(p.slot).to_le_bytes());
    let count = p.samples.len().min(SAMPLES);
    put(&mut b, 28, &(count as u32).to_le_bytes());
    put(&mut b, 32, &p.seq.to_le_bytes());
    put(&mut b, 36, &p.record.to_le_bytes());
    for (k, (index, origin)) in p.samples.iter().take(SAMPLES).enumerate() {
        for (c, v) in origin.iter().enumerate() {
            put(&mut b, ORIGINS_AT + 16 * k + 4 * c, &v.to_le_bytes());
        }
        put(&mut b, INDICES_AT + 4 * k, &index.to_le_bytes());
    }
    b
}

/// Record words ([`MSL`]).
mod at {
    pub(super) const SEQ: usize = 0;
    pub(super) const MAGIC: usize = 1;
    pub(super) const SLOT: usize = 2;
    pub(super) const RID_LO: usize = 3;
    pub(super) const RID_HI: usize = 4;
    pub(super) const RAYS: usize = 5;
    pub(super) const CAND_CANDIDATES: usize = 6;
    pub(super) const CAND_COMMITTED: usize = 7;
    pub(super) const OPAQUE_COMMITTED: usize = 8;
    pub(super) const INST_MIN: usize = 9;
    pub(super) const INST_MAX: usize = 10;
    pub(super) const SELF_MASK: usize = 11;
    pub(super) const STATUS: usize = 12;
    /// The kernel's own run-once guard; the host only zeroes it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) const STARTED: usize = 14;
}

/// `status` bits the kernel sets.
pub(crate) mod status {
    /// `Dest + STUB` has no copy in the directory (or lies past its view).
    pub(crate) const MAGIC_UNREADABLE: u32 = 1;
    /// `Dest + STUB_SLOT` likewise.
    pub(crate) const SLOT_UNREADABLE: u32 = 2;
    /// `heap[rt_base + slot]` names no header.
    pub(crate) const NO_HEADER: u32 = 4;
    /// The header's resource id is 0: nothing traced.
    pub(crate) const NO_STRUCTURE: u32 = 8;
}

/// The `status` bits by name, `ok` for none.
fn status_names(bits: u32) -> String {
    let names: Vec<&str> = [
        (status::MAGIC_UNREADABLE, "magic_unreadable"),
        (status::SLOT_UNREADABLE, "slot_unreadable"),
        (status::NO_HEADER, "no_header"),
        (status::NO_STRUCTURE, "no_structure"),
    ]
    .into_iter()
    .filter_map(|(bit, name)| (bits & bit != 0).then_some(name))
    .collect();
    if names.is_empty() { "ok".to_owned() } else { names.join(",") }
}

/// A record before its probe runs: all zero but `inst_min` (no hit yet).
pub(crate) fn record_init() -> [u32; RECORD_WORDS] {
    let mut r = [0; RECORD_WORDS];
    r[at::INST_MIN] = u32::MAX;
    r
}

/// What a finished probe wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) gpu_magic: u32,
    pub(crate) gpu_slot: u32,
    pub(crate) gpu_rid: u64,
    pub(crate) rays: u32,
    pub(crate) cand_candidates: u32,
    pub(crate) cand_committed: u32,
    pub(crate) opaque_committed: u32,
    /// Instance indices of the hits (both passes); none: no hit.
    pub(crate) inst: Option<(u32, u32)>,
    /// Bit `k`: sample `k` hit its own instance.
    pub(crate) self_mask: u32,
    pub(crate) status: u32,
}

/// The [`Outcome`] in `words`, once the probe of `seq` finished there.
pub(crate) fn decode(words: &[u32; RECORD_WORDS], seq: u32) -> Option<Outcome> {
    (words[at::SEQ] == seq && seq != 0).then(|| Outcome {
        gpu_magic: words[at::MAGIC],
        gpu_slot: words[at::SLOT],
        gpu_rid: u64::from(words[at::RID_LO]) | u64::from(words[at::RID_HI]) << 32,
        rays: words[at::RAYS],
        cand_candidates: words[at::CAND_CANDIDATES],
        cand_committed: words[at::CAND_COMMITTED],
        opaque_committed: words[at::OPAQUE_COMMITTED],
        inst: (words[at::INST_MIN] <= words[at::INST_MAX]).then_some((words[at::INST_MIN], words[at::INST_MAX])),
        self_mask: words[at::SELF_MASK],
        status: words[at::STATUS],
    })
}

/// A probe the host made, waiting for its record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Issued {
    pub(crate) frame: u64,
    pub(crate) slot: u8,
    pub(crate) dest: u64,
    pub(crate) elements: u32,
    pub(crate) registry_rid: u64,
    pub(crate) samples: u32,
    /// [`SlotSample::live`].
    pub(crate) live: u32,
    /// The samples' origins: lowest and highest x, y, z (`None`: no sample).
    pub(crate) origins: Option<([f32; 3], [f32; 3])>,
    pub(crate) record: usize,
    pub(crate) seq: u32,
}

/// The bounding box of `samples`' origins (`None`: no sample).
pub(crate) fn origins_box(samples: &[(u32, [f32; 3])]) -> Option<([f32; 3], [f32; 3])> {
    let (_, first) = samples.first()?;
    Some(samples.iter().fold((*first, *first), |(lo, hi), (_, p)| {
        (std::array::from_fn(|c| lo[c].min(p[c])), std::array::from_fn(|c| hi[c].max(p[c])))
    }))
}

/// `min(x,y,z)..max(x,y,z)`, or `none`.
fn origins_text(origins: Option<([f32; 3], [f32; 3])>) -> String {
    origins.map_or_else(
        || "none".to_owned(),
        |(lo, hi)| format!("({:.3},{:.3},{:.3})..({:.3},{:.3},{:.3})", lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]),
    )
}

impl Issued {
    /// The result line (after the tag).
    pub(crate) fn line(&self, o: &Outcome) -> String {
        let unreadable = |bit: u32, v: u32| if o.status & bit != 0 { "unreadable".to_owned() } else { format!("{v:#x}") };
        let (inst_min, inst_max) = o.inst.map_or_else(|| ("none".to_owned(), "none".to_owned()), |(lo, hi)| (lo.to_string(), hi.to_string()));
        format!(
            "frame={} slot={} dest={:#x} elements={} gpu_magic={} gpu_slot={} gpu_rid={:#x} registry_rid={:#x} rays={} cand_candidates={} cand_committed={} opaque_committed={} inst_min={inst_min} inst_max={inst_max} self_hits={} samples={} live={} origins={} status={}",
            self.frame,
            self.slot,
            self.dest,
            self.elements,
            unreadable(status::MAGIC_UNREADABLE, o.gpu_magic),
            unreadable(status::SLOT_UNREADABLE, o.gpu_slot),
            o.gpu_rid,
            self.registry_rid,
            o.rays,
            o.cand_candidates,
            o.cand_committed,
            o.opaque_committed,
            o.self_mask.count_ones(),
            self.samples,
            self.live,
            origins_text(self.origins),
            status_names(o.status),
        )
    }

    /// The line of a probe whose record was never written (its dispatch was
    /// not encoded, or its command buffer failed).
    pub(crate) fn not_run_line(&self) -> String {
        format!(
            "frame={} slot={} dest={:#x} elements={} registry_rid={:#x} samples={} not_run",
            self.frame, self.slot, self.dest, self.elements, self.registry_rid, self.samples
        )
    }

    /// Whether a record still unwritten at `frame` is given up: two turns on.
    pub(crate) fn stale(&self, frame: u64) -> bool {
        frame >= self.frame.saturating_add(2 * EVERY)
    }
}

/// The probe kernel. One threadgroup of [`THREADS`]: thread 0 reads the
/// stub through the memory directory (`lower/memory.rs`: page = address
/// bits 16..40, entry = (view, start), view at `memory_base + view`, byte =
/// start + low 16 bits) and the slot header; then thread `6i + d` traces
/// ray `d` of sample `i`. A record runs once: a second run of the same
/// command list leaves it as the first wrote it.
pub(crate) const MSL: &str = r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct MemEntry { device const uchar* va; ulong view; ulong meta; };
struct RtHeader { instance_acceleration_structure accel; ulong contributions; };
struct RtEntry { device const RtHeader* va; ulong view; ulong meta; };

struct Params {
    device const uint2* directory;
    ulong dest;
    uint memory_base;
    uint rt_base;
    uint slot;
    uint count;
    uint seq;
    uint record;
    uint pad0;
    uint pad1;
    float4 origins[16];
    uint indices[16];
};

constant uint MEMORY_PAGES = 1u << 21;
constant uint W_SEQ = 0, W_MAGIC = 1, W_SLOT = 2, W_RID_LO = 3, W_RID_HI = 4, W_RAYS = 5,
    W_CAND = 6, W_CAND_COMMITTED = 7, W_OPAQUE = 8, W_MIN = 9, W_MAX = 10, W_SELF = 11,
    W_STATUS = 12, W_STARTED = 14;

static bool read_dword(device const MemEntry* heap, constant Params& p, ulong address, thread uint& out) {
    uint lo = uint(address);
    uint hi = uint(address >> 32);
    uint page = min((lo >> 16) | ((hi & 0xffu) << 16), MEMORY_PAGES - 1u);
    uint2 entry = p.directory[page];
    if (entry.x == 0u) {
        return false;
    }
    device const MemEntry& view = heap[p.memory_base + entry.x];
    uint byte = entry.y + (lo & 0xffffu);
    if (view.va == nullptr || ulong(byte) + 4ul > (view.meta & 0xfffffffful)) {
        return false;
    }
    out = *(device const uint*)(view.va + byte);
    return true;
}

static void note_hit(device atomic_uint* r, uint instance, uint sample, uint wanted) {
    atomic_fetch_min_explicit(&r[W_MIN], instance, memory_order_relaxed);
    atomic_fetch_max_explicit(&r[W_MAX], instance, memory_order_relaxed);
    if (instance == wanted) {
        atomic_fetch_or_explicit(&r[W_SELF], 1u << sample, memory_order_relaxed);
    }
}

kernel void vm_rt_gpu_probe(device const MemEntry* heap [[buffer(0)]],
                            device atomic_uint* out [[buffer(3)]],
                            constant Params& p [[buffer(4)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint go;
    threadgroup uint owner;
    device atomic_uint* r = out + p.record * 16u;
    if (tid == 0u) {
        uint first = atomic_exchange_explicit(&r[W_STARTED], 1u, memory_order_relaxed) == 0u ? 1u : 0u;
        uint status = 0u;
        uint magic = 0u;
        uint slot = 0u;
        if (!read_dword(heap, p, p.dest + 0x40ul, magic)) {
            status |= 1u;
        }
        if (!read_dword(heap, p, p.dest + 0x44ul, slot)) {
            status |= 2u;
        }
        device const RtEntry* table = (device const RtEntry*)heap;
        device const RtHeader* header = table[p.rt_base + p.slot].va;
        ulong rid = 0ul;
        if (header == nullptr) {
            status |= 4u;
        } else {
            rid = *(device const ulong*)header;
        }
        if (rid == 0ul) {
            status |= 8u;
        }
        if (first != 0u) {
            atomic_store_explicit(&r[W_MAGIC], magic, memory_order_relaxed);
            atomic_store_explicit(&r[W_SLOT], slot, memory_order_relaxed);
            atomic_store_explicit(&r[W_RID_LO], uint(rid), memory_order_relaxed);
            atomic_store_explicit(&r[W_RID_HI], uint(rid >> 32), memory_order_relaxed);
            atomic_store_explicit(&r[W_STATUS], status, memory_order_relaxed);
        }
        owner = first;
        go = (first != 0u && rid != 0ul) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sample = tid / 6u;
    if (go != 0u && sample < p.count) {
        device const RtHeader* header = ((device const RtEntry*)heap)[p.rt_base + p.slot].va;
        instance_acceleration_structure accel = header->accel;
        uint d = tid % 6u;
        float3 direction = float3(0.0f);
        direction[d >> 1] = (d & 1u) != 0u ? -1.0f : 1.0f;
        ray probe_ray(p.origins[sample].xyz, direction, 0.0f, INFINITY);
        uint wanted = p.indices[sample];

        intersection_params params;
        params.force_opacity(forced_opacity::non_opaque);
        params.assume_geometry_type(geometry_type::triangle);
        intersection_query<instancing, triangle_data> query;
        query.reset(probe_ray, accel, 0xffu, params);
        uint candidates = 0u;
        while (query.next()) {
            if (query.get_candidate_intersection_type() == intersection_type::triangle) {
                candidates += 1u;
                query.commit_triangle_intersection();
            }
        }
        atomic_fetch_add_explicit(&r[W_RAYS], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&r[W_CAND], candidates, memory_order_relaxed);
        if (query.get_committed_intersection_type() == intersection_type::triangle) {
            atomic_fetch_add_explicit(&r[W_CAND_COMMITTED], 1u, memory_order_relaxed);
            note_hit(r, query.get_committed_instance_id(), sample, wanted);
        }

        intersector<triangle_data, instancing> opaque;
        opaque.force_opacity(forced_opacity::opaque);
        opaque.assume_geometry_type(geometry_type::triangle);
        auto hit = opaque.intersect(probe_ray, accel, 0xffu);
        if (hit.type == intersection_type::triangle) {
            atomic_fetch_add_explicit(&r[W_OPAQUE], 1u, memory_order_relaxed);
            note_hit(r, hit.instance_id, sample, wanted);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u && owner != 0u) {
        atomic_store_explicit(&r[W_SEQ], p.seq, memory_order_relaxed);
    }
}
"#;

pub(crate) const FUNCTION: &str = "vm_rt_gpu_probe";

/// The backend side: the kernel, its records, the probes made at a lifted
/// dispatch and their steps in the dispatch's encoder.
#[cfg(windows)]
mod host {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};

    use victory_metal::{Buffer, Compute, ComputePipeline};

    use super::*;

    struct Kernel {
        pipeline: ComputePipeline,
        /// [`RECORDS`] records, shared (the host reads them back).
        out: Buffer,
        /// `out`'s contents.
        words: u64,
    }

    static KERNEL: OnceLock<Option<Kernel>> = OnceLock::new();

    /// The kernel and its records, built on the first turn.
    fn kernel(device: &victory_metal::Device) -> Option<&'static Kernel> {
        KERNEL
            .get_or_init(|| {
                let pipeline = device
                    .compute_pipeline_msl(MSL, FUNCTION)
                    .inspect_err(|error| tracing::warn!("[vm-rt-gpu-probe] kernel unavailable: {error}"))
                    .ok()?;
                let out = device
                    .shared_untracked_buffer((RECORDS * RECORD_BYTES) as u64)
                    .inspect_err(|error| tracing::warn!("[vm-rt-gpu-probe] no record buffer: {error}"))
                    .ok()?;
                let words = out.cpu_address?;
                Some(Kernel { pipeline, out, words })
            })
            .as_ref()
    }

    /// The probes of one turn, encoded after the lifted dispatch that takes them.
    pub(crate) struct Launch {
        pipeline: &'static ComputePipeline,
        out: &'static Buffer,
        heap: Arc<Buffer>,
        params: Vec<[u8; PARAMS_BYTES]>,
        /// The frame of the lifted dispatch that made them: a dispatch of
        /// another frame (that one dropped before its push) never takes them.
        frame: u64,
    }

    thread_local! {
        /// The turn's probes, until the dispatch whose memory made them is recorded.
        static PENDING: RefCell<Option<Arc<Launch>>> = const { RefCell::new(None) };
    }

    static ISSUED: Mutex<Vec<Issued>> = Mutex::new(Vec::new());
    static NEXT_RECORD: AtomicUsize = AtomicUsize::new(0);
    static NEXT_SEQ: AtomicU32 = AtomicU32::new(1);
    static RESULT_LINES: AtomicU64 = AtomicU64::new(0);
    static SUMMARIES: AtomicU64 = AtomicU64::new(0);
    static IDLE_LINES: AtomicU64 = AtomicU64::new(0);

    /// A turn with nothing to probe: a few lines, apart from the results'.
    fn log_idle(line: &str) {
        if IDLE_LINES.fetch_add(1, Relaxed) < IDLE_TURN_LINES {
            tracing::info!("[vm-rt-gpu-probe] {line}");
        }
    }

    fn log_result(line: &str) {
        if RESULT_LINES.fetch_add(1, Relaxed) < LINES {
            tracing::info!("[vm-rt-gpu-probe] {line}");
        }
    }

    fn read_record(k: &Kernel, record: usize) -> [u32; RECORD_WORDS] {
        // SAFETY: record < RECORDS lies in `out`, which lives for the run;
        // the GPU may be writing it (read as it is: the sequence word tells).
        // Aligned: Metal buffer contents are page-aligned and every offset is
        // a multiple of 4 (RECORD_BYTES is).
        std::array::from_fn(|w| unsafe { (k.words as *const u32).add(record * RECORD_WORDS + w).read_volatile() })
    }

    /// Logs the probes whose records were written, and gives up on those
    /// still unwritten two turns on.
    fn drain(k: &Kernel, frame: u64) {
        let mut issued = ISSUED.lock().unwrap_or_else(PoisonError::into_inner);
        issued.retain(|probe| {
            if let Some(outcome) = decode(&read_record(k, probe.record), probe.seq) {
                log_result(&probe.line(&outcome));
                false
            } else if probe.stale(frame) {
                log_result(&probe.not_run_line());
                false
            } else {
                true
            }
        });
    }

    /// At a lifted dispatch's memory (`draw.rs` `metal_memory`): on a probe
    /// turn, the probes of every occupied slot, for the dispatch recorded
    /// next on this thread ([`take`]). `heap`: the view heap's Metal
    /// buffer the dispatch binds; `directory`, `memory_base`: its memory
    /// roots; `rt_base`: its `USER_RT_BASE`.
    pub(crate) fn at_lifted_dispatch(
        m: &crate::backend::metal::MetalBackend,
        heap: &Arc<Buffer>,
        directory: u64,
        memory_base: u32,
        rt_base: Option<u32>,
    ) {
        let frame = crate::frame::current();
        if !turn(frame) {
            return;
        }
        let Some(k) = kernel(&m.device) else { return };
        drain(k, frame);
        let Some(rt_base) = rt_base else {
            log_idle(&format!("frame={frame} no rt_base (no view heap bound)"));
            return;
        };
        let slots = crate::backend::metal_rt_bridge::probe_slots();
        if slots.is_empty() {
            log_idle(&format!("frame={frame} no top level in a slot (or no native ray tracing)"));
            return;
        }
        let mut params = Vec::new();
        let mut issued = Vec::new();
        for s in &slots {
            if SUMMARIES.fetch_add(1, Relaxed) < SUMMARY_LINES {
                tracing::info!("[vm-rt-blas-summary] {}", s.blas.line(frame, s.slot, s.dest, s.elements));
            }
            crate::rt_ray_flags::note_slot(frame, s.slot, s.dest, &s.opacity);
            let record = NEXT_RECORD.fetch_add(1, Relaxed);
            if record >= RECORDS {
                continue;
            }
            let seq = NEXT_SEQ.fetch_add(1, Relaxed);
            let init = record_init();
            for (w, v) in init.iter().enumerate() {
                // SAFETY: a record no probe has used: nothing on the GPU reads it yet.
                // In `out` (record < RECORDS) and 4-aligned (page-aligned contents, word offsets).
                unsafe { (k.words as *mut u32).add(record * RECORD_WORDS + w).write_volatile(*v) };
            }
            params.push(params_bytes(&Params {
                directory,
                dest: s.dest,
                memory_base,
                rt_base,
                slot: s.slot,
                record: record as u32,
                seq,
                samples: &s.samples,
            }));
            issued.push(Issued {
                frame,
                slot: s.slot,
                dest: s.dest,
                elements: s.elements,
                registry_rid: s.registry_rid,
                samples: s.samples.len() as u32,
                live: s.live,
                origins: origins_box(&s.samples),
                record,
                seq,
            });
        }
        if params.is_empty() {
            return;
        }
        ISSUED.lock().unwrap_or_else(PoisonError::into_inner).extend(issued);
        let launch = Launch { pipeline: &k.pipeline, out: &k.out, heap: Arc::clone(heap), params, frame };
        PENDING.with_borrow_mut(|pending| *pending = Some(Arc::new(launch)));
    }

    /// The probes waiting for the dispatch being recorded, whose view heap
    /// buffer is `views` (`None`: it binds none). Off: none, no other work.
    pub(crate) fn take(views: Option<&Arc<Buffer>>) -> Option<Arc<Launch>> {
        if !on() {
            return None;
        }
        let launch = PENDING.with_borrow_mut(Option::take)?;
        if launch.frame != crate::frame::current() {
            static STALE: std::sync::Once = std::sync::Once::new();
            STALE.call_once(|| tracing::warn!("[vm-rt-gpu-probe] probes of an earlier frame's dropped dispatch: dropped (their lines read not_run)"));
            return None;
        }
        if views.is_some_and(|v| v.gpu_address != launch.heap.gpu_address) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!("[vm-rt-gpu-probe] a probe's dispatch binds another view heap: dropped (its lines read not_run)"));
            return None;
        }
        Some(launch)
    }

    /// The probes' steps, after the lifted dispatch in its encoder. The
    /// caller hands them to `compact_helper_steps` (the title's next
    /// dispatch rebinds what they changed).
    pub(crate) fn append_steps<'a>(launch: &'a Launch, steps: &mut Vec<Compute<'a>>) {
        steps.push(Compute::Pipeline { pipeline: launch.pipeline, threads_per_group: [THREADS, 1, 1] });
        steps.push(Compute::Buffer { buffer: &launch.heap, offset: 0, index: HEAP_INDEX });
        steps.push(Compute::Buffer { buffer: launch.out, offset: 0, index: OUT_INDEX });
        for params in &launch.params {
            steps.push(Compute::Bytes { bytes: params, index: PARAMS_INDEX });
            steps.push(Compute::Dispatch { groups: [1, 1, 1] });
        }
    }
}

#[cfg(windows)]
pub(crate) use host::{Launch, append_steps, at_lifted_dispatch, take};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_takes_0_and_1_and_refuses_the_rest() {
        for v in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse(v), Ok(false), "{v:?}");
        }
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some(" 1\n")), Ok(true));
        assert_eq!(parse(Some("on")), Err("on".to_owned()));
        assert_eq!(parse(Some("census")), Err("census".to_owned()));
    }

    #[test]
    fn a_turn_every_60_frames() {
        assert!(due(u64::MAX, 0));
        assert!(!due(10, 69));
        assert!(due(10, 70));
        assert!(!due(u64::MAX - 1, 5));
    }

    #[test]
    fn sixteen_evenly_spread_instances() {
        assert!(sample_indices(0).is_empty());
        assert_eq!(sample_indices(1), [0]);
        assert_eq!(sample_indices(3), [0, 1, 2]);
        assert_eq!(sample_indices(16), (0..16).collect::<Vec<_>>());
        assert_eq!(sample_indices(32), (0..16).map(|k| 2 * k).collect::<Vec<_>>());
        let big = sample_indices(5259);
        assert_eq!(big.len(), 16);
        assert_eq!(big[0], 0);
        assert_eq!(big[1], 328);
        assert_eq!(big[15], 15 * 5259 / 16);
        assert!(big.iter().all(|&i| i < 5259));
        assert_eq!(sample_indices(1186)[8], 593);
        assert_eq!(sample_indices(u32::MAX).len(), 16);
    }

    #[test]
    fn translation_is_the_last_column() {
        let m = [[1.0, 0.0, 0.0, 10.0], [0.0, 1.0, 0.0, -20.5], [0.0, 0.0, 1.0, 3.25]];
        assert_eq!(translation(&m), [10.0, -20.5, 3.25]);
    }

    fn node(desc: &crate::rt::InstanceDesc, blas_base: u64) -> Vec<u8> {
        crate::rt::instance_node(desc, blas_base).to_vec()
    }

    fn desc(t: [f32; 3], mask: u8, blas: u64) -> crate::rt::InstanceDesc {
        // A rotation about Z by 90 degrees and a scale of 2, then the translation.
        crate::rt::InstanceDesc {
            transform: [[0.0, -2.0, 0.0, t[0]], [2.0, 0.0, 0.0, t[1]], [0.0, 0.0, 2.0, t[2]]],
            instance_id: 7,
            mask,
            contribution: 0,
            flags: 0,
            blas,
        }
    }

    #[test]
    fn a_node_gives_back_its_instance_origin() {
        for t in [[0.0, 0.0, 0.0], [100.5, -3.0, 2048.0], [-7.25, 1e4, -0.5]] {
            let got = node_translation(&node(&desc(t, 0xff, 0x1000), 0x1000));
            for c in 0..3 {
                assert!((got[c] - t[c]).abs() <= 1e-3 * t[c].abs().max(1.0), "{t:?} -> {got:?}");
            }
        }
        // The node as the title reads it: T at +64..+76, so with R⁻¹ = (1/2)·Rz(−90°)
        // the origin is −R·T; a node in the old row layout would not give it back.
        let raw = node(&desc([3.0, 4.0, 5.0], 0xff, 0x1000), 0x1000);
        let f = |at: usize| f32::from_bits(word(&raw, at));
        assert_eq!([f(64), f(68), f(72)], [-2.0, 1.5, -2.5], "T = −R⁻¹t");
        assert_eq!([f(76), f(80), f(84)], [0.0, 0.5, 0.0], "R⁻¹ row 0");
        // A singular transform has no inverse: the origin reads 0.
        let mut flat = desc([5.0, 6.0, 7.0], 0xff, 0x1000);
        flat.transform[2] = [0.0, 0.0, 0.0, 7.0];
        assert_eq!(node_translation(&node(&flat, 0x1000)), [0.0; 3]);
    }

    const DEST: u64 = 0x7_0000_0000;

    #[test]
    fn summary_counts_bottoms_missing_and_masked() {
        let a = 0xe4_0150_0000;
        let b = 0xe4_0150_0100;
        let c = 0xe5_0000_0000;
        let mut nodes = Vec::new();
        for (mask, blas) in [(0xff, a), (0xff, a), (0, b), (0xff, c), (0xff, DEST), (0xff, 0xdead_0000)] {
            nodes.extend(node(&desc([0.0; 3], mask, blas), blas));
        }
        let known = [a, b, c];
        let s = summarize(DEST, &nodes, |va| known.contains(&va), |_| 0);
        assert_eq!(
            s,
            BlasSummary {
                instances: 6,
                unique_blas: 3,
                missing_bottom: 2,
                mask0: 1,
                mask_or: 0xff,
                mask_and: 0,
                windows: 2,
                lo: a,
                hi: c,
                top: vec![(a, 2), (b, 1), (c, 1)],
                emptied_inst: 0,
                suspects: vec![],
                history: vec![],
            }
        );
        assert_eq!(
            s.line(120, 1, DEST, 5259),
            "frame=120 slot=1 dest=0x700000000 elements=5259 nodes=6 unique_blas=3 missing_bottom=2 mask0=1 mask_or=0xff mask_and=0x0 windows=2 blas_lo=0xe401500000 blas_hi=0xe500000000 top_blas=0xe401500000:2,0xe401500100:1,0xe500000000:1 emptied_inst=0 suspects=[] history=[]"
        );
        let empty = summarize(DEST, &[], |_| true, |_| 0);
        assert_eq!(empty, BlasSummary::default());
        assert!(empty.line(0, 2, DEST, 0).ends_with("blas_lo=0x0 blas_hi=0x0 top_blas=none emptied_inst=0 suspects=[] history=[]"));
    }

    #[test]
    fn summary_counts_emptied_instances_and_names_suspects() {
        let (a, b, c) = (0xe4_0150_0000u64, 0xe4_0150_0100u64, 0xe5_0000_0000u64);
        let mut nodes = Vec::new();
        for blas in [a, a, a, b, c, c, DEST] {
            nodes.extend(node(&desc([0.0; 3], 0xff, blas), blas));
        }
        let marks = |va: u64| match va {
            _ if va == a => EMPTIED,
            _ if va == c => EMPTIED | POISON,
            _ if va == DEST => EMPTIED,
            _ => 0,
        };
        let s = summarize(DEST, &nodes, |va| va != DEST, marks);
        assert_eq!(s.emptied_inst, 5, "a's three and c's two; the missing one names no bottom level");
        assert_eq!(s.suspects, [(a, EMPTIED), (c, EMPTIED | POISON)]);
        assert!(s.line(1, 1, DEST, 7).ends_with("emptied_inst=5 suspects=[0xe401500000:emptied,0xe500000000:emptied+poison] history=[]"));
        // The history of the named ones, each once, top first.
        let h = |chain| History { chain, ratio: 150, build_frame: 4567 };
        let s = s.with_history(|va| (va != b).then(|| h(if va == a { 3 } else { 70 })));
        assert_eq!(s.history, [(a, h(3)), (c, h(70))]);
        assert!(s.line(1, 1, DEST, 7).ends_with(
            "history=[0xe401500000:chain=3/ratio=150/build_frame=4567,0xe500000000:chain=70/ratio=150/build_frame=4567]"
        ));
        let poison = summarize(DEST, &nodes, |va| va != DEST, |va| if va == b { POISON } else { 0 });
        assert_eq!((poison.emptied_inst, poison.suspects.as_slice()), (0, &[(b, POISON)][..]));
        assert!(poison.line(1, 1, DEST, 7).ends_with("suspects=[0xe401500100:poison] history=[]"));
        // At most SUSPECTS of them.
        let many: Vec<u8> = (0..20u64).flat_map(|k| node(&desc([0.0; 3], 0xff, 0x1000 + (k << 8)), 0x1000 + (k << 8))).collect();
        assert_eq!(summarize(DEST, &many, |_| true, |_| POISON).suspects.len(), SUSPECTS);
    }

    #[test]
    fn marks_keep_the_last_build_of_a_bottom_level() {
        let dest = 0xfeed_0000_0000;
        assert_eq!(suspect(dest), 0);
        mark(dest, EMPTIED);
        assert_eq!(suspect(dest), EMPTIED);
        mark(dest, POISON);
        assert_eq!(suspect(dest), POISON);
        mark(dest, 0);
        assert_eq!(suspect(dest), 0);
    }

    #[test]
    fn a_slot_samples_its_nodes() {
        let mut nodes = Vec::new();
        for i in 0..40u32 {
            nodes.extend(node(&desc([i as f32, 0.0, 0.0], 0xff, 0x1_0000), 0x1_0000));
        }
        let s = sample_slot(2, DEST, 40, 0xa1, Some(&nodes), |_| true, |_| None, |_| 0, |_| None);
        assert_eq!(s.samples.len(), 16);
        assert_eq!(s.samples[1].0, 2);
        assert!((s.samples[15].1[0] - 37.0).abs() < 1e-3);
        assert_eq!(s.blas.instances, 40);
        assert_eq!((s.opacity.instances, s.opacity.geo_unknown, s.opacity.masks_or), (40, 40, 0xff));
        assert_eq!(s.live, 40);
        let none = sample_slot(3, DEST, 9, 0, None, |_| true, |_| None, |_| 0, |_| None);
        assert!(none.samples.is_empty());
        assert_eq!(none.blas.instances, 0);
    }

    #[test]
    fn params_follow_the_kernel_layout() {
        let samples = [(0u32, [1.0f32, 2.0, 3.0]), (328, [-4.5, 0.0, 9.0])];
        let p = Params {
            directory: 0x1122_3344_5566_7788,
            dest: 0xe4_0150_0000,
            memory_base: 0x400,
            rt_base: 0x3f7,
            slot: 2,
            record: 5,
            seq: 9,
            samples: &samples,
        };
        let b = params_bytes(&p);
        let w = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let f = |at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(u64::from_le_bytes(b[0..8].try_into().unwrap()), p.directory);
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), p.dest);
        assert_eq!([w(16), w(20), w(24), w(28), w(32), w(36)], [0x400, 0x3f7, 2, 2, 9, 5]);
        assert_eq!([f(48), f(52), f(56), f(60)], [1.0, 2.0, 3.0, 0.0]);
        assert_eq!([f(64), f(68), f(72)], [-4.5, 0.0, 9.0]);
        assert_eq!([w(304), w(308), w(312)], [0, 328, 0]);
        // At most 16 samples.
        let many = vec![(1u32, [0.0f32; 3]); 20];
        let b = params_bytes(&Params { samples: &many, ..p });
        assert_eq!(u32::from_le_bytes(b[28..32].try_into().unwrap()), 16);
    }

    #[test]
    fn the_kernel_source_names_what_the_host_packs() {
        assert!(MSL.contains(&format!("kernel void {FUNCTION}(")));
        assert!(MSL.contains(&format!("[[buffer({HEAP_INDEX})]]")));
        assert!(MSL.contains(&format!("[[buffer({OUT_INDEX})]]")));
        assert!(MSL.contains(&format!("[[buffer({PARAMS_INDEX})]]")));
        assert!(MSL.contains(&format!("p.record * {RECORD_WORDS}u")));
        assert!(MSL.contains(&format!("float4 origins[{SAMPLES}]")));
        assert!(MSL.contains(&format!("uint indices[{SAMPLES}]")));
        assert!(MSL.contains(&format!("1u << {}", victory_shader::emit::MEMORY_PAGES.trailing_zeros())));
        assert!(MSL.contains(&format!("p.dest + {:#x}ul", crate::rt::STUB)));
        assert!(MSL.contains(&format!("p.dest + {:#x}ul", crate::rt::STUB_SLOT)));
        assert!(MSL.contains(&format!("tid / {RAYS_PER_INSTANCE}u")));
        for (name, word) in [
            ("W_SEQ", at::SEQ),
            ("W_MAGIC", at::MAGIC),
            ("W_SLOT", at::SLOT),
            ("W_RID_LO", at::RID_LO),
            ("W_RID_HI", at::RID_HI),
            ("W_RAYS", at::RAYS),
            ("W_CAND", at::CAND_CANDIDATES),
            ("W_CAND_COMMITTED", at::CAND_COMMITTED),
            ("W_OPAQUE", at::OPAQUE_COMMITTED),
            ("W_MIN", at::INST_MIN),
            ("W_MAX", at::INST_MAX),
            ("W_SELF", at::SELF_MASK),
            ("W_STATUS", at::STATUS),
            ("W_STARTED", at::STARTED),
        ] {
            assert!(MSL.contains(&format!("{name} = {word}")), "{name}");
        }
        assert_eq!(crate::rt::SLOT_HEADER_BYTES, 64);
        // Every brace closes.
        assert_eq!(MSL.matches('{').count(), MSL.matches('}').count());
        assert_eq!(MSL.matches('(').count(), MSL.matches(')').count());
    }

    fn record(seq: u32) -> [u32; RECORD_WORDS] {
        let mut r = record_init();
        r[at::SEQ] = seq;
        r[at::MAGIC] = crate::rt::MAGIC;
        r[at::SLOT] = 2;
        (r[at::RID_LO], r[at::RID_HI]) = (0xcafe_0001, 0x12);
        r[at::RAYS] = 96;
        r[at::CAND_CANDIDATES] = 40;
        r[at::CAND_COMMITTED] = 30;
        r[at::OPAQUE_COMMITTED] = 31;
        (r[at::INST_MIN], r[at::INST_MAX]) = (3, 1100);
        r[at::SELF_MASK] = 0b1011;
        r
    }

    #[test]
    fn samples_come_from_live_instances() {
        let live = 0x1_0000;
        // Instances 0..40: every fourth names a built bottom level with a mask;
        // the rest are masked out, name the top level itself or an unknown one.
        let mut nodes = Vec::new();
        for i in 0..40u32 {
            let (mask, blas) = match i % 4 {
                0 => (0xff, live),
                1 => (0, live),
                2 => (0xff, DEST),
                _ => (0xff, 0xdead_0000),
            };
            nodes.extend(node(&desc([i as f32, 0.0, 0.0], mask, blas), blas));
        }
        let s = sample_slot(1, DEST, 40, 0, Some(&nodes), |va| va == live, |_| None, |_| 0, |_| None);
        assert_eq!(s.live, 10);
        assert_eq!(s.samples.len(), 10);
        assert!(s.samples.iter().all(|(i, _)| i % 4 == 0), "{:?}", s.samples);
        assert!((s.samples[9].1[0] - 36.0).abs() < 1e-3);
        // No live instance: samples from all.
        let none = sample_slot(1, DEST, 40, 0, Some(&nodes), |_| false, |_| None, |_| 0, |_| None);
        assert_eq!(none.live, 0);
        assert_eq!(none.samples.len(), 16);
        assert_eq!(none.samples[1].0, 2);
        let empty = summarize(DEST, &[], |_| true, |_| 0);
        assert_eq!((empty.mask_or, empty.mask_and), (0, 0));
    }

    #[test]
    fn origins_box_spans_the_samples() {
        assert_eq!(origins_box(&[]), None);
        let b = origins_box(&[(0, [1.0, -2.0, 3.0]), (5, [-1.0, 4.0, 3.5]), (9, [0.0, 0.0, -7.0])]);
        assert_eq!(b, Some(([-1.0, -2.0, -7.0], [1.0, 4.0, 3.5])));
        assert_eq!(origins_text(None), "none");
        assert_eq!(origins_text(b), "(-1.000,-2.000,-7.000)..(1.000,4.000,3.500)");
    }

    const ISSUED: Issued = Issued {
        frame: 600,
        slot: 2,
        dest: 0xe4_0150_0000,
        elements: 1186,
        registry_rid: 0x12_cafe_0001,
        samples: 16,
        live: 12,
        origins: Some(([-1.5, 0.0, 2.0], [3.25, 4.0, 8.5])),
        record: 4,
        seq: 7,
    };

    #[test]
    fn a_finished_record_reads_back_as_its_line() {
        assert_eq!(decode(&record_init(), 7), None, "not run yet");
        assert_eq!(decode(&record(6), 7), None, "another probe's sequence");
        let mut zero = record_init();
        zero[at::SEQ] = 0;
        assert_eq!(decode(&zero, 0), None, "sequence 0 never reads done");
        let o = decode(&record(7), 7).unwrap();
        assert_eq!(o.gpu_rid, 0x12_cafe_0001);
        assert_eq!(o.inst, Some((3, 1100)));
        assert_eq!(
            ISSUED.line(&o),
            "frame=600 slot=2 dest=0xe401500000 elements=1186 gpu_magic=0x31545256 gpu_slot=0x2 gpu_rid=0x12cafe0001 registry_rid=0x12cafe0001 rays=96 cand_candidates=40 cand_committed=30 opaque_committed=31 inst_min=3 inst_max=1100 self_hits=3 samples=16 live=12 origins=(-1.500,0.000,2.000)..(3.250,4.000,8.500) status=ok"
        );
        let mut miss = record(7);
        (miss[at::INST_MIN], miss[at::INST_MAX], miss[at::SELF_MASK]) = (u32::MAX, 0, 0);
        miss[at::STATUS] = status::MAGIC_UNREADABLE | status::NO_STRUCTURE;
        let line = ISSUED.line(&decode(&miss, 7).unwrap());
        assert!(line.contains("gpu_magic=unreadable gpu_slot=0x2 "), "{line}");
        assert!(line.contains("inst_min=none inst_max=none self_hits=0"), "{line}");
        assert!(line.ends_with("status=magic_unreadable,no_structure"), "{line}");
        assert_eq!(status_names(status::SLOT_UNREADABLE | status::NO_HEADER), "slot_unreadable,no_header");
    }

    #[test]
    fn an_unwritten_record_is_given_up_two_turns_on() {
        assert!(!ISSUED.stale(600));
        assert!(!ISSUED.stale(600 + 2 * EVERY - 1));
        assert!(ISSUED.stale(600 + 2 * EVERY));
        assert_eq!(
            ISSUED.not_run_line(),
            "frame=600 slot=2 dest=0xe401500000 elements=1186 registry_rid=0x12cafe0001 samples=16 not_run"
        );
    }
}
