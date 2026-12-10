//! `VICTORY_RT_GPU_SANITIZE_VF6=0|count|1` (unset: `1` on SX-RT when native RT
//! and `VICTORY_RT_XBOX_DECODE` are both on, else `0`): a compute pass
//! right before every bottom-level build and refit that reads a Float3
//! geometry from title memory ([`MSL`], `vf6_scan` and `vf6_write`).
//!
//! The CPU guard (`VICTORY_RT_GUARD_BAD_VF6`) scans the vertices when the
//! run is planned; the title's GPU work may write them after that, before
//! the build reads them. This pass runs in the same command buffer, after
//! that work and right before the structure encoder.
//!
//! - `count`: counts only, the build still reads the title. Per geometry a
//!   record ([`Record`]): bad triangles, bad and non-finite vertices, the
//!   largest |coordinate| and the first good vertex. Read back once its
//!   command buffer completed (a frame or more later): the frame profile's
//!   `rt_gpu_bad_tris` and `rt_gpu_bad_geoms`, the decade histogram of the
//!   largest |coordinate| ([`decade`]) in the `rt_gpu_sanitize` log line.
//! - `1`: also writes a sanitized copy into RT staging and the build reads
//!   the copy. A bad triangle collapses to one finite point of the geometry
//!   (its first good corner, else the first good vertex of the geometry),
//!   never NaN: the M3 Max microtest showed Metal drops a NaN triangle from
//!   the tree for good, and one −1.7e38 vertex makes rays 440× slower. The
//!   title's buffer is never written.
//!
//! A vertex is bad when a coordinate is NaN, infinite or past [`LIMIT`] in
//! magnitude, or an index names one past the geometry's vertex count.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The kernels (compiled at runtime from source, like the other helpers).
pub(crate) const MSL: &str = include_str!("rt_gpu_sanitize.metal");
pub(crate) const SCAN_FUNCTION: &str = "vf6_scan";
pub(crate) const WRITE_FUNCTION: &str = "vf6_write";

/// Buffer indices of the kernels.
pub(crate) const VERTICES_INDEX: u8 = 0;
pub(crate) const INDICES_INDEX: u8 = 1;
pub(crate) const OUT_VERTICES_INDEX: u8 = 2;
pub(crate) const OUT_INDICES_INDEX: u8 = 3;
pub(crate) const RECORDS_INDEX: u8 = 4;
pub(crate) const PARAMS_INDEX: u8 = 5;

/// Threads per group, and the most groups along x (the rest go along y).
pub(crate) const THREADS: u64 = 64;
const GROUPS_X: u64 = 65_535;
/// Buffers are bound at this alignment; the rest of an offset goes to the
/// kernel as a skip.
const BIND_ALIGN: u64 = 16;

/// Until the `count` histogram says otherwise: a finite coordinate past
/// this magnitude is bad.
pub const LIMIT: f32 = 1e18;

/// The record of one geometry: `u32` words.
pub(crate) const RECORD_WORDS: usize = 8;
pub(crate) const RECORD_BYTES: u64 = (RECORD_WORDS * 4) as u64;
const BAD_TRIS: usize = 0;
const BAD_VERTS: usize = 1;
const NONFINITE_VERTS: usize = 2;
const MAX_ABS: usize = 3;
const FIRST_GOOD: usize = 4;
const OOB_TRIS: usize = 5;
const NO_VERTEX: u32 = u32::MAX;
const INF_BITS: u32 = 0x7f80_0000;

/// `Params::flags` bits (shared with [`MSL`]).
/// Refittable indexed geometry: copy indices verbatim (clamping OOB to 0)
/// so Metal `refitAccelerationStructure` never sees mutated topology.
pub(crate) const FLAG_STABLE_INDICES: u32 = 1;
/// Shared vertex stream already written by an earlier job in this resolve
/// pass: `vf6_write` skips writing `out_vertices`.
pub(crate) const FLAG_SKIP_VERTICES: u32 = 2;

/// What the pass does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Counts only.
    Count,
    /// Counts and builds from the sanitized copy.
    Fix,
}

/// `VICTORY_RT_GPU_SANITIZE_VF6` against native RT and `VICTORY_RT_XBOX_DECODE`:
/// `0`/`off` off, `count` count-only, `1`/`on`/`fix` fix; unset or empty
/// defaults to [`Mode::Fix`] when `native_rt && xbox_decode` (SX-RT), else
/// [`Mode::Off`]; `Err` carries a value it does not know.
pub fn mode_for(value: Option<&str>, native_rt: bool, xbox_decode: bool) -> Result<Mode, String> {
    let default = if native_rt && xbox_decode { Mode::Fix } else { Mode::Off };
    match value.map(str::trim) {
        None | Some("") => Ok(default),
        Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("off") => Ok(Mode::Off),
        Some(v) if v.eq_ignore_ascii_case("count") => Ok(Mode::Count),
        Some(v) if v.eq_ignore_ascii_case("1") || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("fix") => Ok(Mode::Fix),
        Some(other) => Err(other.to_owned()),
    }
}

/// `0`/`off` (or unset, empty) off, `count`, `1`/`on`/`fix`; `Err` carries a
/// value it does not know.
#[cfg(test)]
pub fn parse(value: Option<&str>) -> Result<Mode, String> {
    mode_for(value, false, false)
}

/// `VICTORY_RT_GPU_SANITIZE_VF6`, read once ([`mode_for`]; a value it does not
/// know falls back to the SX-RT default, with a warning).
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let native_rt = crate::rt::mode() == crate::rt::Mode::Native;
        let xbox_decode = crate::rt_xbox_decode::enabled();
        let default = if native_rt && xbox_decode { Mode::Fix } else { Mode::Off };
        let value = victory_flags::flag_var!("VICTORY_RT_GPU_SANITIZE_VF6");
        mode_for(value.as_deref(), native_rt, xbox_decode).unwrap_or_else(|value| {
            tracing::warn!(
                target: "rt",
                value,
                native_rt,
                xbox_decode,
                ?default,
                "VICTORY_RT_GPU_SANITIZE_VF6 not understood (0, count, 1): using default"
            );
            default
        })
    })
}

/// The kernel's `Params` ([`MSL`]), little endian.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Params {
    pub vertex_skip: u32,
    pub vertex_stride: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub index_skip: u32,
    pub index_kind: u32,
    pub out_vertex_skip: u32,
    pub out_index_skip: u32,
    pub limit_bits: u32,
    pub record_skip: u32,
    pub flags: u32,
}

pub(crate) const PARAMS_BYTES: usize = 48;

impl Params {
    pub(crate) fn bytes(&self) -> [u8; PARAMS_BYTES] {
        let words = [
            self.vertex_skip,
            self.vertex_stride,
            self.vertex_count,
            self.triangle_count,
            self.index_skip,
            self.index_kind,
            self.out_vertex_skip,
            self.out_index_skip,
            self.limit_bits,
            self.record_skip,
            self.flags,
            0,
        ];
        let mut out = [0; PARAMS_BYTES];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..][..4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// A geometry's index stream for the pass: none (three vertices a
/// triangle), `u16` or `u32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexKind {
    None,
    U16,
    U32,
}

impl IndexKind {
    /// From Metal's index type (`accel::INDEX_*`: 0 none, 1 u16, 2 u32).
    pub(crate) fn from_metal(index_type: u16) -> Option<Self> {
        match index_type {
            0 => Some(Self::None),
            1 => Some(Self::U16),
            2 => Some(Self::U32),
            _ => None,
        }
    }

    pub(crate) fn bytes(self) -> u64 {
        match self {
            Self::None => 0,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    fn word(self) -> u32 {
        match self {
            Self::None => 0,
            Self::U16 => 1,
            Self::U32 => 2,
        }
    }
}

/// Why a geometry gets no pass (it builds as without the lever).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// A vertex or index offset or the stride the kernel cannot read.
    Misaligned,
    /// More than 32-bit word indices reach.
    TooLarge,
    /// Unindexed with fewer than three vertices a triangle (the copy
    /// would end before the build's last triangle).
    Short,
}

/// Where one geometry's pass reads and writes: offsets in their buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Source {
    pub vertex_offset: u64,
    pub vertex_stride: u64,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub index: IndexKind,
    pub index_offset: u64,
}

/// One geometry's dispatch: buffer bind offsets and the kernel's params
/// (their skips past the bindings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Job {
    pub vertex_bind: u64,
    pub index_bind: u64,
    pub out_vertex_bind: u64,
    pub out_index_bind: u64,
    pub record_bind: u64,
    pub params: Params,
    pub groups: [u64; 3],
}

impl Source {
    /// Bytes of the packed vertex copy (12 a vertex).
    pub(crate) fn out_vertex_bytes(&self) -> u64 {
        u64::from(self.vertex_count) * 12
    }

    /// Bytes of the index copy (none for unindexed geometry).
    pub(crate) fn out_index_bytes(&self) -> u64 {
        u64::from(self.triangle_count) * 3 * self.index.bytes()
    }

    /// The dispatch of this geometry: `record` the offset of its record,
    /// `out` the offsets of its vertex and index copies (`count`: none),
    /// `flags` from `FLAG_*` (ignored for unindexed geometry).
    pub(crate) fn job(&self, record: u64, out: Option<(u64, u64)>, limit: f32, flags: u32) -> Result<Job, Refused> {
        let index_align = self.index.bytes().max(2);
        if !self.vertex_offset.is_multiple_of(4)
            || !self.vertex_stride.is_multiple_of(4)
            || self.vertex_stride < 12
            || !record.is_multiple_of(4)
            || (self.index != IndexKind::None && !self.index_offset.is_multiple_of(index_align))
            || out.is_some_and(|(v, i)| !v.is_multiple_of(4) || !i.is_multiple_of(index_align))
        {
            return Err(Refused::Misaligned);
        }
        if self.index == IndexKind::None && u64::from(self.triangle_count) * 3 > u64::from(self.vertex_count) {
            return Err(Refused::Short);
        }
        let bind = |offset: u64| (offset - offset % BIND_ALIGN, offset % BIND_ALIGN);
        let (vertex_bind, vertex_skip) = bind(self.vertex_offset);
        let (index_bind, index_skip) = bind(self.index_offset);
        let (record_bind, record_skip) = bind(record);
        let (out_vertex, out_index) = out.unwrap_or((0, 0));
        let (out_vertex_bind, out_vertex_skip) = bind(out_vertex);
        let (out_index_bind, out_index_skip) = bind(out_index);
        // Every word the kernel indexes stays under 2^32.
        let stride = self.vertex_stride / 4;
        let last_vertex = (vertex_skip / 4) + u64::from(self.vertex_count) * stride;
        let last_index = index_skip / 2 + u64::from(self.triangle_count) * 3 * 2;
        let last_out = out_vertex_skip / 4 + u64::from(self.vertex_count) * 3;
        if last_vertex > u64::from(u32::MAX) || last_index > u64::from(u32::MAX) || last_out > u64::from(u32::MAX) {
            return Err(Refused::TooLarge);
        }
        let params = Params {
            vertex_skip: (vertex_skip / 4) as u32,
            vertex_stride: stride as u32,
            vertex_count: self.vertex_count,
            triangle_count: self.triangle_count,
            index_skip: (index_skip / 2) as u32,
            index_kind: self.index.word(),
            out_vertex_skip: (out_vertex_skip / 4) as u32,
            out_index_skip: (out_index_skip / 2) as u32,
            limit_bits: limit_bits(limit),
            record_skip: (record_skip / 4) as u32,
            flags: if self.index == IndexKind::None { 0 } else { flags },
        };
        Ok(Job {
            vertex_bind,
            index_bind,
            out_vertex_bind,
            out_index_bind,
            record_bind,
            params,
            groups: groups(u64::from(self.vertex_count.max(self.triangle_count))),
        })
    }
}

/// The bits of `limit`'s magnitude: a coordinate's `|x|` bits above them is bad.
pub(crate) fn limit_bits(limit: f32) -> u32 {
    limit.abs().to_bits()
}

fn groups(threads: u64) -> [u64; 3] {
    let total = threads.div_ceil(THREADS).max(1);
    let x = total.min(GROUPS_X);
    [x, total.div_ceil(x), 1]
}

/// The record a pass starts from (all zero, no good vertex yet).
pub(crate) fn record_init() -> [u8; RECORD_BYTES as usize] {
    let mut out = [0; RECORD_BYTES as usize];
    out[FIRST_GOOD * 4..][..4].copy_from_slice(&NO_VERTEX.to_le_bytes());
    out
}

/// A geometry's record, read back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Record {
    pub bad_tris: u32,
    pub bad_verts: u32,
    pub nonfinite_verts: u32,
    /// The bits of the largest |coordinate| (an infinity or NaN past every finite one).
    pub max_abs_bits: u32,
    pub first_good: Option<u32>,
    /// Of `bad_tris`, those naming a vertex past the count.
    pub oob_tris: u32,
}

impl Record {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let word = |i: usize| bytes.get(i * 4..i * 4 + 4).map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")));
        Some(Self {
            bad_tris: word(BAD_TRIS)?,
            bad_verts: word(BAD_VERTS)?,
            nonfinite_verts: word(NONFINITE_VERTS)?,
            max_abs_bits: word(MAX_ABS)?,
            first_good: Some(word(FIRST_GOOD)?).filter(|&v| v != NO_VERTEX),
            oob_tris: word(OOB_TRIS)?,
        })
    }
}

/// Buckets of the largest |coordinate| by decimal order: `[0]` below 1,
/// `[1 + n]` from 1e`n` to 1e`n+1` (n = 0..=38), the last non-finite.
pub(crate) const DECADES: usize = 41;

/// The bucket of a largest |coordinate| given as bits ([`DECADES`]).
pub(crate) fn decade(max_abs_bits: u32) -> usize {
    if max_abs_bits >= INF_BITS {
        return DECADES - 1;
    }
    let value = f32::from_bits(max_abs_bits);
    if value < 1.0 {
        return 0;
    }
    // log10 rounds near the edges: step it to the power that holds `value`.
    let mut n = value.log10().floor() as i32;
    while n > 0 && 10f64.powi(n) > f64::from(value) {
        n -= 1;
    }
    while n < 38 && 10f64.powi(n + 1) <= f64::from(value) {
        n += 1;
    }
    1 + n.clamp(0, 38) as usize
}

fn decade_label(bucket: usize) -> String {
    match bucket {
        0 => "lt1".into(),
        b if b == DECADES - 1 => "nonfinite".into(),
        b => format!("e{}", b - 1),
    }
}

// Lifetime counters (the log line) and the histogram.
static GEOMS: AtomicU64 = AtomicU64::new(0);
static BAD_GEOMS: AtomicU64 = AtomicU64::new(0);
static BAD_TRIS_TOTAL: AtomicU64 = AtomicU64::new(0);
static BAD_VERTS_TOTAL: AtomicU64 = AtomicU64::new(0);
static NONFINITE_TOTAL: AtomicU64 = AtomicU64::new(0);
static OOB_TOTAL: AtomicU64 = AtomicU64::new(0);
static FIXED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static NO_STAGING: AtomicU64 = AtomicU64::new(0);
static NO_RECORD: AtomicU64 = AtomicU64::new(0);
static HISTOGRAM: [AtomicU64; DECADES] = [const { AtomicU64::new(0) }; DECADES];
static EVENTS: AtomicU64 = AtomicU64::new(0);

/// A geometry the pass did not take: refused ([`Refused`]), no staging for
/// its copy (`1`; built from the title as without the lever) or no record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    Refused,
    NoStaging,
    NoRecord,
}

pub(crate) fn note_skip(skip: Skip) {
    match skip {
        Skip::Refused => &REFUSED,
        Skip::NoStaging => &NO_STAGING,
        Skip::NoRecord => &NO_RECORD,
    }
    .fetch_add(1, Ordering::Relaxed);
}

/// A geometry built from its sanitized copy.
pub(crate) fn note_fixed() {
    FIXED.fetch_add(1, Ordering::Relaxed);
}

/// What a record read back tells the frame it is read in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub bad_tris: u64,
    pub bad_geoms: u64,
}

impl Tally {
    pub(crate) fn add(&mut self, record: &Record) {
        self.bad_tris += u64::from(record.bad_tris);
        self.bad_geoms += u64::from(record.bad_tris != 0);
    }
}

/// A record read back for the geometry the run planned in `plan_frame` into
/// structure `object` with `tris` triangles: into the lifetime counters
/// and the histogram; one with bad triangles logs a line (the first 32,
/// then at powers of two).
pub(crate) fn note_record(record: &Record, plan_frame: u64, object: u64, tris: u32, fixed: bool) {
    GEOMS.fetch_add(1, Ordering::Relaxed);
    HISTOGRAM[decade(record.max_abs_bits)].fetch_add(1, Ordering::Relaxed);
    if record.bad_tris == 0 {
        return;
    }
    BAD_GEOMS.fetch_add(1, Ordering::Relaxed);
    BAD_TRIS_TOTAL.fetch_add(u64::from(record.bad_tris), Ordering::Relaxed);
    BAD_VERTS_TOTAL.fetch_add(u64::from(record.bad_verts), Ordering::Relaxed);
    NONFINITE_TOTAL.fetch_add(u64::from(record.nonfinite_verts), Ordering::Relaxed);
    OOB_TOTAL.fetch_add(u64::from(record.oob_tris), Ordering::Relaxed);
    let n = EVENTS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        tracing::info!(
            target: "rt",
            event = n,
            plan_frame,
            object = format_args!("{object:#x}"),
            tris,
            bad_tris = record.bad_tris,
            oob_tris = record.oob_tris,
            bad_verts = record.bad_verts,
            nonfinite_verts = record.nonfinite_verts,
            max_abs = f32::from_bits(record.max_abs_bits),
            fixed,
            "[vm-rt-gpu-sanitize] bad vf6 triangles at build time"
        );
    }
}

/// Lifetime counters: `(geoms, bad_geoms, bad_tris, bad_verts, nonfinite,
/// oob_tris, fixed, refused, no_staging, no_record)`.
pub(crate) fn counters() -> [u64; 10] {
    [
        &GEOMS,
        &BAD_GEOMS,
        &BAD_TRIS_TOTAL,
        &BAD_VERTS_TOTAL,
        &NONFINITE_TOTAL,
        &OOB_TOTAL,
        &FIXED,
        &REFUSED,
        &NO_STAGING,
        &NO_RECORD,
    ]
    .map(|c| c.load(Ordering::Relaxed))
}

// Step 1 cost diagnostics (lifetime totals; window deltas are computed at log time).
static PASSES: AtomicU64 = AtomicU64::new(0);
static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static STATIC_GEOMS: AtomicU64 = AtomicU64::new(0);
static DYNAMIC_GEOMS: AtomicU64 = AtomicU64::new(0);
static REPEAT_GEOMS: AtomicU64 = AtomicU64::new(0);
static REPEAT_DYNAMIC_GEOMS: AtomicU64 = AtomicU64::new(0);
static GPU_NS: AtomicU64 = AtomicU64::new(0);
static GPU_SAMPLES: AtomicU64 = AtomicU64::new(0);

/// Maximum distinct geometry identities retained in [`RepeatTracker`].
pub(crate) const REPEAT_TRACKER_CAP: usize = 4096;

/// Staging bytes `vf6_write` writes for one geometry (`0` when `fixed` is
/// false; skips vertex bytes when `FLAG_SKIP_VERTICES` is set).
pub(crate) fn copy_bytes_for(source: &Source, flags: u32, fixed: bool) -> u64 {
    if !fixed {
        return 0;
    }
    let vertices = if flags & FLAG_SKIP_VERTICES == 0 { source.out_vertex_bytes() } else { 0 };
    vertices + source.out_index_bytes()
}

/// Geometry source window for repeat detection (diagnostics only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GeomKey {
    pub vertex_va: u64,
    pub vertex_bytes: u64,
    pub index_va: u64,
    pub index_bytes: u64,
}

/// Mixes the vertex/index windows' mapping, provenance and remap epochs and
/// their Metal buffer handles into one token for [`RepeatTracker`]. None of
/// these move on a plain CPU store or a GPU write (skinning) into the window,
/// so an unchanged token does not mean unchanged vertices.
pub(crate) fn mix_write_gen(vertex_epochs: (u64, u64), index_epochs: (u64, u64), vertex_handle: u64, index_handle: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for word in [vertex_epochs.0, vertex_epochs.1, index_epochs.0, index_epochs.1, vertex_handle, index_handle] {
        h ^= word;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// Bounded FIFO tracker of recently sanitized geometries to count repeats
/// (same `(vertex_va, vertex_bytes, index_va, index_bytes)` and `write_gen`):
/// the same source window under the same mapping, an upper bound on skip
/// candidates, since content writes are not seen ([`mix_write_gen`]).
/// Strictly diagnostic: never skips or alters sanitization.
#[derive(Debug)]
pub(crate) struct RepeatTracker {
    cap: usize,
    seen: HashMap<GeomKey, u64>,
    order: VecDeque<GeomKey>,
}

impl RepeatTracker {
    pub(crate) fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), seen: HashMap::new(), order: VecDeque::new() }
    }

    /// Records `(key, write_gen)` and returns `true` iff `key` was already
    /// tracked with the exact same `write_gen`.
    pub(crate) fn observe(&mut self, key: GeomKey, write_gen: u64) -> bool {
        if let Some(prev) = self.seen.get_mut(&key) {
            if *prev == write_gen {
                return true;
            }
            *prev = write_gen;
            return false;
        }
        if self.seen.len() >= self.cap
            && let Some(oldest) = self.order.pop_front()
        {
            self.seen.remove(&oldest);
        }
        self.seen.insert(key, write_gen);
        self.order.push_back(key);
        false
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.seen.len()
    }
}

/// Snapshot of Step 1 cost diagnostics (either cumulative or a window delta).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CostSnapshot {
    pub passes: u64,
    pub copy_bytes: u64,
    pub dispatches: u64,
    pub static_geoms: u64,
    pub dynamic_geoms: u64,
    pub repeat_geoms: u64,
    /// Repeats among refits: the title asked to update, so the vertices moved.
    pub repeat_dynamic_geoms: u64,
    pub gpu_ns: u64,
    pub gpu_samples: u64,
}

impl CostSnapshot {
    pub(crate) fn gpu_us(&self) -> u64 {
        self.gpu_ns / 1000
    }

    pub(crate) fn delta(&self, prev: &Self) -> Self {
        Self {
            passes: self.passes.saturating_sub(prev.passes),
            copy_bytes: self.copy_bytes.saturating_sub(prev.copy_bytes),
            dispatches: self.dispatches.saturating_sub(prev.dispatches),
            static_geoms: self.static_geoms.saturating_sub(prev.static_geoms),
            dynamic_geoms: self.dynamic_geoms.saturating_sub(prev.dynamic_geoms),
            repeat_geoms: self.repeat_geoms.saturating_sub(prev.repeat_geoms),
            repeat_dynamic_geoms: self.repeat_dynamic_geoms.saturating_sub(prev.repeat_dynamic_geoms),
            gpu_ns: self.gpu_ns.saturating_sub(prev.gpu_ns),
            gpu_samples: self.gpu_samples.saturating_sub(prev.gpu_samples),
        }
    }

    pub(crate) fn pass_copy_bytes(&self) -> u64 {
        self.copy_bytes.checked_div(self.passes).unwrap_or(0)
    }

    pub(crate) fn pass_dispatches(&self) -> u64 {
        self.dispatches.checked_div(self.passes).unwrap_or(0)
    }

    pub(crate) fn pass_gpu_us(&self) -> u64 {
        self.gpu_us().checked_div(self.gpu_samples).unwrap_or(0)
    }
}

/// Records one encoded sanitize compute pass's cost breakdown.
pub(crate) fn note_pass(
    copy_bytes: u64, dispatches: u64, static_geoms: u64, dynamic_geoms: u64, repeat_geoms: u64, repeat_dynamic_geoms: u64,
) {
    PASSES.fetch_add(1, Ordering::Relaxed);
    COPY_BYTES.fetch_add(copy_bytes, Ordering::Relaxed);
    DISPATCHES.fetch_add(dispatches, Ordering::Relaxed);
    STATIC_GEOMS.fetch_add(static_geoms, Ordering::Relaxed);
    DYNAMIC_GEOMS.fetch_add(dynamic_geoms, Ordering::Relaxed);
    REPEAT_GEOMS.fetch_add(repeat_geoms, Ordering::Relaxed);
    REPEAT_DYNAMIC_GEOMS.fetch_add(repeat_dynamic_geoms, Ordering::Relaxed);
}

/// Records GPU execution time (in nanoseconds) of one completed sanitize
/// compute encoder from `metal_gpu_profile`.
pub(crate) fn note_gpu_ns(ns: u64) {
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    GPU_SAMPLES.fetch_add(1, Ordering::Relaxed);
}

/// Cumulative Step 1 cost snapshot.
pub(crate) fn cost_snapshot() -> CostSnapshot {
    CostSnapshot {
        passes: PASSES.load(Ordering::Relaxed),
        copy_bytes: COPY_BYTES.load(Ordering::Relaxed),
        dispatches: DISPATCHES.load(Ordering::Relaxed),
        static_geoms: STATIC_GEOMS.load(Ordering::Relaxed),
        dynamic_geoms: DYNAMIC_GEOMS.load(Ordering::Relaxed),
        repeat_geoms: REPEAT_GEOMS.load(Ordering::Relaxed),
        repeat_dynamic_geoms: REPEAT_DYNAMIC_GEOMS.load(Ordering::Relaxed),
        gpu_ns: GPU_NS.load(Ordering::Relaxed),
        gpu_samples: GPU_SAMPLES.load(Ordering::Relaxed),
    }
}

/// The non-empty buckets of the histogram, `label:count` by order.
pub(crate) fn histogram_line() -> String {
    let counts: Vec<u64> = HISTOGRAM.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    histogram_text(&counts)
}

fn histogram_text(counts: &[u64]) -> String {
    counts
        .iter()
        .enumerate()
        .filter(|(_, n)| **n != 0)
        .map(|(b, n)| format!("{}:{n}", decade_label(b)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Fixed-size slots of records in a buffer of their own, freed once their
/// command buffer completed and the record was read.
#[derive(Debug)]
pub(crate) struct Records<M> {
    free: Vec<u32>,
    /// `(serial, slot, what it was for)`; the run's placeholder serial until sealed.
    pending: Vec<(u64, u32, M)>,
}

impl<M> Records<M> {
    pub(crate) fn new(slots: u32) -> Self {
        Self { free: (0..slots).rev().collect(), pending: Vec::new() }
    }

    /// A slot for command buffer `serial` (`None`: all in flight).
    pub(crate) fn take(&mut self, serial: u64, meta: M) -> Option<u32> {
        let slot = self.free.pop()?;
        self.pending.push((serial, slot, meta));
        Some(slot)
    }

    /// The slots taken with `placeholder` went into command buffer `serial`.
    pub(crate) fn seal(&mut self, placeholder: u64, serial: u64) {
        for p in self.pending.iter_mut().filter(|p| p.0 == placeholder) {
            p.0 = serial;
        }
    }

    /// Command buffers up to `completed` are done (`placeholder`: never):
    /// each slot of theirs to `read`, then free again.
    pub(crate) fn completed(&mut self, placeholder: u64, completed: u64, mut read: impl FnMut(u32, &M)) {
        let free = &mut self.free;
        self.pending.retain(|(serial, slot, meta)| {
            if *serial == placeholder || *serial > completed {
                return true;
            }
            read(*slot, meta);
            free.push(*slot);
            false
        });
    }

    pub(crate) fn waiting(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Slots not in flight.
    pub(crate) fn free(&self) -> u32 {
        self.free.len() as u32
    }
}

/// The byte offset of record slot `slot`.
pub(crate) fn record_offset(slot: u32) -> u64 {
    u64::from(slot) * RECORD_BYTES
}

/// What `vf6_scan` does, thread by thread, on the CPU.
#[cfg(test)]
pub(crate) fn model_scan(p: &Params, vertices: &[u32], indices: &[u16], record: &mut [u32; RECORD_WORDS]) {
    let abs_bits = |v: u32| {
        let at = (p.vertex_skip + v * p.vertex_stride) as usize;
        (0..3).map(|c| vertices[at + c] & 0x7fff_ffff).max().expect("three")
    };
    let corner = |c: u32| match p.index_kind {
        0 => c,
        1 => u32::from(indices[(p.index_skip + c) as usize]),
        _ => {
            let at = (p.index_skip + 2 * c) as usize;
            u32::from(indices[at]) | (u32::from(indices[at + 1]) << 16)
        }
    };
    let threads = p.vertex_count.max(p.triangle_count);
    for t in 0..threads {
        if t < p.vertex_count {
            let bits = abs_bits(t);
            record[MAX_ABS] = record[MAX_ABS].max(bits);
            if bits > p.limit_bits {
                record[BAD_VERTS] += 1;
                record[NONFINITE_VERTS] += u32::from(bits >= INF_BITS);
            } else {
                record[FIRST_GOOD] = record[FIRST_GOOD].min(t);
            }
        }
        if t < p.triangle_count {
            let vs = [0, 1, 2].map(|k| corner(3 * t + k));
            let oob = vs.iter().any(|&v| v >= p.vertex_count);
            let bad_any = vs.iter().any(|&v| v < p.vertex_count && abs_bits(v) > p.limit_bits);
            record[OOB_TRIS] += u32::from(oob);
            record[BAD_TRIS] += u32::from(oob || bad_any);
        }
    }
}

/// What `vf6_write` does, thread by thread, on the CPU.
#[cfg(test)]
pub(crate) fn model_write(
    p: &Params,
    vertices: &[u32],
    indices: &[u16],
    record: &[u32; RECORD_WORDS],
    out_vertices: &mut [u32],
    out_indices: &mut [u16],
) {
    let abs_bits = |v: u32| {
        let at = (p.vertex_skip + v * p.vertex_stride) as usize;
        (0..3).map(|c| vertices[at + c] & 0x7fff_ffff).max().expect("three")
    };
    let bad = |v: u32| v >= p.vertex_count || abs_bits(v) > p.limit_bits;
    let corner = |c: u32| match p.index_kind {
        0 => c,
        1 => u32::from(indices[(p.index_skip + c) as usize]),
        _ => {
            let at = (p.index_skip + 2 * c) as usize;
            u32::from(indices[at]) | (u32::from(indices[at + 1]) << 16)
        }
    };
    let threads = p.vertex_count.max(p.triangle_count);
    let mut anchor = record[FIRST_GOOD];
    if anchor != NO_VERTEX && bad(anchor) {
        anchor = NO_VERTEX;
    }
    for t in 0..threads {
        if (p.flags & FLAG_SKIP_VERTICES) == 0 && t < p.vertex_count {
            let triangle = t / 3;
            let from = if p.index_kind == 0 && triangle < p.triangle_count {
                let corners = [0, 1, 2].map(|k| 3 * triangle + k);
                if corners.iter().any(|&v| bad(v)) {
                    corners.into_iter().find(|&v| !bad(v)).unwrap_or(anchor)
                } else {
                    t
                }
            } else if bad(t) {
                anchor
            } else {
                t
            };
            let out = (p.out_vertex_skip + 3 * t) as usize;
            for c in 0..3 {
                out_vertices[out + c] = if from == NO_VERTEX { 0 } else { vertices[(p.vertex_skip + from * p.vertex_stride) as usize + c] };
            }
        }
        if p.index_kind != 0 && t < p.triangle_count {
            let mut vs = [0, 1, 2].map(|k| corner(3 * t + k));
            if (p.flags & FLAG_STABLE_INDICES) != 0 {
                for v in &mut vs {
                    if *v >= p.vertex_count {
                        *v = 0;
                    }
                }
            } else if vs.iter().any(|&v| bad(v)) {
                let point = vs.iter().copied().find(|&v| !bad(v)).unwrap_or(if vs[0] < p.vertex_count { vs[0] } else { 0 });
                vs = [point; 3];
            }
            for (k, v) in vs.into_iter().enumerate() {
                let c = 3 * t + k as u32;
                if p.index_kind == 1 {
                    out_indices[(p.out_index_skip + c) as usize] = v as u16;
                } else {
                    let at = (p.out_index_skip + 2 * c) as usize;
                    out_indices[at] = (v & 0xffff) as u16;
                    out_indices[at + 1] = (v >> 16) as u16;
                }
            }
        }
    }
}

/// What the kernels do, thread by thread, on the CPU (the tests' model of
/// [`MSL`]): `scan` into `record`, then with `out` the copies.
#[cfg(test)]
pub(crate) fn model(
    p: &Params,
    vertices: &[u32],
    indices: &[u16],
    record: &mut [u32; RECORD_WORDS],
    out: Option<(&mut [u32], &mut [u16])>,
) {
    model_scan(p, vertices, indices, record);
    if let Some((out_vertices, out_indices)) = out {
        model_write(p, vertices, indices, record, out_vertices, out_indices);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_off_count_and_one() {
        assert_eq!(parse(None), Ok(Mode::Off));
        assert_eq!(parse(Some("")), Ok(Mode::Off));
        assert_eq!(parse(Some("0")), Ok(Mode::Off));
        assert_eq!(parse(Some(" count ")), Ok(Mode::Count));
        assert_eq!(parse(Some("1")), Ok(Mode::Fix));
        assert_eq!(parse(Some("yes")), Err("yes".to_owned()));
    }

    #[test]
    fn kernel_names_buffers_and_params_match_the_source() {
        for name in [SCAN_FUNCTION, WRITE_FUNCTION] {
            assert!(MSL.contains(&format!("kernel void {name}(")), "{name}");
        }
        for (index, what) in [
            (VERTICES_INDEX, "*vertices"),
            (INDICES_INDEX, "*indices"),
            (OUT_VERTICES_INDEX, "*out_vertices"),
            (OUT_INDICES_INDEX, "*out_indices"),
            (RECORDS_INDEX, "*records"),
            (PARAMS_INDEX, "&p"),
        ] {
            assert!(MSL.contains(&format!("{what} [[buffer({index})]]")), "{what} at {index}");
        }
        // Twelve `uint` fields, in `Params::bytes` order.
        let fields = [
            "vertex_skip", "vertex_stride", "vertex_count", "triangle_count", "index_skip", "index_kind",
            "out_vertex_skip", "out_index_skip", "limit_bits", "record_skip", "flags", "unused1",
        ];
        let body = MSL.split("struct Params {").nth(1).and_then(|s| s.split("};").next()).expect("Params");
        let declared: Vec<&str> = body.lines().filter_map(|l| l.trim().strip_prefix("uint ")).map(|l| l.split(';').next().expect("field").trim()).collect();
        assert_eq!(declared, fields);
        assert_eq!(PARAMS_BYTES, fields.len() * 4);
        for (name, word) in [("BAD_TRIS", BAD_TRIS), ("BAD_VERTS", BAD_VERTS), ("NONFINITE_VERTS", NONFINITE_VERTS), ("MAX_ABS", MAX_ABS), ("FIRST_GOOD", FIRST_GOOD), ("OOB_TRIS", OOB_TRIS)] {
            assert!(MSL.contains(&format!("constant uint {name} = {word};")), "{name}");
        }
        assert!(MSL.contains(&format!("constant uint FLAG_STABLE_INDICES = {FLAG_STABLE_INDICES}u;")));
        assert!(MSL.contains(&format!("constant uint FLAG_SKIP_VERTICES = {FLAG_SKIP_VERTICES}u;")));
        assert!(MSL.contains(&format!("constant uint NO_VERTEX = {NO_VERTEX:#x}u;")));
        assert!(MSL.contains(&format!("constant uint INF_BITS = {INF_BITS:#x}u;")));
    }

    #[test]
    fn params_pack_little_endian_in_order() {
        let p = Params {
            vertex_skip: 1,
            vertex_stride: 2,
            vertex_count: 3,
            triangle_count: 4,
            index_skip: 5,
            index_kind: 6,
            out_vertex_skip: 7,
            out_index_skip: 8,
            limit_bits: 0x5e5e_5e5e,
            record_skip: 10,
            flags: FLAG_STABLE_INDICES | FLAG_SKIP_VERTICES,
        };
        let b = p.bytes();
        let words: Vec<u32> = b.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(words, [1, 2, 3, 4, 5, 6, 7, 8, 0x5e5e_5e5e, 10, 3, 0]);
    }

    #[test]
    fn record_round_trips_and_starts_with_no_good_vertex() {
        let init = record_init();
        let r = Record::from_bytes(&init).expect("a record");
        assert_eq!(r, Record::default());
        assert_eq!(r.first_good, None);
        let mut words = [0u32; RECORD_WORDS];
        words[BAD_TRIS] = 7;
        words[BAD_VERTS] = 3;
        words[NONFINITE_VERTS] = 1;
        words[MAX_ABS] = f32::INFINITY.to_bits();
        words[FIRST_GOOD] = 9;
        words[OOB_TRIS] = 2;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let r = Record::from_bytes(&bytes).expect("a record");
        assert_eq!(r, Record { bad_tris: 7, bad_verts: 3, nonfinite_verts: 1, max_abs_bits: f32::INFINITY.to_bits(), first_good: Some(9), oob_tris: 2 });
        assert_eq!(Record::from_bytes(&bytes[..20]), None);
        let mut tally = Tally::default();
        tally.add(&r);
        tally.add(&Record::default());
        assert_eq!(tally, Tally { bad_tris: 7, bad_geoms: 1 });
    }

    #[test]
    fn decades_bucket_by_decimal_order() {
        let b = |x: f32| decade(x.abs().to_bits());
        assert_eq!(b(0.0), 0);
        assert_eq!(b(0.999), 0);
        assert_eq!(b(1.0), 1);
        assert_eq!(b(9.99), 1);
        assert_eq!(b(10.0), 2);
        assert_eq!(b(1e6), 7);
        // 1e18 as f32 is just below 1e18: the e17 bucket.
        assert_eq!(b(1e18), 18);
        assert_eq!(b(2e18), 19);
        assert_eq!(b(3.7e19), 20);
        assert_eq!(b(1.7e38), 39);
        assert_eq!(b(f32::MAX), 39);
        assert_eq!(b(f32::INFINITY), DECADES - 1);
        assert_eq!(decade(f32::NAN.to_bits() & 0x7fff_ffff), DECADES - 1);
        for n in 0..=38 {
            let at = format!("1e{n}").parse::<f32>().unwrap();
            // f32 rounds some powers of ten just below them.
            assert!(b(at) == 1 + n as usize || (at as f64) < 10f64.powi(n), "1e{n}");
        }
        assert_eq!(histogram_text(&{
            let mut c = [0u64; DECADES];
            c[0] = 2;
            c[20] = 1;
            c[DECADES - 1] = 3;
            c
        }), "lt1:2 e19:1 nonfinite:3");
    }

    #[test]
    fn limit_bits_order_finite_huge_and_nonfinite() {
        let limit = limit_bits(LIMIT);
        assert!(1e17f32.to_bits() <= limit);
        assert!(3.7e19f32.to_bits() > limit);
        assert!((-1.7e38f32).abs().to_bits() > limit);
        assert!(f32::INFINITY.to_bits() > limit);
        assert!((f32::NAN.to_bits() & 0x7fff_ffff) > limit);
    }

    #[test]
    fn jobs_bind_aligned_and_pass_the_rest_as_skips() {
        let s = Source { vertex_offset: 0x1234, vertex_stride: 24, vertex_count: 100, triangle_count: 50, index: IndexKind::U16, index_offset: 0x56, };
        let job = s.job(0x40 + 8, Some((0x1000 + 4, 0x2000 + 2)), LIMIT, FLAG_STABLE_INDICES).expect("a job");
        assert_eq!((job.vertex_bind, job.params.vertex_skip), (0x1230, 1));
        assert_eq!(job.params.vertex_stride, 6);
        assert_eq!((job.index_bind, job.params.index_skip), (0x50, 3));
        assert_eq!((job.record_bind, job.params.record_skip), (0x40, 2));
        assert_eq!((job.out_vertex_bind, job.params.out_vertex_skip), (0x1000, 1));
        assert_eq!((job.out_index_bind, job.params.out_index_skip), (0x2000, 1));
        assert_eq!(job.params.index_kind, 1);
        assert_eq!(job.params.flags, FLAG_STABLE_INDICES);
        assert_eq!(job.groups, [2, 1, 1]);
        assert_eq!(s.out_vertex_bytes(), 1200);
        assert_eq!(s.out_index_bytes(), 300);
        // A count job writes nothing.
        let count = s.job(0, None, LIMIT, 0).expect("a job");
        assert_eq!((count.out_vertex_bind, count.out_index_bind), (0, 0));
        // What the kernel cannot read as words or halfwords.
        assert_eq!(Source { vertex_offset: 2, ..s }.job(0, None, LIMIT, 0), Err(Refused::Misaligned));
        assert_eq!(Source { vertex_stride: 14, ..s }.job(0, None, LIMIT, 0), Err(Refused::Misaligned));
        assert_eq!(Source { vertex_stride: 8, ..s }.job(0, None, LIMIT, 0), Err(Refused::Misaligned));
        assert_eq!(Source { index: IndexKind::U32, index_offset: 2, ..s }.job(0, None, LIMIT, 0), Err(Refused::Misaligned));
        // Unindexed geometries clear index-only flags.
        let unindexed = Source { index: IndexKind::None, index_offset: 1, vertex_count: 150, ..s }
            .job(0, None, LIMIT, FLAG_STABLE_INDICES | FLAG_SKIP_VERTICES)
            .expect("unindexed job");
        assert_eq!((unindexed.params.index_kind, unindexed.params.flags), (0, 0));
        assert_eq!(s.job(0, Some((2, 0)), LIMIT, 0), Err(Refused::Misaligned));
        assert_eq!(Source { vertex_count: u32::MAX, ..s }.job(0, None, LIMIT, 0), Err(Refused::TooLarge));
        assert_eq!(Source { index: IndexKind::None, vertex_count: 149, triangle_count: 50, ..s }.job(0, None, LIMIT, 0), Err(Refused::Short));
        // Past 65,535 groups the grid goes along y.
        let big = Source { vertex_count: 10_000_000, triangle_count: 1, index: IndexKind::None, ..s };
        let g = big.job(0, None, LIMIT, 0).expect("a job").groups;
        assert!(g[0] <= GROUPS_X && g[0] * g[1] * THREADS >= 10_000_000);
    }

    #[test]
    fn records_free_only_after_their_command_buffer_completes() {
        const U: u64 = u64::MAX;
        let mut r: Records<&str> = Records::new(2);
        assert_eq!(r.take(U, "a"), Some(0));
        assert_eq!(r.take(U, "b"), Some(1));
        assert_eq!(r.take(U, "c"), None, "both in flight");
        let mut read = Vec::new();
        r.completed(U, 100, |s, m| read.push((s, *m)));
        assert!(read.is_empty(), "unsealed slots are never read");
        r.seal(U, 7);
        r.completed(U, 6, |s, m| read.push((s, *m)));
        assert!(read.is_empty());
        r.completed(U, 7, |s, m| read.push((s, *m)));
        assert_eq!(read, [(0, "a"), (1, "b")]);
        assert!(!r.waiting());
        assert_eq!(r.free(), 2);
        assert!(r.take(U, "d").is_some());
        assert_eq!(r.free(), 1);
        assert_eq!(record_offset(3), 96);
    }

    fn f(v: [f32; 3]) -> [u32; 3] {
        v.map(f32::to_bits)
    }

    fn position(out: &[u32], v: usize) -> [f32; 3] {
        [0, 1, 2].map(|c| f32::from_bits(out[3 * v + c]))
    }

    /// Indexed: a triangle naming a bad vertex collapses to its first good
    /// corner, or (none good) to its first corner, whose copy is the first
    /// good vertex of the geometry; good triangles and vertices are copied.
    #[test]
    fn indexed_bad_triangles_collapse_to_a_finite_point_of_the_geometry() {
        let good = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]];
        let mut v: Vec<u32> = Vec::new();
        for p in good {
            v.extend(f(p));
            v.push(0xdead); // stride 16
        }
        v.extend(f([-1.7e38, 0.0, 0.0]));
        v.push(0);
        v.extend(f([f32::NAN, 0.0, 0.0]));
        v.push(0);
        // 4 good (0..3), 4 = -1.7e38, 5 = NaN.
        let indices: Vec<u32> = vec![0, 1, 2, /* bad, first good corner 2 */ 4, 2, 3, /* none good */ 5, 4, 5, /* past the count */ 1, 9, 2, 1, 2, 3];
        for kind in [1, 2] {
            let ib: Vec<u16> = if kind == 1 { indices.iter().map(|&i| i as u16).collect() } else { indices.iter().flat_map(|&i| [(i & 0xffff) as u16, (i >> 16) as u16]).collect() };
            let p = Params { vertex_stride: 4, vertex_count: 6, triangle_count: 5, index_kind: kind, limit_bits: limit_bits(LIMIT), ..Params::default() };
            let mut record = [0u32; RECORD_WORDS];
            record[FIRST_GOOD] = NO_VERTEX;
            let mut out_v = vec![0xffff_ffffu32; 18];
            let mut out_i = vec![0xffffu16; ib.len()];
            model(&p, &v, &ib, &mut record, Some((&mut out_v, &mut out_i)));
            assert_eq!(record[BAD_TRIS], 3, "kind {kind}");
            assert_eq!(record[OOB_TRIS], 1);
            assert_eq!(record[BAD_VERTS], 2);
            assert_eq!(record[NONFINITE_VERTS], 1);
            assert_eq!(record[FIRST_GOOD], 0);
            assert_eq!(record[MAX_ABS], f32::NAN.to_bits() & 0x7fff_ffff);
            let read = |c: usize| if kind == 1 { u32::from(out_i[c]) } else { u32::from(out_i[2 * c]) | (u32::from(out_i[2 * c + 1]) << 16) };
            let tris: Vec<[u32; 3]> = (0..5).map(|t| [read(3 * t), read(3 * t + 1), read(3 * t + 2)]).collect();
            assert_eq!(tris, [[0, 1, 2], [2, 2, 2], [5, 5, 5], [1, 1, 1], [1, 2, 3]]);
            for (k, p) in good.iter().enumerate() {
                assert_eq!(position(&out_v, k), *p);
            }
            // Bad vertices take the first good one: every copy is finite.
            assert_eq!(position(&out_v, 4), good[0]);
            assert_eq!(position(&out_v, 5), good[0]);
        }
    }

    /// Unindexed: the three vertices of a bad triangle become one point.
    #[test]
    fn unindexed_bad_triangles_collapse_their_own_vertices() {
        let mut v: Vec<u32> = Vec::new();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 2.0, 2.0], [3.7e19, 0.0, 0.0], [2.0, 3.0, 2.0], [f32::INFINITY, 0.0, 0.0], [f32::NAN; 3], [-1.7e38, 1.0, 1.0]] {
            v.extend(f(p));
        }
        let p = Params { vertex_stride: 3, vertex_count: 9, triangle_count: 3, limit_bits: limit_bits(LIMIT), ..Params::default() };
        let mut record = [0u32; RECORD_WORDS];
        record[FIRST_GOOD] = NO_VERTEX;
        let mut out_v = vec![0u32; 27];
        model(&p, &v, &[], &mut record, Some((&mut out_v, &mut [])));
        assert_eq!((record[BAD_TRIS], record[BAD_VERTS], record[NONFINITE_VERTS], record[FIRST_GOOD]), (2, 4, 2, 0));
        let out: Vec<[f32; 3]> = (0..9).map(|k| position(&out_v, k)).collect();
        assert_eq!(&out[..3], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert_eq!(&out[3..6], &[[2.0, 2.0, 2.0]; 3], "first good corner");
        assert_eq!(&out[6..9], &[[0.0, 0.0, 0.0]; 3], "no good corner: the geometry's first good vertex");
        assert!(out.iter().flatten().all(|c| c.is_finite()));
    }

    /// No good vertex at all: everything collapses to the origin, never NaN.
    #[test]
    fn a_geometry_with_no_good_vertex_collapses_to_the_origin() {
        let v: Vec<u32> = [[f32::NAN; 3], [1e30, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0]].iter().flat_map(|p| f(*p)).collect();
        let p = Params { vertex_stride: 3, vertex_count: 3, triangle_count: 1, index_kind: 1, limit_bits: limit_bits(LIMIT), ..Params::default() };
        let mut record = [0u32; RECORD_WORDS];
        record[FIRST_GOOD] = NO_VERTEX;
        let (mut out_v, mut out_i) = (vec![7u32; 9], vec![7u16; 3]);
        model(&p, &v, &[0, 1, 2], &mut record, Some((&mut out_v, &mut out_i)));
        assert_eq!(record[FIRST_GOOD], NO_VERTEX);
        assert_eq!(out_i, [0, 0, 0]);
        assert_eq!(out_v, [0; 9]);
    }

    /// `count` and a clean geometry: the copy is the title's, packed.
    #[test]
    fn a_clean_geometry_copies_exactly() {
        let v: Vec<u32> = (0..12u32).map(|i| (i as f32 * 0.5).to_bits()).collect();
        let p = Params { vertex_stride: 3, vertex_count: 4, triangle_count: 2, index_kind: 1, limit_bits: limit_bits(LIMIT), ..Params::default() };
        let mut record = [0u32; RECORD_WORDS];
        record[FIRST_GOOD] = NO_VERTEX;
        let (mut out_v, mut out_i) = (vec![0u32; 12], vec![0u16; 6]);
        model(&p, &v, &[0, 1, 2, 2, 1, 3], &mut record, Some((&mut out_v, &mut out_i)));
        assert_eq!(out_v, v);
        assert_eq!(out_i, [0, 1, 2, 2, 1, 3]);
        assert_eq!((record[BAD_TRIS], record[BAD_VERTS], record[FIRST_GOOD]), (0, 0, 0));
        assert_eq!(decade(record[MAX_ABS]), 1);
    }

    /// P2-1: refittable indexed geometries keep index topology stable across
    /// build and refit (only OOB indices clamp to 0), while bad vertices are
    /// replaced with the validated finite anchor (or origin, never NaN).
    #[test]
    fn stable_indices_preserve_topology_and_sanitize_vertices_only() {
        let good = [[0.5, -1.0, 2.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]];
        let mut v: Vec<u32> = Vec::new();
        for p in good {
            v.extend(f(p));
            v.push(0xbeef);
        }
        v.extend(f([-1.7e38, 0.0, 0.0]));
        v.push(0);
        v.extend(f([f32::NAN, 0.0, 0.0]));
        v.push(0);
        let indices: Vec<u32> = vec![0, 1, 2, 4, 2, 3, 5, 4, 5, 1, 9, 2];
        for kind in [1, 2] {
            let ib: Vec<u16> = if kind == 1 {
                indices.iter().map(|&i| i as u16).collect()
            } else {
                indices.iter().flat_map(|&i| [(i & 0xffff) as u16, (i >> 16) as u16]).collect()
            };
            let p = Params {
                vertex_stride: 4,
                vertex_count: 6,
                triangle_count: 4,
                index_kind: kind,
                limit_bits: limit_bits(LIMIT),
                flags: FLAG_STABLE_INDICES,
                ..Params::default()
            };
            let mut record = [0u32; RECORD_WORDS];
            record[FIRST_GOOD] = NO_VERTEX;
            let mut out_v = vec![0xffff_ffffu32; 18];
            let mut out_i = vec![0xffffu16; ib.len()];
            model(&p, &v, &ib, &mut record, Some((&mut out_v, &mut out_i)));
            assert_eq!((record[BAD_TRIS], record[OOB_TRIS], record[BAD_VERTS]), (3, 1, 2));
            let read = |c: usize| if kind == 1 { u32::from(out_i[c]) } else { u32::from(out_i[2 * c]) | (u32::from(out_i[2 * c + 1]) << 16) };
            let tris: Vec<[u32; 3]> = (0..4).map(|t| [read(3 * t), read(3 * t + 1), read(3 * t + 2)]).collect();
            // Indices verbatim except OOB 9 -> 0.
            assert_eq!(tris, [[0, 1, 2], [4, 2, 3], [5, 4, 5], [1, 0, 2]]);
            for (k, g) in good.iter().enumerate() {
                assert_eq!(position(&out_v, k), *g);
            }
            assert_eq!(position(&out_v, 4), good[0]);
            assert_eq!(position(&out_v, 5), good[0]);
        }
    }

    /// P3-4: if a concurrent write corrupts the anchor vertex between scan and
    /// write, `vf6_write` re-validates it and falls back to the origin.
    #[test]
    fn write_revalidates_corrupted_anchor_to_origin() {
        let mut v: Vec<u32> = [[1.0, 2.0, 3.0], [-1.7e38, 0.0, 0.0], [4.0, 5.0, 6.0]].iter().flat_map(|p| f(*p)).collect();
        let p = Params { vertex_stride: 3, vertex_count: 3, triangle_count: 1, index_kind: 1, limit_bits: limit_bits(LIMIT), ..Params::default() };
        let mut record = [0u32; RECORD_WORDS];
        record[FIRST_GOOD] = NO_VERTEX;
        model_scan(&p, &v, &[0, 1, 2], &mut record);
        assert_eq!(record[FIRST_GOOD], 0);
        // Simulate async GPU write corrupting vertex 0 between scan and write.
        v[0] = f32::NAN.to_bits();
        let (mut out_v, mut out_i) = (vec![0xdead_beefu32; 9], vec![0xffffu16; 3]);
        model_write(&p, &v, &[0, 1, 2], &record, &mut out_v, &mut out_i);
        assert_eq!(position(&out_v, 0), [0.0, 0.0, 0.0]);
        assert_eq!(position(&out_v, 1), [0.0, 0.0, 0.0]);
        assert_eq!(position(&out_v, 2), [4.0, 5.0, 6.0]);
        assert_eq!(out_i, [2, 2, 2]);
    }

    /// P2-2: `FLAG_SKIP_VERTICES` leaves `out_vertices` untouched while still
    /// writing `out_indices`.
    #[test]
    fn skip_vertices_flag_leaves_shared_vertex_buffer_untouched() {
        let v: Vec<u32> = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].iter().flat_map(|p| f(*p)).collect();
        let p = Params {
            vertex_stride: 3,
            vertex_count: 3,
            triangle_count: 1,
            index_kind: 1,
            limit_bits: limit_bits(LIMIT),
            flags: FLAG_SKIP_VERTICES | FLAG_STABLE_INDICES,
            ..Params::default()
        };
        let mut record = [0u32; RECORD_WORDS];
        record[FIRST_GOOD] = NO_VERTEX;
        let mut out_v = vec![0x5a5a_5a5au32; 9];
        let mut out_i = vec![0xffffu16; 3];
        model(&p, &v, &[0, 2, 9], &mut record, Some((&mut out_v, &mut out_i)));
        assert_eq!(out_v, vec![0x5a5a_5a5au32; 9]);
        assert_eq!(out_i, [0, 2, 0]);
    }

    /// Guard against MSL reserved keywords sneaking in as parameter or variable
    /// names (C++14 shims accept `uint vertex`, while Apple's Metal compiler
    /// rejects `vertex` outside function attributes).
    fn find_msl_keyword_as_identifier(source: &str) -> Vec<(usize, String)> {
        const FORBIDDEN_ANYWHERE: &[&str] = &[
            "vertex",
            "fragment",
            "object",
            "mesh",
            "visible",
            "stitchable",
            "threadgroup_imageblock",
            "ray_data",
        ];
        const QUALIFIERS: &[&str] = &["kernel", "device", "constant", "thread", "threadgroup"];
        let mut hits = Vec::new();
        for (idx, raw_line) in source.lines().enumerate() {
            let line = raw_line.split("//").next().unwrap_or("");
            let bytes = line.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let word = &line[start..i];
                    if FORBIDDEN_ANYWHERE.contains(&word) {
                        hits.push((idx + 1, word.to_string()));
                    } else if QUALIFIERS.contains(&word) {
                        let next_non_ws = line[i..].bytes().find(|b| !b.is_ascii_whitespace());
                        if matches!(next_non_ws, Some(b',' | b')' | b';' | b'=' | b'[' | b'.' | b'+' | b'-' | b'*' | b'/' | b'<' | b'>')) {
                            hits.push((idx + 1, word.to_string()));
                        }
                    }
                } else {
                    i += 1;
                }
            }
        }
        hits
    }

    #[test]
    fn msl_has_no_reserved_keywords_as_identifiers() {
        assert_eq!(find_msl_keyword_as_identifier(MSL), Vec::<(usize, String)>::new());
        // Prove the guard catches the exact bug Apple Metal rejected.
        let bad = "static uint abs_bits(device const uint *vertices, constant Params &p, uint vertex) {\n    uint device = vertex;\n}";
        assert_eq!(
            find_msl_keyword_as_identifier(bad),
            vec![(1, "vertex".into()), (2, "device".into()), (2, "vertex".into())]
        );
    }

    #[test]
    fn sxrt_default_is_fix_and_explicit_values_override() {
        // Unset / blank: Fix iff native_rt && xbox_decode (SX-RT).
        assert_eq!(mode_for(None, true, true), Ok(Mode::Fix));
        assert_eq!(mode_for(Some("  "), true, true), Ok(Mode::Fix));
        assert_eq!(mode_for(None, false, true), Ok(Mode::Off));
        assert_eq!(mode_for(None, true, false), Ok(Mode::Off));
        assert_eq!(mode_for(None, false, false), Ok(Mode::Off));
        // Explicit values always override the SX-RT default.
        assert_eq!(mode_for(Some("0"), true, true), Ok(Mode::Off));
        assert_eq!(mode_for(Some("off"), true, true), Ok(Mode::Off));
        assert_eq!(mode_for(Some("OFF"), true, true), Ok(Mode::Off));
        assert_eq!(mode_for(Some("count"), true, true), Ok(Mode::Count));
        assert_eq!(mode_for(Some("COUNT"), false, false), Ok(Mode::Count));
        assert_eq!(mode_for(Some("1"), false, false), Ok(Mode::Fix));
        assert_eq!(mode_for(Some("on"), false, false), Ok(Mode::Fix));
        assert_eq!(mode_for(Some("fix"), false, false), Ok(Mode::Fix));
        assert_eq!(mode_for(Some("bogus"), true, true), Err("bogus".to_owned()));
    }

    #[test]
    fn copy_bytes_respects_fixed_and_skip_vertices_flag() {
        let u16_src = Source {
            vertex_offset: 0,
            vertex_stride: 24,
            vertex_count: 100,
            triangle_count: 50,
            index: IndexKind::U16,
            index_offset: 0,
        };
        assert_eq!(copy_bytes_for(&u16_src, 0, true), 100 * 12 + 50 * 3 * 2);
        assert_eq!(copy_bytes_for(&u16_src, FLAG_SKIP_VERTICES, true), 50 * 3 * 2);
        assert_eq!(copy_bytes_for(&u16_src, FLAG_SKIP_VERTICES | FLAG_STABLE_INDICES, true), 50 * 3 * 2);
        assert_eq!(copy_bytes_for(&u16_src, 0, false), 0);

        let u32_src = Source { index: IndexKind::U32, ..u16_src };
        assert_eq!(copy_bytes_for(&u32_src, FLAG_SKIP_VERTICES, true), 50 * 3 * 4);

        let unindexed = Source { index: IndexKind::None, vertex_count: 150, ..u16_src };
        assert_eq!(copy_bytes_for(&unindexed, 0, true), 150 * 12);
        assert_eq!(copy_bytes_for(&unindexed, 0, false), 0);
    }

    #[test]
    fn repeat_tracker_detects_unchanged_and_evicts_bounded() {
        let mut tracker = RepeatTracker::new(2);
        let k1 = GeomKey { vertex_va: 0x1000, vertex_bytes: 1200, index_va: 0x2000, index_bytes: 300 };
        let k2 = GeomKey { vertex_va: 0x1000, vertex_bytes: 2400, index_va: 0x2000, index_bytes: 300 };
        let k3 = GeomKey { vertex_va: 0x3000, vertex_bytes: 1200, index_va: 0, index_bytes: 0 };

        let g1 = mix_write_gen((1, 1), (1, 1), 10, 20);
        let g2 = mix_write_gen((2, 1), (1, 1), 10, 20);
        assert_ne!(g1, g2);

        assert!(!tracker.observe(k1, g1), "first sight is not a repeat");
        assert!(tracker.observe(k1, g1), "same key and write_gen is a repeat");
        assert!(!tracker.observe(k1, g2), "changed write_gen is not a repeat");
        assert!(tracker.observe(k1, g2), "same updated write_gen is a repeat");
        assert!(!tracker.observe(k2, g1), "different vertex_bytes is distinct");
        assert_eq!(tracker.len(), 2);

        // Inserting a 3rd key evicts oldest (k1) to keep memory bounded at cap=2.
        assert!(!tracker.observe(k3, g1));
        assert_eq!(tracker.len(), 2);
        assert!(!tracker.observe(k1, g2), "evicted k1 is no longer counted as repeat");
    }

    #[test]
    fn cost_snapshot_delta_and_per_pass_averages() {
        let zero = CostSnapshot::default();
        assert_eq!((zero.gpu_us(), zero.pass_copy_bytes(), zero.pass_dispatches(), zero.pass_gpu_us()), (0, 0, 0, 0));

        let prev = CostSnapshot {
            passes: 2,
            copy_bytes: 1_000,
            dispatches: 10,
            static_geoms: 3,
            dynamic_geoms: 2,
            repeat_geoms: 1,
            repeat_dynamic_geoms: 1,
            gpu_ns: 40_000,
            gpu_samples: 2,
        };
        let curr = CostSnapshot {
            passes: 6,
            copy_bytes: 9_000,
            dispatches: 50,
            static_geoms: 11,
            dynamic_geoms: 14,
            repeat_geoms: 7,
            repeat_dynamic_geoms: 4,
            gpu_ns: 240_000,
            gpu_samples: 6,
        };
        let win = curr.delta(&prev);
        assert_eq!(win.passes, 4);
        assert_eq!(win.copy_bytes, 8_000);
        assert_eq!(win.dispatches, 40);
        assert_eq!(win.static_geoms, 8);
        assert_eq!(win.dynamic_geoms, 12);
        assert_eq!(win.repeat_geoms, 6);
        assert_eq!(win.repeat_dynamic_geoms, 3);
        assert_eq!(win.gpu_us(), 200);
        assert_eq!(win.gpu_samples, 4);
        assert_eq!(win.pass_copy_bytes(), 2_000);
        assert_eq!(win.pass_dispatches(), 10);
        assert_eq!(win.pass_gpu_us(), 50);
    }
}
