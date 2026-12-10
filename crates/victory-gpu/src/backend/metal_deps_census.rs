//! E13 (`VICTORY_METAL_DEPS_CENSUS=1`, off by default): read-only pass
//! dependency census, attachment load/store under `LayoutBefore=UNDEFINED`,
//! and compute unexact / read-only hop census.
//!
//! Observation only: no plan, barrier, queue, or encoder reads this module.
//! When off, every entry point returns on one cached flag check with zero
//! event recording and zero locks.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::sync::{Mutex, OnceLock, PoisonError};

use super::metal_state_contract::{
    self as contract, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_READ,
    ACCESS_DEPTH_STENCIL_WRITE, ACCESS_RENDER_TARGET, ACCESS_RESOLVE_DEST, ACCESS_RESOLVE_SOURCE,
    ACCESS_SHADER_RESOURCE, ACCESS_SHADING_RATE_SOURCE, ACCESS_UNORDERED_ACCESS,
    LAYOUT_COMPUTE_QUEUE_COPY_SOURCE, LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
    LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, LAYOUT_DEPTH_STENCIL_READ,
    LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_QUEUE_COPY_SOURCE, LAYOUT_DIRECT_QUEUE_GENERIC_READ,
    LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET,
    LAYOUT_RESOLVE_SOURCE, LAYOUT_SHADER_RESOURCE, LAYOUT_SHADING_RATE_SOURCE, LAYOUT_UNDEFINED,
    SYNC_SPLIT,
    SubresourceRange,
};

const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_DIRECT_QUEUE_COPY_DEST: u32 = 23;
const LAYOUT_COMPUTE_QUEUE_COPY_DEST: u32 = 29;

/// Frames per summary window (`[vm-deps]`, `[vm-deps2]`, `[vm-att-*-census]`, `[vm-unexact-census]`).
pub(crate) const WINDOW_FRAMES: u64 = 60;
/// Emit per-pass `[vm-deps-pass]` lines every Nth 3D frame.
pub(crate) const PASS_DUMP_EVERY_3D_FRAMES: u64 = 10;
/// Cap on tracked textures to bound memory on long runs.
const MAX_TRACKED_TEXTURES: usize = 1 << 18;
/// Cap on per-texture explicit subresource entries before collapsing to unknown.
const MAX_SUBS_PER_TEXTURE: usize = 64;

/// `1`, `on`, or `true`: enabled; anything else (unset included) off.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// `VICTORY_METAL_DEPS_CENSUS`, read once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_METAL_DEPS_CENSUS").as_deref());
        if on {
            tracing::info!("Metal backend E13 pass dependency census enabled (VICTORY_METAL_DEPS_CENSUS=1)");
        }
        on
    })
}

/// Pass kind matching `[vm-gpuprof-enc] kind=r|c|b|a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PassKind {
    Render,
    Compute,
    Blit,
    Accel,
}

impl PassKind {
    pub(crate) const fn letter(self) -> char {
        match self {
            Self::Render => 'r',
            Self::Compute => 'c',
            Self::Blit => 'b',
            Self::Accel => 'a',
        }
    }
}

#[cfg(any(windows, test))]
impl From<victory_metal::gpu_profile::Kind> for PassKind {
    fn from(kind: victory_metal::gpu_profile::Kind) -> Self {
        match kind {
            victory_metal::gpu_profile::Kind::Render => Self::Render,
            victory_metal::gpu_profile::Kind::Compute => Self::Compute,
            victory_metal::gpu_profile::Kind::Blit => Self::Blit,
            victory_metal::gpu_profile::Kind::Accel => Self::Accel,
        }
    }
}

/// E13b unexactness class of a dispatch/draw/pass (`W > B > T > Exact`).
///
/// - `Exact`: all resource accesses are named.
/// - `T`: only image reads are unnamed (no unnamed image writes/atomics, no unnamed buffer accesses).
/// - `B`: at least one buffer access (or non-image write) is unnamed, no unnamed image write.
/// - `W`: an unnamed image write is possible (or analysis/frontend/program unavailable — conservative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum UnexactClass {
    #[default]
    Exact = 0,
    T = 1,
    B = 2,
    W = 3,
}

impl UnexactClass {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::T => "T",
            Self::B => "B",
            Self::W => "W",
        }
    }
}

/// Cached static E13b classification of a shader whose `metal_heap_access` is `None`.
#[derive(Clone, Debug)]
pub(crate) struct UnexactShaderInfo {
    pub(crate) reason: UnexactReason,
    pub(crate) class: UnexactClass,
    /// Named table bindings from `metal_ccs_summary::summarize` when `class == UnexactClass::T`
    /// (`(binding, is_write)`), so named accesses are still collected under the state rule.
    pub(crate) bindings: Vec<(super::metal_ccs_summary::TableBinding, bool)>,
}

/// Per-dispatch E13b metadata attached to unexact `MetalCmd`s (`None` when off or exact).
#[derive(Clone, Debug)]
pub(crate) struct CensusComputeInfo {
    pub(crate) class: UnexactClass,
    /// Resolved `(view_heap_slot, is_write)` pairs for named table bindings when `class == T`.
    pub(crate) slots: Vec<(u32, bool)>,
}

/// Classifies an unexact shader's [`super::metal_heap_access::Analysis`] into `T`/`B`/`W`
/// using existing `metal_ccs_summary::summarize` and `Analysis::heap_residue` facts.
pub(crate) fn classify_unexact_analysis(
    analysis: &super::metal_heap_access::Analysis,
) -> (UnexactClass, Vec<(super::metal_ccs_summary::TableBinding, bool)>) {
    let summary = super::metal_ccs_summary::summarize(
        &analysis.ir,
        &analysis.native.layout,
        &analysis.native.used,
        &analysis.resources,
        false,
    );
    classify_access_summary(&summary, analysis.heap_residue())
}

/// Pure classifier from [`super::metal_ccs_summary::AccessSummary`] + optional `heap_residue`
/// to `(UnexactClass, named_bindings)`.
pub(crate) fn classify_access_summary(
    summary: &super::metal_ccs_summary::AccessSummary,
    _heap_residue: Option<u32>,
) -> (UnexactClass, Vec<(super::metal_ccs_summary::TableBinding, bool)>) {
    if summary.unnamed_image_write {
        return (UnexactClass::W, Vec::new());
    }
    if summary.unnamed_buffer || summary.unnamed_write || summary.raw_write || summary.unlisted_write {
        return (UnexactClass::B, Vec::new());
    }
    let bindings = summary
        .bindings
        .iter()
        .map(|(b, acc)| (*b, !matches!(acc, super::metal_ccs_summary::BindingAccess::Read)))
        .collect();
    (UnexactClass::T, bindings)
}

/// Deterministic conflict reason for `[vm-deps-pass] lo_why=` / `hi_why=`.
///
/// Priority when two exact passes conflict on multiple resource classes:
/// `Args > Depth > Tex > Buf`. Any conflict involving an unexact pass is `Unexact`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ConflictWhy {
    None,
    Tex,
    Buf,
    Args,
    Depth,
    Unexact,
}

impl ConflictWhy {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Tex => "tex",
            Self::Buf => "buf",
            Self::Args => "args",
            Self::Depth => "depth",
            Self::Unexact => "unexact",
        }
    }
}

/// Half-open byte interval `[start, end)` in GPU/title address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BufRange {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

impl BufRange {
    pub(crate) const fn new(start: u64, len: u64) -> Option<Self> {
        if len == 0 {
            return None;
        }
        Some(Self { start, end: start.saturating_add(len) })
    }

    pub(crate) const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

fn canonicalize_ids(ids: &mut Vec<u64>) {
    ids.retain(|&id| id != 0);
    ids.sort_unstable();
    ids.dedup();
}

fn canonicalize_ranges(ranges: &mut Vec<BufRange>) {
    ranges.retain(|r| r.start < r.end);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let next = ranges[read];
        if next.start <= ranges[write].end {
            ranges[write].end = ranges[write].end.max(next.end);
        } else {
            write += 1;
            ranges[write] = next;
        }
    }
    ranges.truncate(write + 1);
}

fn sets_overlap(a: &[u64], b: &[u64]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

fn ranges_overlap(a: &[BufRange], b: &[BufRange]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].overlaps(b[j]) {
            return true;
        }
        if a[i].end <= b[j].start {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// Resolved shader texture accesses of one recorded draw (`VICTORY_METAL_DEPS_CENSUS=1` only).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawCensusTextures {
    /// Sorted, deduplicated `(texture_identity, is_uav)` pairs from view-heap and explicit image slots.
    pub(crate) textures: Vec<(u64, bool)>,
    /// Worst unexactness class across this draw's stages (`Exact` iff all stages resolved cleanly).
    pub(crate) class: UnexactClass,
}

impl DrawCensusTextures {
    /// Applies this draw's resolved shader textures and unexactness class onto a render pass's
    /// [`PassAccess`], calling `note_access` for each touched texture identity so pending
    /// attachment stores / undefined states are consumed.
    pub(crate) fn apply_to_pass(&self, access: &mut PassAccess, mut note_access: impl FnMut(u64)) {
        access.class = access.class.max(self.class);
        for &(tex, is_uav) in &self.textures {
            if tex != 0 {
                if is_uav {
                    access.tex_writes.push(tex);
                } else {
                    access.tex_reads.push(tex);
                }
                note_access(tex);
            }
        }
    }
}

/// Exact resource footprint of one pass (Part A + E13b Part 1 & 2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassAccess {
    pub(crate) tex_reads: Vec<u64>,
    pub(crate) tex_writes: Vec<u64>,
    pub(crate) depth_reads: Vec<u64>,
    pub(crate) depth_writes: Vec<u64>,
    pub(crate) buf_reads: Vec<BufRange>,
    pub(crate) buf_writes: Vec<BufRange>,
    pub(crate) args_reads: Vec<BufRange>,
    /// Worst unexactness class across all dispatches/draws in this pass (`Exact`/`T`/`B`/`W`).
    pub(crate) class: UnexactClass,
    /// For `class == UnexactClass::T` passes: sorted set of texture identities proven to be in
    /// a strictly non-readable layout/state at the moment this pass executed. Any texture NOT in
    /// this set is treated as potentially readable by this pass's unnamed image reads.
    pub(crate) unreadable_tex: Vec<u64>,
}

impl PassAccess {
    #[inline]
    pub(crate) const fn is_exact(&self) -> bool {
        matches!(self.class, UnexactClass::Exact)
    }

    pub(crate) fn canonicalize(&mut self) {
        canonicalize_ids(&mut self.tex_reads);
        canonicalize_ids(&mut self.tex_writes);
        canonicalize_ids(&mut self.depth_reads);
        canonicalize_ids(&mut self.depth_writes);
        canonicalize_ranges(&mut self.buf_reads);
        canonicalize_ranges(&mut self.buf_writes);
        canonicalize_ranges(&mut self.args_reads);
        canonicalize_ids(&mut self.unreadable_tex);
    }

    pub(crate) fn reads_count(&self) -> usize {
        self.tex_reads.len() + self.depth_reads.len() + self.buf_reads.len() + self.args_reads.len()
    }

    pub(crate) fn writes_count(&self) -> usize {
        self.tex_writes.len() + self.depth_writes.len() + self.buf_writes.len()
    }

    /// Named-access conflict between two canonicalized passes (ignoring `class`).
    /// Priority: `Args > Depth > Tex > Buf`.
    fn named_conflict_with(&self, other: &Self) -> ConflictWhy {
        // Indirect argument / count buffer RAW or WAR.
        if ranges_overlap(&self.buf_writes, &other.args_reads)
            || ranges_overlap(&other.buf_writes, &self.args_reads)
        {
            return ConflictWhy::Args;
        }
        // Depth texture RAW / WAW / WAR (including depth written/read as sampled texture).
        if sets_overlap(&self.depth_writes, &other.depth_reads)
            || sets_overlap(&self.depth_writes, &other.depth_writes)
            || sets_overlap(&self.depth_writes, &other.tex_reads)
            || sets_overlap(&self.depth_writes, &other.tex_writes)
            || sets_overlap(&other.depth_writes, &self.depth_reads)
            || sets_overlap(&other.depth_writes, &self.tex_reads)
            || sets_overlap(&other.depth_writes, &self.tex_writes)
            || sets_overlap(&self.tex_writes, &other.depth_reads)
            || sets_overlap(&other.tex_writes, &self.depth_reads)
        {
            return ConflictWhy::Depth;
        }
        // Color / general texture RAW / WAW / WAR.
        if sets_overlap(&self.tex_writes, &other.tex_reads)
            || sets_overlap(&self.tex_writes, &other.tex_writes)
            || sets_overlap(&other.tex_writes, &self.tex_reads)
        {
            return ConflictWhy::Tex;
        }
        // Buffer RAW / WAW / WAR.
        if ranges_overlap(&self.buf_writes, &other.buf_reads)
            || ranges_overlap(&self.buf_writes, &other.buf_writes)
            || ranges_overlap(&other.buf_writes, &self.buf_reads)
        {
            return ConflictWhy::Buf;
        }
        ConflictWhy::None
    }

    /// Computes the E13 conflict reason between two canonicalized passes.
    ///
    /// Two reads never conflict. Any unexact pass (`class != Exact`) conflicts with every pass
    /// (`Unexact`). For two exact passes, priority is deterministic: `Args > Depth > Tex > Buf`.
    pub(crate) fn conflict_with(&self, other: &Self) -> ConflictWhy {
        if !self.is_exact() || !other.is_exact() {
            return ConflictWhy::Unexact;
        }
        self.named_conflict_with(other)
    }

    /// Computes the E13b state-rule conflict reason between two canonicalized passes.
    ///
    /// - `B` and `W` passes conflict with every pass (`Unexact`), same as E13.
    /// - `T` passes conflict on all named accesses AND on any texture/depth written by the other
    ///   pass that was NOT proven strictly non-readable (`unreadable_tex`) at the `T` pass's
    ///   execution point (conservative: unknown, mixed, simultaneous, or never-barriered textures
    ///   are absent from `unreadable_tex` and therefore conflict).
    pub(crate) fn conflict_with_state_rule(&self, other: &Self) -> ConflictWhy {
        if self.class >= UnexactClass::B || other.class >= UnexactClass::B {
            return ConflictWhy::Unexact;
        }
        let named = self.named_conflict_with(other);
        if named != ConflictWhy::None {
            return named;
        }
        let unnamed_read_conflict = |reader: &Self, writer: &Self| -> ConflictWhy {
            if reader.class != UnexactClass::T {
                return ConflictWhy::None;
            }
            if writer.depth_writes.iter().any(|d| reader.unreadable_tex.binary_search(d).is_err()) {
                return ConflictWhy::Depth;
            }
            if writer.tex_writes.iter().any(|t| reader.unreadable_tex.binary_search(t).is_err()) {
                return ConflictWhy::Tex;
            }
            ConflictWhy::None
        };
        let c1 = unnamed_read_conflict(self, other);
        if c1 != ConflictWhy::None {
            return c1;
        }
        unnamed_read_conflict(other, self)
    }
}

/// One encoded pass of the current frame.
#[derive(Clone, Debug)]
pub(crate) struct RecordedPass {
    /// Ephemeral command-buffer token stamped with the final submission `cb` serial on commit.
    pub(crate) cb_token: u64,
    pub(crate) cb: u64,
    pub(crate) ord: u32,
    pub(crate) kind: PassKind,
    pub(crate) head: u64,
    pub(crate) access: PassAccess,
}

/// Freedom windows (E13 + E13b state-rule) of one pass within its frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassWindow {
    pub(crate) lo: i64,
    pub(crate) hi: i64,
    pub(crate) lo_idx: i64,
    pub(crate) hi_idx: i64,
    pub(crate) lo_cb: i64,
    pub(crate) hi_cb: i64,
    pub(crate) lo_why: ConflictWhy,
    pub(crate) hi_why: ConflictWhy,
    /// True when at least one render pass (`kind=r`) lies strictly between `lo` and this pass.
    pub(crate) free_lo: bool,
    /// True when at least one render pass (`kind=r`) lies strictly between this pass and `hi`.
    pub(crate) free_hi: bool,
    /// E13b second window under the state rule (equals first window for `Exact`, `B`, `W`).
    pub(crate) lo2_idx: i64,
    pub(crate) hi2_idx: i64,
    pub(crate) lo2_why: ConflictWhy,
    pub(crate) hi2_why: ConflictWhy,
    pub(crate) free2_lo: bool,
    pub(crate) free2_hi: bool,
}

/// Computes E13 and E13b freedom windows for every pass in one frame.
///
/// Frame boundaries are implicit conflicts (`-1`); no cross-frame state is kept.
pub(crate) fn compute_frame_windows(passes: &[RecordedPass]) -> Vec<PassWindow> {
    let n = passes.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut lo_pos = None;
        let mut lo_why = ConflictWhy::None;
        for j in (0..i).rev() {
            let why = passes[j].access.conflict_with(&passes[i].access);
            if why != ConflictWhy::None {
                lo_pos = Some(j);
                lo_why = why;
                break;
            }
        }
        let mut hi_pos = None;
        let mut hi_why = ConflictWhy::None;
        for (offset, later) in passes[i + 1..].iter().enumerate() {
            let why = passes[i].access.conflict_with(&later.access);
            if why != ConflictWhy::None {
                hi_pos = Some(i + 1 + offset);
                hi_why = why;
                break;
            }
        }
        let lo = lo_pos.map_or(-1, |j| i64::from(passes[j].ord));
        let hi = hi_pos.map_or(-1, |k| i64::from(passes[k].ord));
        let lo_idx = lo_pos.map_or(-1, |j| j as i64);
        let hi_idx = hi_pos.map_or(-1, |k| k as i64);
        let lo_cb = lo_pos.map_or(-1, |j| passes[j].cb as i64);
        let hi_cb = hi_pos.map_or(-1, |k| passes[k].cb as i64);
        let lo_start = lo_pos.map_or(0, |j| j + 1);
        let hi_end = hi_pos.unwrap_or(n);
        let free_lo = passes[lo_start..i].iter().any(|p| p.kind == PassKind::Render);
        let free_hi = passes[i + 1..hi_end].iter().any(|p| p.kind == PassKind::Render);

        // E13b Part 2: second window under the state rule.
        // For exact passes (and B/W, which conflict with every pass), lo2/hi2 equal the first window.
        let (lo2_idx, hi2_idx, lo2_why, hi2_why, free2_lo, free2_hi) =
            if passes[i].access.class == UnexactClass::T {
                let mut lo2_pos = None;
                let mut lo2_why = ConflictWhy::None;
                for j in (0..i).rev() {
                    let why = passes[j].access.conflict_with_state_rule(&passes[i].access);
                    if why != ConflictWhy::None {
                        lo2_pos = Some(j);
                        lo2_why = why;
                        break;
                    }
                }
                let mut hi2_pos = None;
                let mut hi2_why = ConflictWhy::None;
                for (offset, later) in passes[i + 1..].iter().enumerate() {
                    let why = passes[i].access.conflict_with_state_rule(&later.access);
                    if why != ConflictWhy::None {
                        hi2_pos = Some(i + 1 + offset);
                        hi2_why = why;
                        break;
                    }
                }
                let lo2_start = lo2_pos.map_or(0, |j| j + 1);
                let hi2_end = hi2_pos.unwrap_or(n);
                let f2_lo = passes[lo2_start..i].iter().any(|p| p.kind == PassKind::Render);
                let f2_hi = passes[i + 1..hi2_end].iter().any(|p| p.kind == PassKind::Render);
                (
                    lo2_pos.map_or(-1, |j| j as i64),
                    hi2_pos.map_or(-1, |k| k as i64),
                    lo2_why,
                    hi2_why,
                    f2_lo,
                    f2_hi,
                )
            } else {
                (lo_idx, hi_idx, lo_why, hi_why, free_lo, free_hi)
            };

        out.push(PassWindow {
            lo,
            hi,
            lo_idx,
            hi_idx,
            lo_cb,
            hi_cb,
            lo_why,
            hi_why,
            free_lo,
            free_hi,
            lo2_idx,
            hi2_idx,
            lo2_why,
            hi2_why,
            free2_lo,
            free2_hi,
        });
    }
    out
}

/// Formats one `[vm-deps-pass]` line matching `[vm-gpuprof-enc]` keys (`rf`, `cb`, `ord`, `kind`, `head`).
///
/// `frame` is the frame the pass was recorded in, which `[vm-gpuprof-enc]` prints as `rf=`; its own
/// `frame=` is the later frame whose window took the completed buffer. Join on `cb` and `ord`
/// (`cb` is the process-wide commit serial), with `rf` as a check.
pub(crate) fn format_pass_line(frame: u64, idx: usize, pass: &RecordedPass, win: &PassWindow) -> String {
    format!(
        "[vm-deps-pass] frame={frame} rf={frame} idx={idx} cb={} ord={} kind={} head={:016x} lo={} hi={} lo_idx={} hi_idx={} lo_cb={} hi_cb={} lo_why={} hi_why={} reads={} writes={} exact={} cls={} lo2_idx={} hi2_idx={} lo2_why={} hi2_why={}",
        pass.cb,
        pass.ord,
        pass.kind.letter(),
        pass.head,
        win.lo,
        win.hi,
        win.lo_idx,
        win.hi_idx,
        win.lo_cb,
        win.hi_cb,
        win.lo_why.as_str(),
        win.hi_why.as_str(),
        pass.access.reads_count(),
        pass.access.writes_count(),
        u8::from(pass.access.is_exact()),
        pass.access.class.as_str(),
        win.lo2_idx,
        win.hi2_idx,
        win.lo2_why.as_str(),
        win.hi2_why.as_str(),
    )
}

/// Window summary counts for `[vm-deps]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DepsWindowCounts {
    pub(crate) frames: u64,
    pub(crate) passes: u64,
    pub(crate) compute: u64,
    pub(crate) compute_free_both: u64,
    pub(crate) compute_free_lo: u64,
    pub(crate) compute_free_hi: u64,
    pub(crate) compute_unexact: u64,
    pub(crate) render_unexact: u64,
}

impl DepsWindowCounts {
    pub(crate) fn add_frame(&mut self, passes: &[RecordedPass], windows: &[PassWindow]) {
        self.frames += 1;
        self.passes += passes.len() as u64;
        for (pass, win) in passes.iter().zip(windows) {
            match pass.kind {
                PassKind::Compute => {
                    self.compute += 1;
                    if !pass.access.is_exact() {
                        self.compute_unexact += 1;
                    }
                    if win.free_lo {
                        self.compute_free_lo += 1;
                    }
                    if win.free_hi {
                        self.compute_free_hi += 1;
                    }
                    if win.free_lo && win.free_hi {
                        self.compute_free_both += 1;
                    }
                }
                PassKind::Render => {
                    if !pass.access.is_exact() {
                        self.render_unexact += 1;
                    }
                }
                PassKind::Blit | PassKind::Accel => {}
            }
        }
    }

    pub(crate) fn format_line(&self) -> String {
        format!(
            "[vm-deps] frames={} passes={} compute={} compute_free_both={} compute_free_lo={} compute_free_hi={} compute_unexact={} render_unexact={}",
            self.frames,
            self.passes,
            self.compute,
            self.compute_free_both,
            self.compute_free_lo,
            self.compute_free_hi,
            self.compute_unexact,
            self.render_unexact,
        )
    }
}

/// Window summary counts for E13b `[vm-deps2]` (class breakdown + state-rule second window).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Deps2WindowCounts {
    pub(crate) frames: u64,
    pub(crate) compute: u64,
    pub(crate) compute_t: u64,
    pub(crate) compute_b: u64,
    pub(crate) compute_w: u64,
    pub(crate) compute_free2_lo: u64,
    pub(crate) compute_free2_hi: u64,
    pub(crate) compute_free2_both: u64,
    pub(crate) render_t: u64,
    pub(crate) render_b: u64,
    pub(crate) render_w: u64,
}

impl Deps2WindowCounts {
    pub(crate) fn add_frame(&mut self, passes: &[RecordedPass], windows: &[PassWindow]) {
        self.frames += 1;
        for (pass, win) in passes.iter().zip(windows) {
            match pass.kind {
                PassKind::Compute => {
                    self.compute += 1;
                    match pass.access.class {
                        UnexactClass::Exact => {}
                        UnexactClass::T => self.compute_t += 1,
                        UnexactClass::B => self.compute_b += 1,
                        UnexactClass::W => self.compute_w += 1,
                    }
                    if win.free2_lo {
                        self.compute_free2_lo += 1;
                    }
                    if win.free2_hi {
                        self.compute_free2_hi += 1;
                    }
                    if win.free2_lo && win.free2_hi {
                        self.compute_free2_both += 1;
                    }
                }
                PassKind::Render => match pass.access.class {
                    UnexactClass::Exact => {}
                    UnexactClass::T => self.render_t += 1,
                    UnexactClass::B => self.render_b += 1,
                    UnexactClass::W => self.render_w += 1,
                },
                PassKind::Blit | PassKind::Accel => {}
            }
        }
    }

    pub(crate) fn format_line(&self) -> String {
        format!(
            "[vm-deps2] frames={} compute={} compute_T={} compute_B={} compute_W={} compute_free2_lo={} compute_free2_hi={} render_T={} render_B={} render_W={} compute_free2_both={}",
            self.frames,
            self.compute,
            self.compute_t,
            self.compute_b,
            self.compute_w,
            self.compute_free2_lo,
            self.compute_free2_hi,
            self.render_t,
            self.render_b,
            self.render_w,
            self.compute_free2_both,
        )
    }
}

// ---------------------------------------------------------------------------
// Part B: Attachment load / store under LayoutBefore=UNDEFINED or Discard
// ---------------------------------------------------------------------------

/// Attachment aspect for `[vm-att-load-census]` breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AttAspect {
    Color,
    Depth,
    Stencil,
}

/// Barrier or discard event recorded in command-list order for Part B & Part C.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarrierKind {
    Legacy {
        state_after: u32,
        whole: bool,
    },
    Enhanced {
        layout_before: u32,
        layout_after: u32,
        access_after: u32,
        sync_after: u32,
    },
    Discard,
}

/// One barrier/discard event attached to an op index within a command list or batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BarrierEvent {
    pub(crate) op_index: usize,
    pub(crate) texture: u64,
    pub(crate) kind: BarrierKind,
    pub(crate) range: SubresourceRange,
    pub(crate) simultaneous: bool,
}

/// The textures a texture conflict between a wave and the next dispatch is
/// about: those one side writes and the other names. `(texture, write)` pairs.
pub(crate) fn conflicting_textures(wave: &[(u64, bool)], next: &[(u64, bool)]) -> Vec<u64> {
    let mut out: Vec<u64> = wave
        .iter()
        .filter(|&&(tex, wave_writes)| next.iter().any(|&(other, next_writes)| other == tex && (wave_writes || next_writes)))
        .map(|&(tex, _)| tex)
        .collect();
    canonicalize_ids(&mut out);
    out
}

/// Concrete code-branch reason why a compute dispatch lacked an exact view-heap slot list (Part C.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum UnexactReason {
    /// `shader.frontend()` returned an error.
    NoFrontend,
    /// `frontend.program(container)` returned an error.
    NoProgram,
    /// `metal_heap_access::analyze` failed (container/IR/structure/resource tracking).
    NoAnalysis,
    /// `HeapAccess::from_resources` returned `None` (dynamic/per-lane/address-built/heap-indexed descriptor).
    HeapUnresolved,
    /// `access.indexed != t.host.root_indexed_views`.
    IndexedMismatch,
    /// A referenced table root slot was not bound as `Root::Table`.
    RootNotTable,
    /// `self.heap_of(*table)` failed to locate the bound view heap.
    HeapMiss,
    /// Cached `None` or unclassified branch.
    Other,
}

impl UnexactReason {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::NoFrontend => "no_frontend",
            Self::NoProgram => "no_program",
            Self::NoAnalysis => "no_analysis",
            Self::HeapUnresolved => "heap_unresolved",
            Self::IndexedMismatch => "indexed_mismatch",
            Self::RootNotTable => "root_not_table",
            Self::HeapMiss => "heap_miss",
            Self::Other => "other",
        }
    }
}

/// Per-list recorded barrier events and unexact-compute facts, frozen on list close.
#[derive(Clone, Debug, Default)]
pub(crate) struct ListBarriers {
    pub(crate) events: Vec<BarrierEvent>,
    pub(crate) dispatches: u64,
    pub(crate) unexact: Vec<(u64, UnexactReason, UnexactClass)>,
}

impl ListBarriers {
    pub(crate) const CAPACITY: usize = 1 << 16;

    pub(crate) fn push_barrier(&mut self, event: BarrierEvent) {
        if self.events.len() < Self::CAPACITY {
            self.events.push(event);
        }
    }

    pub(crate) fn note_dispatch(&mut self, head: u64, unexact: Option<(UnexactReason, UnexactClass)>) {
        self.dispatches += 1;
        if let Some((reason, class)) = unexact
            && self.unexact.len() < Self::CAPACITY
        {
            self.unexact.push((head, reason, class));
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.events.is_empty() && self.dispatches == 0 && self.unexact.is_empty()
    }
}

/// A pending `Store` waiting to see whether the next access is a read or `LayoutBefore=UNDEFINED`/`Discard`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingStore {
    resource: usize,
    mip: u16,
    slice: u16,
    plane: u8,
    bytes: u64,
    head: u64,
    width: u32,
    height: u32,
    format: u32,
}

fn range_covers(range: SubresourceRange, mip: u16, slice: u16, plane: u8) -> bool {
    match range {
        SubresourceRange::All => true,
        SubresourceRange::Region {
            first_mip,
            mip_count,
            first_slice,
            slice_count,
            first_plane,
            plane_count,
        } => {
            let m1 = first_mip.saturating_add(mip_count.max(1));
            let s1 = first_slice.saturating_add(slice_count.max(1));
            let p1 = first_plane.saturating_add(plane_count.max(1));
            mip >= first_mip && mip < m1 && slice >= first_slice && slice < s1 && plane >= first_plane && plane < p1
        }
    }
}

fn is_readonly_enhanced_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_SHADER_RESOURCE
            | LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
            | LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
            | LAYOUT_GENERIC_READ
            | LAYOUT_DIRECT_QUEUE_GENERIC_READ
            | LAYOUT_COMPUTE_QUEUE_GENERIC_READ
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_COPY_SOURCE
            | LAYOUT_DIRECT_QUEUE_COPY_SOURCE
            | LAYOUT_COMPUTE_QUEUE_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
    )
}

fn has_write_enhanced_access(access: u32) -> bool {
    const WRITE_MASK: u32 = ACCESS_RENDER_TARGET
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_DEPTH_STENCIL_WRITE
        | ACCESS_COPY_DEST
        | ACCESS_RESOLVE_DEST
        | (1 << 8)
        | (1 << 15)
        | (1 << 18)
        | (1 << 20)
        | (1 << 22);
    access & WRITE_MASK != 0
}

fn is_readonly_legacy_state(state: u32) -> bool {
    // COMMON (0) allows implicit promotion to writes; non-zero with no write bits is read-only.
    const LEGACY_WRITE_MASK: u32 =
        contract::RENDER_TARGET | contract::UNORDERED_ACCESS | contract::DEPTH_WRITE | 0x100 | 0x400 | 0x1000;
    state != 0 && (state & LEGACY_WRITE_MASK) == 0
}

/// Strictly non-readable enhanced layout for the E13b state rule (Part 2).
///
/// Readable layouts (`COMMON`, `DIRECT_QUEUE_COMMON`, `COMPUTE_QUEUE_COMMON`,
/// `SHADER_RESOURCE`, `GENERIC_READ` and their queue variants, `DEPTH_STENCIL_READ`,
/// `COPY_SOURCE` and queue variants, `RESOLVE_SOURCE`, `SHADING_RATE_SOURCE`) and any
/// unknown/extension layouts return `false` (conservative: treated as readable).
///
/// `UNORDERED_ACCESS` and its queue variants are readable too: an unnamed MIMG load can go
/// through a UAV descriptor (`RWTexture*` load), which the program summary cannot tell from
/// an SRV one, and a UAV load needs the texture in a UAV layout.
fn is_strictly_nonreadable_enhanced_layout(layout: u32, access_after: u32) -> bool {
    if access_after & READABLE_ACCESS_MASK != 0 {
        return false;
    }
    matches!(
        layout,
        LAYOUT_RENDER_TARGET
            | LAYOUT_DEPTH_STENCIL_WRITE
            | LAYOUT_COPY_DEST
            | LAYOUT_RESOLVE_DEST
            | LAYOUT_DIRECT_QUEUE_COPY_DEST
            | LAYOUT_COMPUTE_QUEUE_COPY_DEST
            | LAYOUT_UNDEFINED
    )
}

/// Enhanced-barrier accesses through which an unnamed image read may reach a texture.
const READABLE_ACCESS_MASK: u32 = ACCESS_SHADER_RESOURCE
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_DEPTH_STENCIL_READ
    | ACCESS_COPY_SOURCE
    | ACCESS_RESOLVE_SOURCE
    | ACCESS_SHADING_RATE_SOURCE;

/// Strictly non-readable legacy state for the E13b state rule (Part 2).
///
/// `COMMON` (0), `UNORDERED_ACCESS` (a UAV load reads it), any unknown/extension bit above
/// `0x3fff`, or any readable bit returns `false` (conservative: treated as readable).
fn is_strictly_nonreadable_legacy_state(state: u32) -> bool {
    const KNOWN_STATES: u32 = 0x3fff;
    const STRICT_WRITE_MASK: u32 = contract::RENDER_TARGET | contract::DEPTH_WRITE | 0x100 | 0x400 | 0x1000;
    state != 0 && (state & !KNOWN_STATES) == 0 && (state & !STRICT_WRITE_MASK) == 0
}

/// Execution-order tracking state for one texture (Part B + Part C.2 + E13b Part 2).
#[derive(Clone, Debug, Default)]
struct TextureTrack {
    /// Whole texture currently undefined since its last `LayoutBefore=UNDEFINED` or `Discard`.
    undefined_all: bool,
    /// Specific `(mip, slice, plane)` subresources currently undefined.
    undefined_subs: HashSet<(u16, u16, u8)>,
    /// Stores awaiting their next access.
    pending_stores: Vec<PendingStore>,
    /// Whether the texture is known to be in a read-only layout/state without write permission.
    readonly: Option<bool>,
    /// E13b state rule: true iff the whole texture is proven in a strictly non-readable layout/state.
    proven_unreadable: bool,
    /// E13b state rule: true once a partial-subresource or split barrier touched this texture
    /// (cautious: always treated as readable).
    mixed: bool,
    /// E13b state rule: true if the texture has `D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS`
    /// (cautious: always treated as readable).
    simultaneous: bool,
}

impl TextureTrack {
    fn mark_undefined(&mut self, range: SubresourceRange) {
        match range {
            SubresourceRange::All => {
                self.undefined_all = true;
                self.undefined_subs.clear();
            }
            SubresourceRange::Region {
                first_mip,
                mip_count,
                first_slice,
                slice_count,
                first_plane,
                plane_count,
            } => {
                if self.undefined_all {
                    return;
                }
                let mc = mip_count.max(1);
                let sc = slice_count.max(1);
                let pc = plane_count.max(1);
                let total = usize::from(mc).saturating_mul(usize::from(sc)).saturating_mul(usize::from(pc));
                if self.undefined_subs.len().saturating_add(total) > MAX_SUBS_PER_TEXTURE {
                    return;
                }
                for m in first_mip..first_mip.saturating_add(mc) {
                    for s in first_slice..first_slice.saturating_add(sc) {
                        for p in first_plane..first_plane.saturating_add(pc) {
                            self.undefined_subs.insert((m, s, p));
                        }
                    }
                }
            }
        }
    }

    fn is_undefined_at(&self, mip: u16, slice: u16, plane: u8) -> bool {
        self.undefined_all || self.undefined_subs.contains(&(mip, slice, plane))
    }

    fn clear_undefined_at(&mut self, mip: u16, slice: u16, plane: u8) {
        self.undefined_all = false;
        self.undefined_subs.remove(&(mip, slice, plane));
    }

    fn clear_undefined_all(&mut self) {
        self.undefined_all = false;
        self.undefined_subs.clear();
    }

    fn consume_undefined_stores(&mut self, range: SubresourceRange) -> Vec<PendingStore> {
        let mut consumed = Vec::new();
        self.pending_stores.retain(|st| {
            if range_covers(range, st.mip, st.slice, st.plane) {
                consumed.push(*st);
                false
            } else {
                true
            }
        });
        consumed
    }

    fn clear_pending_stores_at(&mut self, mip: u16, slice: u16, plane: u8) {
        self.pending_stores
            .retain(|st| !(st.mip == mip && st.slice == slice && st.plane == plane));
    }

    fn clear_pending_stores_all(&mut self) {
        self.pending_stores.clear();
    }
}

/// Per-texture volume accumulator for E13b Part 3 `top=` in `[vm-att-load-census]` and `[vm-att-store-census]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AttTexTop {
    pub(crate) resource: usize,
    pub(crate) head: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: u32,
    pub(crate) bytes: u64,
    pub(crate) count: u64,
}

fn format_att_top(by_tex: &HashMap<u64, AttTexTop>, frames: u64) -> String {
    let mut items: Vec<AttTexTop> = by_tex.values().copied().collect();
    items.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.resource.cmp(&b.resource)));
    items.truncate(10);
    if items.is_empty() {
        return "-".to_string();
    }
    let denom = frames.max(1) as f64;
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        #[cfg(any(windows, test))]
        let fmt = super::metal_gpu_profile::format_name(item.format);
        #[cfg(not(any(windows, test)))]
        let fmt = format!("f{}", item.format);
        let mb = bytes_to_mb(item.bytes, frames);
        let cnt = item.count as f64 / denom;
        let _ = write!(
            out,
            "{:#x}:{:016x}:{}x{}:{fmt}:{mb:.2}:{cnt:.2}",
            item.resource, item.head, item.width, item.height
        );
    }
    out
}

/// Window counts for `[vm-att-load-census]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AttLoadCounts {
    pub(crate) frames: u64,
    pub(crate) loads: u64,
    pub(crate) loads_bytes: u64,
    pub(crate) elided_now: u64,
    pub(crate) elided_now_bytes: u64,
    pub(crate) undefined_first: u64,
    pub(crate) undefined_first_bytes: u64,
    pub(crate) color: u64,
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) first: Option<String>,
    pub(crate) by_tex: HashMap<u64, AttTexTop>,
}

impl AttLoadCounts {
    pub(crate) fn format_line(&self) -> String {
        let first = self.first.as_deref().unwrap_or("-");
        let top = format_att_top(&self.by_tex, self.frames);
        format!(
            "[vm-att-load-census] frames={} loads={} loads_mb={:.2} elided_now={} elided_now_mb={:.2} undefined_first={} undefined_first_mb={:.2} color={} depth={} stencil={} first={first} top={top}",
            self.frames,
            self.loads,
            bytes_to_mb(self.loads_bytes, self.frames),
            self.elided_now,
            bytes_to_mb(self.elided_now_bytes, self.frames),
            self.undefined_first,
            bytes_to_mb(self.undefined_first_bytes, self.frames),
            self.color,
            self.depth,
            self.stencil,
        )
    }
}

/// Window counts for `[vm-att-store-census]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AttStoreCounts {
    pub(crate) frames: u64,
    pub(crate) stores: u64,
    pub(crate) stores_bytes: u64,
    pub(crate) undefined_next: u64,
    pub(crate) undefined_next_bytes: u64,
    pub(crate) by_tex: HashMap<u64, AttTexTop>,
}

impl AttStoreCounts {
    pub(crate) fn format_line(&self) -> String {
        let top = format_att_top(&self.by_tex, self.frames);
        format!(
            "[vm-att-store-census] frames={} stores={} stores_mb={:.2} undefined_next={} undefined_next_mb={:.2} top={top}",
            self.frames,
            self.stores,
            bytes_to_mb(self.stores_bytes, self.frames),
            self.undefined_next,
            bytes_to_mb(self.undefined_next_bytes, self.frames),
        )
    }
}

// ---------------------------------------------------------------------------
// Part C: Unexact compute reasons + read-only hop classification
// ---------------------------------------------------------------------------

/// Classification of one compute-encoder wave break / barrier hop (Part C.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HopKind {
    Readonly,
    Unexact,
    Real,
}

fn format_top_heads(map: &HashMap<u64, u64>) -> String {
    let mut heads: Vec<(u64, u64)> = map.iter().map(|(&h, &n)| (h, n)).collect();
    heads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    heads.truncate(10);
    if heads.is_empty() {
        return "-".to_string();
    }
    let mut s = String::new();
    for (i, (h, n)) in heads.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{h:016x}:{n}");
    }
    s
}

/// Window counts for `[vm-unexact-census]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct UnexactWindowCounts {
    pub(crate) frames: u64,
    pub(crate) dispatches: u64,
    pub(crate) unexact: u64,
    pub(crate) why: HashMap<UnexactReason, u64>,
    pub(crate) heads: HashMap<u64, u64>,
    pub(crate) cls_t: u64,
    pub(crate) cls_b: u64,
    pub(crate) cls_w: u64,
    pub(crate) heads_t: HashMap<u64, u64>,
    pub(crate) heads_b: HashMap<u64, u64>,
    pub(crate) heads_w: HashMap<u64, u64>,
    pub(crate) hops: u64,
    pub(crate) hops_readonly: u64,
    pub(crate) hops_unexact: u64,
    pub(crate) hops_real: u64,
}

impl UnexactWindowCounts {
    pub(crate) fn note_hop(&mut self, kind: HopKind) {
        self.hops += 1;
        match kind {
            HopKind::Readonly => self.hops_readonly += 1,
            HopKind::Unexact => self.hops_unexact += 1,
            HopKind::Real => self.hops_real += 1,
        }
    }

    pub(crate) fn format_line(&self) -> String {
        let mut reasons: Vec<(UnexactReason, u64)> = self.why.iter().map(|(&r, &n)| (r, n)).collect();
        reasons.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.as_str().cmp(b.0.as_str())));
        let why_str = if reasons.is_empty() {
            "-".to_string()
        } else {
            let mut s = String::new();
            for (i, (r, n)) in reasons.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(s, "{}:{n}", r.as_str());
            }
            s
        };

        let heads_str = format_top_heads(&self.heads);
        let heads_t = format_top_heads(&self.heads_t);
        let heads_b = format_top_heads(&self.heads_b);
        let heads_w = format_top_heads(&self.heads_w);

        format!(
            "[vm-unexact-census] frames={} dispatches={} unexact={} why={why_str} heads={heads_str} cls=T:{},B:{},W:{} heads_T={heads_t} heads_B={heads_b} heads_W={heads_w} hops={} hops_readonly={} hops_unexact={} hops_real={}",
            self.frames,
            self.dispatches,
            self.unexact,
            self.cls_t,
            self.cls_b,
            self.cls_w,
            self.hops,
            self.hops_readonly,
            self.hops_unexact,
            self.hops_real,
        )
    }
}

/// MiB per frame of the window, as `load_mb` / `store_mb` in `[vm-gpuprof]`.
fn bytes_to_mb(bytes: u64, frames: u64) -> f64 {
    bytes as f64 / frames.max(1) as f64 / (1024.0 * 1024.0)
}

// ---------------------------------------------------------------------------
// Core stateful accumulator (pure Rust, unit-testable without Metal/Windows)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub(crate) struct CensusState {
    /// Passes encoded in the current open frame (cleared at every frame boundary).
    frame_passes: Vec<RecordedPass>,
    /// Execution-order per-texture state for Part B, Part C.2, and E13b Part 2.
    textures: HashMap<u64, TextureTrack>,
    /// Textures currently proven strictly non-readable (maintained in O(1) on barrier/forget).
    unreadable_now: HashSet<u64>,
    /// Indices in `frame_passes` of class-`T` passes pushed since the last barrier drain. A pass
    /// is pushed after its ops were encoded but before the barriers between those ops are
    /// applied, so its `unreadable_tex` is the state at its first op; a barrier inside its span
    /// that leaves a texture readable must take that texture out ([`Self::apply_barrier_in_span`]).
    span_t: Vec<usize>,
    /// Window accumulators.
    deps: DepsWindowCounts,
    deps2: Deps2WindowCounts,
    att_load: AttLoadCounts,
    att_store: AttStoreCounts,
    unexact: UnexactWindowCounts,
}

impl CensusState {
    fn sync_unreadable(&mut self, texture: u64, proven_unreadable: bool) {
        if proven_unreadable {
            self.unreadable_now.insert(texture);
        } else {
            self.unreadable_now.remove(&texture);
        }
    }

    fn record_undefined_stores(&mut self, texture: u64, consumed: Vec<PendingStore>) {
        for st in consumed {
            self.att_store.undefined_next += 1;
            self.att_store.undefined_next_bytes = self.att_store.undefined_next_bytes.saturating_add(st.bytes);
            let entry = self.att_store.by_tex.entry(texture).or_insert(AttTexTop {
                resource: st.resource,
                head: st.head,
                width: st.width,
                height: st.height,
                format: st.format,
                bytes: 0,
                count: 0,
            });
            entry.bytes = entry.bytes.saturating_add(st.bytes);
            entry.count += 1;
        }
    }

    pub(crate) fn apply_barrier(&mut self, event: BarrierEvent) {
        if event.texture == 0 {
            return;
        }
        if !self.textures.contains_key(&event.texture) && self.textures.len() >= MAX_TRACKED_TEXTURES {
            return;
        }
        let mut consumed = Vec::new();
        let proven_unreadable = {
            let track = self.textures.entry(event.texture).or_default();
            if event.simultaneous {
                track.simultaneous = true;
            }
            match event.kind {
                BarrierKind::Discard => {
                    consumed = track.consume_undefined_stores(event.range);
                    track.mark_undefined(event.range);
                    track.readonly = None;
                    track.proven_unreadable = false;
                }
                BarrierKind::Enhanced { layout_before, layout_after, access_after, sync_after } => {
                    // `LAYOUT_UNDEFINED -> LAYOUT_UNDEFINED` is an access-only barrier (preserves contents & layout).
                    let is_undefined_discard = layout_before == LAYOUT_UNDEFINED && layout_after != LAYOUT_UNDEFINED;
                    if is_undefined_discard {
                        consumed = track.consume_undefined_stores(event.range);
                        track.mark_undefined(event.range);
                    }
                    if sync_after & SYNC_SPLIT != 0 || event.range != SubresourceRange::All {
                        track.readonly = None;
                        track.mixed = true;
                        track.proven_unreadable = false;
                    } else if layout_before == LAYOUT_UNDEFINED && layout_after == LAYOUT_UNDEFINED {
                        if let Some(was_ro) = track.readonly {
                            track.readonly = Some(was_ro && !has_write_enhanced_access(access_after));
                        }
                        if track.mixed || track.simultaneous {
                            track.proven_unreadable = false;
                        } else if track.proven_unreadable {
                            if access_after & READABLE_ACCESS_MASK != 0 {
                                track.proven_unreadable = false;
                            }
                        }
                    } else {
                        track.readonly =
                            Some(is_readonly_enhanced_layout(layout_after) && !has_write_enhanced_access(access_after));
                        track.proven_unreadable = !track.mixed
                            && !track.simultaneous
                            && is_strictly_nonreadable_enhanced_layout(layout_after, access_after);
                    }
                }
                BarrierKind::Legacy { state_after, whole } => {
                    track.readonly = whole.then(|| is_readonly_legacy_state(state_after));
                    if !whole {
                        track.mixed = true;
                        track.proven_unreadable = false;
                    } else {
                        track.proven_unreadable =
                            !track.mixed && !track.simultaneous && is_strictly_nonreadable_legacy_state(state_after);
                    }
                }
            }
            track.proven_unreadable
        };
        self.sync_unreadable(event.texture, proven_unreadable);
        if !consumed.is_empty() {
            self.record_undefined_stores(event.texture, consumed);
        }
    }

    /// Notes an attachment load (remaining `Load` or already elided `elided_now`) before recording pass writes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn note_attachment_load(
        &mut self,
        texture: u64,
        resource: usize,
        mip: u16,
        slice: u16,
        plane: u8,
        aspect: AttAspect,
        bytes: u64,
        head: u64,
        width: u32,
        height: u32,
        format: u32,
        elided: bool,
    ) {
        if elided {
            self.att_load.elided_now += 1;
            self.att_load.elided_now_bytes = self.att_load.elided_now_bytes.saturating_add(bytes);
            if let Some(track) = self.textures.get_mut(&texture) {
                track.clear_undefined_at(mip, slice, plane);
                track.clear_pending_stores_at(mip, slice, plane);
            }
            return;
        }
        self.att_load.loads += 1;
        self.att_load.loads_bytes = self.att_load.loads_bytes.saturating_add(bytes);
        if let Some(track) = self.textures.get_mut(&texture) {
            // A Load reads the previous contents, so any pending Store is consumed as read (NOT undefined_next).
            track.clear_pending_stores_at(mip, slice, plane);
            if track.is_undefined_at(mip, slice, plane) {
                track.clear_undefined_at(mip, slice, plane);
                self.att_load.undefined_first += 1;
                self.att_load.undefined_first_bytes = self.att_load.undefined_first_bytes.saturating_add(bytes);
                match aspect {
                    AttAspect::Color => self.att_load.color += 1,
                    AttAspect::Depth => self.att_load.depth += 1,
                    AttAspect::Stencil => self.att_load.stencil += 1,
                }
                if self.att_load.first.is_none() {
                    self.att_load.first = Some(format!("{resource:#x}:{head:016x}:{width}x{height}"));
                }
                let entry = self.att_load.by_tex.entry(texture).or_insert(AttTexTop {
                    resource,
                    head,
                    width,
                    height,
                    format,
                    bytes: 0,
                    count: 0,
                });
                entry.bytes = entry.bytes.saturating_add(bytes);
                entry.count += 1;
            }
        }
    }

    /// Notes an attachment clear/dont-care (non-Load): clears `undefined` and supersedes any pending store.
    pub(crate) fn note_attachment_non_load(&mut self, texture: u64, mip: u16, slice: u16, plane: u8) {
        if let Some(track) = self.textures.get_mut(&texture) {
            track.clear_undefined_at(mip, slice, plane);
            track.clear_pending_stores_at(mip, slice, plane);
        }
    }

    /// Notes an attachment `Store` action at the end of a render pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn note_attachment_store(
        &mut self,
        texture: u64,
        resource: usize,
        mip: u16,
        slice: u16,
        plane: u8,
        bytes: u64,
        head: u64,
        width: u32,
        height: u32,
        format: u32,
    ) {
        self.att_store.stores += 1;
        self.att_store.stores_bytes = self.att_store.stores_bytes.saturating_add(bytes);
        if texture == 0 {
            return;
        }
        if !self.textures.contains_key(&texture) && self.textures.len() >= MAX_TRACKED_TEXTURES {
            return;
        }
        let track = self.textures.entry(texture).or_default();
        track.clear_undefined_at(mip, slice, plane);
        track.clear_pending_stores_at(mip, slice, plane);
        track.pending_stores.push(PendingStore { resource, mip, slice, plane, bytes, head, width, height, format });
    }

    /// Notes any non-attachment texture access (SRV/UAV/Copy/Resolve) in execution order.
    pub(crate) fn note_texture_access(&mut self, texture: u64) {
        if let Some(track) = self.textures.get_mut(&texture) {
            track.clear_undefined_all();
            track.clear_pending_stores_all();
        }
    }

    /// Classifies a compute-encoder wave break / barrier hop using the current texture state table.
    ///
    /// - `is_unexact`: true when the conflict was `UnknownWave | UnknownNext`.
    /// - `is_texture_conflict`: true when the conflict was `Conflict::Texture`.
    /// - `textures`: observation identities of the textures involved in the conflict (non-empty for
    ///   a texture conflict to prove all involved textures are in a read-only layout).
    pub(crate) fn classify_hop(&self, is_unexact: bool, is_texture_conflict: bool, textures: &[u64]) -> HopKind {
        if is_unexact {
            return HopKind::Unexact;
        }
        if is_texture_conflict
            && !textures.is_empty()
            && textures.iter().all(|&tex| self.textures.get(&tex).and_then(|t| t.readonly) == Some(true))
        {
            return HopKind::Readonly;
        }
        HopKind::Real
    }

    pub(crate) fn note_hop(&mut self, is_unexact: bool, is_texture_conflict: bool, textures: &[u64]) -> HopKind {
        let kind = self.classify_hop(is_unexact, is_texture_conflict, textures);
        self.unexact.note_hop(kind);
        kind
    }

    pub(crate) fn note_list_dispatches(&mut self, dispatches: u64, unexact: &[(u64, UnexactReason, UnexactClass)]) {
        self.unexact.dispatches += dispatches;
        for &(head, reason, class) in unexact {
            self.unexact.unexact += 1;
            *self.unexact.why.entry(reason).or_insert(0) += 1;
            *self.unexact.heads.entry(head).or_insert(0) += 1;
            match class {
                UnexactClass::T => {
                    self.unexact.cls_t += 1;
                    *self.unexact.heads_t.entry(head).or_insert(0) += 1;
                }
                UnexactClass::B => {
                    self.unexact.cls_b += 1;
                    *self.unexact.heads_b.entry(head).or_insert(0) += 1;
                }
                UnexactClass::W | UnexactClass::Exact => {
                    self.unexact.cls_w += 1;
                    *self.unexact.heads_w.entry(head).or_insert(0) += 1;
                }
            }
        }
    }

    /// [`Self::apply_barrier`] for a barrier drained after the passes of [`Self::span_t`] were
    /// pushed. `inside`: the barrier sits between ops of those passes, so a texture it leaves
    /// readable may have been read by them and leaves their `unreadable_tex`.
    pub(crate) fn apply_barrier_in_span(&mut self, event: BarrierEvent, inside: bool) {
        self.apply_barrier(event);
        if !inside || self.span_t.is_empty() || self.unreadable_now.contains(&event.texture) {
            return;
        }
        for &idx in &self.span_t {
            if let Some(pass) = self.frame_passes.get_mut(idx)
                && let Ok(at) = pass.access.unreadable_tex.binary_search(&event.texture)
            {
                pass.access.unreadable_tex.remove(at);
            }
        }
    }

    /// Ends the span of the passes pushed since the previous drain.
    pub(crate) fn close_span(&mut self) {
        self.span_t.clear();
    }

    pub(crate) fn push_pass(&mut self, mut pass: RecordedPass) {
        // Snapshot proven-unreadable textures at this exact execution point for class-T passes.
        if pass.access.class == UnexactClass::T && pass.access.unreadable_tex.is_empty() {
            pass.access.unreadable_tex = self.unreadable_now.iter().copied().collect();
        }
        if pass.access.class == UnexactClass::T {
            self.span_t.push(self.frame_passes.len());
        }
        pass.access.canonicalize();
        // Non-attachment reads/writes in this pass also consume `undefined` and `pending_stores`.
        for &tex in pass
            .access
            .tex_reads
            .iter()
            .chain(&pass.access.tex_writes)
            .chain(&pass.access.depth_reads)
            .chain(&pass.access.depth_writes)
        {
            // Render attachments are handled with per-subresource precision in `note_attachment_*`;
            // for non-render passes (compute/blit), clear whole-texture tracking here.
            if pass.kind != PassKind::Render {
                self.note_texture_access(tex);
            }
        }
        self.frame_passes.push(pass);
    }

    pub(crate) fn stamp_cb_serial(&mut self, cb_token: u64, serial: u64) {
        for pass in &mut self.frame_passes {
            if pass.cb_token == cb_token {
                pass.cb = serial;
                pass.cb_token = 0;
            }
        }
    }

    pub(crate) fn forget_texture(&mut self, texture: u64) {
        if texture != 0 {
            self.textures.remove(&texture);
            self.unreadable_now.remove(&texture);
        }
    }

    /// Finishes one frame at present, returning all lines to emit (`[vm-deps-pass]` on every 10th 3D
    /// frame, and window summary lines every [`WINDOW_FRAMES`] frames).
    pub(crate) fn finish_frame(&mut self, frame: u64, is_3d: bool, three_d_frame: u64) -> Vec<String> {
        self.span_t.clear();
        let passes = std::mem::take(&mut self.frame_passes);
        let windows = compute_frame_windows(&passes);
        let mut lines = Vec::new();
        if is_3d && three_d_frame > 0 && three_d_frame.is_multiple_of(PASS_DUMP_EVERY_3D_FRAMES) {
            for (idx, (pass, win)) in passes.iter().zip(&windows).enumerate() {
                lines.push(format_pass_line(frame, idx, pass, win));
            }
        }
        self.deps.add_frame(&passes, &windows);
        self.deps2.add_frame(&passes, &windows);
        self.att_load.frames += 1;
        self.att_store.frames += 1;
        self.unexact.frames += 1;
        if self.deps.frames >= WINDOW_FRAMES {
            lines.extend(self.take_window_lines());
        }
        lines
    }

    /// Flushes any open frame / partial window at shutdown.
    pub(crate) fn flush_lines(&mut self) -> Vec<String> {
        let mut lines = Vec::new();
        self.span_t.clear();
        if !self.frame_passes.is_empty() {
            let passes = std::mem::take(&mut self.frame_passes);
            let windows = compute_frame_windows(&passes);
            self.deps.add_frame(&passes, &windows);
            self.deps2.add_frame(&passes, &windows);
            self.att_load.frames += 1;
            self.att_store.frames += 1;
            self.unexact.frames += 1;
        }
        if self.deps.frames > 0
            || self.att_load.loads > 0
            || self.att_load.elided_now > 0
            || self.att_store.stores > 0
            || self.unexact.dispatches > 0
            || self.unexact.hops > 0
        {
            lines.extend(self.take_window_lines());
        }
        lines
    }

    fn take_window_lines(&mut self) -> Vec<String> {
        let deps = std::mem::take(&mut self.deps);
        let deps2 = std::mem::take(&mut self.deps2);
        let att_load = std::mem::take(&mut self.att_load);
        let att_store = std::mem::take(&mut self.att_store);
        let unexact = std::mem::take(&mut self.unexact);
        vec![
            deps.format_line(),
            deps2.format_line(),
            att_load.format_line(),
            att_store.format_line(),
            unexact.format_line(),
        ]
    }
}

// ---------------------------------------------------------------------------
// Global process instance (zero locks when `enabled() == false`)
// ---------------------------------------------------------------------------

static STATE: OnceLock<Mutex<CensusState>> = OnceLock::new();

fn state() -> &'static Mutex<CensusState> {
    STATE.get_or_init(|| Mutex::new(CensusState::default()))
}

fn with_state<R>(f: impl FnOnce(&mut CensusState) -> R) -> R {
    let mut guard = state().lock().unwrap_or_else(PoisonError::into_inner);
    f(&mut guard)
}

pub(crate) fn apply_barrier(event: BarrierEvent) {
    if !enabled() {
        return;
    }
    with_state(|s| s.apply_barrier(event));
}

/// Applies the barriers `drain` yields as `(event, inside)` ([`CensusState::apply_barrier_in_span`])
/// and ends the span of the passes pushed before them, under one lock.
pub(crate) fn apply_barriers_in_span(drain: impl Iterator<Item = (BarrierEvent, bool)>) {
    if !enabled() {
        return;
    }
    with_state(|s| {
        for (event, inside) in drain {
            s.apply_barrier_in_span(event, inside);
        }
        s.close_span();
    });
}

pub(crate) fn note_list_dispatches(dispatches: u64, unexact: &[(u64, UnexactReason, UnexactClass)]) {
    if !enabled() || (dispatches == 0 && unexact.is_empty()) {
        return;
    }
    with_state(|s| s.note_list_dispatches(dispatches, unexact));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn note_attachment_load(
    texture: u64,
    resource: usize,
    mip: u16,
    slice: u16,
    plane: u8,
    aspect: AttAspect,
    bytes: u64,
    head: u64,
    width: u32,
    height: u32,
    format: u32,
    elided: bool,
) {
    if !enabled() {
        return;
    }
    with_state(|s| {
        s.note_attachment_load(texture, resource, mip, slice, plane, aspect, bytes, head, width, height, format, elided)
    });
}

pub(crate) fn note_attachment_non_load(texture: u64, mip: u16, slice: u16, plane: u8) {
    if !enabled() {
        return;
    }
    with_state(|s| s.note_attachment_non_load(texture, mip, slice, plane));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn note_attachment_store(
    texture: u64,
    resource: usize,
    mip: u16,
    slice: u16,
    plane: u8,
    bytes: u64,
    head: u64,
    width: u32,
    height: u32,
    format: u32,
) {
    if !enabled() {
        return;
    }
    with_state(|s| s.note_attachment_store(texture, resource, mip, slice, plane, bytes, head, width, height, format));
}

pub(crate) fn note_texture_access(texture: u64) {
    if !enabled() || texture == 0 {
        return;
    }
    with_state(|s| s.note_texture_access(texture));
}

pub(crate) fn note_hop(is_unexact: bool, is_texture_conflict: bool, textures: &[u64]) {
    if !enabled() {
        return;
    }
    with_state(|s| {
        s.note_hop(is_unexact, is_texture_conflict, textures);
    });
}

pub(crate) fn push_pass(pass: RecordedPass) {
    if !enabled() {
        return;
    }
    with_state(|s| s.push_pass(pass));
}

pub(crate) fn on_cb_committed(cb_token: u64, serial: u64) {
    if !enabled() {
        return;
    }
    with_state(|s| s.stamp_cb_serial(cb_token, serial));
}

pub(crate) fn forget(texture: u64) {
    if !enabled() || texture == 0 {
        return;
    }
    with_state(|s| s.forget_texture(texture));
}

pub(crate) fn on_present_end(frame: u64, is_3d: bool, three_d_frame: u64) {
    if !enabled() {
        return;
    }
    let lines = with_state(|s| s.finish_frame(frame, is_3d, three_d_frame));
    for line in lines {
        tracing::info!("{line}");
    }
}

pub(crate) fn flush() {
    if !enabled() {
        return;
    }
    let lines = with_state(CensusState::flush_lines);
    for line in lines {
        tracing::info!("{line}");
    }
}

/// Pure helper: resolves a texture identity for Part A/B/C (prefers observation identity, falls
/// back to a tagged Metal handle when observation identity is unavailable).
#[cfg(windows)]
pub(crate) fn texture_key(resource: usize, metal_handle: u64) -> u64 {
    let id = contract::texture_identity(resource);
    if id != 0 {
        id
    } else if metal_handle != 0 {
        metal_handle | (1u64 << 63)
    } else {
        0
    }
}

/// Pure helper: parses the first 16 hex chars of a shader hash into `u64` (same as `gpu_profile::head`).
pub(crate) fn head_u64(hash: &str) -> u64 {
    hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::metal_gpu_profile::{Clock, Origin, Window as GpuProfWindow};
    use crate::backend::metal_state_contract::{
        ACCESS_COMMON, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET,
        LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS,
    };
    use victory_metal::gpu_profile::{Calibration, EncoderClass, EncoderMeta, Kind as GpuKind, Resolved};

    fn make_pass(cb: u64, ord: u32, kind: PassKind, head: u64, mut access: PassAccess) -> RecordedPass {
        access.canonicalize();
        RecordedPass { cb_token: 0, cb, ord, kind, head, access }
    }

    #[test]
    fn part_a_conflicts_raw_waw_war_two_reads_args_unexact() {
        // 0: Render writes tex 10, depth 20, buf [0x1000, 0x1100)
        // 1: Compute reads tex 10 (RAW tex with 0), writes buf [0x2000, 0x2040)
        // 2: Compute reads tex 10 (no conflict with 1! RAW tex with 0), reads args [0x2000, 0x2010) (RAW args with 1)
        // 3: Compute reads tex 10 only (two reads: no conflict with 1 or 2, RAW tex with 0)
        // 4: Render writes tex 10 (WAW with 0, WAR with 1/2/3 -> closest earlier is 3 with tex)
        // 5: Compute unexact (conflicts with 4 and 6 with unexact)
        // 6: Blit reads buf [0x3000, 0x3100) (exact, but conflicts with unexact 5)
        let passes = vec![
            make_pass(
                7,
                0,
                PassKind::Render,
                0xaaaa,
                PassAccess {
                    tex_writes: vec![10],
                    depth_writes: vec![20],
                    buf_writes: vec![BufRange::new(0x1000, 0x100).unwrap()],
                    class: UnexactClass::Exact,
                    ..Default::default()
                },
            ),
            make_pass(
                7,
                1,
                PassKind::Compute,
                0xbbbb,
                PassAccess {
                    tex_reads: vec![10],
                    buf_writes: vec![BufRange::new(0x2000, 0x40).unwrap()],
                    class: UnexactClass::Exact,
                    ..Default::default()
                },
            ),
            make_pass(
                7,
                2,
                PassKind::Compute,
                0xcccc,
                PassAccess {
                    tex_reads: vec![10],
                    args_reads: vec![BufRange::new(0x2000, 0x10).unwrap()],
                    class: UnexactClass::Exact,
                    ..Default::default()
                },
            ),
            make_pass(
                7,
                3,
                PassKind::Compute,
                0xdddd,
                PassAccess { tex_reads: vec![10], class: UnexactClass::Exact, ..Default::default() },
            ),
            make_pass(
                7,
                4,
                PassKind::Render,
                0xeeee,
                PassAccess { tex_writes: vec![10], class: UnexactClass::Exact, ..Default::default() },
            ),
            make_pass(
                7,
                5,
                PassKind::Compute,
                0xffff,
                PassAccess { class: UnexactClass::W, ..Default::default() },
            ),
            make_pass(
                7,
                6,
                PassKind::Blit,
                0,
                PassAccess { buf_reads: vec![BufRange::new(0x3000, 0x100).unwrap()], class: UnexactClass::Exact, ..Default::default() },
            ),
        ];

        let wins = compute_frame_windows(&passes);
        assert_eq!(wins[0].lo, -1);
        assert_eq!(wins[0].lo_why, ConflictWhy::None);
        assert_eq!(wins[0].hi, 1);
        assert_eq!(wins[0].hi_why, ConflictWhy::Tex);

        // Pass 1: RAW tex with 0, RAW args with 2.
        assert_eq!(wins[1].lo, 0);
        assert_eq!(wins[1].lo_why, ConflictWhy::Tex);
        assert_eq!(wins[1].hi, 2);
        assert_eq!(wins[1].hi_why, ConflictWhy::Args);

        // Pass 2: RAW args with 1, WAR tex with 4 (not 3, since 3 only reads tex 10).
        assert_eq!(wins[2].lo, 1);
        assert_eq!(wins[2].lo_why, ConflictWhy::Args);
        assert_eq!(wins[2].hi, 4);
        assert_eq!(wins[2].hi_why, ConflictWhy::Tex);

        // Pass 3: two reads with 1 & 2 -> lo is 0 (tex), hi is 4 (WAR tex).
        assert_eq!(wins[3].lo, 0);
        assert_eq!(wins[3].lo_why, ConflictWhy::Tex);
        assert_eq!(wins[3].hi, 4);
        assert_eq!(wins[3].hi_why, ConflictWhy::Tex);

        // Pass 4: WAR tex with 3, unexact with 5.
        assert_eq!(wins[4].lo, 3);
        assert_eq!(wins[4].lo_why, ConflictWhy::Tex);
        assert_eq!(wins[4].hi, 5);
        assert_eq!(wins[4].hi_why, ConflictWhy::Unexact);

        // Pass 5 (unexact): conflicts with immediate neighbors 4 and 6.
        assert_eq!(wins[5].lo, 4);
        assert_eq!(wins[5].lo_why, ConflictWhy::Unexact);
        assert_eq!(wins[5].hi, 6);
        assert_eq!(wins[5].hi_why, ConflictWhy::Unexact);

        // Pass 6: lo is unexact 5, hi is -1.
        assert_eq!(wins[6].lo, 5);
        assert_eq!(wins[6].lo_why, ConflictWhy::Unexact);
        assert_eq!(wins[6].hi, -1);
        assert_eq!(wins[6].hi_why, ConflictWhy::None);
    }

    #[test]
    fn part_a_free_lo_free_hi_free_both_and_summary() {
        // 0: Render writes tex 1
        // 1: Compute writes buf A (no conflict with 0 or 2 -> free_lo=true, free_hi=true => free_both)
        // 2: Render writes tex 2
        // 3: Compute reads buf A (conflicts with 1; render 2 sits between 1 and 3 -> free_lo=true, free_hi=false)
        let passes = vec![
            make_pass(1, 0, PassKind::Render, 0x1, PassAccess { tex_writes: vec![1], class: UnexactClass::Exact, ..Default::default() }),
            make_pass(
                1,
                1,
                PassKind::Compute,
                0x2,
                PassAccess { buf_writes: vec![BufRange::new(0x100, 0x10).unwrap()], class: UnexactClass::Exact, ..Default::default() },
            ),
            make_pass(1, 2, PassKind::Render, 0x3, PassAccess { tex_writes: vec![2], class: UnexactClass::Exact, ..Default::default() }),
            make_pass(
                1,
                3,
                PassKind::Compute,
                0x4,
                PassAccess { buf_reads: vec![BufRange::new(0x100, 0x10).unwrap()], class: UnexactClass::Exact, ..Default::default() },
            ),
        ];
        let wins = compute_frame_windows(&passes);
        assert!(wins[1].free_lo && wins[1].free_hi);
        assert!(wins[3].free_lo && !wins[3].free_hi);

        let mut counts = DepsWindowCounts::default();
        counts.add_frame(&passes, &wins);
        assert_eq!(
            counts.format_line(),
            "[vm-deps] frames=1 passes=4 compute=2 compute_free_both=1 compute_free_lo=2 compute_free_hi=1 compute_unexact=0 render_unexact=0"
        );
    }

    #[test]
    fn part_a_keys_match_vm_gpuprof_enc_on_synthetic_frame() {
        // Synthetic frame 30 (30th 3D frame), CB serial 42, 3 encoders: Render(0), Compute(1), Blit(2).
        let frame = 30u64;
        let serial = 42u64;
        let heads = [0x1122_3344_5566_7788u64, 0xdead_beef_cafe_babeu64, 0u64];

        // 1. Produce `[vm-gpuprof-enc]` lines from `metal_gpu_profile::Window`.
        let clock = Clock::new(None, Calibration { cpu_ns: 0, gpu_ticks: 0, uptime_ns: 0 });
        let resolved = Resolved {
            gpu_start_ns: 1_000,
            gpu_end_ns: 10_000,
            encoders: vec![
                EncoderMeta { kind: GpuKind::Render, class: EncoderClass::Title, base: Some(0), head: heads[0], ..Default::default() },
                EncoderMeta { kind: GpuKind::Compute, class: EncoderClass::Title, base: Some(4), head: heads[1], ..Default::default() },
                EncoderMeta { kind: GpuKind::Blit, class: EncoderClass::Copy, base: Some(6), head: heads[2], ..Default::default() },
            ],
            samples: vec![1_000, 2_000, 2_000, 3_000, 4_000, 6_000, 7_000, 8_000],
            raw_encoders: 0,
        };
        let mut prof = GpuProfWindow::default();
        prof.add_frame();
        prof.add_from(&resolved, &clock, Some(Origin { serial, recording_frame: frame }));
        // The buffer recorded in `frame` completes later: a later frame's window prints it.
        let prof_lines: Vec<String> = prof
            .finish(frame + 1, 0)
            .into_iter()
            .filter(|l| l.starts_with("[vm-gpuprof-enc] "))
            .collect();
        assert_eq!(prof_lines.len(), 3);

        // 2. Produce `[vm-deps-pass]` lines from `CensusState` for the same frame.
        let mut census = CensusState::default();
        let cb_tok = 0xabcdu64;
        census.push_pass(RecordedPass {
            cb_token: cb_tok,
            cb: 0,
            ord: 0,
            kind: PassKind::Render,
            head: heads[0],
            access: PassAccess { tex_writes: vec![1], class: UnexactClass::Exact, ..Default::default() },
        });
        census.push_pass(RecordedPass {
            cb_token: cb_tok,
            cb: 0,
            ord: 1,
            kind: PassKind::Compute,
            head: heads[1],
            access: PassAccess { tex_reads: vec![1], class: UnexactClass::Exact, ..Default::default() },
        });
        census.push_pass(RecordedPass {
            cb_token: cb_tok,
            cb: 0,
            ord: 2,
            kind: PassKind::Blit,
            head: heads[2],
            access: PassAccess { tex_reads: vec![1], class: UnexactClass::Exact, ..Default::default() },
        });
        census.stamp_cb_serial(cb_tok, serial);
        let deps_lines: Vec<String> = census
            .finish_frame(frame, true, 30)
            .into_iter()
            .filter(|l| l.starts_with("[vm-deps-pass] "))
            .collect();
        assert_eq!(deps_lines.len(), 3);

        // 3. Extract (frame, cb, ord, kind, head) from both and assert 1:1 equality.
        let extract = |line: &str| -> (String, String, String, String, String) {
            let get = |k: &str| -> String {
                line.split_whitespace()
                    .find_map(|tok| tok.strip_prefix(k))
                    .unwrap_or("")
                    .to_string()
            };
            (get("rf="), get("cb="), get("ord="), get("kind="), get("head="))
        };
        for (p, d) in prof_lines.iter().zip(&deps_lines) {
            assert_eq!(extract(p), extract(d), "gpuprof={p}\ndeps={d}");
        }
    }

    #[test]
    fn part_c_hop_textures_are_the_conflicting_ones() {
        // Wave writes 1 and reads 2; next reads 1 and 3, writes 4: only 1 conflicts.
        assert_eq!(conflicting_textures(&[(1, true), (2, false)], &[(1, false), (3, false), (4, true)]), vec![1]);
        // Two reads of one texture: no texture conflicts.
        assert!(conflicting_textures(&[(2, false)], &[(2, false)]).is_empty());
        // Next writes what the wave reads.
        assert_eq!(conflicting_textures(&[(2, false), (2, false)], &[(2, true)]), vec![2]);
    }

    #[test]
    fn part_a_pass_dump_only_every_10th_3d_frame() {
        let mut census = CensusState::default();
        for f in 1..=30u64 {
            census.push_pass(make_pass(1, 0, PassKind::Render, 0x1, PassAccess { class: UnexactClass::Exact, ..Default::default() }));
            let lines = census.finish_frame(f, true, f);
            let pass_lines = lines.iter().filter(|l| l.starts_with("[vm-deps-pass] ")).count();
            if f % 10 == 0 {
                assert_eq!(pass_lines, 1, "expected pass dump on 3D frame {f}");
            } else {
                assert_eq!(pass_lines, 0, "unexpected pass dump on 3D frame {f}");
            }
        }
    }

    #[test]
    fn part_b_undefined_load_and_store_census() {
        let mut census = CensusState::default();
        let mb4 = 4 * 1024 * 1024u64;

        // Texture 100: Enhanced barrier LayoutBefore=UNDEFINED -> RT, then Load => undefined_first!
        census.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 100,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_COMMON,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        census.note_attachment_load(100, 0x1234, 0, 0, 0, AttAspect::Color, mb4, 0xabcd, 1920, 1080, 115, false);
        // Second Load on same texture is NOT first after UNDEFINED.
        census.note_attachment_load(100, 0x1234, 0, 0, 0, AttAspect::Color, mb4, 0xabcd, 1920, 1080, 115, false);
        // An already elided load counts in elided_now, not loads.
        census.note_attachment_load(100, 0x1234, 0, 0, 0, AttAspect::Color, mb4, 0xabcd, 1920, 1080, 115, true);

        // Store on texture 100, followed directly by LayoutBefore=UNDEFINED => undefined_next!
        census.note_attachment_store(100, 0x1234, 0, 0, 0, mb4, 0xabcd, 1920, 1080, 115);
        census.apply_barrier(BarrierEvent {
            op_index: 1,
            texture: 100,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_COMMON,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });

        // Store on texture 200, followed by a read, THEN LayoutBefore=UNDEFINED => NOT undefined_next!
        census.note_attachment_store(200, 0x2222, 0, 0, 0, mb4, 0xbeef, 1920, 1080, 70);
        census.note_texture_access(200);
        census.apply_barrier(BarrierEvent {
            op_index: 2,
            texture: 200,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_COMMON,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });

        // Discard on texture 300 -> Depth Load => undefined_first (depth=1).
        census.apply_barrier(BarrierEvent {
            op_index: 3,
            texture: 300,
            kind: BarrierKind::Discard,
            range: SubresourceRange::All,
            simultaneous: false,
        });
        census.note_attachment_load(300, 0x5678, 0, 0, 0, AttAspect::Depth, mb4, 0x9999, 1280, 720, 260, false);

        let lines = census.flush_lines();
        let load_line = lines.iter().find(|l| l.starts_with("[vm-att-load-census] ")).unwrap();
        let store_line = lines.iter().find(|l| l.starts_with("[vm-att-store-census] ")).unwrap();
        assert_eq!(
            load_line,
            "[vm-att-load-census] frames=0 loads=3 loads_mb=12.00 elided_now=1 elided_now_mb=4.00 undefined_first=2 undefined_first_mb=8.00 color=1 depth=1 stencil=0 first=0x1234:000000000000abcd:1920x1080 top=0x1234:000000000000abcd:1920x1080:RGBA16F:4.00:1.00,0x5678:0000000000009999:1280x720:D32S8:4.00:1.00"
        );
        assert_eq!(
            store_line,
            "[vm-att-store-census] frames=0 stores=2 stores_mb=8.00 undefined_next=1 undefined_next_mb=4.00 top=0x1234:000000000000abcd:1920x1080:RGBA16F:4.00:1.00"
        );
    }

    #[test]
    fn part_c_unexact_reasons_top10_heads_and_readonly_hops() {
        let mut census = CensusState::default();
        // 12 distinct heads, head 1..=12 with counts 1..=12; top 10 should be 12 down to 3.
        let mut unexact = Vec::new();
        for h in 1..=12u64 {
            let reason = if h % 2 == 0 { UnexactReason::HeapUnresolved } else { UnexactReason::RootNotTable };
            let class = match h % 3 {
                0 => UnexactClass::W,
                1 => UnexactClass::T,
                _ => UnexactClass::B,
            };
            for _ in 0..h {
                unexact.push((h, reason, class));
            }
        }
        census.note_list_dispatches(100, &unexact);

        // Texture 10 in read-only layout (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE).
        census.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 10,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_RENDER_TARGET,
                layout_after: LAYOUT_SHADER_RESOURCE,
                access_after: ACCESS_SHADER_RESOURCE,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        // Texture 20 in writable layout (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS).
        census.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 20,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_SHADER_RESOURCE,
                layout_after: LAYOUT_UNORDERED_ACCESS,
                access_after: ACCESS_UNORDERED_ACCESS,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });

        assert_eq!(census.note_hop(false, true, &[10]), HopKind::Readonly);
        assert_eq!(census.note_hop(false, true, &[10, 20]), HopKind::Real);
        assert_eq!(census.note_hop(true, false, &[]), HopKind::Unexact);
        assert_eq!(census.note_hop(false, false, &[]), HopKind::Real);

        let lines = census.flush_lines();
        let line = lines.iter().find(|l| l.starts_with("[vm-unexact-census] ")).unwrap();
        assert!(line.contains("dispatches=100 unexact=78 "), "{line}");
        assert!(line.contains("why=heap_unresolved:42,root_not_table:36 "), "{line}");
        assert!(line.contains("heads=000000000000000c:12,000000000000000b:11,"), "{line}");
        assert!(!line.contains("0000000000000002:2,"), "top-10 should exclude 11th head: {line}");
        assert!(line.contains("cls=T:22,B:26,W:30 "), "{line}");
        assert!(line.contains("heads_T=000000000000000a:10,"), "{line}");
        assert!(line.contains("heads_B=000000000000000b:11,"), "{line}");
        assert!(line.contains("heads_W=000000000000000c:12,"), "{line}");
        assert!(line.ends_with("hops=4 hops_readonly=1 hops_unexact=1 hops_real=2"), "{line}");
    }

    #[test]
    fn disabled_records_nothing_and_takes_no_lock() {
        assert!(!parse(None));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(parse(Some("1")));
        assert!(parse(Some("true")));
        assert!(parse(Some("ON")));

        // With VICTORY_METAL_DEPS_CENSUS unset in tests, enabled() is false and all entry points are no-ops.
        if !enabled() {
            apply_barrier(BarrierEvent {
                op_index: 0,
                texture: 1,
                kind: BarrierKind::Discard,
                range: SubresourceRange::All,
                simultaneous: false,
            });
            note_list_dispatches(5, &[(0x1, UnexactReason::HeapUnresolved, UnexactClass::T)]);
            note_attachment_load(1, 0x1, 0, 0, 0, AttAspect::Color, 1024, 0x1, 16, 16, 70, false);
            note_attachment_store(1, 0x1, 0, 0, 0, 1024, 0x1, 16, 16, 70);
            note_hop(true, false, &[]);
            push_pass(make_pass(1, 0, PassKind::Compute, 0x1, PassAccess::default()));
            on_cb_committed(1, 2);
            on_present_end(30, true, 30);
            flush();
            assert!(STATE.get().is_none(), "disabled census must never initialize or lock STATE");
        }
    }

    #[test]
    fn p1_1_part_a_render_shader_srv_bounds_compute_and_unexact_render_counts() {
        // Compute writes texture T (id=42); render pass samples T as a shader SRV (NOT an attachment).
        let mut census = CensusState::default();
        let compute_pass = make_pass(
            1,
            0,
            PassKind::Compute,
            0xc1,
            PassAccess { tex_writes: vec![42], class: UnexactClass::Exact, ..Default::default() },
        );
        let mut render_access = PassAccess { tex_writes: vec![99], class: UnexactClass::Exact, ..Default::default() };
        let draw_textures = DrawCensusTextures { textures: vec![(42, false)], class: UnexactClass::Exact };
        draw_textures.apply_to_pass(&mut render_access, |tex| census.note_texture_access(tex));
        let render_pass = make_pass(1, 1, PassKind::Render, 0x20, render_access);

        // A third render pass with unexact shader heap slots must mark class=W and increment render_unexact.
        let mut unexact_render_access = PassAccess { tex_writes: vec![100], class: UnexactClass::Exact, ..Default::default() };
        let unexact_draw = DrawCensusTextures { textures: vec![], class: UnexactClass::W };
        unexact_draw.apply_to_pass(&mut unexact_render_access, |tex| census.note_texture_access(tex));
        let unexact_render = make_pass(1, 2, PassKind::Render, 0x21, unexact_render_access);

        census.push_pass(compute_pass);
        census.push_pass(render_pass);
        census.push_pass(unexact_render);

        let windows = compute_frame_windows(&census.frame_passes);
        // Compute (idx 0) hi is bounded at idx 1 by Tex conflict, NOT free_hi!
        assert_eq!(windows[0].hi, 1);
        assert_eq!(windows[0].hi_why, ConflictWhy::Tex);
        assert!(!windows[0].free_hi);
        // Render (idx 1) lo is bounded by idx 0 (Tex) and hi is bounded by idx 2 (Unexact).
        assert_eq!(windows[1].lo, 0);
        assert_eq!(windows[1].lo_why, ConflictWhy::Tex);
        assert_eq!(windows[1].hi, 2);
        assert_eq!(windows[1].hi_why, ConflictWhy::Unexact);
        // Unexact render (idx 2) conflicts with idx 1 as Unexact.
        assert!(!census.frame_passes[2].access.is_exact());
        assert_eq!(windows[2].lo, 1);
        assert_eq!(windows[2].lo_why, ConflictWhy::Unexact);

        let mut counts = DepsWindowCounts::default();
        counts.add_frame(&census.frame_passes, &windows);
        assert_eq!(counts.compute_free_hi, 0);
        assert_eq!(counts.compute_free_both, 0);
        assert_eq!(counts.render_unexact, 1);
    }

    #[test]
    fn p1_1_part_b_render_srv_consumes_pending_store_before_undefined_barrier() {
        // Render pass 1 stores texture T (id=77); render pass 2 samples T via shader SRV;
        // subsequent barrier transitions T from LAYOUT_UNDEFINED -> must NOT count as undefined_next!
        let mut census = CensusState::default();
        census.note_attachment_store(77, 0x77, 0, 0, 0, 1024 * 1024, 0x1, 512, 512, 70);

        let mut pass2_access = PassAccess { tex_writes: vec![88], class: UnexactClass::Exact, ..Default::default() };
        let draw_srv = DrawCensusTextures { textures: vec![(77, false)], class: UnexactClass::Exact };
        draw_srv.apply_to_pass(&mut pass2_access, |tex| census.note_texture_access(tex));
        census.push_pass(make_pass(1, 1, PassKind::Render, 0x22, pass2_access));

        census.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 77,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_COMMON,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });

        assert_eq!(census.att_store.stores, 1);
        assert_eq!(census.att_store.undefined_next, 0);
        assert_eq!(census.att_store.undefined_next_bytes, 0);
    }

    #[test]
    fn p2_3_unexact_helper_pass_bounds_neighbors_with_unexact() {
        // Disjoint exact compute pass (tex 1) -> unexact helper pass (Rt/Resolve/Upscale) -> disjoint exact render pass (tex 2).
        // Without the helper pass, compute would have free_hi=true across the render pass; with it, hi stops at the helper with Unexact.
        let passes = vec![
            make_pass(1, 0, PassKind::Compute, 0xc1, PassAccess { tex_writes: vec![1], class: UnexactClass::Exact, ..Default::default() }),
            make_pass(1, 1, PassKind::Accel, 0, PassAccess { class: UnexactClass::W, ..Default::default() }),
            make_pass(1, 2, PassKind::Render, 0x20, PassAccess { tex_writes: vec![2], class: UnexactClass::Exact, ..Default::default() }),
        ];
        let windows = compute_frame_windows(&passes);
        assert_eq!(windows[0].hi, 1);
        assert_eq!(windows[0].hi_why, ConflictWhy::Unexact);
        assert!(!windows[0].free_hi);
        assert_eq!(windows[2].lo, 1);
        assert_eq!(windows[2].lo_why, ConflictWhy::Unexact);
    }

    #[test]
    fn e13b_unexact_class_t_b_w_and_worst_per_pass() {
        use crate::backend::metal_ccs_summary::{AccessSummary, BindingAccess, TableBinding};

        let mut t_sum = AccessSummary::default();
        t_sum.unnamed_image_read = true;
        t_sum.bindings.push((TableBinding { slot: 0, offset: 32 }, BindingAccess::Read));
        let (cls_t, bindings_t) = classify_access_summary(&t_sum, Some(1));
        assert_eq!(cls_t, UnexactClass::T);
        assert_eq!(bindings_t, vec![(TableBinding { slot: 0, offset: 32 }, false)]);

        let mut b_sum = t_sum.clone();
        b_sum.unnamed_buffer = true;
        assert_eq!(classify_access_summary(&b_sum, None).0, UnexactClass::B);

        let mut w_sum = b_sum.clone();
        w_sum.unnamed_image_write = true;
        assert_eq!(classify_access_summary(&w_sum, None).0, UnexactClass::W);

        // Ordering: W > B > T > Exact.
        assert_eq!(UnexactClass::Exact.max(UnexactClass::T), UnexactClass::T);
        assert_eq!(UnexactClass::T.max(UnexactClass::B), UnexactClass::B);
        assert_eq!(UnexactClass::B.max(UnexactClass::W), UnexactClass::W);
    }

    #[test]
    fn e13b_state_rule_second_window_rt_readable_mixed_simultaneous_and_b_w() {
        let mut census = CensusState::default();

        // Texture 100 enters LAYOUT_RENDER_TARGET (proven strictly non-readable).
        census.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 100,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_RENDER_TARGET,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        // Pass 0 (Render, Exact): writes RT 100.
        census.push_pass(RecordedPass {
            cb_token: 0,
            cb: 10,
            ord: 0,
            kind: PassKind::Render,
            head: 0x1,
            access: PassAccess { tex_writes: vec![100], class: UnexactClass::Exact, ..Default::default() },
        });
        // Pass 1 (Compute, class T): runs while RT 100 is still in LAYOUT_RENDER_TARGET.
        // No conflict with Pass 0 under state rule -> free2_lo=true across Render Pass 0!
        census.push_pass(RecordedPass {
            cb_token: 0,
            cb: 10,
            ord: 1,
            kind: PassKind::Compute,
            head: 0x2,
            access: PassAccess { class: UnexactClass::T, ..Default::default() },
        });
        // Transition texture 100 to LAYOUT_SHADER_RESOURCE (readable!).
        census.apply_barrier(BarrierEvent {
            op_index: 1,
            texture: 100,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_RENDER_TARGET,
                layout_after: LAYOUT_SHADER_RESOURCE,
                access_after: ACCESS_SHADER_RESOURCE,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        // Pass 2 (Compute, class T): now texture 100 IS readable -> conflicts with Pass 0 (tex)!
        census.push_pass(RecordedPass {
            cb_token: 0,
            cb: 11,
            ord: 0,
            kind: PassKind::Compute,
            head: 0x3,
            access: PassAccess { class: UnexactClass::T, ..Default::default() },
        });
        // Pass 3 (Compute, class B): conflicts with every neighbor (unexact)!
        census.push_pass(RecordedPass {
            cb_token: 0,
            cb: 11,
            ord: 1,
            kind: PassKind::Compute,
            head: 0x4,
            access: PassAccess { class: UnexactClass::B, ..Default::default() },
        });

        let wins = compute_frame_windows(&census.frame_passes);
        // Pass 1 (T while 100 in RENDER_TARGET):
        //   E13 first window: lo_idx=0 (Unexact), hi_idx=2 (Unexact), free_lo=false
        //   E13b second window: lo2_idx=-1 (None! no conflict with Pass 0!), hi2_idx=3 (Unexact with B), free2_lo=true!
        assert_eq!(wins[1].lo_idx, 0);
        assert_eq!(wins[1].lo_cb, 10);
        assert_eq!(wins[1].lo_why, ConflictWhy::Unexact);
        assert_eq!(wins[1].lo2_idx, -1);
        assert_eq!(wins[1].lo2_why, ConflictWhy::None);
        assert!(wins[1].free2_lo);
        assert_eq!(wins[1].hi2_idx, 3);
        assert_eq!(wins[1].hi2_why, ConflictWhy::Unexact);

        // Pass 2 (T after 100 moved to SHADER_RESOURCE):
        //   lo2_idx=0 (Tex conflict with Pass 0!), hi2_idx=3 (Unexact with B).
        assert_eq!(wins[2].lo2_idx, 0);
        assert_eq!(wins[2].lo2_why, ConflictWhy::Tex);
        assert!(!wins[2].free2_lo);
        assert_eq!(wins[2].hi2_idx, 3);
        assert_eq!(wins[2].hi2_why, ConflictWhy::Unexact);

        // Pass 3 (class B): conflicts with Pass 2 (Unexact) in both windows.
        assert_eq!(wins[3].lo_idx, 2);
        assert_eq!(wins[3].lo2_idx, 2);
        assert_eq!(wins[3].lo2_why, ConflictWhy::Unexact);

        // Check [vm-deps-pass] formatting includes idx, lo_idx, hi_idx, lo_cb, hi_cb, cls, lo2_*, hi2_*.
        let line1 = format_pass_line(10, 1, &census.frame_passes[1], &wins[1]);
        assert!(line1.contains("idx=1 cb=10 ord=1 "), "{line1}");
        assert!(line1.contains("lo_idx=0 hi_idx=2 lo_cb=10 hi_cb=11 "), "{line1}");
        assert!(line1.contains("cls=T lo2_idx=-1 hi2_idx=3 lo2_why=none hi2_why=unexact"), "{line1}");

        // Check [vm-deps2] summary line.
        let mut deps2 = Deps2WindowCounts::default();
        deps2.add_frame(&census.frame_passes, &wins);
        assert_eq!(
            deps2.format_line(),
            "[vm-deps2] frames=1 compute=3 compute_T=2 compute_B=1 compute_W=0 compute_free2_lo=1 compute_free2_hi=0 render_T=0 render_B=0 render_W=0 compute_free2_both=0"
        );

        // Cautious cases: mixed (subresource barrier), simultaneous, and no-barrier texture MUST conflict!
        let mut cautious = CensusState::default();
        // Texture 200: mixed via partial subresource barrier, then whole RT -> stays mixed -> conflicts!
        cautious.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 200,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_RENDER_TARGET,
                sync_after: 0,
            },
            range: SubresourceRange::Region {
                first_mip: 0,
                mip_count: 1,
                first_slice: 0,
                slice_count: 1,
                first_plane: 0,
                plane_count: 1,
            },
            simultaneous: false,
        });
        cautious.apply_barrier(BarrierEvent {
            op_index: 1,
            texture: 200,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_RENDER_TARGET,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        // Texture 300: ALLOW_SIMULTANEOUS_ACCESS in LAYOUT_RENDER_TARGET -> conflicts!
        cautious.apply_barrier(BarrierEvent {
            op_index: 2,
            texture: 300,
            kind: BarrierKind::Enhanced {
                layout_before: LAYOUT_UNDEFINED,
                layout_after: LAYOUT_RENDER_TARGET,
                access_after: ACCESS_RENDER_TARGET,
                sync_after: 0,
            },
            range: SubresourceRange::All,
            simultaneous: true,
        });
        // Texture 400: never saw any barrier -> conflicts!
        for (i, tex) in [200u64, 300, 400].into_iter().enumerate() {
            cautious.push_pass(RecordedPass {
                cb_token: 0,
                cb: 1,
                ord: (i * 2) as u32,
                kind: PassKind::Render,
                head: 0x10,
                access: PassAccess { tex_writes: vec![tex], class: UnexactClass::Exact, ..Default::default() },
            });
            cautious.push_pass(RecordedPass {
                cb_token: 0,
                cb: 1,
                ord: (i * 2 + 1) as u32,
                kind: PassKind::Compute,
                head: 0x20,
                access: PassAccess { class: UnexactClass::T, ..Default::default() },
            });
        }
        let cwins = compute_frame_windows(&cautious.frame_passes);
        assert_eq!(cwins[1].lo2_idx, 0, "mixed texture must conflict");
        assert_eq!(cwins[1].lo2_why, ConflictWhy::Tex);
        assert_eq!(cwins[3].lo2_idx, 2, "simultaneous texture must conflict");
        assert_eq!(cwins[3].lo2_why, ConflictWhy::Tex);
        assert_eq!(cwins[5].lo2_idx, 4, "never-barriered texture must conflict");
        assert_eq!(cwins[5].lo2_why, ConflictWhy::Tex);
    }

    fn enhanced(texture: u64, layout_before: u32, layout_after: u32, access_after: u32) -> BarrierEvent {
        BarrierEvent {
            op_index: 0,
            texture,
            kind: BarrierKind::Enhanced { layout_before, layout_after, access_after, sync_after: 0 },
            range: SubresourceRange::All,
            simultaneous: false,
        }
    }

    fn writer_then_t(census: &mut CensusState, texture: u64) {
        census.push_pass(make_pass(1, 0, PassKind::Compute, 0x1, PassAccess { tex_writes: vec![texture], ..Default::default() }));
        census.push_pass(make_pass(1, 1, PassKind::Compute, 0x2, PassAccess { class: UnexactClass::T, ..Default::default() }));
    }

    #[test]
    fn e13b_uav_layout_is_readable_by_unnamed_image_reads() {
        // An unnamed MIMG load may go through a UAV descriptor: a texture in a UAV layout
        // (enhanced or legacy) is readable, so a writer of it bounds the class-T pass.
        let mut census = CensusState::default();
        census.apply_barrier(enhanced(500, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS));
        writer_then_t(&mut census, 500);
        let wins = compute_frame_windows(&census.frame_passes);
        assert_eq!((wins[1].lo2_idx, wins[1].lo2_why), (0, ConflictWhy::Tex), "UAV layout must count as readable");

        let mut legacy = CensusState::default();
        legacy.apply_barrier(BarrierEvent {
            op_index: 0,
            texture: 501,
            kind: BarrierKind::Legacy { state_after: contract::UNORDERED_ACCESS, whole: true },
            range: SubresourceRange::All,
            simultaneous: false,
        });
        writer_then_t(&mut legacy, 501);
        let wins = compute_frame_windows(&legacy.frame_passes);
        assert_eq!((wins[1].lo2_idx, wins[1].lo2_why), (0, ConflictWhy::Tex), "legacy UAV state must count as readable");

        // RENDER_TARGET stays strictly non-readable: no conflict.
        let mut rt = CensusState::default();
        rt.apply_barrier(enhanced(502, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET));
        writer_then_t(&mut rt, 502);
        assert_eq!(compute_frame_windows(&rt.frame_passes)[1].lo2_idx, -1);
    }

    #[test]
    fn e13b_barrier_inside_t_pass_span_makes_texture_readable() {
        // The T pass is pushed with the state at its first op. A barrier between its ops that
        // moves texture 600 from RENDER_TARGET to SHADER_RESOURCE lets a later op of the pass
        // read it: the earlier writer of 600 must bound the pass.
        for (inside, lo2) in [(true, 0), (false, -1)] {
            let mut census = CensusState::default();
            census.apply_barrier(enhanced(600, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET));
            census.close_span();
            writer_then_t(&mut census, 600);
            census.apply_barrier_in_span(
                enhanced(600, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE),
                inside,
            );
            census.close_span();
            let wins = compute_frame_windows(&census.frame_passes);
            assert_eq!(wins[1].lo2_idx, lo2, "inside={inside}");
        }

        // A closed span is not reopened by a later barrier.
        let mut census = CensusState::default();
        census.apply_barrier(enhanced(601, LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET));
        writer_then_t(&mut census, 601);
        census.close_span();
        census.apply_barrier_in_span(enhanced(601, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE), true);
        assert_eq!(compute_frame_windows(&census.frame_passes)[1].lo2_idx, -1);
    }

    #[test]
    fn p2_4_shader_unexact_reason_is_cached_once() {
        let shader = crate::pipeline::shader_for_test("compute", b"not-a-valid-container");
        let calls = std::cell::Cell::new(0usize);
        let first = shader.cached_heap_unexact_reason(|| {
            calls.set(calls.get() + 1);
            UnexactReason::HeapUnresolved
        });
        let second = shader.cached_heap_unexact_reason(|| {
            calls.set(calls.get() + 1);
            UnexactReason::Other
        });
        assert_eq!(first, UnexactReason::HeapUnresolved);
        assert_eq!(second, UnexactReason::HeapUnresolved);
        assert_eq!(calls.get(), 1);
    }
}
