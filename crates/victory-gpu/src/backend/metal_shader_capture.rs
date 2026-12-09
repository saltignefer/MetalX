//! W12-314: Opt-in Top-30 Shader Capture module for standalone native macOS replay
//! and bit-exact verification (`native/victorymetal/tools/shader_replay.mm`).
//!
//! Zero steady-state overhead when unset: [`enabled`] checks a single cached
//! [`OnceLock<bool>`] (one atomic load, branch-predicted never-taken).
//!
//! Opt-in runtime-only environment variables (registered in `RUNTIME_ONLY_LEVERS`):
//! - `VICTORY_METAL_SHADER_CAPTURE_HASHES`: comma-separated shader hashes/prefixes
//!   (e.g. `a53a7977fe762268,0a5ecfee`), or `top` / `*` (optionally `top:N` / `*:N`,
//!   default cap 30 distinct hashes). Empty/unset = disabled.
//! - `VICTORY_METAL_SHADER_CAPTURE_FRAME`: target 3D frame index (`u64`, default `120`).
//! - `VICTORY_METAL_SHADER_CAPTURE_DIR`: output directory for self-contained bundles
//!   (default `./shader-captures`).
//! - `VICTORY_METAL_SHADER_CAPTURE_MAX_MB`: per-capture memory budget in MiB
//!   (`u64`, default `64`).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const ENV_HASHES: &str = "VICTORY_METAL_SHADER_CAPTURE_HASHES";
pub const ENV_FRAME: &str = "VICTORY_METAL_SHADER_CAPTURE_FRAME";
pub const ENV_DIR: &str = "VICTORY_METAL_SHADER_CAPTURE_DIR";
pub const ENV_MAX_MB: &str = "VICTORY_METAL_SHADER_CAPTURE_MAX_MB";

#[cfg(test)]
pub const ALL_ENV_VARS: [&str; 4] = [ENV_HASHES, ENV_FRAME, ENV_DIR, ENV_MAX_MB];

pub const DEFAULT_FRAME: u64 = 120;
pub const DEFAULT_MAX_MB: u64 = 64;
pub const DEFAULT_WILDCARD_CAP: usize = 30;
pub const DEFAULT_DIR: &str = "shader-captures";

/// UAVs up to this size store full golden bytes; larger UAVs store sparse changed 4 KiB pages.
pub const SPARSE_THRESHOLD_BYTES: usize = 256 * 1024;
/// Page size for sparse golden diffs.
pub const SPARSE_PAGE_BYTES: usize = 4096;

/// Manifest schema version understood by `native/victorymetal/tools/shader_replay.mm`.
/// Version 2 (#5906 V5) adds the `pair` object and buffers' `typed_prefix_bytes`.
pub const MANIFEST_VERSION: u32 = 2;

static ENABLED: OnceLock<bool> = OnceLock::new();
static CONFIG: OnceLock<Option<CaptureConfig>> = OnceLock::new();
static STATE: OnceLock<Mutex<CaptureTracker>> = OnceLock::new();
static DISPATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// Which shaders to capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HashFilter {
    /// Capture up to `cap` distinct shader hashes (from `top`, `*`, `top:N`, `*:N`).
    Wildcard { cap: usize },
    /// Capture shaders matching any of these lowercase hex hashes or prefixes.
    ExactOrPrefix(Vec<String>),
}

impl HashFilter {
    pub fn matches(&self, hash: &str) -> bool {
        let lower = hash.to_ascii_lowercase();
        match self {
            Self::Wildcard { .. } => !lower.is_empty(),
            Self::ExactOrPrefix(list) => list.iter().any(|pat| lower.starts_with(pat)),
        }
    }
}

/// Parsed capture configuration from environment variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureConfig {
    pub filter: HashFilter,
    pub target_frame: u64,
    pub output_dir: PathBuf,
    pub max_bytes: u64,
}

/// Parse capture configuration from raw env string values (pure, unit-testable).
pub fn parse_config(
    hashes_val: Option<&str>,
    frame_val: Option<&str>,
    dir_val: Option<&str>,
    max_mb_val: Option<&str>,
) -> Option<CaptureConfig> {
    let raw_hashes = hashes_val.map(str::trim).filter(|s| !s.is_empty())?;
    let filter = parse_hash_filter(raw_hashes)?;
    let target_frame = frame_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_FRAME);
    let output_dir = dir_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_DIR));
    let max_mb = max_mb_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MAX_MB)
        .max(1);
    Some(CaptureConfig {
        filter,
        target_frame,
        output_dir,
        max_bytes: max_mb.saturating_mul(1024 * 1024),
    })
}

fn parse_hash_filter(raw: &str) -> Option<HashFilter> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "0" || lower == "off" || lower == "none" {
        return None;
    }
    if lower == "*" || lower == "top" {
        return Some(HashFilter::Wildcard { cap: DEFAULT_WILDCARD_CAP });
    }
    if let Some(rest) = lower.strip_prefix("top:").or_else(|| lower.strip_prefix("*:")) {
        let cap = rest.trim().parse::<usize>().ok().filter(|&n| n > 0)?;
        return Some(HashFilter::Wildcard { cap });
    }
    let mut items = Vec::new();
    for part in lower.split(',') {
        let token = part.trim().trim_start_matches("0x");
        if token.is_empty() {
            continue;
        }
        if !token.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        if !items.iter().any(|existing| existing == token) {
            items.push(token.to_owned());
        }
    }
    if items.is_empty() {
        None
    } else {
        Some(HashFilter::ExactOrPrefix(items))
    }
}

use super::out_policy::ensure_outside_repo;

/// Parse capture configuration and enforce that `output_dir` lies outside the repository.
fn resolve_config(
    hashes_val: Option<&str>,
    frame_val: Option<&str>,
    dir_val: Option<&str>,
    max_mb_val: Option<&str>,
) -> Option<CaptureConfig> {
    let cfg = parse_config(hashes_val, frame_val, dir_val, max_mb_val)?;
    if let Err(error) = ensure_outside_repo(&cfg.output_dir) {
        tracing::warn!(
            %error,
            dir = %cfg.output_dir.display(),
            "Metal shader capture directory refused (must be outside repo)"
        );
        return None;
    }
    Some(cfg)
}

fn config() -> Option<&'static CaptureConfig> {
    CONFIG
        .get_or_init(|| {
            let h = std::env::var(ENV_HASHES).ok();
            let f = std::env::var(ENV_FRAME).ok();
            let d = std::env::var(ENV_DIR).ok();
            let m = std::env::var(ENV_MAX_MB).ok();
            let parsed = resolve_config(h.as_deref(), f.as_deref(), d.as_deref(), m.as_deref());
            if let Some(ref cfg) = parsed {
                tracing::info!(
                    target_frame = cfg.target_frame,
                    dir = %cfg.output_dir.display(),
                    max_mb = cfg.max_bytes / (1024 * 1024),
                    filter = ?cfg.filter,
                    "Metal shader capture armed"
                );
            }
            parsed
        })
        .as_ref()
}

/// Single `OnceLock<bool>` fast-path guard. Returns `false` with zero allocation
/// or locking overhead when shader capture is not configured.
#[inline]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| config().is_some())
}

#[derive(Default)]
struct CaptureTracker {
    captured_hashes: HashSet<String>,
    in_flight_hashes: HashSet<String>,
    exhausted: bool,
}

impl CaptureTracker {
    fn wants(&self, cfg: &CaptureConfig, hash: &str, frame_3d: u64) -> bool {
        if self.exhausted || frame_3d < cfg.target_frame {
            return false;
        }
        let lower = hash.to_ascii_lowercase();
        if self.captured_hashes.contains(&lower) || self.in_flight_hashes.contains(&lower) {
            return false;
        }
        cfg.filter.matches(&lower)
    }

    /// Reserve `hash` as in-flight without marking it permanently captured until publish succeeds.
    fn begin_capture(&mut self, cfg: &CaptureConfig, hash: &str, frame_3d: u64) -> Option<u64> {
        if !self.wants(cfg, hash, frame_3d) {
            return None;
        }
        let lower = hash.to_ascii_lowercase();
        self.in_flight_hashes.insert(lower);
        Some(DISPATCH_SEQ.fetch_add(1, Ordering::Relaxed))
    }

    /// Complete an in-flight capture. Marks `hash` captured (and updates `exhausted`) only on success.
    fn finish_capture(&mut self, cfg: &CaptureConfig, hash: &str, succeeded: bool) {
        let lower = hash.to_ascii_lowercase();
        self.in_flight_hashes.remove(&lower);
        if !succeeded {
            return;
        }
        self.captured_hashes.insert(lower);
        match &cfg.filter {
            HashFilter::Wildcard { cap } => {
                if self.captured_hashes.len() >= *cap {
                    self.exhausted = true;
                }
            }
            HashFilter::ExactOrPrefix(patterns) => {
                if patterns
                    .iter()
                    .all(|pat| self.captured_hashes.iter().any(|h| h.starts_with(pat)))
                {
                    self.exhausted = true;
                }
            }
        }
    }
}

#[cfg(windows)]
struct CaptureClaim {
    cfg: &'static CaptureConfig,
    hash: String,
    finished: AtomicBool,
}

#[cfg(windows)]
impl CaptureClaim {
    fn begin(cfg: &'static CaptureConfig, hash: &str, frame_3d: u64) -> Option<(Self, u64)> {
        let seq = {
            let mut guard = tracker().lock().unwrap_or_else(|e| e.into_inner());
            guard.begin_capture(cfg, hash, frame_3d)?
        };
        Some((
            Self {
                cfg,
                hash: hash.to_owned(),
                finished: AtomicBool::new(false),
            },
            seq,
        ))
    }

    fn mark_succeeded(&self) {
        if !self.finished.swap(true, Ordering::AcqRel) {
            let mut guard = tracker().lock().unwrap_or_else(|e| e.into_inner());
            guard.finish_capture(self.cfg, &self.hash, true);
        }
    }
}

#[cfg(windows)]
impl Drop for CaptureClaim {
    fn drop(&mut self) {
        if !self.finished.swap(true, Ordering::AcqRel) {
            let mut guard = tracker().lock().unwrap_or_else(|e| e.into_inner());
            guard.finish_capture(self.cfg, &self.hash, false);
        }
    }
}

fn tracker() -> &'static Mutex<CaptureTracker> {
    STATE.get_or_init(|| Mutex::new(CaptureTracker::default()))
}

/// Per-capture memory budget tracker enforcing `VICTORY_METAL_SHADER_CAPTURE_MAX_MB`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureBudget {
    cap: u64,
    used: u64,
    truncated: bool,
}

impl CaptureBudget {
    pub fn new(cap_bytes: u64) -> Self {
        Self { cap: cap_bytes, used: 0, truncated: false }
    }

    pub fn try_reserve(&mut self, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        match self.used.checked_add(bytes) {
            Some(next) if next <= self.cap => {
                self.used = next;
                true
            }
            _ => {
                self.truncated = true;
                false
            }
        }
    }

    /// Reserve up to `wanted` bytes. When `wanted` fits within remaining budget, reserves all
    /// `wanted` bytes without alignment truncation; only clamps down to a multiple of `align`
    /// and sets `truncated` when remaining budget is strictly less than `wanted`.
    #[cfg(test)]
    pub fn reserve_up_to(&mut self, wanted: u64, align: u64) -> u64 {
        if wanted == 0 {
            return 0;
        }
        let remaining = self.cap.saturating_sub(self.used);
        if wanted <= remaining {
            self.used += wanted;
            return wanted;
        }
        let align = align.max(1);
        let take = (remaining / align) * align;
        self.truncated = true;
        self.used += take;
        take
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    pub fn truncated(&self) -> bool {
        self.truncated
    }
}

// ============================================================================
// Sparse 4 KiB page diff / reconstruction for large UAV golden outputs
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparsePage {
    pub offset: u64,
    pub len: u32,
    pub file_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseResourcePages {
    pub total_bytes: u64,
    pub page_size: u32,
    pub pages: Vec<SparsePage>,
}

/// Diff `pre` and `post` in 4 KiB pages. Returns `(SparseResourcePages, concatenated_changed_bytes)`.
pub fn compute_sparse_diff(pre: &[u8], post: &[u8]) -> (SparseResourcePages, Vec<u8>) {
    let total = post.len();
    let mut pages = Vec::new();
    let mut data = Vec::new();
    let mut offset = 0usize;
    while offset < total {
        let end = (offset + SPARSE_PAGE_BYTES).min(total);
        let post_page = &post[offset..end];
        let changed = match pre.get(offset..end) {
            Some(pre_page) => pre_page != post_page,
            None => true,
        };
        if changed {
            let file_offset = data.len() as u64;
            data.extend_from_slice(post_page);
            pages.push(SparsePage {
                offset: offset as u64,
                len: (end - offset) as u32,
                file_offset,
            });
        }
        offset = end;
    }
    (
        SparseResourcePages {
            total_bytes: total as u64,
            page_size: SPARSE_PAGE_BYTES as u32,
            pages,
        },
        data,
    )
}

/// Reconstruct full post-dispatch bytes from `pre`, `sparse` descriptor, and `diff_bytes`.
#[cfg(test)]
pub fn reconstruct_from_sparse(
    pre: &[u8],
    sparse: &SparseResourcePages,
    diff_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let total = usize::try_from(sparse.total_bytes).map_err(|_| "total_bytes overflow".to_owned())?;
    let mut out = vec![0u8; total];
    let copy_len = pre.len().min(total);
    out[..copy_len].copy_from_slice(&pre[..copy_len]);
    for page in &sparse.pages {
        let dst_off = usize::try_from(page.offset).map_err(|_| "page offset overflow".to_owned())?;
        let src_off = usize::try_from(page.file_offset).map_err(|_| "file_offset overflow".to_owned())?;
        let len = page.len as usize;
        let dst = out
            .get_mut(dst_off..dst_off.checked_add(len).ok_or("dst overflow")?)
            .ok_or("sparse page out of destination bounds")?;
        let src = diff_bytes
            .get(src_off..src_off.checked_add(len).ok_or("src overflow")?)
            .ok_or("sparse page out of diff data bounds")?;
        dst.copy_from_slice(src);
    }
    Ok(out)
}

// ============================================================================
// Capture Manifest & Golden Pages Schema (Zero-Dependency Deterministic JSON)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopLevelEntry {
    pub kind: String,
    pub space: u32,
    pub slot: u32,
    pub offset: u32,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferBinding {
    pub id: u32,
    pub binding_kind: String, // "heap_slot" | "root_descriptor" | "one_view_table" | "const_window" | "slot_strides"
    pub heap_slot: Option<u32>,
    pub top_offset: Option<u32>,
    pub original_gpu_va: u64,
    pub meta_lo: u32,
    pub meta_hi: u32,
    pub size_bytes: u64,
    pub is_uav: bool,
    pub element_hint: String, // "u32" | "f32" | "raw"
    pub typed_pixel_format: Option<u32>,
    /// Bytes before the view's first element that the file and golden also hold
    /// ([`typed_skip_prefix`]); `size_bytes` counts from the first element.
    pub typed_prefix_bytes: u64,
    pub file: String,
    pub golden_file: Option<String>,
    pub golden_mode: String, // "none" | "full" | "sparse_pages"
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureBinding {
    pub id: u32,
    pub heap_slot: Option<u32>,
    pub top_offset: Option<u32>,
    pub original_resource_id: u64,
    pub backing_texture_type: u32,
    pub backing_mip_count: u32,
    pub backing_array_length: u32,
    pub alloc_first_mip: u32,
    pub texture_type: u32,
    pub pixel_format: u32,
    pub view_pixel_format: u32,
    pub view_texture_type: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mipmap_level_count: u32,
    pub array_length: u32,
    pub sample_count: u32,
    pub usage: u32,
    pub view_first_mip: u16,
    pub view_mip_count: u16,
    pub view_first_slice: u16,
    pub view_slice_count: u16,
    pub view_swizzle: [u8; 4],
    pub meta_lo: u32,
    pub meta_hi: u32,
    pub is_uav: bool,
    pub element_hint: String, // "f32" | "f16" | "raw"
    pub bytes_per_row: u32,
    pub bytes_per_image: u32,
    pub captured_mips: u32,
    pub captured_slices: u32,
    pub file: String,
    pub golden_file: Option<String>,
    pub golden_mode: String, // "none" | "full" | "sparse_pages"
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerBinding {
    pub id: u32,
    pub binding_kind: String, // "sampler_heap" | "static_table"
    pub slot: u32,
    pub top_offset: Option<u32>,
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mip_filter: u32,
    pub s_address_mode: u32,
    pub t_address_mode: u32,
    pub r_address_mode: u32,
    pub border_color: u32,
    pub compare_function: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub max_anisotropy: u32,
    pub lod_bias: f32,
}

// ============================================================================
// #5906 V5: the MSC / Direct MSL artifact pair of a compute program
// ============================================================================

/// Bundle files of the pair. The executed side's file is also the manifest's `shader_file`.
pub const PAIR_BASELINE_FILE: &str = "pair/baseline.metallib";
pub const PAIR_CANDIDATE_AIR_FILE: &str = "pair/candidate.dmsl.metallib";
pub const PAIR_CANDIDATE_SOURCE_FILE: &str = "pair/candidate.metal";

/// Why a captured compute program has no MSC / Direct MSL pair (`pair.no_pair_reason`).
/// `shader_replay --suite` gives such a bundle `INCONCLUSIVE no-pair`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoPair {
    /// Direct MSL does not take the program: `VICTORY_SHADER_DIRECT_MSL` is off, or `rt_only`
    /// and the program has no ray query.
    DirectOff,
    /// The printer refused the program, or its source is past the live limit and has no
    /// `.dmsl.metallib` (`metal_direct_msl::source` logs the reason once per program).
    PrinterRefused,
    /// Metal compiled neither the library nor the pipeline: the program kept MSC's pipeline.
    CandidateMetalFailed,
}

impl NoPair {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::DirectOff => "direct-msl-off",
            Self::PrinterRefused => "printer-refused",
            Self::CandidateMetalFailed => "candidate-metal-failed",
        }
    }
}

/// The `MTLCompileOptions` the runtime gives `newLibraryWithSource` for a direct MSL source
/// (`winemetal_unix.c` `_MTLDevice_newLibraryWithSource`): only `languageVersion`, 3.2 on
/// macOS 15 and later, 3.1 before. `fastMathEnabled`, `mathMode` and the preprocessor macros
/// stay Metal's defaults (the source asks for its math mode by pragma).
/// `language_version` is `None` when the OS version is unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceCompileOptions {
    pub language_version: Option<(u8, u8)>,
}

impl SourceCompileOptions {
    /// The options of a runtime source compile on macOS `os_major` (`None`: unknown).
    pub(crate) fn runtime(os_major: Option<u64>) -> Self {
        Self { language_version: os_major.map(|major| if major >= 15 { (3, 2) } else { (3, 1) }) }
    }

    fn to_manifest(self) -> CompileOptionsManifest {
        CompileOptionsManifest {
            language_version: self
                .language_version
                .map_or_else(|| "unknown".to_owned(), |(major, minor)| format!("{major}.{minor}")),
            fast_math_enabled: "default".to_owned(),
            math_mode: "default".to_owned(),
            preprocessor_macros: Vec::new(),
        }
    }
}

/// One side's artifact, as the runtime loaded it (or would load it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PairArtifact {
    /// MSC's metallib (`Converted::metallib`): the bytes `MetalCompiler::library` loads.
    Msc(Vec<u8>),
    /// (a) The `.dmsl.metallib` the direct library came from, the bytes the runtime read.
    Air(Vec<u8>),
    /// (b) A source Metal compiled in the process, with the options it compiled under.
    Source { source: String, options: SourceCompileOptions },
}

impl PairArtifact {
    fn kind(&self) -> &'static str {
        match self {
            Self::Msc(_) => "msc",
            Self::Air(_) => "air",
            Self::Source { .. } => "source",
        }
    }

    fn file(&self) -> &'static str {
        match self {
            Self::Msc(_) => PAIR_BASELINE_FILE,
            Self::Air(_) => PAIR_CANDIDATE_AIR_FILE,
            Self::Source { .. } => PAIR_CANDIDATE_SOURCE_FILE,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Msc(bytes) | Self::Air(bytes) => bytes,
            Self::Source { source, .. } => source.as_bytes(),
        }
    }
}

/// The compute pipeline descriptor fields the runtime sets on one side
/// (`victory_metal::msc::ComputePipelineHints`, which the host build does not have).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PsoHints {
    /// `maxTotalThreadsPerThreadgroup`, 0 for Metal's default (no TG cap).
    pub max_total_threads: u32,
    pub tgsize_is_multiple_of_sgwidth: bool,
    pub immutable_buffers: u32,
}

/// One side of the pair: its artifact, entry point and the pipeline descriptor hints the
/// runtime makes its pipeline with (`archived_compute_pso`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PairSide {
    pub artifact: PairArtifact,
    pub entry: String,
    pub hints: PsoHints,
}

/// The candidate's floating point profile (spec §1 picks the f32 tolerance by it): the math
/// mode its source asks for, and whether it calls a transcendental function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FpProfile {
    pub fast_math: bool,
    pub transcendental: bool,
}

impl FpProfile {
    /// The profile of direct MSL `source`.
    pub(crate) fn of(source: &str) -> Self {
        Self { fast_math: source.contains("math_mode(fast)"), transcendental: has_transcendental(source) }
    }
}

/// Whether MSL `source` calls `exp`, `log`, `pow`, a trigonometric function or `rsqrt` (with or
/// without a `metal::`, `fast::` or `precise::` qualifier).
pub fn has_transcendental(source: &str) -> bool {
    const NAMES: [&str; 14] =
        ["exp", "exp2", "exp10", "log", "log2", "log10", "pow", "powr", "sin", "cos", "tan", "sincos", "rsqrt", "atan2"];
    let bytes = source.as_bytes();
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut at = 0;
    while at < bytes.len() {
        if !ident(bytes[at]) {
            at += 1;
            continue;
        }
        let start = at;
        while at < bytes.len() && ident(bytes[at]) {
            at += 1;
        }
        let word = &source[start..at];
        let mut next = at;
        while next < bytes.len() && bytes[next] == b' ' {
            next += 1;
        }
        let call = bytes.get(next) == Some(&b'(');
        let member = start > 0 && bytes[start - 1] == b'.';
        if call && !member && NAMES.contains(&word) {
            return true;
        }
    }
    false
}

/// The MSC baseline and the Direct MSL candidate of one compute program (#5906 V5). The
/// runtime executed one of them; the bundle keeps both, or the reason there is no candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CapturePair {
    pub baseline: PairSide,
    pub candidate: Result<(PairSide, FpProfile), NoPair>,
    /// Whether the runtime dispatched the candidate (else MSC's pipeline).
    pub candidate_executed: bool,
}

impl CapturePair {
    fn executed(&self) -> &PairSide {
        match &self.candidate {
            Ok((side, _)) if self.candidate_executed => side,
            _ => &self.baseline,
        }
    }

    /// The executed side's bundle file (the manifest's `shader_file`) and entry point.
    pub(crate) fn executed_file_and_entry(&self) -> (&'static str, &str) {
        let side = self.executed();
        (side.artifact.file(), &side.entry)
    }

    /// The bundle files of both sides.
    pub(crate) fn files(&self) -> Vec<(&'static str, &[u8])> {
        let mut files = vec![(self.baseline.artifact.file(), self.baseline.artifact.bytes())];
        if let Ok((side, _)) = &self.candidate {
            files.push((side.artifact.file(), side.artifact.bytes()));
        }
        files
    }

    /// The manifest's `pair` object.
    pub(crate) fn manifest(&self, threadgroup: [u32; 3]) -> PairManifest {
        let side = |side: &PairSide, fp: Option<FpProfile>| PairSideManifest {
            kind: side.artifact.kind().to_owned(),
            file: side.artifact.file().to_owned(),
            entry: side.entry.clone(),
            pso: PsoManifest {
                max_total_threads_per_threadgroup: side.hints.max_total_threads,
                threadgroup_size_is_multiple_of_execution_width: side.hints.tgsize_is_multiple_of_sgwidth,
                immutable_buffers_mask: side.hints.immutable_buffers,
                threadgroup,
            },
            math_mode: fp.map(|fp| if fp.fast_math { "fast" } else { "safe" }.to_owned()),
            transcendental: fp.is_some_and(|fp| fp.transcendental),
            compile_options: match &side.artifact {
                PairArtifact::Source { options, .. } => Some(options.to_manifest()),
                _ => None,
            },
        };
        PairManifest {
            executed: if self.candidate_executed && self.candidate.is_ok() { "candidate" } else { "baseline" }.to_owned(),
            baseline: side(&self.baseline, None),
            candidate: self.candidate.as_ref().ok().map(|(c, fp)| side(c, Some(*fp))),
            no_pair_reason: self.candidate.as_ref().err().map(|why| why.code().to_owned()),
            function_constants: Vec::new(),
        }
    }
}

/// `MTLCompileOptions` of a source side as the manifest records them; `"default"` is a field
/// the runtime leaves at Metal's default (the replay leaves it too).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileOptionsManifest {
    pub language_version: String,
    pub fast_math_enabled: String,
    pub math_mode: String,
    pub preprocessor_macros: Vec<(String, String)>,
}

/// Pipeline descriptor fields of one side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsoManifest {
    /// `maxTotalThreadsPerThreadgroup`, 0 for Metal's default (no TG cap).
    pub max_total_threads_per_threadgroup: u32,
    pub threadgroup_size_is_multiple_of_execution_width: bool,
    /// Bind points the pipeline marks immutable (`ComputePipelineHints::immutable_buffers`).
    pub immutable_buffers_mask: u32,
    /// The threads per group every dispatch of the pipeline runs.
    pub threadgroup: [u32; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairSideManifest {
    /// `"msc"` (baseline), `"air"` (candidate (a)) or `"source"` (candidate (b)).
    pub kind: String,
    pub file: String,
    pub entry: String,
    pub pso: PsoManifest,
    /// Candidate only: the math mode its source asks for, `"safe"` or `"fast"`.
    pub math_mode: Option<String>,
    /// Candidate only: whether its source calls a transcendental function.
    pub transcendental: bool,
    /// Kind `"source"` only: the compile options the replay must compile it with.
    pub compile_options: Option<CompileOptionsManifest>,
}

/// The manifest's `pair` object (manifest version 2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairManifest {
    /// `"baseline"` or `"candidate"`: which side the runtime dispatched.
    pub executed: String,
    pub baseline: PairSideManifest,
    pub candidate: Option<PairSideManifest>,
    /// [`NoPair::code`] when there is no candidate.
    pub no_pair_reason: Option<String>,
    /// Function constants of both pipelines (the runtime sets none).
    pub function_constants: Vec<String>,
}

impl PairManifest {
    fn to_json(&self) -> String {
        let side = |s: &PairSideManifest| {
            let options = s.compile_options.as_ref().map_or_else(
                || "null".to_owned(),
                |o| {
                    let macros: Vec<String> =
                        o.preprocessor_macros.iter().map(|(k, v)| format!("{}: {}", json_str(k), json_str(v))).collect();
                    format!(
                        "{{\"language_version\": {}, \"fast_math_enabled\": {}, \"math_mode\": {}, \"preprocessor_macros\": {{{}}}}}",
                        json_str(&o.language_version),
                        json_str(&o.fast_math_enabled),
                        json_str(&o.math_mode),
                        macros.join(", ")
                    )
                },
            );
            format!(
                "{{\"kind\": {}, \"file\": {}, \"entry\": {}, \"pso\": {{\"max_total_threads_per_threadgroup\": {}, \
                 \"threadgroup_size_is_multiple_of_execution_width\": {}, \"immutable_buffers_mask\": {}, \
                 \"threadgroup\": [{}, {}, {}]}}, \"math_mode\": {}, \"transcendental\": {}, \"compile_options\": {}}}",
                json_str(&s.kind),
                json_str(&s.file),
                json_str(&s.entry),
                s.pso.max_total_threads_per_threadgroup,
                s.pso.threadgroup_size_is_multiple_of_execution_width,
                s.pso.immutable_buffers_mask,
                s.pso.threadgroup[0],
                s.pso.threadgroup[1],
                s.pso.threadgroup[2],
                json_opt_str(s.math_mode.as_deref()),
                s.transcendental,
                options
            )
        };
        let constants: Vec<String> = self.function_constants.iter().map(|c| json_str(c)).collect();
        format!(
            "{{\n    \"executed\": {},\n    \"baseline\": {},\n    \"candidate\": {},\n    \"no_pair_reason\": {},\n    \"function_constants\": [{}]\n  }}",
            json_str(&self.executed),
            side(&self.baseline),
            self.candidate.as_ref().map_or_else(|| "null".to_owned(), side),
            json_opt_str(self.no_pair_reason.as_deref()),
            constants.join(", ")
        )
    }

    #[cfg(test)]
    fn from_json(obj: &JsonObj) -> Result<Self, String> {
        let side = |v: &JsonVal| -> Result<PairSideManifest, String> {
            let o = v.as_obj()?;
            let pso = o.get("pso").ok_or("missing pso")?.as_obj()?;
            Ok(PairSideManifest {
                kind: o.req_str("kind")?,
                file: o.req_str("file")?,
                entry: o.req_str("entry")?,
                pso: PsoManifest {
                    max_total_threads_per_threadgroup: pso.req_u32("max_total_threads_per_threadgroup")?,
                    threadgroup_size_is_multiple_of_execution_width: pso
                        .req_bool("threadgroup_size_is_multiple_of_execution_width")?,
                    immutable_buffers_mask: pso.req_u32("immutable_buffers_mask")?,
                    threadgroup: pso.req_u32x3("threadgroup")?,
                },
                math_mode: o.opt_str("math_mode")?,
                transcendental: o.req_bool("transcendental")?,
                compile_options: match o.get("compile_options") {
                    None | Some(JsonVal::Null) => None,
                    Some(v) => {
                        let c = v.as_obj()?;
                        let macros = c.get("preprocessor_macros").ok_or("missing preprocessor_macros")?.as_obj()?;
                        Some(CompileOptionsManifest {
                            language_version: c.req_str("language_version")?,
                            fast_math_enabled: c.req_str("fast_math_enabled")?,
                            math_mode: c.req_str("math_mode")?,
                            preprocessor_macros: macros
                                .0
                                .iter()
                                .map(|(k, v)| Ok((k.clone(), v.as_str()?.to_owned())))
                                .collect::<Result<_, String>>()?,
                        })
                    }
                },
            })
        };
        Ok(Self {
            executed: obj.req_str("executed")?,
            baseline: side(obj.get("baseline").ok_or("missing baseline")?)?,
            candidate: match obj.get("candidate") {
                None | Some(JsonVal::Null) => None,
                Some(v) => Some(side(v)?),
            },
            no_pair_reason: obj.opt_str("no_pair_reason")?,
            function_constants: obj
                .req_arr("function_constants")?
                .iter()
                .map(|v| v.as_str().map(str::to_owned))
                .collect::<Result<_, String>>()?,
        })
    }
}

/// The capture log's line for the pair of `hash`'s bundle: `[vm-shader-capture] pair hash=H
/// baseline=msc candidate=air|source executed=baseline|candidate`, or `[vm-shader-capture]
/// no-pair hash=H reason=R` (`no-artifacts` when the pipeline kept none).
pub fn pair_log_line(hash: &str, pair: Option<&PairManifest>) -> String {
    match pair {
        Some(PairManifest { candidate: Some(candidate), executed, baseline, .. }) => format!(
            "[vm-shader-capture] pair hash={hash} baseline={} candidate={} executed={executed}",
            baseline.kind, candidate.kind
        ),
        Some(PairManifest { no_pair_reason, .. }) => format!(
            "[vm-shader-capture] no-pair hash={hash} reason={}",
            no_pair_reason.as_deref().unwrap_or("unknown")
        ),
        None => format!("[vm-shader-capture] no-pair hash={hash} reason=no-artifacts"),
    }
}

/// Bytes before a typed buffer view's first element that its Metal view also covers (#5906
/// B2). The runtime makes a typed view at the offset rounded down to the format's linear
/// alignment and keeps the element skip in `meta_hi & 0xff` (`typed_view` in
/// `view_and_sampler_caches.rs`): a shader reads element `index + skip` of that view. The
/// capture copies these bytes too, so the replay can rebuild the same view. `None` when the
/// source buffer does not reach that far back (`source_offset` below the prefix).
pub fn typed_skip_prefix(meta_hi: u32, element_bytes: u64, source_offset: u64) -> Option<u64> {
    let prefix = u64::from(meta_hi & 0xff) * element_bytes;
    (prefix <= source_offset).then_some(prefix)
}

/// Identity `MTLTextureSwizzle` channels: `[Red(2), Green(3), Blue(4), Alpha(5)]`.
pub const IDENTITY_SWIZZLE_CHANNELS: [u8; 4] = [2, 3, 4, 5];

/// Map an `MTLPixelFormat` numeric ID to `(block_width, block_height, block_bytes)`.
/// Supports all uncompressed color/integer/snorm/depth/stencil formats and BC1-BC7 (`130..=153`).
pub fn capture_format_layout(mtl_pixel_format: u32) -> Option<(u64, u64, u64)> {
    match mtl_pixel_format {
        // 1-byte uncompressed + 8-bit stencil plane (Stencil8 / X32_Stencil8 / X24_Stencil8)
        1 | 10 | 11 | 12 | 13 | 14 | 253 | 261 | 262 => Some((1, 1, 1)),
        // 2-byte uncompressed + Depth16Unorm
        20 | 22 | 23 | 24 | 25 | 30 | 31 | 32 | 33 | 34 | 40 | 41 | 42 | 43 | 250 => {
            Some((1, 1, 2))
        }
        // 4-byte uncompressed + Depth32Float + Depth32Float_Stencil8 (depth plane) + XR10
        53 | 54 | 55 | 60 | 62 | 63 | 64 | 65 | 70 | 71 | 72 | 73 | 74 | 80 | 81 | 90 | 91
        | 92 | 93 | 94 | 252 | 255 | 260 | 554 | 555 => Some((1, 1, 4)),
        // 8-byte uncompressed + BGRA10_XR
        103 | 104 | 105 | 110 | 112 | 113 | 114 | 115 | 552 | 553 => Some((1, 1, 8)),
        // 16-byte uncompressed
        123..=125 => Some((1, 1, 16)),
        // BC1 & BC4: 4x4 blocks, 8 bytes/block
        130 | 131 | 140 | 141 => Some((4, 4, 8)),
        // BC2, BC3, BC5, BC6H, BC7: 4x4 blocks, 16 bytes/block
        132 | 133 | 134 | 135 | 142 | 143 | 150 | 151 | 152 | 153 => Some((4, 4, 16)),
        _ => None,
    }
}

/// Compute the Metal `bytesPerImage` argument for a texture copy/replace operation.
/// Metal requires non-zero `bytesPerImage` for every mip of a 3D texture (`MTLTextureType3D == 7`),
/// even when that mip's depth has shrunk to `1`.
pub fn texture_copy_bytes_per_image(
    backing_texture_type: u32,
    depth: u64,
    bytes_per_image: u32,
) -> u32 {
    if backing_texture_type == 7 || depth > 1 {
        bytes_per_image
    } else {
        0
    }
}

/// Apply half-twin view conversion (`RGBA16F -> RGBA16Uint`, etc.) when probing a twin slot
/// (`index >= heap_count`), matching `process_guest_remaps_locked` and `refresh_record_cell`.
pub fn apply_capture_twin_view(
    index: u32,
    heap_count: u32,
    view: Option<crate::descriptor::View>,
) -> Option<crate::descriptor::View> {
    if index >= heap_count {
        view.map(|v| super::metal_views::half_view(&v).unwrap_or(v))
    } else {
        view
    }
}

/// Classify a descriptor slot miss when probing `heap[slot]`.
/// Only genuinely empty in-range (`slot < memory_base`) `DescriptorEntry::NULL` slots are non-fatal;
/// out-of-range / title-memory / TLAS slots (`slot >= memory_base`) and missing heaps are fatal.
pub fn classify_slot_miss(slot: u32, memory_base: Option<u32>) -> (String, bool) {
    match memory_base {
        Some(base) if slot >= base => (
            format!("heap[{slot}]: slot >= memory_base ({base}; title-memory/TLAS/out-of-range)"),
            true,
        ),
        Some(_) => (format!("heap[{slot}]: empty/null descriptor"), false),
        None => (format!("heap[{slot}]: missing or unregistered view heap"), true),
    }
}

/// Compute how many bytes of `SLOT_STRIDES` (and optional min-LOD tail) to capture,
/// querying `has_min_lod` ONLY for the captured candidate slots (`O(N_captured)`).
pub fn compute_slot_strides_capture_bytes(
    captured_slots: &[u32],
    max_slot: u32,
    heap_count: u32,
    avail: u64,
    mut has_min_lod: impl FnMut(u32) -> bool,
) -> u64 {
    let cap_slots = victory_shader::emit::SLOT_STRIDES_COUNT;
    let max_captured = captured_slots
        .iter()
        .copied()
        .filter(|&s| s < cap_slots)
        .max()
        .map_or(0, |s| s + 1);
    let used_slots = max_slot.max(max_captured);
    let used_slots = if used_slots > 0 { used_slots } else { heap_count.min(1) }.min(cap_slots);
    let any_min_lod = captured_slots
        .iter()
        .copied()
        .filter(|&s| s < cap_slots)
        .any(&mut has_min_lod);
    let desired = if any_min_lod {
        (u64::from(cap_slots) + u64::from(used_slots)) * 4
    } else {
        (u64::from(used_slots) * 4).max(16)
    };
    desired.min(avail)
}

/// Compute the replay view heap slot count so translated shaders clamping out-of-range
/// indices to `USER_VIEW_COUNT` (`heap_clamp_count`) always land on an in-bounds zeroed
/// clamp slot at `heap[heap_clamp_count]`.
pub fn compute_replay_heap_slot_count(max_captured_slot: u32, heap_clamp_count: Option<u32>) -> u32 {
    match heap_clamp_count {
        Some(count) => max_captured_slot.max(count.saturating_add(1)),
        None => max_captured_slot,
    }
}

/// Compute the replay sampler heap slot count so empty/clamped sampler slots stay in-bounds,
/// capped at 2049 (D3D12 max 2048 sampler slots + 1 clamp slot).
pub fn compute_replay_sampler_heap_slot_count(
    max_captured_slot: u32,
    sampler_heap_count: Option<u32>,
) -> u32 {
    const MAX_SAMPLER_HEAP_SLOTS: u32 = 2049;
    let with_clamp = match sampler_heap_count {
        Some(count) => max_captured_slot.max(count.saturating_add(1)),
        None => max_captured_slot,
    };
    with_clamp.min(MAX_SAMPLER_HEAP_SLOTS)
}

/// Construct a real 1x1 zeroed `TextureBinding` (plus inline zeroed mip bytes) for a D3D12
/// null-texture sentinel so `shader_replay.mm` binds a valid `MTLTexture` `gpuResourceID` into
/// `heap[slot].texture_view_id` instead of leaving `0` (which would cause a Metal GPU page fault).
#[allow(clippy::too_many_arguments)]
pub fn build_null_texture_binding(
    id: u32,
    heap_slot: u32,
    original_resource_id: u64,
    meta_lo: u32,
    meta_hi: u32,
    texture_type: u32,
    pixel_format: u32,
    slices: u32,
    usage: u32,
) -> Option<(TextureBinding, Vec<u8>)> {
    let slices = slices.max(1);
    let backing_array_length = match texture_type {
        1 | 3 | 8 => slices,
        6 => (slices / 6).max(1),
        _ => 1,
    };
    let layout = capture_format_layout(pixel_format)?;
    let (mip_layouts, total_bytes) =
        compute_texture_mip_layouts(1, 1, 1, texture_type, 1, 0, 1, layout, slices)?;
    let total_usize = usize::try_from(total_bytes).ok()?;
    let bpr = mip_layouts[0].bytes_per_row;
    let bpi = mip_layouts[0].bytes_per_image;
    let binding = TextureBinding {
        id,
        heap_slot: Some(heap_slot),
        top_offset: None,
        original_resource_id,
        backing_texture_type: texture_type,
        backing_mip_count: 1,
        backing_array_length,
        alloc_first_mip: 0,
        texture_type,
        pixel_format,
        view_pixel_format: pixel_format,
        view_texture_type: texture_type,
        width: 1,
        height: 1,
        depth: 1,
        mipmap_level_count: 1,
        array_length: backing_array_length,
        sample_count: 1,
        usage: usage | 0x03, // ShaderRead | ShaderWrite (preserve ShaderAtomic if set)
        view_first_mip: 0,
        view_mip_count: 1,
        view_first_slice: 0,
        view_slice_count: u16::try_from(slices).unwrap_or(1),
        view_swizzle: IDENTITY_SWIZZLE_CHANNELS,
        meta_lo,
        meta_hi,
        is_uav: false,
        element_hint: element_hint_for_mtl_format(pixel_format).to_owned(),
        bytes_per_row: bpr,
        bytes_per_image: bpi,
        captured_mips: 1,
        captured_slices: slices,
        file: format!("textures/tex_{id}.bin"),
        golden_file: None,
        golden_mode: "none".to_owned(),
    };
    Some((binding, vec![0u8; total_usize]))
}

/// Per-mip layout for multi-mip texture capture and replay (`view_mip_count > 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedMipLayout {
    pub metal_mip: u32,
    pub dims: [u64; 3],
    pub bytes_per_row: u32,
    pub bytes_per_image: u32,
    pub slice_stride: u64,
    pub base_offset: u64,
}

/// Compute contiguous per-mip download layouts for all mips in a texture view.
/// Mip 0's slices come first (identical to single-mip layout), followed by mip 1..N-1.
/// `format_layout` is `(block_w, block_h, block_bytes)` from [`capture_format_layout`].
#[allow(clippy::too_many_arguments)]
pub fn compute_texture_mip_layouts(
    backing_w: u64,
    backing_h: u64,
    backing_d: u64,
    backing_type: u32,
    backing_mips: u32,
    first_metal_mip: u32,
    view_mip_count: u16,
    format_layout: (u64, u64, u64),
    slices: u32,
) -> Option<(Vec<CapturedMipLayout>, u64)> {
    let (bw, bh, block_bytes) = format_layout;
    let max_avail = backing_mips.max(1).saturating_sub(first_metal_mip);
    if max_avail == 0 || bw == 0 || bh == 0 || block_bytes == 0 || slices == 0 {
        return None;
    }
    let mip_count = u32::from(view_mip_count).max(1).min(max_avail);
    let mut layouts = Vec::with_capacity(mip_count as usize);
    let mut running_offset = 0u64;
    for m in 0..mip_count {
        let level = first_metal_mip + m;
        let w = backing_w.checked_shr(level).unwrap_or(0).max(1);
        let h = backing_h.checked_shr(level).unwrap_or(0).max(1);
        let d = if backing_type == 7 {
            backing_d.checked_shr(level).unwrap_or(0).max(1)
        } else {
            1
        };
        let blocks_x = w.div_ceil(bw);
        let blocks_y = h.div_ceil(bh);
        let bpr = u32::try_from(blocks_x.checked_mul(block_bytes)?.next_multiple_of(256))
            .ok()
            .filter(|&v| v > 0)?;
        let bpi = u32::try_from(u64::from(bpr).checked_mul(blocks_y)?)
            .ok()
            .filter(|&v| v > 0)?;
        let slice_stride = u64::from(bpi).checked_mul(d)?;
        let mip_bytes = slice_stride.checked_mul(u64::from(slices))?;
        layouts.push(CapturedMipLayout {
            metal_mip: level,
            dims: [w, h, d],
            bytes_per_row: bpr,
            bytes_per_image: bpi,
            slice_stride,
            base_offset: running_offset,
        });
        running_offset = running_offset.checked_add(mip_bytes)?;
    }
    Some((layouts, running_offset))
}

/// Audit all non-constant pointer slots in `top_level_layout` against `patched_top_offsets`.
/// Returns unresolved root labels (empty means all live root pointers are reconstructed).
pub fn audit_top_level_roots(
    layout: &[TopLevelEntry],
    top_bytes: &[u8],
    patched_top_offsets: &std::collections::BTreeSet<u32>,
    already_reported_offsets: &std::collections::BTreeSet<u32>,
    has_sampler_heap: bool,
    sampler_heap_complete: bool,
) -> Vec<String> {
    use victory_shader::emit::{
        ROOT_CBV_SPACE, SLOT_CONST_WINDOW_FAULTS, SLOT_FAULTS, SLOT_MEMORY, SLOT_SAMPLER_HEAP,
        SLOT_STRIDES, SLOT_VIEW_ADDRESSES,
    };
    let mut unresolved = Vec::new();
    for l in layout {
        if l.kind == "constant" {
            continue;
        }
        let off = l.offset as usize;
        let top_va = top_bytes
            .get(off..off + 8)
            .and_then(|b| b.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0);
        if top_va == 0
            || patched_top_offsets.contains(&l.offset)
            || already_reported_offsets.contains(&l.offset)
        {
            continue;
        }
        if l.kind == "srv"
            && l.space == ROOT_CBV_SPACE
            && l.slot == u32::from(SLOT_SAMPLER_HEAP)
        {
            if has_sampler_heap && sampler_heap_complete {
                continue;
            }
            unresolved.push(format!("SLOT_SAMPLER_HEAP(srv:t{})@{}", l.slot, l.offset));
            continue;
        }
        let label = match (l.kind.as_str(), l.space, l.slot) {
            ("srv", s, slot) if s == ROOT_CBV_SPACE && slot == u32::from(SLOT_MEMORY) => {
                format!("SLOT_MEMORY(srv:t{slot})@{}", l.offset)
            }
            ("uav", s, slot) if s == ROOT_CBV_SPACE && slot == u32::from(SLOT_FAULTS) => {
                format!("SLOT_FAULTS(uav:u{slot})@{}", l.offset)
            }
            ("srv", s, slot) if s == ROOT_CBV_SPACE && slot == u32::from(SLOT_VIEW_ADDRESSES) => {
                format!("SLOT_VIEW_ADDRESSES(srv:t{slot})@{}", l.offset)
            }
            ("srv", s, slot) if s == ROOT_CBV_SPACE && slot == u32::from(SLOT_STRIDES) => {
                format!("SLOT_STRIDES(srv:t{slot})@{}", l.offset)
            }
            ("uav", s, slot)
                if s == ROOT_CBV_SPACE && slot == u32::from(SLOT_CONST_WINDOW_FAULTS) =>
            {
                format!("SLOT_CONST_WINDOW_FAULTS(uav:u{slot})@{}", l.offset)
            }
            _ => format!("root_{}(space={},slot={})@{}", l.kind, l.space, l.slot, l.offset),
        };
        unresolved.push(label);
    }
    unresolved
}

/// Record a slot skip reason, distinguishing non-fatal empty/null/unused slots from
/// fatal skips that make the bundle non-replayable.
pub fn record_slot_skip(
    fatal_skipped_slots: &mut Vec<String>,
    all_skipped_reasons: &mut Vec<String>,
    reason: String,
    fatal: bool,
) {
    if fatal {
        fatal_skipped_slots.push(reason.clone());
    }
    all_skipped_reasons.push(reason);
}

#[derive(Clone, Debug, PartialEq)]
pub struct CaptureManifest {
    pub version: u32,
    pub shader_hash: String,
    pub shader_file: Option<String>,
    pub entry_point: String,
    pub stage: String,
    pub frame: u64,
    pub dispatch_seq: u64,
    pub threadgroup: [u32; 3],
    pub grid: [u32; 3],
    pub grid_is_indirect: bool,
    pub top_bytes_len: u64,
    pub top_file: String,
    pub heap_file: Option<String>,
    pub heap_slot_count: u32,
    pub heap_clamp_count: u32,
    pub sampler_heap_file: Option<String>,
    pub sampler_heap_slot_count: u32,
    pub top_level_layout: Vec<TopLevelEntry>,
    pub buffers: Vec<BufferBinding>,
    pub textures: Vec<TextureBinding>,
    pub samplers: Vec<SamplerBinding>,
    pub truncated_by_budget: bool,
    pub replayable: bool,
    pub skipped_slots: Vec<String>,
    pub skipped_slot_reasons: Vec<String>,
    pub unresolved_roots: Vec<String>,
    pub budget_bytes_used: u64,
    pub budget_bytes_cap: u64,
    /// The MSC / Direct MSL pair ([`CapturePair::manifest`]); `None` when the pipeline kept no
    /// artifacts.
    pub pair: Option<PairManifest>,
}

impl CaptureManifest {
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096);
        s.push_str("{\n");
        let _ = writeln!(s, "  \"version\": {},", self.version);
        let _ = writeln!(s, "  \"shader_hash\": {},", json_str(&self.shader_hash));
        let _ = writeln!(s, "  \"shader_file\": {},", json_opt_str(self.shader_file.as_deref()));
        let _ = writeln!(s, "  \"entry_point\": {},", json_str(&self.entry_point));
        let _ = writeln!(s, "  \"stage\": {},", json_str(&self.stage));
        let _ = writeln!(s, "  \"frame\": {},", self.frame);
        let _ = writeln!(s, "  \"dispatch_seq\": {},", self.dispatch_seq);
        let _ = writeln!(
            s,
            "  \"threadgroup\": [{}, {}, {}],",
            self.threadgroup[0], self.threadgroup[1], self.threadgroup[2]
        );
        let _ = writeln!(s, "  \"grid\": [{}, {}, {}],", self.grid[0], self.grid[1], self.grid[2]);
        let _ = writeln!(s, "  \"grid_is_indirect\": {},", self.grid_is_indirect);
        let _ = writeln!(s, "  \"top_bytes_len\": {},", self.top_bytes_len);
        let _ = writeln!(s, "  \"top_file\": {},", json_str(&self.top_file));
        let _ = writeln!(s, "  \"heap_file\": {},", json_opt_str(self.heap_file.as_deref()));
        let _ = writeln!(s, "  \"heap_slot_count\": {},", self.heap_slot_count);
        let _ = writeln!(s, "  \"heap_clamp_count\": {},", self.heap_clamp_count);
        let _ = writeln!(
            s,
            "  \"sampler_heap_file\": {},",
            json_opt_str(self.sampler_heap_file.as_deref())
        );
        let _ = writeln!(s, "  \"sampler_heap_slot_count\": {},", self.sampler_heap_slot_count);

        s.push_str("  \"top_level_layout\": [");
        for (idx, item) in self.top_level_layout.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\n    {{\"kind\": {}, \"space\": {}, \"slot\": {}, \"offset\": {}, \"size\": {}}}",
                json_str(&item.kind),
                item.space,
                item.slot,
                item.offset,
                item.size
            );
        }
        if !self.top_level_layout.is_empty() {
            s.push_str("\n  ");
        }
        s.push_str("],\n");

        s.push_str("  \"buffers\": [");
        for (idx, b) in self.buffers.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\n    {{\"id\": {}, \"binding_kind\": {}, \"heap_slot\": {}, \"top_offset\": {}, \
                 \"original_gpu_va\": {}, \"meta_lo\": {}, \"meta_hi\": {}, \"size_bytes\": {}, \
                 \"is_uav\": {}, \"element_hint\": {}, \"typed_pixel_format\": {}, \"typed_prefix_bytes\": {}, \
                 \"file\": {}, \"golden_file\": {}, \"golden_mode\": {}}}",
                b.id,
                json_str(&b.binding_kind),
                json_opt_u32(b.heap_slot),
                json_opt_u32(b.top_offset),
                b.original_gpu_va,
                b.meta_lo,
                b.meta_hi,
                b.size_bytes,
                b.is_uav,
                json_str(&b.element_hint),
                json_opt_u32(b.typed_pixel_format),
                b.typed_prefix_bytes,
                json_str(&b.file),
                json_opt_str(b.golden_file.as_deref()),
                json_str(&b.golden_mode),
            );
        }
        if !self.buffers.is_empty() {
            s.push_str("\n  ");
        }
        s.push_str("],\n");

        s.push_str("  \"textures\": [");
        for (idx, t) in self.textures.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\n    {{\"id\": {}, \"heap_slot\": {}, \"top_offset\": {}, \"original_resource_id\": {}, \
                 \"backing_texture_type\": {}, \"backing_mip_count\": {}, \"backing_array_length\": {}, \
                 \"alloc_first_mip\": {}, \"texture_type\": {}, \"pixel_format\": {}, \
                 \"view_pixel_format\": {}, \"view_texture_type\": {}, \
                 \"width\": {}, \"height\": {}, \"depth\": {}, \
                 \"mipmap_level_count\": {}, \"array_length\": {}, \"sample_count\": {}, \"usage\": {}, \
                 \"view_first_mip\": {}, \"view_mip_count\": {}, \"view_first_slice\": {}, \"view_slice_count\": {}, \
                 \"view_swizzle\": [{}, {}, {}, {}], \
                 \"meta_lo\": {}, \"meta_hi\": {}, \"is_uav\": {}, \"element_hint\": {}, \"bytes_per_row\": {}, \
                 \"bytes_per_image\": {}, \"captured_mips\": {}, \"captured_slices\": {}, \"file\": {}, \
                 \"golden_file\": {}, \"golden_mode\": {}}}",
                t.id,
                json_opt_u32(t.heap_slot),
                json_opt_u32(t.top_offset),
                t.original_resource_id,
                t.backing_texture_type,
                t.backing_mip_count,
                t.backing_array_length,
                t.alloc_first_mip,
                t.texture_type,
                t.pixel_format,
                t.view_pixel_format,
                t.view_texture_type,
                t.width,
                t.height,
                t.depth,
                t.mipmap_level_count,
                t.array_length,
                t.sample_count,
                t.usage,
                t.view_first_mip,
                t.view_mip_count,
                t.view_first_slice,
                t.view_slice_count,
                t.view_swizzle[0],
                t.view_swizzle[1],
                t.view_swizzle[2],
                t.view_swizzle[3],
                t.meta_lo,
                t.meta_hi,
                t.is_uav,
                json_str(&t.element_hint),
                t.bytes_per_row,
                t.bytes_per_image,
                t.captured_mips,
                t.captured_slices,
                json_str(&t.file),
                json_opt_str(t.golden_file.as_deref()),
                json_str(&t.golden_mode),
            );
        }
        if !self.textures.is_empty() {
            s.push_str("\n  ");
        }
        s.push_str("],\n");

        s.push_str("  \"samplers\": [");
        for (idx, smp) in self.samplers.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\n    {{\"id\": {}, \"binding_kind\": {}, \"slot\": {}, \"top_offset\": {}, \
                 \"min_filter\": {}, \"mag_filter\": {}, \"mip_filter\": {}, \
                 \"s_address_mode\": {}, \"t_address_mode\": {}, \"r_address_mode\": {}, \
                 \"border_color\": {}, \"compare_function\": {}, \"lod_min_clamp\": {}, \
                 \"lod_max_clamp\": {}, \"max_anisotropy\": {}, \"lod_bias\": {}}}",
                smp.id,
                json_str(&smp.binding_kind),
                smp.slot,
                json_opt_u32(smp.top_offset),
                smp.min_filter,
                smp.mag_filter,
                smp.mip_filter,
                smp.s_address_mode,
                smp.t_address_mode,
                smp.r_address_mode,
                smp.border_color,
                smp.compare_function,
                json_f32(smp.lod_min_clamp),
                json_f32(smp.lod_max_clamp),
                smp.max_anisotropy,
                json_f32(smp.lod_bias),
            );
        }
        if !self.samplers.is_empty() {
            s.push_str("\n  ");
        }
        s.push_str("],\n");

        let _ = writeln!(
            s,
            "  \"pair\": {},",
            self.pair.as_ref().map_or_else(|| "null".to_owned(), PairManifest::to_json)
        );
        let _ = writeln!(s, "  \"truncated_by_budget\": {},", self.truncated_by_budget);
        let _ = writeln!(s, "  \"replayable\": {},", self.replayable);
        s.push_str("  \"skipped_slots\": [");
        for (idx, item) in self.skipped_slots.iter().enumerate() {
            if idx > 0 {
                s.push_str(", ");
            }
            s.push_str(&json_str(item));
        }
        s.push_str("],\n");
        s.push_str("  \"skipped_slot_reasons\": [");
        for (idx, item) in self.skipped_slot_reasons.iter().enumerate() {
            if idx > 0 {
                s.push_str(", ");
            }
            s.push_str(&json_str(item));
        }
        s.push_str("],\n");
        s.push_str("  \"unresolved_roots\": [");
        for (idx, item) in self.unresolved_roots.iter().enumerate() {
            if idx > 0 {
                s.push_str(", ");
            }
            s.push_str(&json_str(item));
        }
        s.push_str("],\n");
        let _ = writeln!(s, "  \"budget_bytes_used\": {},", self.budget_bytes_used);
        let _ = writeln!(s, "  \"budget_bytes_cap\": {}", self.budget_bytes_cap);
        s.push_str("}\n");
        s
    }

    #[cfg(test)]
    pub fn from_json(input: &str) -> Result<Self, String> {
        let root = parse_json(input)?;
        let obj = root.as_obj()?;
        Ok(Self {
            version: obj.req_u32("version")?,
            shader_hash: obj.req_str("shader_hash")?,
            shader_file: obj.opt_str("shader_file")?,
            entry_point: obj.req_str("entry_point")?,
            stage: obj.req_str("stage")?,
            frame: obj.req_u64("frame")?,
            dispatch_seq: obj.req_u64("dispatch_seq")?,
            threadgroup: obj.req_u32x3("threadgroup")?,
            grid: obj.req_u32x3("grid")?,
            grid_is_indirect: obj.req_bool("grid_is_indirect")?,
            top_bytes_len: obj.req_u64("top_bytes_len")?,
            top_file: obj.req_str("top_file")?,
            heap_file: obj.opt_str("heap_file")?,
            heap_slot_count: obj.req_u32("heap_slot_count")?,
            heap_clamp_count: obj.req_u32("heap_clamp_count")?,
            sampler_heap_file: obj.opt_str("sampler_heap_file")?,
            sampler_heap_slot_count: obj.req_u32("sampler_heap_slot_count")?,
            top_level_layout: obj
                .req_arr("top_level_layout")?
                .iter()
                .map(|v| {
                    let o = v.as_obj()?;
                    Ok(TopLevelEntry {
                        kind: o.req_str("kind")?,
                        space: o.req_u32("space")?,
                        slot: o.req_u32("slot")?,
                        offset: o.req_u32("offset")?,
                        size: o.req_u64("size")?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?,
            buffers: obj
                .req_arr("buffers")?
                .iter()
                .map(|v| {
                    let o = v.as_obj()?;
                    Ok(BufferBinding {
                        id: o.req_u32("id")?,
                        binding_kind: o.req_str("binding_kind")?,
                        heap_slot: o.opt_u32("heap_slot")?,
                        top_offset: o.opt_u32("top_offset")?,
                        original_gpu_va: o.req_u64("original_gpu_va")?,
                        meta_lo: o.req_u32("meta_lo")?,
                        meta_hi: o.req_u32("meta_hi")?,
                        size_bytes: o.req_u64("size_bytes")?,
                        is_uav: o.req_bool("is_uav")?,
                        element_hint: o.req_str("element_hint")?,
                        typed_pixel_format: o.opt_u32("typed_pixel_format")?,
                        typed_prefix_bytes: o.req_u64("typed_prefix_bytes")?,
                        file: o.req_str("file")?,
                        golden_file: o.opt_str("golden_file")?,
                        golden_mode: o.req_str("golden_mode")?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?,
            textures: obj
                .req_arr("textures")?
                .iter()
                .map(|v| {
                    let o = v.as_obj()?;
                    Ok(TextureBinding {
                        id: o.req_u32("id")?,
                        heap_slot: o.opt_u32("heap_slot")?,
                        top_offset: o.opt_u32("top_offset")?,
                        original_resource_id: o.req_u64("original_resource_id")?,
                        backing_texture_type: o.req_u32("backing_texture_type")?,
                        backing_mip_count: o.req_u32("backing_mip_count")?,
                        backing_array_length: o.req_u32("backing_array_length")?,
                        alloc_first_mip: o.req_u32("alloc_first_mip")?,
                        texture_type: o.req_u32("texture_type")?,
                        pixel_format: o.req_u32("pixel_format")?,
                        view_pixel_format: o.req_u32("view_pixel_format")?,
                        view_texture_type: o.req_u32("view_texture_type")?,
                        width: o.req_u32("width")?,
                        height: o.req_u32("height")?,
                        depth: o.req_u32("depth")?,
                        mipmap_level_count: o.req_u32("mipmap_level_count")?,
                        array_length: o.req_u32("array_length")?,
                        sample_count: o.req_u32("sample_count")?,
                        usage: o.req_u32("usage")?,
                        view_first_mip: o.req_u32("view_first_mip")? as u16,
                        view_mip_count: o.req_u32("view_mip_count")? as u16,
                        view_first_slice: o.req_u32("view_first_slice")? as u16,
                        view_slice_count: o.req_u32("view_slice_count")? as u16,
                        view_swizzle: match o.get("view_swizzle") {
                            Some(v) => {
                                let a = v.as_arr()?;
                                if a.len() != 4 {
                                    return Err("view_swizzle must have 4 elements".to_owned());
                                }
                                [
                                    a[0].as_u32()? as u8,
                                    a[1].as_u32()? as u8,
                                    a[2].as_u32()? as u8,
                                    a[3].as_u32()? as u8,
                                ]
                            }
                            None => IDENTITY_SWIZZLE_CHANNELS,
                        },
                        meta_lo: o.req_u32("meta_lo")?,
                        meta_hi: o.req_u32("meta_hi")?,
                        is_uav: o.req_bool("is_uav")?,
                        element_hint: o.req_str("element_hint")?,
                        bytes_per_row: o.req_u32("bytes_per_row")?,
                        bytes_per_image: o.req_u32("bytes_per_image")?,
                        captured_mips: o.req_u32("captured_mips")?,
                        captured_slices: o.req_u32("captured_slices")?,
                        file: o.req_str("file")?,
                        golden_file: o.opt_str("golden_file")?,
                        golden_mode: o.req_str("golden_mode")?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?,
            samplers: obj
                .req_arr("samplers")?
                .iter()
                .map(|v| {
                    let o = v.as_obj()?;
                    Ok(SamplerBinding {
                        id: o.req_u32("id")?,
                        binding_kind: o.req_str("binding_kind")?,
                        slot: o.req_u32("slot")?,
                        top_offset: o.opt_u32("top_offset")?,
                        min_filter: o.req_u32("min_filter")?,
                        mag_filter: o.req_u32("mag_filter")?,
                        mip_filter: o.req_u32("mip_filter")?,
                        s_address_mode: o.req_u32("s_address_mode")?,
                        t_address_mode: o.req_u32("t_address_mode")?,
                        r_address_mode: o.req_u32("r_address_mode")?,
                        border_color: o.req_u32("border_color")?,
                        compare_function: o.req_u32("compare_function")?,
                        lod_min_clamp: o.req_f32("lod_min_clamp")?,
                        lod_max_clamp: o.req_f32("lod_max_clamp")?,
                        max_anisotropy: o.req_u32("max_anisotropy")?,
                        lod_bias: o.req_f32("lod_bias")?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?,
            truncated_by_budget: obj.req_bool("truncated_by_budget")?,
            replayable: obj.req_bool("replayable")?,
            skipped_slots: obj
                .req_arr("skipped_slots")?
                .iter()
                .map(|v| v.as_str().map(str::to_owned))
                .collect::<Result<Vec<_>, String>>()?,
            skipped_slot_reasons: match obj.0.get("skipped_slot_reasons") {
                Some(JsonVal::Arr(arr)) => arr
                    .iter()
                    .map(|v| v.as_str().map(str::to_owned))
                    .collect::<Result<Vec<_>, String>>()?,
                _ => Vec::new(),
            },
            unresolved_roots: obj
                .req_arr("unresolved_roots")?
                .iter()
                .map(|v| v.as_str().map(str::to_owned))
                .collect::<Result<Vec<_>, String>>()?,
            budget_bytes_used: obj.req_u64("budget_bytes_used")?,
            budget_bytes_cap: obj.req_u64("budget_bytes_cap")?,
            pair: match obj.get("pair") {
                None | Some(JsonVal::Null) => None,
                Some(v) => Some(PairManifest::from_json(v.as_obj()?)?),
            },
        })
    }
}

pub fn golden_pages_to_json(entries: &BTreeMap<String, SparseResourcePages>) -> String {
    let mut s = String::with_capacity(512);
    s.push_str("{\n  \"version\": 1,\n  \"resources\": {");
    for (idx, (key, res)) in entries.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "\n    {}: {{\"total_bytes\": {}, \"page_size\": {}, \"pages\": [",
            json_str(key),
            res.total_bytes,
            res.page_size
        );
        for (pidx, p) in res.pages.iter().enumerate() {
            if pidx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"offset\": {}, \"len\": {}, \"file_offset\": {}}}",
                p.offset, p.len, p.file_offset
            );
        }
        s.push_str("]}");
    }
    if !entries.is_empty() {
        s.push_str("\n  ");
    }
    s.push_str("}\n}\n");
    s
}

#[cfg(test)]
pub fn golden_pages_from_json(input: &str) -> Result<BTreeMap<String, SparseResourcePages>, String> {
    let root = parse_json(input)?;
    let obj = root.as_obj()?;
    let resources = obj.get("resources").ok_or("missing resources")?.as_obj()?;
    let mut out = BTreeMap::new();
    for (k, v) in &resources.0 {
        let ro = v.as_obj()?;
        let pages = ro
            .req_arr("pages")?
            .iter()
            .map(|pv| {
                let po = pv.as_obj()?;
                Ok(SparsePage {
                    offset: po.req_u64("offset")?,
                    len: po.req_u32("len")?,
                    file_offset: po.req_u64("file_offset")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        out.insert(
            k.clone(),
            SparseResourcePages {
                total_bytes: ro.req_u64("total_bytes")?,
                page_size: ro.req_u32("page_size")?,
                pages,
            },
        );
    }
    Ok(out)
}

/// Write an atomic, self-contained bundle directory `<dir>/<hash>_f<frame>_d<seq>/`.
pub fn write_bundle_atomic(
    output_dir: &Path,
    manifest: &CaptureManifest,
    files: &[(&str, &[u8])],
    golden_pages: &BTreeMap<String, SparseResourcePages>,
) -> std::io::Result<PathBuf> {
    ensure_outside_repo(output_dir)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::PermissionDenied, err))?;
    std::fs::create_dir_all(output_dir)?;
    let bundle_name = format!(
        "{}_f{}_d{}",
        manifest.shader_hash, manifest.frame, manifest.dispatch_seq
    );
    let final_dir = output_dir.join(&bundle_name);
    let tmp_dir = output_dir.join(format!(
        ".tmp_{}_{}_{}",
        bundle_name,
        std::process::id(),
        DISPATCH_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("buffers"))?;
    std::fs::create_dir_all(tmp_dir.join("textures"))?;
    std::fs::create_dir_all(tmp_dir.join("golden"))?;

    let write_all = || -> std::io::Result<()> {
        for &(rel, bytes) in files {
            let full = tmp_dir.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(full, bytes)?;
        }
        std::fs::write(tmp_dir.join("manifest.json"), manifest.to_json().as_bytes())?;
        std::fs::write(
            tmp_dir.join("golden_pages.json"),
            golden_pages_to_json(golden_pages).as_bytes(),
        )?;
        Ok(())
    };

    if let Err(err) = write_all() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(err);
    }

    if final_dir.exists() {
        let _ = std::fs::remove_dir_all(&final_dir);
    }
    if let Err(err) = std::fs::rename(&tmp_dir, &final_dir) {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(err);
    }
    Ok(final_dir)
}

/// Infer element hint (`"f32"`, `"f16"`, or `"raw"`) from an `MTLPixelFormat` numeric value.
/// Only genuine IEEE-754 32-bit and 16-bit float formats receive float hints; all other formats
/// (`R8/RGBA8 Unorm`, `RG11B10`, `RGB9E5`, `RGB10A2`, `D32F_S8`, integer, BC) use `"raw"`
/// (strict bit-exact comparison).
pub fn element_hint_for_mtl_format(pixel_format: u32) -> &'static str {
    match pixel_format {
        // Genuine IEEE-754 32-bit float formats:
        // R32Float (55), RG32Float (105), RGBA32Float (125), Depth32Float (252)
        55 | 105 | 125 | 252 => "f32",
        // Genuine IEEE-754 16-bit float formats:
        // R16Float (25), RG16Float (65), RGBA16Float (115)
        25 | 65 | 115 => "f16",
        // All other formats enforce strict bit-exact memcmp.
        _ => "raw",
    }
}

// ============================================================================
// Minimal JSON formatting & parsing helpers (zero external deps)
// ============================================================================

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(opt: Option<&str>) -> String {
    match opt {
        Some(v) => json_str(v),
        None => "null".to_owned(),
    }
}

fn json_opt_u32(opt: Option<u32>) -> String {
    match opt {
        Some(v) => v.to_string(),
        None => "null".to_owned(),
    }
}

fn json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "0.0".to_owned()
    }
}

#[cfg(test)]
#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(JsonObj),
}

#[cfg(test)]
#[derive(Debug)]
struct JsonObj(BTreeMap<String, JsonVal>);

#[cfg(test)]
impl JsonVal {
    fn as_obj(&self) -> Result<&JsonObj, String> {
        match self {
            Self::Obj(o) => Ok(o),
            _ => Err("expected JSON object".to_owned()),
        }
    }

    fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err("expected JSON string".to_owned()),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err("expected JSON bool".to_owned()),
        }
    }

    fn as_u64(&self) -> Result<u64, String> {
        match self {
            Self::Num(n) => n.parse::<u64>().map_err(|e| format!("bad u64 {n}: {e}")),
            _ => Err("expected JSON number".to_owned()),
        }
    }

    fn as_u32(&self) -> Result<u32, String> {
        match self {
            Self::Num(n) => n.parse::<u32>().map_err(|e| format!("bad u32 {n}: {e}")),
            _ => Err("expected JSON number".to_owned()),
        }
    }

    fn as_f32(&self) -> Result<f32, String> {
        match self {
            Self::Num(n) => n.parse::<f32>().map_err(|e| format!("bad f32 {n}: {e}")),
            _ => Err("expected JSON number".to_owned()),
        }
    }

    fn as_arr(&self) -> Result<&[JsonVal], String> {
        match self {
            Self::Arr(a) => Ok(a),
            _ => Err("expected JSON array".to_owned()),
        }
    }
}

#[cfg(test)]
impl JsonObj {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.0.get(key)
    }

    fn req_str(&self, key: &str) -> Result<String, String> {
        self.get(key).ok_or_else(|| format!("missing {key}"))?.as_str().map(str::to_owned)
    }

    fn opt_str(&self, key: &str) -> Result<Option<String>, String> {
        match self.get(key) {
            None | Some(JsonVal::Null) => Ok(None),
            Some(v) => Ok(Some(v.as_str()?.to_owned())),
        }
    }

    fn req_u32(&self, key: &str) -> Result<u32, String> {
        self.get(key).ok_or_else(|| format!("missing {key}"))?.as_u32()
    }

    fn opt_u32(&self, key: &str) -> Result<Option<u32>, String> {
        match self.get(key) {
            None | Some(JsonVal::Null) => Ok(None),
            Some(v) => Ok(Some(v.as_u32()?)),
        }
    }

    fn req_u64(&self, key: &str) -> Result<u64, String> {
        self.get(key).ok_or_else(|| format!("missing {key}"))?.as_u64()
    }

    fn req_f32(&self, key: &str) -> Result<f32, String> {
        self.get(key).ok_or_else(|| format!("missing {key}"))?.as_f32()
    }

    fn req_bool(&self, key: &str) -> Result<bool, String> {
        self.get(key).ok_or_else(|| format!("missing {key}"))?.as_bool()
    }

    fn req_arr(&self, key: &str) -> Result<&[JsonVal], String> {
        self.get(key).ok_or_else(|| format!("missing {key}"))?.as_arr()
    }

    fn req_u32x3(&self, key: &str) -> Result<[u32; 3], String> {
        let a = self.req_arr(key)?;
        if a.len() != 3 {
            return Err(format!("{key} must have 3 elements"));
        }
        Ok([a[0].as_u32()?, a[1].as_u32()?, a[2].as_u32()?])
    }
}

#[cfg(test)]
struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

#[cfg(test)]
impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek().ok_or("unexpected EOF")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => self.expect_lit(b"true").map(|()| JsonVal::Bool(true)),
            b'f' => self.expect_lit(b"false").map(|()| JsonVal::Bool(false)),
            b'n' => self.expect_lit(b"null").map(|()| JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num().map(JsonVal::Num),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".to_owned());
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.bytes.get(self.pos..self.pos + 4).ok_or("bad \\u")?;
                            let hex_str = std::str::from_utf8(hex).map_err(|_| "bad \\u utf8")?;
                            let code = u32::from_str_radix(hex_str, 16).map_err(|_| "bad \\u hex")?;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                            self.pos += 4;
                        }
                        other => return Err(format!("unknown escape \\{}", other as char)),
                    }
                }
                _ => {
                    // Decode full UTF-8 sequence starting at pos - 1.
                    let start = self.pos - 1;
                    let tail = std::str::from_utf8(&self.bytes[start..]).map_err(|_| "bad utf8")?;
                    let ch = tail.chars().next().ok_or("eof in string")?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated string".to_owned())
    }

    fn parse_num(&mut self) -> Result<String, String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map(str::to_owned)
            .map_err(|_| "bad number utf8".to_owned())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(JsonObj(map)));
        }
        loop {
            let key = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(JsonObj(map)));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

#[cfg(test)]
fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser { bytes: input.as_bytes(), pos: 0 };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(val)
}

// ============================================================================
// Windows / Metal GPU-ordered Compute Capture Seam
// ============================================================================

#[cfg(windows)]
mod live {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::sync::Arc;

    use victory_metal::blit::{BlitEncoder, ReadbackBuffer};
    use victory_metal::ir::{DescriptorEntry, ResourceType};
    use victory_metal::sys;
    use victory_metal::{Buffer, Compute, PassBatch};
    use victory_shader::emit::{
        ROOT_CBV_SPACE, SLOT_STRIDES, USER_DATA_SPACE, USER_VIEW_COUNT, view_heap_limit,
    };
    use victory_shader::native::{ResourceType as GuestResource, RootType};
    use victory_shader::UsedResource;

    use super::{
        BufferBinding, CaptureBudget, CaptureClaim, CaptureManifest, CapturePair,
        CapturedMipLayout, MANIFEST_VERSION, SPARSE_THRESHOLD_BYTES, SamplerBinding,
        SparseResourcePages, TextureBinding, TopLevelEntry, audit_top_level_roots,
        build_null_texture_binding, capture_format_layout, classify_slot_miss,
        compute_replay_heap_slot_count, compute_replay_sampler_heap_slot_count,
        compute_sparse_diff, compute_texture_mip_layouts, config, element_hint_for_mtl_format,
        enabled, record_slot_skip, texture_copy_bytes_per_image, tracker, typed_skip_prefix,
        write_bundle_atomic,
    };
    use crate::backend::metal::{ComputeGrid, MetalBackend, MetalCmd};
    use crate::backend::metal_map::{
        map_address_mode, map_border_color, map_compare_function, map_sampler_filter,
    };
    use crate::backend::metal_render::order_barrier;
    use crate::backend::metal_texture::MetalTexture;
    use crate::backend::metal_views::{self, NoRange, Request};
    use crate::descriptor::View;

    /// Outcome of probing a descriptor heap slot during shader capture.
    pub(crate) enum CaptureSlotProbe {
        Slot(DescriptorEntry, Option<View>),
        Empty,
        PastMemoryBase { memory_base: u32 },
        MissingHeap,
    }

    /// Count `Compute::Dispatch` and `Compute::DispatchIndirect` steps executed under `title_pso_handle`
    /// (excluding translator helper dispatches bound under helper pipelines).
    pub(crate) fn count_title_dispatches(steps: &[Compute<'_>], title_pso_handle: u64) -> usize {
        let mut current_pso: Option<u64> = None;
        let mut count = 0usize;
        for step in steps {
            match step {
                Compute::Pipeline { pipeline, .. } => {
                    current_pso = Some(pipeline.handle());
                }
                Compute::Dispatch { .. } | Compute::DispatchIndirect { .. } => {
                    if current_pso == Some(title_pso_handle) {
                        count += 1;
                    }
                }
                _ => {}
            }
        }
        count
    }

    /// Resolve the exact live `MTLBuffer` + offset whose GPU address matches `expected_gpu_va`,
    /// never blocking on submission/mapping locks (`title_window_now` + lock-free pool section lookup).
    /// Returns `None` on miss or GPU-VA mismatch (fail closed; never blit an incoherent buffer).
    fn resolve_exact_buffer_source(
        backend: &MetalBackend,
        va: u64,
        copy_len: u64,
        expected_gpu_va: u64,
    ) -> Option<(Buffer, u64)> {
        if let Some((source, offset)) = backend.title_window_now(va, copy_len)
            && source.span_live()
            && offset.checked_add(copy_len).is_some_and(|e| e <= source.len)
            && source.gpu_address.checked_add(offset) == Some(expected_gpu_va)
        {
            return Some((source, offset));
        }
        if let Some((source, offset)) = victory_metal::pool::buffer_for_gpu_va(expected_gpu_va, copy_len)
            && source.span_live()
            && offset.checked_add(copy_len).is_some_and(|e| e <= source.len)
            && source.gpu_address.checked_add(offset) == Some(expected_gpu_va)
        {
            return Some((source, offset));
        }
        None
    }

    /// Fast predicate used by the compute encoder isolation loop.
    pub(crate) fn wants_compute(cmd: &MetalCmd, frame_3d: u64) -> bool {
        if !enabled() {
            return false;
        }
        let Some(cfg) = config() else { return false };
        let guard = tracker().lock().unwrap_or_else(|e| e.into_inner());
        guard.wants(cfg, &cmd.shader.hash, frame_3d)
    }

    enum PreBufferSource {
        Gpu {
            pre_rb: ReadbackBuffer,
            source: Buffer,
            source_offset: u64,
        },
        Inline(Vec<u8>),
    }

    struct CapturedBufferPre {
        binding: BufferBinding,
        pre: PreBufferSource,
        copy_len: u64,
    }

    enum PreTextureSource {
        Gpu {
            pre_rb: ReadbackBuffer,
            backing: Arc<MetalTexture>,
            backing_type: u32,
            backing_pixel: u32,
            view_pixel: u32,
            first_slice: u32,
            slices: u32,
            mip_layouts: Vec<CapturedMipLayout>,
            total_bytes: u64,
        },
        Inline(Vec<u8>),
    }

    struct CapturedTexturePre {
        binding: TextureBinding,
        pre: PreTextureSource,
    }

    struct IndirectCaptureSource {
        buffer: Buffer,
        offset: u64,
        /// True when a helper translation step runs inside the same compute encoder
        /// (so the resolved 12-byte grid must be read back post-dispatch).
        read_post: bool,
    }

    pub(crate) struct PendingCapture {
        claim: CaptureClaim,
        output_dir: PathBuf,
        manifest: CaptureManifest,
        pair: Option<CapturePair>,
        top_bytes: Vec<u8>,
        indirect_rb_pre: Option<(ReadbackBuffer, Buffer)>,
        indirect_post: Option<IndirectCaptureSource>,
        buffers: Vec<CapturedBufferPre>,
        textures: Vec<CapturedTexturePre>,
        budget: CaptureBudget,
    }

    enum PreBufferPost {
        Gpu {
            pre_rb: ReadbackBuffer,
            _source: Buffer,
        },
        Inline(Vec<u8>),
    }

    struct CapturedBufferPost {
        id: u32,
        pre: PreBufferPost,
        post_rb: Option<ReadbackBuffer>,
    }

    enum PreTexturePost {
        Gpu {
            pre_rb: ReadbackBuffer,
            _backing: Arc<MetalTexture>,
        },
        Inline(Vec<u8>),
    }

    struct CapturedTexturePost {
        id: u32,
        pre: PreTexturePost,
        post_rb: Option<ReadbackBuffer>,
    }

    /// Owned readback state published on the async command-buffer completion worker.
    pub(crate) struct Readback {
        claim: CaptureClaim,
        output_dir: PathBuf,
        manifest: CaptureManifest,
        pair: Option<CapturePair>,
        top_bytes: Vec<u8>,
        indirect_rb: Option<(ReadbackBuffer, Buffer)>,
        buffers: Vec<CapturedBufferPost>,
        textures: Vec<CapturedTexturePost>,
    }

    /// Copy one texture slice into a readback buffer, passing the appropriate depth/stencil
    /// `WMTBlitOption` when `backing_pixel` is `Depth32Float_Stencil8` (260) and passing
    /// non-zero `bytesPerImage` for all 3D texture mips (even when `size[2] == 1`).
    #[allow(clippy::too_many_arguments)]
    fn encode_texture_download(
        blit: &mut BlitEncoder,
        backing: &MetalTexture,
        backing_type: u32,
        backing_pixel: u32,
        view_pixel: u32,
        slice: u32,
        metal_mip: u32,
        size: [u64; 3],
        dst: &Buffer,
        dst_off: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
    ) {
        let bpi = texture_copy_bytes_per_image(backing_type, size[2], bytes_per_image);
        if backing_pixel == sys::WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8.0 {
            let options = if view_pixel == sys::WMTPixelFormat::WMTPixelFormatX32_Stencil8.0
                || view_pixel == sys::WMTPixelFormat::WMTPixelFormatStencil8.0
            {
                sys::WMTBlitOption::WMTBlitOptionStencilFromDepthStencil.0
            } else {
                sys::WMTBlitOption::WMTBlitOptionDepthFromDepthStencil.0
            };
            // SAFETY: `backing.texture` and `dst` are retained in `PendingCapture`/`Readback`
            // until the command buffer finishes.
            unsafe {
                blit.download_plane(sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption {
                    type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToBufferWithBlitOption,
                    reserved: [0; 3],
                    next: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
                    src: backing.texture.handle(),
                    slice,
                    level: metal_mip as u16,
                    options,
                    origin: sys::WMTOrigin { x: 0, y: 0, z: 0 },
                    size: sys::WMTSize { width: size[0], height: size[1], depth: size[2] },
                    dst: dst.handle(),
                    offset: dst_off,
                    bytes_per_row,
                    bytes_per_image: bpi,
                });
            }
        } else {
            blit.copy_from_texture_to_buffer(
                &backing.texture,
                slice,
                metal_mip,
                [0, 0, 0],
                size,
                dst,
                dst_off,
                bytes_per_row,
                bpi,
            );
        }
    }

    fn resource_type_name(kind: ResourceType) -> String {
        match kind {
            ResourceType::Table => "table".to_owned(),
            ResourceType::Constant => "constant".to_owned(),
            ResourceType::Cbv => "cbv".to_owned(),
            ResourceType::Srv => "srv".to_owned(),
            ResourceType::Uav => "uav".to_owned(),
            ResourceType::Sampler => "sampler".to_owned(),
            ResourceType::Other(v) => format!("other_{v}"),
        }
    }

    fn descriptor_slot(cmd: &MetalCmd, resource: &UsedResource) -> Option<u32> {
        let translated = cmd.shader.translated()?;
        if resource.root != RootType::Table
            || translated
                .host
                .user_data
                .iter()
                .any(|word| word.root == RootType::Other(USER_VIEW_COUNT))
        {
            return None;
        }
        let table = translated.host.user_data.iter().find(|word| {
            word.root == RootType::Table && word.slot == resource.slot && word.dword == 0
        })?;
        let constants = cmd.pso.top_level.layout.iter().find(|location| {
            location.kind == ResourceType::Constant
                && location.space == USER_DATA_SPACE
                && location.slot == 0
        })?;
        let at = usize::try_from(u64::from(constants.offset) + u64::from(table.index) * 4).ok()?;
        let base = u32::from_le_bytes(cmd.top.get(at..at + 4)?.try_into().ok()?);
        let index = base.wrapping_add(resource.table_offset_dwords.wrapping_mul(4)) >> 5;
        let limit = view_heap_limit();
        Some(if limit == 0 { index } else { index.min(limit) })
    }

    fn collect_candidate_slots(
        backend: &MetalBackend,
        cmd: &MetalCmd,
    ) -> (Vec<u32>, BTreeSet<u32>, Option<String>) {
        let mut slots = BTreeSet::new();
        let mut uav_slots = BTreeSet::new();

        if let Some(exact) = cmd.heap_slots.as_deref() {
            slots.extend(exact.iter().copied());
        }
        if let Some(binding) = cmd.binding_slots.as_deref() {
            slots.extend(binding.iter().copied());
        }
        if let Some(ref resolved) = cmd.resolve_slots {
            slots.extend(resolved.slots.iter().copied());
            slots.extend(resolved.store_only.iter().copied());
            uav_slots.extend(resolved.store_only.iter().copied());
        }
        for deferred in &cmd.deferred_slots {
            slots.insert(deferred.twin.unwrap_or(deferred.index));
        }
        if let Some(ref writes) = cmd.depth_images.writes {
            slots.extend(writes.iter().copied());
            uav_slots.extend(writes.iter().copied());
        }
        if let Some(translated) = cmd.shader.translated() {
            for res in &translated.used {
                if let Some(slot) = descriptor_slot(cmd, res) {
                    slots.insert(slot);
                    if res.kind == GuestResource::Uav {
                        uav_slots.insert(slot);
                    }
                }
            }
        }
        for window in &cmd.const_windows.windows {
            if let Some((_, slot)) = window.slot {
                slots.insert(slot);
            }
        }
        // Single-lock bounded scan for bindless compute shaders (`cmd.heap_slots.is_none()`).
        // If `memory_base > cap` (or heap missing), flag incomplete bindless discovery so the
        // bundle is never falsely marked `replayable = true`.
        let mut bindless_incomplete = None;
        if cmd.heap_slots.is_none() && cmd.heap.is_some() {
            const BINDLESS_SCAN_CAP: u32 = 4096;
            let (active, memory_base) = backend.scan_capture_heap_slots(cmd, BINDLESS_SCAN_CAP);
            slots.extend(active);
            match memory_base {
                None => {
                    bindless_incomplete =
                        Some("heap: missing view heap during bindless discovery".to_owned());
                }
                Some(base) if base > BINDLESS_SCAN_CAP => {
                    bindless_incomplete = Some(format!(
                        "heap: incomplete bindless discovery (cmd.heap_slots=None; scanned 0..{BINDLESS_SCAN_CAP} of memory_base={base})"
                    ));
                }
                Some(_) => {}
            }
        }
        (slots.into_iter().collect(), uav_slots, bindless_incomplete)
    }

    fn sampler_words_to_binding(
        id: u32,
        binding_kind: &str,
        slot: u32,
        top_offset: Option<u32>,
        w: &[u32; 13],
    ) -> Option<SamplerBinding> {
        let f = map_sampler_filter(w[0] as i32)?;
        let s_addr = map_address_mode(w[1] as i32)? as u32;
        let t_addr = map_address_mode(w[2] as i32)? as u32;
        let r_addr = map_address_mode(w[3] as i32)? as u32;
        let lod_bias = f32::from_bits(w[4]);
        let rgba = [
            f32::from_bits(w[7]),
            f32::from_bits(w[8]),
            f32::from_bits(w[9]),
            f32::from_bits(w[10]),
        ];
        let border = map_border_color(rgba);
        let compare = if f.compare {
            map_compare_function(w[6] as i32)? as u32
        } else {
            7 // MTLCompareFunctionAlways
        };
        Some(SamplerBinding {
            id,
            binding_kind: binding_kind.to_owned(),
            slot,
            top_offset,
            min_filter: f.min_filter as u32,
            mag_filter: f.mag_filter as u32,
            mip_filter: f.mip_filter as u32,
            s_address_mode: s_addr,
            t_address_mode: t_addr,
            r_address_mode: r_addr,
            border_color: border.border_color as u32,
            compare_function: compare,
            lod_min_clamp: f32::from_bits(w[11]).max(0.0),
            lod_max_clamp: f32::from_bits(w[12]).min(1000.0),
            max_anisotropy: if f.anisotropic { w[5].clamp(1, 16) } else { 1 },
            lod_bias,
        })
    }

    fn console_sampler_to_words(console: &[u32; 27]) -> [u32; 13] {
        let d = crate::sampler::console(console, true);
        [
            d.Filter.0 as u32,
            d.AddressU.0 as u32,
            d.AddressV.0 as u32,
            d.AddressW.0 as u32,
            d.MipLODBias.to_bits(),
            d.MaxAnisotropy,
            d.ComparisonFunc.0 as u32,
            d.BorderColor[0].to_bits(),
            d.BorderColor[1].to_bits(),
            d.BorderColor[2].to_bits(),
            d.BorderColor[3].to_bits(),
            d.MinLOD.to_bits(),
            d.MaxLOD.to_bits(),
        ]
    }

    fn resolve_buffer_va_and_size(view: &View, entry: DescriptorEntry) -> Option<(u64, u64, Option<u32>)> {
        let named = match view {
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as crate::object::This)
                    .map(|(ptr, len)| (ptr as u64, len))
            }
            _ => None,
        };
        let (req, _) = metal_views::buffer_request(view, named, true);
        let entry_size = entry.metadata & 0xffff_ffff;
        match req {
            Ok(Request::Range { va, bytes }) => {
                let sz = if entry_size > 0 { bytes.min(entry_size) } else { bytes };
                Some((va, sz, None))
            }
            Err(NoRange::Typed { va, bytes, format }) => {
                let sz = if entry_size > 0 { bytes.min(entry_size) } else { bytes };
                let mtl_fmt = crate::backend::metal_map::map_pixel_format(format as i32)
                    .map(|f| f as u32);
                Some((va, sz, mtl_fmt))
            }
            _ => None,
        }
    }

    /// Pre-dispatch GPU-ordered capture hook (called immediately before `passes.compute_with_live_objects`).
    pub(crate) fn capture_pre(
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        cmd: &MetalCmd,
        frame_3d: u64,
        top_bytes: &[u8],
        steps: &[Compute<'_>],
    ) -> Option<PendingCapture> {
        if !enabled() {
            return None;
        }
        let cfg = config()?;
        let (claim, dispatch_seq) = CaptureClaim::begin(cfg, &cmd.shader.hash, frame_3d)?;

        let mut budget = CaptureBudget::new(cfg.max_bytes);
        let _ = budget.try_reserve(top_bytes.len() as u64);

        let mut skipped_slots: Vec<String> = Vec::new();
        let mut skipped_slot_reasons: Vec<String> = Vec::new();
        let mut unresolved_roots: Vec<String> = Vec::new();
        let mut patched_top_offsets: BTreeSet<u32> = BTreeSet::new();
        let mut reported_top_offsets: BTreeSet<u32> = BTreeSet::new();

        let note_skip = |skipped: &mut Vec<String>, reasons: &mut Vec<String>, reason: String| {
            tracing::warn!(hash = %cmd.shader.hash, %reason, "[vm-shader-capture] skipped resource");
            record_slot_skip(skipped, reasons, reason, true);
        };
        let note_nonfatal_skip = |skipped: &mut Vec<String>, reasons: &mut Vec<String>, reason: String| {
            tracing::debug!(hash = %cmd.shader.hash, %reason, "[vm-shader-capture] skipped empty/null slot (non-fatal)");
            record_slot_skip(skipped, reasons, reason, false);
        };

        let (grid, grid_is_indirect, indirect_src) = match &cmd.grid {
            ComputeGrid::Direct(groups) => (*groups, false, None),
            ComputeGrid::Indirect(_) => {
                let title_pso = cmd.pso.pso.handle();
                let mut current_pso: Option<u64> = None;
                let mut has_helper_dispatch = false;
                let mut indirect_step = None;
                for s in steps {
                    match s {
                        Compute::Pipeline { pipeline, .. } => {
                            current_pso = Some(pipeline.handle());
                        }
                        Compute::Dispatch { .. } => {
                            if current_pso != Some(title_pso) {
                                has_helper_dispatch = true;
                            }
                        }
                        Compute::DispatchIndirect { buffer, offset } => {
                            if current_pso == Some(title_pso) {
                                indirect_step = Some(((*buffer).clone(), *offset));
                            } else {
                                has_helper_dispatch = true;
                            }
                        }
                        _ => {}
                    }
                }
                let src = indirect_step.map(|(buffer, offset)| IndirectCaptureSource {
                    buffer,
                    offset,
                    read_post: has_helper_dispatch,
                });
                ([0, 0, 0], true, src)
            }
        };

        let top_level_layout: Vec<TopLevelEntry> = cmd
            .pso
            .top_level
            .layout
            .iter()
            .map(|l| TopLevelEntry {
                kind: resource_type_name(l.kind),
                space: l.space,
                slot: l.slot,
                offset: l.offset,
                size: l.size,
            })
            .collect();

        // Collect static samplers from translated host metadata.
        let mut samplers: Vec<SamplerBinding> = Vec::new();
        let mut next_sampler_id = 0u32;
        if let Some(translated) = cmd.shader.translated() {
            let static_smps = crate::backend::metal::static_samplers(&translated.host);
            if !static_smps.is_empty() {
                let static_top_offset = cmd
                    .pso
                    .top_level
                    .layout
                    .last()
                    .filter(|l| l.kind == ResourceType::Table)
                    .map(|l| l.offset);
                let mut all_static_mapped = static_top_offset.is_some();
                for (slot, smp) in static_smps.iter().enumerate() {
                    let words = crate::backend::metal_static_samplers::words(smp);
                    if let Some(b) = sampler_words_to_binding(
                        next_sampler_id,
                        "static_table",
                        slot as u32,
                        static_top_offset,
                        &words,
                    ) {
                        samplers.push(b);
                        next_sampler_id += 1;
                    } else {
                        all_static_mapped = false;
                        note_skip(
                            &mut skipped_slots,
                            &mut skipped_slot_reasons,
                            format!("static_sampler[{slot}]: unsupported sampler words"),
                        );
                    }
                }
                if let Some(off) = static_top_offset
                    && all_static_mapped
                {
                    patched_top_offsets.insert(off);
                } else {
                    unresolved_roots.push(format!(
                        "static_sampler_table@{:?}",
                        static_top_offset
                    ));
                }
            }
        }

        // Probe active sampler heap slots in ONE `heaps` lock acquisition.
        let mut max_sampler_slot = 0u32;
        let mut sampler_heap_count = None;
        let mut sampler_heap_complete = true;
        if let Some(ref smp_heap) = cmd.sampler_heap {
            let (active_samplers, smp_count, smp_truncated) =
                backend.scan_capture_sampler_heap(smp_heap, 2048);
            sampler_heap_count = smp_count;
            if smp_truncated {
                sampler_heap_complete = false;
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    "sampler_heap: truncated or unregistered sampler heap".to_owned(),
                );
            }
            for (slot, _entry, view) in active_samplers {
                max_sampler_slot = max_sampler_slot.max(slot + 1);
                let words = match view {
                    Some(View::Sampler(w)) => Some(w),
                    Some(View::ConsoleSampler(c)) => Some(console_sampler_to_words(&c)),
                    _ => None,
                };
                if let Some(w) = words
                    && let Some(b) = sampler_words_to_binding(
                        next_sampler_id,
                        "sampler_heap",
                        slot,
                        None,
                        &w,
                    )
                {
                    samplers.push(b);
                    next_sampler_id += 1;
                } else {
                    sampler_heap_complete = false;
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("sampler_heap[{slot}]: unmapped sampler descriptor"),
                    );
                }
            }
        }

        // Collect active view heap slots, buffers, and textures.
        let (candidate_slots, uav_slot_set, bindless_incomplete) =
            collect_candidate_slots(backend, cmd);
        if let Some(reason) = bindless_incomplete {
            note_skip(&mut skipped_slots, &mut skipped_slot_reasons, reason);
        }
        let (probed_slots, heap_clamp_count) = backend.probe_capture_slots(cmd, &candidate_slots);
        let mut max_heap_slot = 0u32;
        let mut captured_buffers: Vec<CapturedBufferPre> = Vec::new();
        let mut captured_textures: Vec<CapturedTexturePre> = Vec::new();
        let mut next_buf_id = 0u32;
        let mut next_tex_id = 0u32;

        // Open GPU-ordered blit encoder once for all pre-dispatch readbacks.
        passes.drain();
        if !order_barrier(&backend.device, passes) {
            return None;
        }
        passes.drain();
        let mut blit = passes.command_buffer().blit_encoder().ok()?;

        // 1. Capture direct indirect args (12 bytes) pre-dispatch if no helper translation runs.
        let mut indirect_rb_pre = None;
        let mut indirect_post = None;
        if let Some(src) = indirect_src {
            if src.read_post {
                indirect_post = Some(src);
            } else if src.offset.checked_add(12).is_some_and(|e| e <= src.buffer.len)
                && budget.try_reserve(12)
                && let Ok(rb) = ReadbackBuffer::new(&backend.device, 12)
            {
                blit.copy_buffer(&src.buffer, src.offset, rb.buffer(), 0, 12);
                indirect_rb_pre = Some((rb, src.buffer));
            } else {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    "indirect_args: failed to capture 12B grid".to_owned(),
                );
            }
        }
        if grid_is_indirect && indirect_rb_pre.is_none() && indirect_post.is_none() {
            unresolved_roots.push("indirect_grid_args".to_owned());
        }

        // 2. Capture heap slot resources (buffers & textures).
        for (slot, probe) in probed_slots {
            let (entry, view) = match probe {
                CaptureSlotProbe::Slot(entry, view) => (entry, view),
                CaptureSlotProbe::Empty => {
                    let (msg, fatal) = classify_slot_miss(slot, Some(slot.saturating_add(1)));
                    if fatal {
                        note_skip(&mut skipped_slots, &mut skipped_slot_reasons, msg);
                    } else {
                        note_nonfatal_skip(&mut skipped_slots, &mut skipped_slot_reasons, msg);
                    }
                    continue;
                }
                CaptureSlotProbe::PastMemoryBase { memory_base } => {
                    let (msg, _fatal) = classify_slot_miss(slot, Some(memory_base));
                    note_skip(&mut skipped_slots, &mut skipped_slot_reasons, msg);
                    continue;
                }
                CaptureSlotProbe::MissingHeap => {
                    let (msg, _fatal) = classify_slot_miss(slot, None);
                    note_skip(&mut skipped_slots, &mut skipped_slot_reasons, msg);
                    continue;
                }
            };
            if entry.gpu_va == 0 && entry.texture_view_id == 0 {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("heap[{slot}]: non-null descriptor with zero gpu_va and texture_view_id (meta={:#x})", entry.metadata),
                );
                continue;
            }
            max_heap_slot = max_heap_slot.max(slot + 1);
            let is_uav = uav_slot_set.contains(&slot)
                || view
                    .as_ref()
                    .is_some_and(|v| matches!(v, View::Unordered(..) | View::Placed(true, ..)));

            if entry.gpu_va != 0 {
                // Buffer or typed buffer (never truncate mid-buffer while meta_lo claims full size).
                let Some(ref view_ref) = view else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: missing buffer view"),
                    );
                    continue;
                };
                let Some((va, raw_bytes, typed_fmt)) = resolve_buffer_va_and_size(view_ref, entry) else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: unresolved buffer VA/size"),
                    );
                    continue;
                };
                if raw_bytes == 0 {
                    note_nonfatal_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: zero-size buffer view"),
                    );
                    continue;
                }
                if !budget.try_reserve(raw_bytes) {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: buffer {raw_bytes}B exceeds capture budget"),
                    );
                    continue;
                }
                let Some((source, offset)) =
                    resolve_exact_buffer_source(backend, va, raw_bytes, entry.gpu_va)
                else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!(
                            "heap[{slot}]: coherent buffer lookup miss ({raw_bytes}B, entry_va={:#x})",
                            entry.gpu_va
                        ),
                    );
                    continue;
                };
                // A typed view also covers the elements its skip steps over: keep them, so the
                // replay rebuilds the runtime's view (`typed_skip_prefix`). Without them (out of
                // budget or before the source) the replay calls a skipped view inconclusive.
                let meta_hi = (entry.metadata >> 32) as u32;
                let prefix = typed_fmt
                    .and_then(capture_format_layout)
                    .and_then(|(_, _, elem)| typed_skip_prefix(meta_hi, elem, offset))
                    .filter(|&prefix| prefix == 0 || budget.try_reserve(prefix))
                    .unwrap_or(0);
                let copy_len = raw_bytes + prefix;
                let Ok(pre_rb) = ReadbackBuffer::new(&backend.device, copy_len as usize) else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: ReadbackBuffer alloc failed ({copy_len}B)"),
                    );
                    continue;
                };
                blit.copy_buffer(&source, offset - prefix, pre_rb.buffer(), 0, copy_len);
                let id = next_buf_id;
                next_buf_id += 1;
                let element_hint = typed_fmt
                    .map(element_hint_for_mtl_format)
                    .unwrap_or("u32")
                    .to_owned();
                captured_buffers.push(CapturedBufferPre {
                    binding: BufferBinding {
                        id,
                        binding_kind: "heap_slot".to_owned(),
                        heap_slot: Some(slot),
                        top_offset: None,
                        original_gpu_va: entry.gpu_va,
                        meta_lo: entry.metadata as u32,
                        meta_hi,
                        size_bytes: raw_bytes,
                        is_uav,
                        element_hint,
                        typed_pixel_format: typed_fmt,
                        typed_prefix_bytes: prefix,
                        file: format!("buffers/buf_{id}.bin"),
                        golden_file: None,
                        golden_mode: "none".to_owned(),
                    },
                    pre: PreBufferSource::Gpu {
                        pre_rb,
                        source,
                        source_offset: offset - prefix,
                    },
                    copy_len,
                });
            } else if entry.texture_view_id != 0 {
                // Null texture sentinel (D3D12 null SRV/UAV backed by shared 1x1 zeroed texture):
                // emit a real 1x1 zeroed TextureBinding so replay writes a valid live gpuResourceID
                // into `heap[slot].texture_view_id` (preventing a Metal GPU page fault).
                if let Some((null_type, null_fmt, null_slices, null_usage)) =
                    backend.probe_null_texture(entry)
                {
                    let id = next_tex_id;
                    let Some((binding, zero_bytes)) = build_null_texture_binding(
                        id,
                        slot,
                        entry.texture_view_id,
                        entry.metadata as u32,
                        (entry.metadata >> 32) as u32,
                        null_type,
                        null_fmt,
                        null_slices,
                        null_usage,
                    ) else {
                        note_skip(
                            &mut skipped_slots,
                            &mut skipped_slot_reasons,
                            format!("heap[{slot}]: unsupported null texture format {null_fmt}"),
                        );
                        continue;
                    };
                    if !budget.try_reserve(zero_bytes.len() as u64) {
                        note_skip(
                            &mut skipped_slots,
                            &mut skipped_slot_reasons,
                            format!("heap[{slot}]: null texture {}B exceeds capture budget", zero_bytes.len()),
                        );
                        continue;
                    }
                    next_tex_id += 1;
                    captured_textures.push(CapturedTexturePre {
                        binding,
                        pre: PreTextureSource::Inline(zero_bytes),
                    });
                    continue;
                }
                // Texture binding (record full backing & view metadata; size relative to Metal mip 0).
                let Some(view_val) = view else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: missing texture view"),
                    );
                    continue;
                };
                let Some(probed) = backend.probe_texture(view_val, entry.texture_view_id) else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: probe_texture returned None"),
                    );
                    continue;
                };
                let backing = &probed.backing;
                let meta = backing.texture.meta();
                let backing_pixel = meta.map_or(backing.pixel.0, |m| m.pixel_format);
                let backing_type = meta.map_or(backing.texture_type().0, |m| m.texture_type);
                let backing_mips = meta
                    .map_or(backing.metal_mips(), |m| m.mipmap_level_count as u32)
                    .max(1);
                let backing_array_length = meta
                    .map_or(backing.slices, |m| m.array_length as u32)
                    .max(1);
                let Some(fmt_layout) = capture_format_layout(probed.format.0)
                    .or_else(|| capture_format_layout(backing_pixel))
                else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: unsupported texture pixel_format {}", probed.format.0),
                    );
                    continue;
                };
                if backing.desc.sample_count > 1 {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: MSAA texture (samples={}) unsupported", backing.desc.sample_count),
                    );
                    continue;
                }
                let first_mip = probed.levels.0;
                let Some(metal_mip) = backing.metal_mip(u32::from(first_mip)) else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!(
                            "heap[{slot}]: guest mip {first_mip} unallocated (alloc_first_mip={})",
                            backing.alloc_first_mip
                        ),
                    );
                    continue;
                };
                // `meta.width`/`meta.height`/`meta.depth` are already at Metal mip 0 (guest mip == alloc_first_mip).
                let backing_w = meta
                    .map_or_else(
                        || backing.desc.width.checked_shr(backing.alloc_first_mip).unwrap_or(0).max(1),
                        |m| m.width,
                    )
                    .max(1);
                let backing_h = meta
                    .map_or_else(
                        || u64::from(backing.desc.height).checked_shr(backing.alloc_first_mip).unwrap_or(0).max(1),
                        |m| m.height,
                    )
                    .max(1);
                let backing_d = meta.map_or(1, |m| m.depth).max(1);
                let slices = u32::from(probed.slices.1).max(1);
                let Some((mip_layouts, total_bytes)) = compute_texture_mip_layouts(
                    backing_w,
                    backing_h,
                    backing_d,
                    backing_type,
                    backing_mips,
                    metal_mip,
                    probed.levels.1,
                    fmt_layout,
                    slices,
                ) else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: texture mip layout overflow"),
                    );
                    continue;
                };
                if total_bytes == 0 || !budget.try_reserve(total_bytes) {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: texture {total_bytes}B exceeds capture budget"),
                    );
                    continue;
                }
                let Ok(pre_rb) = ReadbackBuffer::new(&backend.device, total_bytes as usize) else {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("heap[{slot}]: texture ReadbackBuffer alloc failed"),
                    );
                    continue;
                };
                let first_slice = u32::from(probed.slices.0);
                for layout in &mip_layouts {
                    for s in 0..slices {
                        let dst_off = layout.base_offset + layout.slice_stride * u64::from(s);
                        encode_texture_download(
                            &mut blit,
                            backing,
                            backing_type,
                            backing_pixel,
                            probed.format.0,
                            first_slice + s,
                            layout.metal_mip,
                            layout.dims,
                            pre_rb.buffer(),
                            dst_off,
                            layout.bytes_per_row,
                            layout.bytes_per_image,
                        );
                    }
                }
                let bytes_per_row = mip_layouts[0].bytes_per_row;
                let bytes_per_image = mip_layouts[0].bytes_per_image;
                let captured_mips = mip_layouts.len() as u32;
                let id = next_tex_id;
                next_tex_id += 1;
                captured_textures.push(CapturedTexturePre {
                    binding: TextureBinding {
                        id,
                        heap_slot: Some(slot),
                        top_offset: None,
                        original_resource_id: entry.texture_view_id,
                        backing_texture_type: backing_type,
                        backing_mip_count: backing_mips,
                        backing_array_length,
                        alloc_first_mip: backing.alloc_first_mip,
                        texture_type: probed.type_.0,
                        pixel_format: backing_pixel,
                        view_pixel_format: probed.format.0,
                        view_texture_type: probed.type_.0,
                        width: backing_w as u32,
                        height: backing_h as u32,
                        depth: backing_d as u32,
                        mipmap_level_count: backing_mips,
                        array_length: backing_array_length,
                        sample_count: backing.desc.sample_count.max(1),
                        usage: meta.map_or(0x07, |m| m.usage),
                        view_first_mip: probed.levels.0,
                        view_mip_count: probed.levels.1,
                        view_first_slice: probed.slices.0,
                        view_slice_count: probed.slices.1,
                        view_swizzle: probed.swizzle.map(|c| c.0),
                        meta_lo: entry.metadata as u32,
                        meta_hi: (entry.metadata >> 32) as u32,
                        is_uav,
                        element_hint: element_hint_for_mtl_format(probed.format.0).to_owned(),
                        bytes_per_row,
                        bytes_per_image,
                        captured_mips,
                        captured_slices: slices,
                        file: format!("textures/tex_{id}.bin"),
                        golden_file: None,
                        golden_mode: "none".to_owned(),
                    },
                    pre: PreTextureSource::Gpu {
                        pre_rb,
                        backing: backing.clone(),
                        backing_type,
                        backing_pixel,
                        view_pixel: probed.format.0,
                        first_slice,
                        slices,
                        mip_layouts,
                        total_bytes,
                    },
                });
            }
        }

        // 3. Capture guest root descriptors (`cmd.guest_roots`, blit directly from the exact
        // bound `MTLBuffer` owned by `root.trace_binding()`, verified against `top_va` / table VA).
        for root in &cmd.guest_roots {
            let (_va, bytes, at, is_table, buf) = root.trace_binding();
            let top_va = top_bytes
                .get(at as usize..at as usize + 8)
                .and_then(|b| b.try_into().ok())
                .map(u64::from_le_bytes)
                .unwrap_or(0);
            if top_va == 0 {
                continue;
            }
            let expected_gpu_va = if is_table {
                cmd.tables
                    .iter()
                    .find(|(o, _)| *o == at)
                    .map(|(_, e)| e.gpu_va)
                    .unwrap_or(0)
            } else {
                top_va
            };
            if expected_gpu_va == 0 || bytes == 0 || !buf.span_live() {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("guest_root@{at}: empty, null, or stale span"),
                );
                unresolved_roots.push(format!("guest_root@{at}"));
                reported_top_offsets.insert(at);
                continue;
            }
            let offset = buf
                .guest_window
                .map(|(_, _, off)| off)
                .or_else(|| expected_gpu_va.checked_sub(buf.gpu_address));
            let Some(offset) = offset.filter(|&off| {
                buf.gpu_address.checked_add(off) == Some(expected_gpu_va)
                    && off.checked_add(bytes).is_some_and(|e| e <= buf.len)
            }) else {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!(
                        "guest_root@{at}: bound buffer GPU-VA mismatch or out of bounds (expected={expected_gpu_va:#x}, buf_va={:#x})",
                        buf.gpu_address
                    ),
                );
                unresolved_roots.push(format!("guest_root@{at}:va_mismatch"));
                reported_top_offsets.insert(at);
                continue;
            };
            if !budget.try_reserve(bytes) {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("guest_root@{at}: {bytes}B exceeds capture budget"),
                );
                unresolved_roots.push(format!("guest_root@{at}:budget"));
                reported_top_offsets.insert(at);
                continue;
            }
            let Ok(pre_rb) = ReadbackBuffer::new(&backend.device, bytes as usize) else {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("guest_root@{at}: ReadbackBuffer alloc failed"),
                );
                unresolved_roots.push(format!("guest_root@{at}:alloc_fail"));
                reported_top_offsets.insert(at);
                continue;
            };
            let source = buf.clone();
            blit.copy_buffer(&source, offset, pre_rb.buffer(), 0, bytes);
            let is_uav = cmd.pso.uav_root_offsets.contains(&at)
                || cmd.pso.uav_table_offsets.contains(&at);
            let id = next_buf_id;
            next_buf_id += 1;
            patched_top_offsets.insert(at);
            captured_buffers.push(CapturedBufferPre {
                binding: BufferBinding {
                    id,
                    binding_kind: if is_table { "one_view_table" } else { "root_descriptor" }.to_owned(),
                    heap_slot: None,
                    top_offset: Some(at),
                    original_gpu_va: expected_gpu_va,
                    meta_lo: bytes.min(u64::from(u32::MAX)) as u32,
                    meta_hi: 0,
                    size_bytes: bytes,
                    is_uav,
                    element_hint: "u32".to_owned(),
                    typed_pixel_format: None,
                    typed_prefix_bytes: 0,
                    file: format!("buffers/buf_{id}.bin"),
                    golden_file: None,
                    golden_mode: "none".to_owned(),
                },
                pre: PreBufferSource::Gpu {
                    pre_rb,
                    source,
                    source_offset: offset,
                },
                copy_len: bytes,
            });
        }

        // 3b. Capture constant-window root CBVs (`cmd.const_windows.windows`).
        let const_window_zero_va = backend.const_window_zero();
        for window in &cmd.const_windows.windows {
            let at = window.at as usize;
            let top_va = top_bytes
                .get(at..at + 8)
                .and_then(|b| b.try_into().ok())
                .map(u64::from_le_bytes)
                .unwrap_or(0);
            if top_va == 0 {
                continue;
            }
            if patched_top_offsets.contains(&window.at) {
                continue;
            }
            let win_bytes = u64::from(window.bytes).max(16);
            if const_window_zero_va == Some(top_va) {
                if !budget.try_reserve(win_bytes) {
                    note_skip(
                        &mut skipped_slots,
                        &mut skipped_slot_reasons,
                        format!("const_window@{}: zero buffer {win_bytes}B exceeds budget", window.at),
                    );
                    unresolved_roots.push(format!("const_window@{}:budget", window.at));
                    reported_top_offsets.insert(window.at);
                    continue;
                }
                let id = next_buf_id;
                next_buf_id += 1;
                patched_top_offsets.insert(window.at);
                captured_buffers.push(CapturedBufferPre {
                    binding: BufferBinding {
                        id,
                        binding_kind: "const_window".to_owned(),
                        heap_slot: None,
                        top_offset: Some(window.at),
                        original_gpu_va: top_va,
                        meta_lo: win_bytes.min(u64::from(u32::MAX)) as u32,
                        meta_hi: 0,
                        size_bytes: win_bytes,
                        is_uav: false,
                        element_hint: "raw".to_owned(),
                        typed_pixel_format: None,
                        typed_prefix_bytes: 0,
                        file: format!("buffers/buf_{id}.bin"),
                        golden_file: None,
                        golden_mode: "none".to_owned(),
                    },
                    pre: PreBufferSource::Inline(vec![0u8; win_bytes as usize]),
                    copy_len: win_bytes,
                });
                continue;
            }
            let resolved = window.slot.and_then(|(heap_addr, slot)| {
                let (entry, view) = backend
                    .probe_capture_heap_slot(heap_addr, slot)
                    .or_else(|| backend.probe_capture_descriptor(cmd, slot))?;
                let view_ref = view.as_ref()?;
                let (va, raw_bytes, _) = resolve_buffer_va_and_size(view_ref, entry)?;
                let copy_len = raw_bytes.min(u64::from(window.bytes));
                if copy_len == 0 {
                    return None;
                }
                let (source, offset) =
                    resolve_exact_buffer_source(backend, va, copy_len, top_va)?;
                Some((source, offset, copy_len))
            });
            let Some((source, offset, copy_len)) = resolved else {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("const_window@{}: unresolved or incoherent backing buffer (top_va={top_va:#x})", window.at),
                );
                unresolved_roots.push(format!("const_window@{}", window.at));
                reported_top_offsets.insert(window.at);
                continue;
            };
            if !budget.try_reserve(copy_len) {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("const_window@{}: {copy_len}B exceeds capture budget", window.at),
                );
                unresolved_roots.push(format!("const_window@{}:budget", window.at));
                reported_top_offsets.insert(window.at);
                continue;
            }
            let Ok(pre_rb) = ReadbackBuffer::new(&backend.device, copy_len as usize) else {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("const_window@{}: ReadbackBuffer alloc failed", window.at),
                );
                unresolved_roots.push(format!("const_window@{}:alloc_fail", window.at));
                reported_top_offsets.insert(window.at);
                continue;
            };
            blit.copy_buffer(&source, offset, pre_rb.buffer(), 0, copy_len);
            let id = next_buf_id;
            next_buf_id += 1;
            patched_top_offsets.insert(window.at);
            captured_buffers.push(CapturedBufferPre {
                binding: BufferBinding {
                    id,
                    binding_kind: "const_window".to_owned(),
                    heap_slot: None,
                    top_offset: Some(window.at),
                    original_gpu_va: top_va,
                    meta_lo: copy_len.min(u64::from(u32::MAX)) as u32,
                    meta_hi: 0,
                    size_bytes: copy_len,
                    is_uav: false,
                    element_hint: "raw".to_owned(),
                    typed_pixel_format: None,
                    typed_prefix_bytes: 0,
                    file: format!("buffers/buf_{id}.bin"),
                    golden_file: None,
                    golden_mode: "none".to_owned(),
                },
                pre: PreBufferSource::Gpu {
                    pre_rb,
                    source,
                    source_offset: offset,
                },
                copy_len,
            });
        }

        // 3c. Capture view-heap `SLOT_STRIDES (srv:t255)` table when bound in `top_level_layout`.
        for l in &cmd.pso.top_level.layout {
            if !(l.kind == ResourceType::Srv
                && l.space == ROOT_CBV_SPACE
                && l.slot == u32::from(SLOT_STRIDES))
            {
                continue;
            }
            let off = l.offset as usize;
            let top_va = top_bytes
                .get(off..off + 8)
                .and_then(|b| b.try_into().ok())
                .map(u64::from_le_bytes)
                .unwrap_or(0);
            if top_va == 0 || patched_top_offsets.contains(&l.offset) {
                continue;
            }
            let Some((strides_buf, strides_offset, copy_len, strides_gpu_va)) =
                backend.probe_view_tables_strides(cmd, &candidate_slots, max_heap_slot)
            else {
                continue;
            };
            if strides_gpu_va != top_va {
                tracing::debug!(
                    hash = %cmd.shader.hash,
                    at = l.offset,
                    top_va = format_args!("{top_va:#x}"),
                    strides_va = format_args!("{strides_gpu_va:#x}"),
                    "[vm-shader-capture] SLOT_STRIDES GPU VA mismatch"
                );
                continue;
            }
            if !budget.try_reserve(copy_len) {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("SLOT_STRIDES(srv:t{})@{}: {copy_len}B exceeds capture budget", l.slot, l.offset),
                );
                unresolved_roots.push(format!("SLOT_STRIDES(srv:t{})@{}:budget", l.slot, l.offset));
                reported_top_offsets.insert(l.offset);
                continue;
            }
            let Ok(pre_rb) = ReadbackBuffer::new(&backend.device, copy_len as usize) else {
                note_skip(
                    &mut skipped_slots,
                    &mut skipped_slot_reasons,
                    format!("SLOT_STRIDES(srv:t{})@{}: ReadbackBuffer alloc failed", l.slot, l.offset),
                );
                unresolved_roots.push(format!("SLOT_STRIDES(srv:t{})@{}:alloc_fail", l.slot, l.offset));
                reported_top_offsets.insert(l.offset);
                continue;
            };
            blit.copy_buffer(&strides_buf, strides_offset, pre_rb.buffer(), 0, copy_len);
            let id = next_buf_id;
            next_buf_id += 1;
            patched_top_offsets.insert(l.offset);
            captured_buffers.push(CapturedBufferPre {
                binding: BufferBinding {
                    id,
                    binding_kind: "slot_strides".to_owned(),
                    heap_slot: None,
                    top_offset: Some(l.offset),
                    original_gpu_va: top_va,
                    meta_lo: copy_len.min(u64::from(u32::MAX)) as u32,
                    meta_hi: 0,
                    size_bytes: copy_len,
                    is_uav: false,
                    element_hint: "u32".to_owned(),
                    typed_pixel_format: None,
                    typed_prefix_bytes: 0,
                    file: format!("buffers/buf_{id}.bin"),
                    golden_file: None,
                    golden_mode: "none".to_owned(),
                },
                pre: PreBufferSource::Gpu {
                    pre_rb,
                    source: strides_buf,
                    source_offset: strides_offset,
                },
                copy_len,
            });
        }

        // 4. Omit raw `buffers/heap.bin` and `buffers/sampler_heap.bin` dumps:
        // `shader_replay.mm` reconstructs both heaps from manifest bindings + slot counts,
        // so dumping unread capture-process GPU addresses would only waste budget & bandwidth.
        let heap_file = None;
        let sampler_heap_file = None;

        // 5. Audit ALL non-constant root pointer slots in `top_level_layout`.
        // Any live non-zero pointer slot that was not captured & reconstructed makes the
        // bundle non-replayable (`replayable = false`) and is recorded in `unresolved_roots`.
        for label in audit_top_level_roots(
            &top_level_layout,
            top_bytes,
            &patched_top_offsets,
            &reported_top_offsets,
            cmd.sampler_heap.is_some(),
            sampler_heap_complete,
        ) {
            tracing::warn!(hash = %cmd.shader.hash, root = %label, "[vm-shader-capture] unresolved root");
            unresolved_roots.push(label);
        }

        blit.try_finish().ok()?;
        let _ = order_barrier(&backend.device, passes);

        let pair = cmd.pso.capture_pair.clone();
        let executed = pair.as_ref().map(CapturePair::executed_file_and_entry);
        let entry_point = executed.map_or_else(|| "vm_main".to_owned(), |(_, entry)| entry.to_owned());
        let shader_file = executed.map(|(file, _)| file.to_owned());
        let threadgroup = cmd.pso.threadgroup.map(|v| v as u32);

        let replayable = !budget.truncated() && skipped_slots.is_empty() && unresolved_roots.is_empty();
        let manifest = CaptureManifest {
            version: MANIFEST_VERSION,
            shader_hash: cmd.shader.hash.clone(),
            shader_file,
            entry_point,
            stage: "compute".to_owned(),
            frame: frame_3d,
            dispatch_seq,
            threadgroup,
            grid,
            grid_is_indirect,
            top_bytes_len: top_bytes.len() as u64,
            top_file: "buffers/top.bin".to_owned(),
            heap_file,
            heap_slot_count: compute_replay_heap_slot_count(max_heap_slot, heap_clamp_count),
            heap_clamp_count: heap_clamp_count.unwrap_or(0),
            sampler_heap_file,
            sampler_heap_slot_count: compute_replay_sampler_heap_slot_count(
                max_sampler_slot,
                sampler_heap_count,
            ),
            top_level_layout,
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers,
            truncated_by_budget: budget.truncated(),
            replayable,
            skipped_slots,
            skipped_slot_reasons,
            unresolved_roots,
            budget_bytes_used: budget.used(),
            budget_bytes_cap: budget.cap(),
            pair: pair.as_ref().map(|pair| pair.manifest(threadgroup)),
        };

        Some(PendingCapture {
            claim,
            output_dir: cfg.output_dir.clone(),
            manifest,
            pair,
            top_bytes: top_bytes.to_vec(),
            indirect_rb_pre,
            indirect_post,
            buffers: captured_buffers,
            textures: captured_textures,
            budget,
        })
    }

    /// Post-dispatch GPU-ordered readback hook (reads back ONLY writable UAVs and any
    /// translated indirect grid args).
    pub(crate) fn capture_post(
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        mut pending: PendingCapture,
    ) -> Option<Readback> {
        passes.drain();
        if !order_barrier(&backend.device, passes) {
            return None;
        }
        passes.drain();
        let mut blit = passes.command_buffer().blit_encoder().ok()?;

        // Read back translated indirect grid args if needed.
        let mut indirect_rb = pending.indirect_rb_pre.take();
        if let Some(src) = pending.indirect_post.take() {
            if src.offset.checked_add(12).is_some_and(|e| e <= src.buffer.len)
                && let Ok(rb) = ReadbackBuffer::new(&backend.device, 12)
            {
                blit.copy_buffer(&src.buffer, src.offset, rb.buffer(), 0, 12);
                indirect_rb = Some((rb, src.buffer));
            } else {
                pending.manifest.unresolved_roots.push("indirect_grid_args_post".to_owned());
            }
        }

        let mut post_buffers = Vec::with_capacity(pending.buffers.len());
        for buf in pending.buffers {
            let id = buf.binding.id;
            let (pre, post_rb) = match buf.pre {
                PreBufferSource::Gpu { pre_rb, source, source_offset } => {
                    let post_rb = if buf.binding.is_uav {
                        if let Ok(rb) = ReadbackBuffer::new(&backend.device, buf.copy_len as usize) {
                            blit.copy_buffer(&source, source_offset, rb.buffer(), 0, buf.copy_len);
                            Some(rb)
                        } else {
                            let msg = format!("buf_{id}: post UAV ReadbackBuffer alloc failed");
                            record_slot_skip(
                                &mut pending.manifest.skipped_slots,
                                &mut pending.manifest.skipped_slot_reasons,
                                msg,
                                true,
                            );
                            None
                        }
                    } else {
                        None
                    };
                    (PreBufferPost::Gpu { pre_rb, _source: source }, post_rb)
                }
                PreBufferSource::Inline(bytes) => (PreBufferPost::Inline(bytes), None),
            };
            pending.manifest.buffers.push(buf.binding);
            post_buffers.push(CapturedBufferPost {
                id,
                pre,
                post_rb,
            });
        }

        let mut post_textures = Vec::with_capacity(pending.textures.len());
        for tex in pending.textures {
            let id = tex.binding.id;
            let (pre, post_rb) = match tex.pre {
                PreTextureSource::Gpu {
                    pre_rb,
                    backing,
                    backing_type,
                    backing_pixel,
                    view_pixel,
                    first_slice,
                    slices,
                    mip_layouts,
                    total_bytes,
                } => {
                    let total_usize = total_bytes as usize;
                    let post_rb = if tex.binding.is_uav && total_usize > 0 {
                        if let Ok(rb) = ReadbackBuffer::new(&backend.device, total_usize) {
                            for layout in &mip_layouts {
                                for s in 0..slices {
                                    let dst_off = layout.base_offset + layout.slice_stride * u64::from(s);
                                    encode_texture_download(
                                        &mut blit,
                                        &backing,
                                        backing_type,
                                        backing_pixel,
                                        view_pixel,
                                        first_slice + s,
                                        layout.metal_mip,
                                        layout.dims,
                                        rb.buffer(),
                                        dst_off,
                                        layout.bytes_per_row,
                                        layout.bytes_per_image,
                                    );
                                }
                            }
                            Some(rb)
                        } else {
                            let msg = format!("tex_{id}: post UAV ReadbackBuffer alloc failed");
                            record_slot_skip(
                                &mut pending.manifest.skipped_slots,
                                &mut pending.manifest.skipped_slot_reasons,
                                msg,
                                true,
                            );
                            None
                        }
                    } else {
                        None
                    };
                    (PreTexturePost::Gpu { pre_rb, _backing: backing }, post_rb)
                }
                PreTextureSource::Inline(bytes) => (PreTexturePost::Inline(bytes), None),
            };
            pending.manifest.textures.push(tex.binding);
            post_textures.push(CapturedTexturePost {
                id,
                pre,
                post_rb,
            });
        }

        blit.try_finish().ok()?;
        let _ = order_barrier(&backend.device, passes);

        pending.manifest.truncated_by_budget = pending.budget.truncated();
        pending.manifest.budget_bytes_used = pending.budget.used();
        pending.manifest.replayable = !pending.manifest.truncated_by_budget
            && pending.manifest.skipped_slots.is_empty()
            && pending.manifest.unresolved_roots.is_empty();

        Some(Readback {
            claim: pending.claim,
            output_dir: pending.output_dir,
            manifest: pending.manifest,
            pair: pending.pair,
            top_bytes: pending.top_bytes,
            indirect_rb,
            buffers: post_buffers,
            textures: post_textures,
        })
    }

    impl Readback {
        /// Called on the async completion worker once the command buffer completes.
        /// # Safety
        /// GPU writes to every [`ReadbackBuffer`] must have completed.
        pub(crate) unsafe fn publish(&self) {
            let mut manifest = self.manifest.clone();

            // Resolve indirect grid dims from the 12-byte GPU readback.
            if let Some((ref rb, _)) = self.indirect_rb {
                // SAFETY: caller guarantees the GPU command buffer writing `rb` has completed.
                let bytes = unsafe { rb.bytes() };
                if bytes.len() >= 12 {
                    manifest.grid = [
                        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                    ];
                }
            }

            let mut owned_files: Vec<(String, Vec<u8>)> = Vec::new();
            let mut golden_pages: BTreeMap<String, SparseResourcePages> = BTreeMap::new();

            if let Some(ref pair) = self.pair {
                for (file, bytes) in pair.files() {
                    owned_files.push((file.to_owned(), bytes.to_vec()));
                }
            }
            owned_files.push((manifest.top_file.clone(), self.top_bytes.clone()));

            for buf in &self.buffers {
                let pre: &[u8] = match &buf.pre {
                    PreBufferPost::Gpu { pre_rb, .. } => {
                        // SAFETY: caller guarantees the GPU command buffer writing `pre_rb` has completed.
                        unsafe { pre_rb.bytes() }
                    }
                    PreBufferPost::Inline(bytes) => bytes.as_slice(),
                };
                owned_files.push((format!("buffers/buf_{}.bin", buf.id), pre.to_vec()));
                if let Some(ref post_rb) = buf.post_rb {
                    // SAFETY: caller guarantees the GPU command buffer writing `post_rb` has completed.
                    let post = unsafe { post_rb.bytes() };
                    let golden_rel = format!("golden/buf_{}.bin", buf.id);
                    let mode = if post.len() <= SPARSE_THRESHOLD_BYTES {
                        owned_files.push((golden_rel.clone(), post.to_vec()));
                        "full"
                    } else {
                        let (sparse, diff_bytes) = compute_sparse_diff(pre, post);
                        golden_pages.insert(format!("buf_{}", buf.id), sparse);
                        owned_files.push((golden_rel.clone(), diff_bytes));
                        "sparse_pages"
                    };
                    if let Some(entry) = manifest.buffers.iter_mut().find(|b| b.id == buf.id) {
                        entry.golden_file = Some(golden_rel);
                        entry.golden_mode = mode.to_owned();
                    }
                }
            }

            for tex in &self.textures {
                let pre: &[u8] = match &tex.pre {
                    PreTexturePost::Gpu { pre_rb, .. } => {
                        // SAFETY: caller guarantees the GPU command buffer writing `pre_rb` has completed.
                        unsafe { pre_rb.bytes() }
                    }
                    PreTexturePost::Inline(bytes) => bytes.as_slice(),
                };
                owned_files.push((format!("textures/tex_{}.bin", tex.id), pre.to_vec()));
                if let Some(ref post_rb) = tex.post_rb {
                    // SAFETY: caller guarantees the GPU command buffer writing `post_rb` has completed.
                    let post = unsafe { post_rb.bytes() };
                    let golden_rel = format!("golden/tex_{}.bin", tex.id);
                    let mode = if post.len() <= SPARSE_THRESHOLD_BYTES {
                        owned_files.push((golden_rel.clone(), post.to_vec()));
                        "full"
                    } else {
                        let (sparse, diff_bytes) = compute_sparse_diff(pre, post);
                        golden_pages.insert(format!("tex_{}", tex.id), sparse);
                        owned_files.push((golden_rel.clone(), diff_bytes));
                        "sparse_pages"
                    };
                    if let Some(entry) = manifest.textures.iter_mut().find(|t| t.id == tex.id) {
                        entry.golden_file = Some(golden_rel);
                        entry.golden_mode = mode.to_owned();
                    }
                }
            }

            let file_refs: Vec<(&str, &[u8])> = owned_files
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();

            match write_bundle_atomic(&self.output_dir, &manifest, &file_refs, &golden_pages) {
                Ok(path) => {
                    self.claim.mark_succeeded();
                    tracing::info!(
                        hash = %manifest.shader_hash,
                        frame = manifest.frame,
                        seq = manifest.dispatch_seq,
                        grid = ?manifest.grid,
                        tg = ?manifest.threadgroup,
                        buffers = manifest.buffers.len(),
                        textures = manifest.textures.len(),
                        samplers = manifest.samplers.len(),
                        replayable = manifest.replayable,
                        skipped = manifest.skipped_slots.len(),
                        unresolved = manifest.unresolved_roots.len(),
                        bundle = %path.display(),
                        "[vm-shader-capture] wrote compute bundle"
                    );
                    // One line per hash (a hash's bundle is written once): the capture arm's
                    // gate counts `pair hash=` lines against the hash list.
                    tracing::info!("{}", super::pair_log_line(&manifest.shader_hash, manifest.pair.as_ref()));
                }
                Err(error) => {
                    tracing::warn!(
                        hash = %manifest.shader_hash,
                        frame = manifest.frame,
                        %error,
                        "[vm-shader-capture] failed to write compute bundle"
                    );
                }
            }
        }
    }
}

#[cfg(windows)]
pub(crate) use live::{
    CaptureSlotProbe, Readback, capture_post, capture_pre, count_title_dispatches, wants_compute,
};

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing_disabled_and_variants() {
        assert_eq!(parse_config(None, None, None, None), None);
        assert_eq!(parse_config(Some(""), Some("120"), Some("/tmp/x"), Some("32")), None);
        assert_eq!(parse_config(Some("off"), None, None, None), None);
        assert_eq!(parse_config(Some("0"), None, None, None), None);
        assert_eq!(parse_config(Some("not-hex!"), None, None, None), None);

        let exact = parse_config(
            Some("A53A7977fe762268, 0a5ecfee , a53a7977fe762268"),
            Some("150"),
            Some("/work/tmp/bundles"),
            Some("128"),
        )
        .expect("exact hashes");
        assert_eq!(
            exact.filter,
            HashFilter::ExactOrPrefix(vec![
                "a53a7977fe762268".to_owned(),
                "0a5ecfee".to_owned(),
            ])
        );
        assert_eq!(exact.target_frame, 150);
        assert_eq!(exact.output_dir, PathBuf::from("/work/tmp/bundles"));
        assert_eq!(exact.max_bytes, 128 * 1024 * 1024);

        let top = parse_config(Some("top"), None, None, None).expect("top wildcard");
        assert_eq!(top.filter, HashFilter::Wildcard { cap: DEFAULT_WILDCARD_CAP });
        assert_eq!(top.target_frame, DEFAULT_FRAME);
        assert_eq!(top.output_dir, PathBuf::from(DEFAULT_DIR));
        assert_eq!(top.max_bytes, DEFAULT_MAX_MB * 1024 * 1024);

        let star_n = parse_config(Some("*:12"), Some("60"), None, Some("0")).expect("*:12");
        assert_eq!(star_n.filter, HashFilter::Wildcard { cap: 12 });
        assert_eq!(star_n.target_frame, 60);
        assert_eq!(star_n.max_bytes, 1024 * 1024); // clamped to 1 MiB minimum
    }

    #[test]
    fn once_lock_disabled_path_is_false_by_default() {
        // In test environment without VICTORY_METAL_SHADER_CAPTURE_HASHES set,
        // `enabled()` caches `false` via OnceLock<bool>.
        if std::env::var_os(ENV_HASHES).is_none() {
            assert!(!enabled());
            assert!(!enabled());
        }
    }

    #[test]
    fn tracker_respects_frame_hash_dedup_and_exhaustion() {
        let cfg = parse_config(Some("a53a7977,0a5ecfee"), Some("120"), None, None).unwrap();
        let mut t = CaptureTracker::default();
        assert!(!t.wants(&cfg, "a53a7977fe762268", 119));
        assert!(t.wants(&cfg, "a53a7977fe762268", 120));
        assert!(!t.wants(&cfg, "deadbeef12345678", 120));

        // Failed capture releases hash for retry and does not mark captured or exhausted.
        assert!(t.begin_capture(&cfg, "a53a7977fe762268", 120).is_some());
        assert!(!t.wants(&cfg, "a53a7977fe762268", 120));
        t.finish_capture(&cfg, "a53a7977fe762268", false);
        assert!(t.wants(&cfg, "a53a7977fe762268", 120));
        assert!(!t.exhausted);

        // Successful capture permanently claims the hash.
        assert!(t.begin_capture(&cfg, "a53a7977fe762268", 120).is_some());
        t.finish_capture(&cfg, "a53a7977fe762268", true);
        assert!(!t.wants(&cfg, "a53a7977fe762268", 120));
        assert!(!t.exhausted);

        assert!(t.begin_capture(&cfg, "0a5ecfee6b79e13b", 121).is_some());
        t.finish_capture(&cfg, "0a5ecfee6b79e13b", true);
        assert!(t.exhausted);
        assert!(!t.wants(&cfg, "0a5ecfee00000000", 122));

        // Wildcard cap enforcement
        let wcfg = parse_config(Some("top:2"), Some("10"), None, None).unwrap();
        let mut wt = CaptureTracker::default();
        assert!(wt.begin_capture(&wcfg, "1111111111111111", 10).is_some());
        wt.finish_capture(&wcfg, "1111111111111111", true);
        assert!(!wt.exhausted);
        assert!(wt.begin_capture(&wcfg, "2222222222222222", 10).is_some());
        wt.finish_capture(&wcfg, "2222222222222222", true);
        assert!(wt.exhausted);
        assert!(!wt.wants(&wcfg, "3333333333333333", 10));
    }

    #[test]
    fn in_repo_output_dir_is_rejected() {
        let in_repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("shader-captures");
        let in_repo_str = in_repo.to_string_lossy();
        assert_eq!(
            resolve_config(Some("top"), Some("120"), Some(&in_repo_str), Some("64")),
            None,
            "in-repo output directory must be rejected by resolve_config"
        );

        let outside = tempfile::tempdir().unwrap();
        let outside_str = outside.path().to_string_lossy();
        let cfg = resolve_config(Some("top"), Some("120"), Some(&outside_str), Some("64"))
            .expect("out-of-repo directory must be accepted");
        assert_eq!(cfg.output_dir, outside.path());

        let manifest = CaptureManifest {
            version: MANIFEST_VERSION,
            shader_hash: "0a5ecfee6b79e13b".to_owned(),
            shader_file: None,
            entry_point: "vm_main".to_owned(),
            stage: "compute".to_owned(),
            frame: 120,
            dispatch_seq: 1,
            threadgroup: [64, 1, 1],
            grid: [1, 1, 1],
            grid_is_indirect: false,
            top_bytes_len: 16,
            top_file: "buffers/top.bin".to_owned(),
            heap_file: None,
            heap_slot_count: 0,
            heap_clamp_count: 0,
            sampler_heap_file: None,
            sampler_heap_slot_count: 0,
            top_level_layout: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            truncated_by_budget: false,
            replayable: true,
            skipped_slots: Vec::new(),
            skipped_slot_reasons: Vec::new(),
            unresolved_roots: Vec::new(),
            budget_bytes_used: 16,
            budget_bytes_cap: 64 * 1024 * 1024,
            pair: None,
        };
        let err = write_bundle_atomic(&in_repo, &manifest, &[], &BTreeMap::new())
            .expect_err("write_bundle_atomic must refuse in-repo paths");
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn element_hint_classifies_f32_f16_and_raw_strictly() {
        // Genuine 32-bit IEEE-754 float formats only.
        for fmt in [55, 105, 125, 252] {
            assert_eq!(element_hint_for_mtl_format(fmt), "f32", "fmt {fmt}");
        }
        // Genuine 16-bit IEEE-754 float formats only.
        for fmt in [25, 65, 115] {
            assert_eq!(element_hint_for_mtl_format(fmt), "f16", "fmt {fmt}");
        }
        // Unorm/Snorm, packed float, RGB10A2, D32F_S8, integer, and BC formats MUST be strict "raw".
        for fmt in [1, 10, 11, 12, 13, 14, 20, 23, 30, 53, 54, 70, 71, 72, 73, 80, 90, 91, 92, 93, 94, 110, 123, 130, 150, 152, 250, 260] {
            assert_eq!(element_hint_for_mtl_format(fmt), "raw", "fmt {fmt} must be raw");
        }
    }

    #[test]
    fn manifest_json_roundtrip_exact() {
        let manifest = CaptureManifest {
            version: MANIFEST_VERSION,
            shader_hash: "a53a7977fe762268".to_owned(),
            shader_file: Some("shader.metal".to_owned()),
            entry_point: "vm_main".to_owned(),
            stage: "compute".to_owned(),
            frame: 120,
            dispatch_seq: 7,
            threadgroup: [64, 1, 1],
            grid: [240, 135, 1],
            grid_is_indirect: true,
            top_bytes_len: 128,
            top_file: "buffers/top.bin".to_owned(),
            heap_file: Some("buffers/heap.bin".to_owned()),
            heap_slot_count: 512,
            heap_clamp_count: 511,
            sampler_heap_file: Some("buffers/sampler_heap.bin".to_owned()),
            sampler_heap_slot_count: 16,
            top_level_layout: vec![
                TopLevelEntry {
                    kind: "constant".to_owned(),
                    space: 0,
                    slot: 0,
                    offset: 0,
                    size: 64,
                },
                TopLevelEntry {
                    kind: "uav".to_owned(),
                    space: 0,
                    slot: 1,
                    offset: 64,
                    size: 8,
                },
            ],
            buffers: vec![BufferBinding {
                id: 0,
                binding_kind: "heap_slot".to_owned(),
                heap_slot: Some(42),
                top_offset: None,
                original_gpu_va: 0x0000_0010_2030_4000,
                meta_lo: 65536,
                meta_hi: 0,
                size_bytes: 65536,
                is_uav: true,
                element_hint: "u32".to_owned(),
                typed_pixel_format: None,
                typed_prefix_bytes: 0,
                file: "buffers/buf_0.bin".to_owned(),
                golden_file: Some("golden/buf_0.bin".to_owned()),
                golden_mode: "full".to_owned(),
            }],
            textures: vec![TextureBinding {
                id: 0,
                heap_slot: Some(99),
                top_offset: None,
                original_resource_id: 0xfeed_beef_0000_0001,
                backing_texture_type: 3,
                backing_mip_count: 5,
                backing_array_length: 6,
                alloc_first_mip: 2,
                texture_type: 5,
                pixel_format: 115,
                view_pixel_format: 115,
                view_texture_type: 5,
                width: 480,
                height: 480,
                depth: 1,
                mipmap_level_count: 5,
                array_length: 6,
                sample_count: 1,
                usage: 3,
                view_first_mip: 3,
                view_mip_count: 2,
                view_first_slice: 0,
                view_slice_count: 6,
                view_swizzle: [2, 2, 2, 1],
                meta_lo: 0,
                meta_hi: 0,
                is_uav: false,
                element_hint: "f16".to_owned(),
                bytes_per_row: 2048,
                bytes_per_image: 491_520,
                captured_mips: 1,
                captured_slices: 6,
                file: "textures/tex_0.bin".to_owned(),
                golden_file: None,
                golden_mode: "none".to_owned(),
            }],
            samplers: vec![SamplerBinding {
                id: 0,
                binding_kind: "static_table".to_owned(),
                slot: 0,
                top_offset: Some(96),
                min_filter: 1,
                mag_filter: 1,
                mip_filter: 2,
                s_address_mode: 0,
                t_address_mode: 0,
                r_address_mode: 0,
                border_color: 0,
                compare_function: 7,
                lod_min_clamp: 0.0,
                lod_max_clamp: 1000.0,
                max_anisotropy: 4,
                lod_bias: -0.5,
            }],
            truncated_by_budget: false,
            replayable: true,
            skipped_slots: vec!["heap[12]: unsupported format 130".to_owned()],
            skipped_slot_reasons: vec![
                "heap[3]: empty/null descriptor".to_owned(),
                "heap[12]: unsupported format 130".to_owned(),
            ],
            unresolved_roots: vec!["SLOT_MEMORY(srv:t254)@64".to_owned()],
            budget_bytes_used: 1_048_576,
            budget_bytes_cap: 67_108_864,
            pair: None,
        };

        let json = manifest.to_json();
        let decoded = CaptureManifest::from_json(&json).expect("manifest roundtrip");
        assert_eq!(decoded, manifest);
    }

    #[test]
    fn sparse_4k_page_diff_and_reconstruct_exact_roundtrip() {
        // Test > 256 KiB buffer with non-page-aligned tail and multiple scattered changes.
        let total = 300 * 1024 + 137;
        let pre: Vec<u8> = (0..total).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let mut post = pre.clone();

        // Touch page 0, page 37, and final partial tail page.
        post[0] ^= 0x5a;
        post[37 * SPARSE_PAGE_BYTES + 123] ^= 0xff;
        post[37 * SPARSE_PAGE_BYTES + 4095] = 0x42;
        post[total - 1] ^= 0x01;

        let (sparse, diff_bytes) = compute_sparse_diff(&pre, &post);
        assert_eq!(sparse.total_bytes, total as u64);
        assert_eq!(sparse.page_size, SPARSE_PAGE_BYTES as u32);
        assert_eq!(sparse.pages.len(), 3);
        assert_eq!(sparse.pages[0].offset, 0);
        assert_eq!(sparse.pages[0].len, SPARSE_PAGE_BYTES as u32);
        assert_eq!(sparse.pages[1].offset, (37 * SPARSE_PAGE_BYTES) as u64);
        assert_eq!(sparse.pages[2].len, 137);
        assert_eq!(diff_bytes.len(), SPARSE_PAGE_BYTES * 2 + 137);

        let mut map = BTreeMap::new();
        map.insert("buf_0".to_owned(), sparse.clone());
        let json = golden_pages_to_json(&map);
        let parsed_map = golden_pages_from_json(&json).expect("golden_pages roundtrip");
        assert_eq!(parsed_map, map);

        let reconstructed =
            reconstruct_from_sparse(&pre, &parsed_map["buf_0"], &diff_bytes).expect("reconstruct");
        assert_eq!(reconstructed, post);

        // Also test identical pre == post (0 changed pages).
        let (empty_sparse, empty_diff) = compute_sparse_diff(&pre, &pre);
        assert!(empty_sparse.pages.is_empty());
        assert!(empty_diff.is_empty());
        let same = reconstruct_from_sparse(&pre, &empty_sparse, &empty_diff).unwrap();
        assert_eq!(same, pre);
    }

    #[test]
    fn budget_enforcement_clamps_and_flags_truncation() {
        // Non-4-byte-aligned size within budget must NOT truncate or drop tail bytes.
        let mut unaligned = CaptureBudget::new(2048);
        assert_eq!(unaligned.reserve_up_to(1001, 4), 1001);
        assert_eq!(unaligned.used(), 1001);
        assert!(!unaligned.truncated());

        let mut b = CaptureBudget::new(1024);
        assert!(b.try_reserve(512));
        assert_eq!(b.used(), 512);
        assert!(!b.truncated());

        assert!(!b.try_reserve(513));
        assert!(b.truncated());
        assert_eq!(b.used(), 512);

        let got = b.reserve_up_to(600, 24);
        // Remaining 512 bytes aligned down to 24 => 21 * 24 = 504.
        assert_eq!(got, 504);
        assert_eq!(b.used(), 1016);
        assert!(b.truncated());
    }

    #[test]
    fn atomic_bundle_writer_creates_complete_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let manifest = CaptureManifest {
            version: MANIFEST_VERSION,
            shader_hash: "0a5ecfee6b79e13b".to_owned(),
            shader_file: Some("shader.metal".to_owned()),
            entry_point: "vm_main".to_owned(),
            stage: "compute".to_owned(),
            frame: 120,
            dispatch_seq: 1,
            threadgroup: [64, 1, 1],
            grid: [16, 1, 1],
            grid_is_indirect: false,
            top_bytes_len: 16,
            top_file: "buffers/top.bin".to_owned(),
            heap_file: None,
            heap_slot_count: 0,
            heap_clamp_count: 0,
            sampler_heap_file: None,
            sampler_heap_slot_count: 0,
            top_level_layout: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            truncated_by_budget: false,
            replayable: true,
            skipped_slots: Vec::new(),
            skipped_slot_reasons: Vec::new(),
            unresolved_roots: Vec::new(),
            budget_bytes_used: 16,
            budget_bytes_cap: 64 * 1024 * 1024,
            pair: None,
        };
        let top = [1u8; 16];
        let shader_src = b"kernel void vm_main() {}\n";
        let pages = BTreeMap::new();
        let bundle_dir = write_bundle_atomic(
            tmp.path(),
            &manifest,
            &[("buffers/top.bin", &top), ("shader.metal", shader_src)],
            &pages,
        )
        .expect("write bundle");
        assert!(bundle_dir.join("manifest.json").is_file());
        assert!(bundle_dir.join("golden_pages.json").is_file());
        assert_eq!(std::fs::read(bundle_dir.join("shader.metal")).unwrap(), shader_src);
        assert_eq!(std::fs::read(bundle_dir.join("buffers/top.bin")).unwrap(), top);
        let parsed = CaptureManifest::from_json(
            &std::fs::read_to_string(bundle_dir.join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(parsed, manifest);
    }

    #[test]
    fn slot_strides_and_const_window_roots_resolve_cleanly() {
        use std::collections::BTreeSet;
        use victory_shader::emit::{ROOT_CBV_SPACE, SLOT_CONST_WINDOWS, SLOT_STRIDES};

        let mut layout = vec![TopLevelEntry {
            kind: "constant".to_owned(),
            space: 0,
            slot: 0,
            offset: 0,
            size: 64,
        }];
        // 7 const_window root CBVs (space=1, slots 232..=238 at offsets 64..=112)
        for k in 0..7u32 {
            layout.push(TopLevelEntry {
                kind: "cbv".to_owned(),
                space: ROOT_CBV_SPACE,
                slot: u32::from(SLOT_CONST_WINDOWS) + k,
                offset: 64 + k * 8,
                size: 8,
            });
        }
        // SLOT_STRIDES (srv:t255) at offset 120
        layout.push(TopLevelEntry {
            kind: "srv".to_owned(),
            space: ROOT_CBV_SPACE,
            slot: u32::from(SLOT_STRIDES),
            offset: 120,
            size: 8,
        });

        let mut top_bytes = vec![0u8; 128];
        for off in (64..=120).step_by(8) {
            let va = 0x1_0000_0000u64 + (off as u64) * 0x100;
            top_bytes[off..off + 8].copy_from_slice(&va.to_le_bytes());
        }

        // Before patching, all 7 root_cbv slots + SLOT_STRIDES are unresolved.
        let empty = BTreeSet::new();
        let before = audit_top_level_roots(&layout, &top_bytes, &empty, &empty, false, true);
        assert_eq!(before.len(), 8);
        assert!(before.iter().any(|s| s == "SLOT_STRIDES(srv:t255)@120"));
        assert!(before.iter().any(|s| s == "root_cbv(space=1,slot=232)@64"));
        assert!(before.iter().any(|s| s == "root_cbv(space=1,slot=238)@112"));

        // Once all 7 const_windows + SLOT_STRIDES are captured and patched, unresolved_roots is empty.
        let patched: BTreeSet<u32> = (64..=120).step_by(8).collect();
        let after = audit_top_level_roots(&layout, &top_bytes, &patched, &empty, false, true);
        assert!(after.is_empty(), "expected no unresolved roots, got {after:?}");
        let replayable = after.is_empty();
        assert!(replayable);
    }

    #[test]
    fn nonfatal_empty_and_null_slots_keep_bundle_replayable() {
        let mut fatal_skipped = Vec::new();
        let mut all_reasons = Vec::new();

        record_slot_skip(
            &mut fatal_skipped,
            &mut all_reasons,
            "heap[0]: empty/null descriptor".to_owned(),
            false,
        );
        record_slot_skip(
            &mut fatal_skipped,
            &mut all_reasons,
            "heap[4]: null texture sentinel".to_owned(),
            false,
        );
        record_slot_skip(
            &mut fatal_skipped,
            &mut all_reasons,
            "heap[9]: zero-size buffer view".to_owned(),
            false,
        );

        assert!(fatal_skipped.is_empty(), "empty/null slots must not be fatal");
        assert_eq!(all_reasons.len(), 3);
        let replayable = fatal_skipped.is_empty();
        assert!(replayable);

        // Fatal skip does mark bundle non-replayable and is also recorded in reasons.
        record_slot_skip(
            &mut fatal_skipped,
            &mut all_reasons,
            "heap[12]: unsupported texture pixel_format 130".to_owned(),
            true,
        );
        assert_eq!(fatal_skipped.len(), 1);
        assert_eq!(all_reasons.len(), 4);
    }

    fn hints(cap: u32) -> PsoHints {
        PsoHints { tgsize_is_multiple_of_sgwidth: true, immutable_buffers: 1 << 2, max_total_threads: cap }
    }

    fn pair(candidate: Result<PairArtifact, NoPair>, executed: bool) -> CapturePair {
        CapturePair {
            baseline: PairSide { artifact: PairArtifact::Msc(b"MTLB-msc".to_vec()), entry: "main0".to_owned(), hints: hints(64) },
            candidate: candidate.map(|artifact| {
                let fp = match &artifact {
                    PairArtifact::Source { source, .. } => FpProfile::of(source),
                    _ => FpProfile { fast_math: false, transcendental: false },
                };
                (PairSide { artifact, entry: "vm_main".to_owned(), hints: hints(0) }, fp)
            }),
            candidate_executed: executed,
        }
    }

    fn bare_manifest(pair: Option<PairManifest>) -> CaptureManifest {
        CaptureManifest {
            version: MANIFEST_VERSION,
            shader_hash: "0a5ecfee6b79e13b".to_owned(),
            shader_file: None,
            entry_point: "vm_main".to_owned(),
            stage: "compute".to_owned(),
            frame: 120,
            dispatch_seq: 1,
            threadgroup: [64, 1, 1],
            grid: [16, 1, 1],
            grid_is_indirect: false,
            top_bytes_len: 16,
            top_file: "buffers/top.bin".to_owned(),
            heap_file: None,
            heap_slot_count: 0,
            heap_clamp_count: 0,
            sampler_heap_file: None,
            sampler_heap_slot_count: 0,
            top_level_layout: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            truncated_by_budget: false,
            replayable: true,
            skipped_slots: Vec::new(),
            skipped_slot_reasons: Vec::new(),
            unresolved_roots: Vec::new(),
            budget_bytes_used: 16,
            budget_bytes_cap: 64 * 1024 * 1024,
            pair,
        }
    }

    #[test]
    fn pair_keeps_both_artifacts_their_kind_and_pso_hints() {
        // (a): the `.dmsl.metallib` bytes the runtime loaded, the candidate executed.
        let air = pair(Ok(PairArtifact::Air(b"MTLB-air".to_vec())), true);
        assert_eq!(
            air.files(),
            vec![(PAIR_BASELINE_FILE, &b"MTLB-msc"[..]), (PAIR_CANDIDATE_AIR_FILE, &b"MTLB-air"[..])]
        );
        assert_eq!(air.executed_file_and_entry(), (PAIR_CANDIDATE_AIR_FILE, "vm_main"));
        let m = air.manifest([64, 1, 1]);
        assert_eq!(m.executed, "candidate");
        assert_eq!(m.baseline.kind, "msc");
        assert_eq!(m.baseline.entry, "main0");
        assert_eq!(m.baseline.pso.max_total_threads_per_threadgroup, 64, "MSC carries the TG cap");
        assert_eq!(m.baseline.pso.immutable_buffers_mask, 4);
        assert!(m.baseline.pso.threadgroup_size_is_multiple_of_execution_width);
        let c = m.candidate.as_ref().expect("candidate");
        assert_eq!((c.kind.as_str(), c.file.as_str()), ("air", PAIR_CANDIDATE_AIR_FILE));
        assert_eq!(c.pso.max_total_threads_per_threadgroup, 0, "direct MSL never carries the cap");
        assert_eq!(c.pso.threadgroup, [64, 1, 1]);
        assert_eq!(c.compile_options, None, "a binary candidate has no compile options");
        assert_eq!(m.no_pair_reason, None);
        assert!(m.function_constants.is_empty());

        // (b): source plus the options it compiled under; MSC executed.
        let src = "#pragma METAL fp math_mode(fast)\nkernel void vm_main() { float x = metal::exp(1.0f); }\n";
        let source = pair(
            Ok(PairArtifact::Source { source: src.to_owned(), options: SourceCompileOptions::runtime(Some(15)) }),
            false,
        );
        assert_eq!(source.executed_file_and_entry(), (PAIR_BASELINE_FILE, "main0"));
        assert_eq!(source.files()[1], (PAIR_CANDIDATE_SOURCE_FILE, src.as_bytes()));
        let m = source.manifest([8, 8, 1]);
        assert_eq!(m.executed, "baseline");
        let c = m.candidate.as_ref().expect("candidate");
        assert_eq!(c.kind, "source");
        assert_eq!((c.math_mode.as_deref(), c.transcendental), (Some("fast"), true));
        let options = c.compile_options.as_ref().expect("source compile options");
        assert_eq!(options.language_version, "3.2");
        assert_eq!((options.fast_math_enabled.as_str(), options.math_mode.as_str()), ("default", "default"));
        assert!(options.preprocessor_macros.is_empty());

        // Both forms survive the manifest's JSON.
        for p in [air, source] {
            let manifest = bare_manifest(Some(p.manifest([64, 1, 1])));
            assert_eq!(CaptureManifest::from_json(&manifest.to_json()).unwrap(), manifest);
        }
    }

    #[test]
    fn no_pair_reason_reaches_the_manifest_and_the_log() {
        for (why, code) in [
            (NoPair::DirectOff, "direct-msl-off"),
            (NoPair::PrinterRefused, "printer-refused"),
            (NoPair::CandidateMetalFailed, "candidate-metal-failed"),
        ] {
            let p = pair(Err(why), true);
            assert_eq!(p.files(), vec![(PAIR_BASELINE_FILE, &b"MTLB-msc"[..])]);
            assert_eq!(p.executed_file_and_entry().0, PAIR_BASELINE_FILE, "no candidate: MSC ran");
            let m = p.manifest([64, 1, 1]);
            assert_eq!((m.candidate.as_ref(), m.no_pair_reason.as_deref()), (None, Some(code)));
            assert_eq!(m.executed, "baseline");
            let manifest = bare_manifest(Some(m));
            let json = manifest.to_json();
            assert!(json.contains("\"candidate\": null"), "{json}");
            assert_eq!(CaptureManifest::from_json(&json).unwrap(), manifest);
            assert_eq!(
                pair_log_line("0a5ecfee6b79e13b", manifest.pair.as_ref()),
                format!("[vm-shader-capture] no-pair hash=0a5ecfee6b79e13b reason={code}")
            );
        }
        let ok = pair(Ok(PairArtifact::Air(b"MTLB-air".to_vec())), true).manifest([64, 1, 1]);
        assert_eq!(
            pair_log_line("0a5ecfee6b79e13b", Some(&ok)),
            "[vm-shader-capture] pair hash=0a5ecfee6b79e13b baseline=msc candidate=air executed=candidate"
        );
        assert_eq!(
            pair_log_line("0a5ecfee6b79e13b", None),
            "[vm-shader-capture] no-pair hash=0a5ecfee6b79e13b reason=no-artifacts"
        );
    }

    #[test]
    fn source_compile_options_are_the_runtime_unix_sides() {
        assert_eq!(SourceCompileOptions::runtime(Some(15)).language_version, Some((3, 2)));
        assert_eq!(SourceCompileOptions::runtime(Some(26)).language_version, Some((3, 2)));
        assert_eq!(SourceCompileOptions::runtime(Some(14)).language_version, Some((3, 1)));
        assert_eq!(SourceCompileOptions::runtime(None).to_manifest().language_version, "unknown");
        // The runtime compiles direct MSL in `_MTLDevice_newLibraryWithSource`: the manifest
        // claims it sets `languageVersion` alone, 3.2 from macOS 15 and 3.1 before. A new
        // option there must reach `SourceCompileOptions` (and the replay) too.
        let unix = include_str!("../../../../native/victorymetal/src/unix/winemetal_unix.c");
        let body = unix
            .split("_MTLDevice_newLibraryWithSource(void *obj) {")
            .nth(1)
            .and_then(|rest| rest.split("\n}\n").next())
            .expect("_MTLDevice_newLibraryWithSource body");
        let set: Vec<&str> = body
            .lines()
            .filter_map(|line| line.trim().strip_prefix("options."))
            .collect();
        assert_eq!(
            set,
            ["languageVersion = MTLLanguageVersion3_2;", "languageVersion = MTLLanguageVersion3_1;"],
            "runtime compile options changed: update SourceCompileOptions"
        );
        assert!(body.contains("@available(macOS 15.0, *)"));
        assert!(body.contains("newLibraryWithSource:source options:options"));
    }

    #[test]
    fn pair_bundle_is_written_outside_the_repo_only() {
        let p = pair(
            Ok(PairArtifact::Source { source: "kernel void vm_main() {}\n".to_owned(), options: SourceCompileOptions::runtime(Some(15)) }),
            true,
        );
        let mut manifest = bare_manifest(Some(p.manifest([64, 1, 1])));
        manifest.shader_file = Some(p.executed_file_and_entry().0.to_owned());
        let files = p.files();

        let in_repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("shader-captures-pair");
        let err = write_bundle_atomic(&in_repo, &manifest, &files, &BTreeMap::new())
            .expect_err("a pair bundle must never be written inside the repo");
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(!in_repo.exists());

        let tmp = tempfile::tempdir().unwrap();
        let dir = write_bundle_atomic(tmp.path(), &manifest, &files, &BTreeMap::new()).expect("outside the repo");
        assert_eq!(std::fs::read(dir.join(PAIR_BASELINE_FILE)).unwrap(), b"MTLB-msc");
        assert_eq!(std::fs::read(dir.join(PAIR_CANDIDATE_SOURCE_FILE)).unwrap(), b"kernel void vm_main() {}\n");
        let parsed = CaptureManifest::from_json(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(parsed.shader_file.as_deref(), Some(PAIR_CANDIDATE_SOURCE_FILE));
        assert_eq!(parsed.version, 2);
        assert_eq!(parsed, manifest);
    }

    /// Writes manifests of the three pair forms to `VICTORY_REPLAY_PAIR_FIXTURES` (outside the
    /// repo) for `replay_verify_test.mm`, which parses them with the replay's own reader.
    #[test]
    fn pair_manifest_fixtures_for_the_replay() {
        let Some(dir) = victory_flags::flag_var_os!("VICTORY_REPLAY_PAIR_FIXTURES").map(PathBuf::from) else { return };
        ensure_outside_repo(&dir).expect("fixtures stay outside the repo");
        std::fs::create_dir_all(&dir).unwrap();
        let src = "#pragma METAL fp math_mode(fast)\nkernel void vm_main() { float y = exp(1.0f); }\n";
        for (name, p) in [
            ("air.json", pair(Ok(PairArtifact::Air(b"MTLB-air".to_vec())), true)),
            (
                "source.json",
                pair(Ok(PairArtifact::Source { source: src.to_owned(), options: SourceCompileOptions::runtime(Some(15)) }), true),
            ),
            ("no_pair.json", pair(Err(NoPair::CandidateMetalFailed), false)),
        ] {
            std::fs::write(dir.join(name), bare_manifest(Some(p.manifest([64, 1, 1]))).to_json()).unwrap();
        }
    }

    #[test]
    fn typed_skip_prefix_covers_the_skipped_elements() {
        // skip 3 of 4-byte elements; bits 8/9 (OOB flags) are not the skip.
        assert_eq!(typed_skip_prefix(0x303, 4, 100), Some(12));
        assert_eq!(typed_skip_prefix(0x300, 16, 0), Some(0));
        assert_eq!(typed_skip_prefix(0xff, 16, 4080), Some(4080));
        // The source does not reach back that far: no prefix.
        assert_eq!(typed_skip_prefix(3, 4, 8), None);
    }

    #[test]
    fn transcendental_calls_are_found_by_name() {
        assert!(has_transcendental("float y = exp(x);"));
        assert!(has_transcendental("float y = metal::fast::rsqrt (x);"));
        assert!(has_transcendental("y = precise::pow(a, b);"));
        assert!(!has_transcendental("float exponent = expected(x); float sinx = 1; v.sin(1);"));
        assert!(!has_transcendental("// no calls\nfloat y = x * x;"));
    }

    #[test]
    fn multi_mip_texture_layout_captures_all_view_mips() {
        let (layouts, total_bytes) =
            compute_texture_mip_layouts(128, 64, 1, 2, 5, 1, 3, (1, 1, 4), 2).expect("mip layouts");
        assert_eq!(layouts.len(), 3);
        // Mip 1: 64x32, bpp=4 => row=256 (aligned 256), bpi=256*32=8192, 2 slices => 16384
        assert_eq!(layouts[0].metal_mip, 1);
        assert_eq!(layouts[0].dims, [64, 32, 1]);
        assert_eq!(layouts[0].bytes_per_row, 256);
        assert_eq!(layouts[0].bytes_per_image, 8192);
        assert_eq!(layouts[0].base_offset, 0);
        // Mip 2: 32x16, bpp=4 => row=256, bpi=256*16=4096, 2 slices => 8192
        assert_eq!(layouts[1].metal_mip, 2);
        assert_eq!(layouts[1].dims, [32, 16, 1]);
        assert_eq!(layouts[1].base_offset, 16384);
        // Mip 3: 16x8, bpp=4 => row=256, bpi=256*8=2048, 2 slices => 4096
        assert_eq!(layouts[2].metal_mip, 3);
        assert_eq!(layouts[2].dims, [16, 8, 1]);
        assert_eq!(layouts[2].base_offset, 24576);
        assert_eq!(total_bytes, 28672);
    }

    #[test]
    fn p0_1_null_texture_emits_1x1_zeroed_binding_for_2d_and_cube() {
        // 2D RGBA8Unorm null texture sentinel -> 1x1x1, 1 slice, 256B zeroed inline buffer
        let (b2d, bytes2d) =
            build_null_texture_binding(0, 17, 0xdead_beef, 1, 2, 2, 70, 1, 0x03).expect("2d null");
        assert_eq!(b2d.heap_slot, Some(17));
        assert_eq!(b2d.backing_texture_type, 2);
        assert_eq!(b2d.pixel_format, 70);
        assert_eq!(b2d.width, 1);
        assert_eq!(b2d.height, 1);
        assert_eq!(b2d.depth, 1);
        assert_eq!(b2d.captured_slices, 1);
        assert_eq!(b2d.view_swizzle, IDENTITY_SWIZZLE_CHANNELS);
        assert!(!b2d.is_uav);
        assert_eq!(bytes2d.len(), 256);
        assert!(bytes2d.iter().all(|&b| b == 0));

        // Cube RGBA16Float null texture sentinel -> 1x1x1, 6 slices, 6 * 256B zeroed inline buffer
        let (bcube, bytes_cube) =
            build_null_texture_binding(1, 29, 0xcafe_babe, 0, 0, 5, 115, 6, 0x03).expect("cube null");
        assert_eq!(bcube.heap_slot, Some(29));
        assert_eq!(bcube.backing_texture_type, 5);
        assert_eq!(bcube.backing_array_length, 1);
        assert_eq!(bcube.view_slice_count, 6);
        assert_eq!(bcube.captured_slices, 6);
        assert_eq!(bcube.element_hint, "f16");
        assert_eq!(bytes_cube.len(), 6 * 256);
        assert!(bytes_cube.iter().all(|&b| b == 0));
    }

    #[test]
    fn p2_1_null_texture_array_sets_backing_array_length() {
        // 2D-array null sentinel with 4 slices -> backing_array_length = 4
        let (b2da, bytes_2da) =
            build_null_texture_binding(2, 41, 0x1234_5678, 0, 0, 3, 70, 4, 0x03)
                .expect("2d array null");
        assert_eq!(b2da.backing_texture_type, 3);
        assert_eq!(b2da.backing_array_length, 4);
        assert_eq!(b2da.array_length, 4);
        assert_eq!(b2da.view_slice_count, 4);
        assert_eq!(b2da.captured_slices, 4);
        assert_eq!(bytes_2da.len(), 4 * 256);
        assert!(bytes_2da.iter().all(|&b| b == 0));

        // 1D-array null sentinel with 3 slices -> backing_array_length = 3
        let (b1da, bytes_1da) =
            build_null_texture_binding(3, 42, 0x1234_5679, 0, 0, 1, 70, 3, 0x03)
                .expect("1d array null");
        assert_eq!(b1da.backing_array_length, 3);
        assert_eq!(b1da.array_length, 3);
        assert_eq!(b1da.captured_slices, 3);
        assert_eq!(bytes_1da.len(), 3 * 256);

        // Cube-array null sentinel with 12 slices (2 cubes) -> backing_array_length = 2
        let (bca, bytes_ca) =
            build_null_texture_binding(4, 43, 0x1234_567a, 0, 0, 6, 115, 12, 0x03)
                .expect("cube array null");
        assert_eq!(bca.backing_array_length, 2);
        assert_eq!(bca.array_length, 2);
        assert_eq!(bca.view_slice_count, 12);
        assert_eq!(bca.captured_slices, 12);
        assert_eq!(bytes_ca.len(), 12 * 256);
    }

    #[test]
    fn p1_1_replay_heap_slot_count_covers_clamp_slot() {
        // Only low slots (0..4) captured, but title heap clamp count is 65536 -> must cover 65537.
        assert_eq!(compute_replay_heap_slot_count(4, Some(65_536)), 65_537);
        // Twin slot past clamp count -> keeps higher captured slot count.
        assert_eq!(compute_replay_heap_slot_count(65_600, Some(65_536)), 65_600);
        // Zero-count heap still reserves slot 0.
        assert_eq!(compute_replay_heap_slot_count(0, Some(0)), 1);
        // No heap bound -> preserves captured slot count.
        assert_eq!(compute_replay_heap_slot_count(0, None), 0);
    }

    #[test]
    fn p2_2_replay_sampler_heap_slot_count_covers_clamp_and_caps_at_2049() {
        // Empty or low-slot sampler heap covers count + 1.
        assert_eq!(compute_replay_sampler_heap_slot_count(0, Some(16)), 17);
        assert_eq!(compute_replay_sampler_heap_slot_count(3, Some(2048)), 2049);
        // Capped at 2049 even if reported count exceeds 2048.
        assert_eq!(compute_replay_sampler_heap_slot_count(0, Some(4096)), 2049);
        // Zero-count sampler heap still reserves slot 0.
        assert_eq!(compute_replay_sampler_heap_slot_count(0, Some(0)), 1);
        // No sampler heap bound.
        assert_eq!(compute_replay_sampler_heap_slot_count(0, None), 0);
    }

    #[test]
    fn p0_2_twin_slot_applies_half_view_conversion() {
        use crate::descriptor::View;
        // DXGI_FORMAT_R16G16B16A16_FLOAT = 10, DXGI_FORMAT_R16G16B16A16_UINT = 12, DIMENSION_BUFFER = 1
        let mut words = [0u32; 10];
        words[0] = 10; // R16G16B16A16_FLOAT
        words[1] = 1; // D3D12_UAV_DIMENSION_BUFFER
        let view = View::Unordered(42, 0, Some(words));

        // Normal slot (< heap_count): untouched RGBA16F
        let normal = apply_capture_twin_view(5, 100, Some(view.clone()));
        assert_eq!(normal, Some(view.clone()));

        // Twin slot (>= heap_count): converted via half_view -> RGBA16Uint (DXGI format 12)
        let twin = apply_capture_twin_view(105, 100, Some(view)).expect("twin view");
        let mut expected_words = words;
        expected_words[0] = 12; // R16G16B16A16_UINT
        assert_eq!(twin, View::Unordered(42, 0, Some(expected_words)));
    }

    #[test]
    fn p1_1_3d_texture_depth_one_mip_keeps_nonzero_bytes_per_image() {
        // 3D texture (MTLTextureType3D == 7): even when mip depth == 1, bytesPerImage MUST be non-zero.
        assert_eq!(texture_copy_bytes_per_image(7, 4, 8192), 8192);
        assert_eq!(texture_copy_bytes_per_image(7, 1, 1024), 1024);
        // 2D texture (MTLTextureType2D == 2): depth == 1 passes 0.
        assert_eq!(texture_copy_bytes_per_image(2, 1, 1024), 0);
        // 2D array (MTLTextureType2DArray == 3): depth == 1 passes 0.
        assert_eq!(texture_copy_bytes_per_image(3, 1, 1024), 0);
    }

    #[test]
    fn p1_2_bc1_bc7_and_integer_snorm_stencil_format_layouts_and_block_math() {
        // BC1/BC4: 4x4, 8 bytes/block
        for fmt in [130, 131, 140, 141] {
            assert_eq!(capture_format_layout(fmt), Some((4, 4, 8)), "fmt {fmt}");
        }
        // BC2/BC3/BC5/BC6H/BC7: 4x4, 16 bytes/block
        for fmt in [132, 133, 134, 135, 142, 143, 150, 151, 152, 153] {
            assert_eq!(capture_format_layout(fmt), Some((4, 4, 16)), "fmt {fmt}");
        }
        // Integer, snorm, depth, stencil formats previously rejected by pixel_bytes
        for (fmt, expected_bpp) in [
            (12, 1),   // R8Snorm
            (14, 1),   // R8Sint
            (22, 2),   // R16Snorm
            (23, 2),   // R16Uint
            (24, 2),   // R16Sint
            (34, 2),   // RG8Sint
            (54, 4),   // R32Sint
            (63, 4),   // RG16Uint
            (64, 4),   // RG16Sint
            (74, 4),   // RGBA8Sint
            (91, 4),   // RGB10A2Uint
            (103, 8),  // RG32Uint
            (104, 8),  // RG32Sint
            (112, 8),  // RGBA16Snorm
            (113, 8),  // RGBA16Uint
            (114, 8),  // RGBA16Sint
            (123, 16), // RGBA32Uint
            (124, 16), // RGBA32Sint
            (252, 4),  // Depth32Float
            (261, 1),  // X32_Stencil8
        ] {
            assert_eq!(
                capture_format_layout(fmt),
                Some((1, 1, expected_bpp)),
                "fmt {fmt}"
            );
        }

        // BC7 256x128 mip chain including sub-block 2x1 and 1x1 mips:
        // Mip 0: 256x128 -> 64x32 blocks -> bpr = 64*16 = 1024, bpi = 1024*32 = 32768
        // Mip 6: 4x2 -> 1x1 blocks -> bpr = 256, bpi = 256
        // Mip 7: 2x1 -> 1x1 blocks -> bpr = 256, bpi = 256
        // Mip 8: 1x1 -> 1x1 blocks -> bpr = 256, bpi = 256
        let bc7 = capture_format_layout(152).unwrap();
        let (layouts, total) =
            compute_texture_mip_layouts(256, 128, 1, 2, 9, 0, 9, bc7, 1).expect("bc7 mips");
        assert_eq!(layouts.len(), 9);
        assert_eq!(layouts[0].dims, [256, 128, 1]);
        assert_eq!(layouts[0].bytes_per_row, 1024);
        assert_eq!(layouts[0].bytes_per_image, 32768);
        assert_eq!(layouts[6].dims, [4, 2, 1]);
        assert_eq!(layouts[6].bytes_per_row, 256);
        assert_eq!(layouts[6].bytes_per_image, 256);
        assert_eq!(layouts[7].dims, [2, 1, 1]);
        assert_eq!(layouts[7].bytes_per_row, 256);
        assert_eq!(layouts[7].bytes_per_image, 256);
        assert_eq!(layouts[8].dims, [1, 1, 1]);
        assert_eq!(layouts[8].bytes_per_row, 256);
        assert_eq!(layouts[8].bytes_per_image, 256);
        assert!(total > 32768);
    }

    #[test]
    fn p1_4_slot_miss_above_memory_base_or_missing_heap_is_fatal() {
        let (_msg_empty, fatal_empty) = classify_slot_miss(42, Some(1024));
        assert!(!fatal_empty, "in-range NULL slot must be non-fatal");

        let (msg_base, fatal_base) = classify_slot_miss(1024, Some(1024));
        assert!(fatal_base, "slot == memory_base must be fatal");
        assert!(msg_base.contains("memory_base"));

        let (_msg_past, fatal_past) = classify_slot_miss(2000, Some(1024));
        assert!(fatal_past, "slot > memory_base must be fatal");

        let (_msg_missing, fatal_missing) = classify_slot_miss(0, None);
        assert!(fatal_missing, "missing heap must be fatal");
    }

    #[test]
    fn p1_5_slot_strides_queries_only_captured_candidates_for_min_lod() {
        let cap_slots = victory_shader::emit::SLOT_STRIDES_COUNT;
        let avail = u64::from(cap_slots) * 8;
        let candidates = [3u32, 17, 400];

        // Uncaptured slot 50 has min_lod != 0, but none of `candidates` do:
        // must ONLY query the 3 candidates (NOT 0..401 or 0..1_000_000) and omit the 8 MiB min-LOD tail!
        let mut queried = Vec::new();
        let bytes_no_lod = compute_slot_strides_capture_bytes(
            &candidates,
            401,
            1_000_000,
            avail,
            |slot| {
                queried.push(slot);
                slot == 50
            },
        );
        assert_eq!(queried, vec![3, 17, 400]);
        assert_eq!(bytes_no_lod, 401 * 4);

        // When one of the captured candidates (17) DOES have min_lod != 0, capture includes the min-LOD tail
        // and short-circuits on the matching candidate.
        queried.clear();
        let bytes_with_lod = compute_slot_strides_capture_bytes(
            &candidates,
            401,
            1_000_000,
            avail,
            |slot| {
                queried.push(slot);
                slot == 17
            },
        );
        assert_eq!(queried, vec![3, 17]);
        assert_eq!(bytes_with_lod, (u64::from(cap_slots) + 401) * 4);
    }

    #[test]
    fn runtime_only_levers_register_all_capture_env_vars() {
        let runtime_rs = include_str!("../../../../launcher/macos/src/runtime.rs");
        let caller_block = runtime_rs
            .split("const CALLER_LEVERS:")
            .nth(1)
            .and_then(|s| s.split("];").next())
            .expect("CALLER_LEVERS block in launcher/macos/src/runtime.rs");
        let runtime_only_block = runtime_rs
            .split("const RUNTIME_ONLY_LEVERS:")
            .nth(1)
            .and_then(|s| s.split("];").next())
            .expect("RUNTIME_ONLY_LEVERS block in launcher/macos/src/runtime.rs");
        for var in ALL_ENV_VARS {
            let quoted = format!("\"{var}\"");
            assert!(
                caller_block.contains(&quoted),
                "{var} must be registered in CALLER_LEVERS"
            );
            assert!(
                runtime_only_block.contains(&quoted),
                "{var} must be registered in RUNTIME_ONLY_LEVERS"
            );
        }
    }
}
