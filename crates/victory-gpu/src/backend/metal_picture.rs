//! Counters of the picture switches taken from the halfwave50 triage and
//! of the places a binding silently reads zero or null (a root view, a
//! heap slot, a cut buffer view, a snapped border), printed as one
//! `Metal picture` line every 120 frames while any of them has counted
//! something.

use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// B5G5R5A1 textures with unordered access made as RGBA8Unorm.
    PackedTextures,
    /// Copies between such a texture and a buffer or a texture still in the
    /// 16-bit format, left out: the bytes are not laid out alike.
    PackedCopiesSkipped,
    /// Slots written with a null texture because no level of their view
    /// is filled yet (`Shown::Nothing`), by the view's kind...
    NullViews2d,
    NullViewsArray,
    NullViewsCube,
    NullViews3d,
    NullViewsOther,
    /// ...and by what the slot held before: a texture of the title (what
    /// a "keep the previous record" rule would have kept), a null texture
    /// (or the same null again), or nothing.
    NullOverTexture,
    NullOverNull,
    NullOverEmpty,
    /// Graphics pipelines made without depth write for a listed pixel
    /// shader (`VICTORY_NO_DEPTH_WRITE`), and draws encoded with them.
    NoDepthWritePipelines,
    NoDepthWriteDraws,
    /// B4G4R4A4 textures (DXGI 115, Metal `ABGR4Unorm`) made with unordered
    /// access: the same missing Write as B5G5R5A1, not substituted; counted
    /// to learn whether the title makes any.
    Abgr4UnorderedTextures,
    /// Comparison samplers whose red-only border colour became opaque white
    /// (`metal_map::red_only_border`), counted once per distinct sampler...
    RedBorderCompareSamplers,
    /// ...and plain samplers with that border.
    RedBorderPlainSamplers,
    /// Samplers whose border colour is none of Metal's three fixed ones and
    /// was snapped to one (`metal_map::map_border_color`, red-only included),
    /// once per distinct sampler.
    InexactBorderSamplers,
    /// Root views the title set (a nonzero address) bound as a null
    /// address when the command was recorded, because no extent was found
    /// for the address...
    RootNullExtent,
    /// ...or because no Metal window covers it. Unlike a guest root that
    /// resolved at record time, these are not resolved again at submission.
    RootNullWindow,
    /// Root constants a shader reads past those the title set, read as 0.
    RootConstantPastSet,
    /// Descriptor tables outside the bound heaps, and roots the title set
    /// as another kind than the shader reads: their user-data word reads 0.
    RootUserDataZero,
    /// Vertex buffers a draw's pipeline reads, set by the title, that no
    /// Metal window covers: the slot is left unbound for that draw.
    VertexBufferUnbound,
    /// Buffer view addresses a shader takes (`USER_VIEW_ADDRESS`) for a
    /// table dword that holds no buffer view: the address reads 0.
    ViewAddressZero,
    /// Heap slots encoded as null, by why: a placed texture view with no
    /// texture at its address...
    SlotNullPlacedUnknown,
    /// ...a texture view the backend could not make...
    SlotNullTexture,
    /// ...a buffer view whose memory has no Metal window (a hole waits for
    /// its remap)...
    SlotNullUnmapped,
    /// ...a typed buffer view no texture buffer could be made for...
    SlotNullTyped,
    /// ...a description that cannot be read...
    SlotNullUnreadable,
    /// ...a sampler the backend could not make.
    SlotNullSampler,
    /// Buffer views cut to their resource's end (`VICTORY_RAW_VIEW_CLAMP`):
    /// shortened, so the shader's bounds check reads 0 past the cut...
    BufferViewCut,
    /// ...or starting at or past it, encoded as null.
    BufferViewPast,
    /// Buffer ranges left unbound until a remap (`TitleRange::Remappable`,
    /// the `guest_hole_fallback` of the frame profile), asked for by a heap
    /// slot...
    HoleSlots,
    /// ...or by a recorded command (a root view, a vertex or index buffer,
    /// a copy).
    HoleRecords,
    /// Such ranges by why (`title_memory::HoleWhy`): mapped at the start,
    /// then a hole (partly mapped: the mapped part is lost too)...
    HoleMappedThenHole,
    /// ...mapped throughout but scattered past the guest wrap cap...
    HoleScatterTooWide,
    /// ...unmapped at the start, nothing of it mapped...
    HoleAtStart,
    /// ...unmapped at the start, a later page mapped...
    HoleAtStartPartly,
    /// ...or running from one kind of memory into another.
    HoleCrossesBoundary,
}

impl Count {
    const ALL: [Count; 37] = [
        Count::PackedTextures,
        Count::PackedCopiesSkipped,
        Count::NullViews2d,
        Count::NullViewsArray,
        Count::NullViewsCube,
        Count::NullViews3d,
        Count::NullViewsOther,
        Count::NullOverTexture,
        Count::NullOverNull,
        Count::NullOverEmpty,
        Count::NoDepthWritePipelines,
        Count::NoDepthWriteDraws,
        Count::Abgr4UnorderedTextures,
        Count::RedBorderCompareSamplers,
        Count::RedBorderPlainSamplers,
        Count::InexactBorderSamplers,
        Count::RootNullExtent,
        Count::RootNullWindow,
        Count::RootConstantPastSet,
        Count::RootUserDataZero,
        Count::VertexBufferUnbound,
        Count::ViewAddressZero,
        Count::SlotNullPlacedUnknown,
        Count::SlotNullTexture,
        Count::SlotNullUnmapped,
        Count::SlotNullTyped,
        Count::SlotNullUnreadable,
        Count::SlotNullSampler,
        Count::BufferViewCut,
        Count::BufferViewPast,
        Count::HoleSlots,
        Count::HoleRecords,
        Count::HoleMappedThenHole,
        Count::HoleScatterTooWide,
        Count::HoleAtStart,
        Count::HoleAtStartPartly,
        Count::HoleCrossesBoundary,
    ];

    fn label(self) -> &'static str {
        match self {
            Count::PackedTextures => "packed_rgba8_textures",
            Count::PackedCopiesSkipped => "packed_copies_skipped",
            Count::NullViews2d => "null_unfilled_2d",
            Count::NullViewsArray => "null_unfilled_array",
            Count::NullViewsCube => "null_unfilled_cube",
            Count::NullViews3d => "null_unfilled_3d",
            Count::NullViewsOther => "null_unfilled_other",
            Count::NullOverTexture => "null_over_texture",
            Count::NullOverNull => "null_over_null",
            Count::NullOverEmpty => "null_over_empty",
            Count::NoDepthWritePipelines => "no_depth_write_pipelines",
            Count::NoDepthWriteDraws => "no_depth_write_draws",
            Count::Abgr4UnorderedTextures => "b4g4r4a4_uav_textures",
            Count::RedBorderCompareSamplers => "red_border_compare_samplers",
            Count::RedBorderPlainSamplers => "red_border_plain_samplers",
            Count::InexactBorderSamplers => "inexact_border_samplers",
            Count::RootNullExtent => "root_null_extent",
            Count::RootNullWindow => "root_null_window",
            Count::RootConstantPastSet => "root_constant_past_set",
            Count::RootUserDataZero => "root_user_data_zero",
            Count::VertexBufferUnbound => "vertex_buffer_unbound",
            Count::ViewAddressZero => "view_address_zero",
            Count::SlotNullPlacedUnknown => "slot_null_placed_unknown",
            Count::SlotNullTexture => "slot_null_texture",
            Count::SlotNullUnmapped => "slot_null_unmapped",
            Count::SlotNullTyped => "slot_null_typed",
            Count::SlotNullUnreadable => "slot_null_unreadable",
            Count::SlotNullSampler => "slot_null_sampler",
            Count::BufferViewCut => "buffer_view_cut",
            Count::BufferViewPast => "buffer_view_past",
            Count::HoleSlots => "hole_slots",
            Count::HoleRecords => "hole_records",
            Count::HoleMappedThenHole => "hole_mapped_then_hole",
            Count::HoleScatterTooWide => "hole_scatter_too_wide",
            Count::HoleAtStart => "hole_at_start",
            Count::HoleAtStartPartly => "hole_at_start_partly",
            Count::HoleCrossesBoundary => "hole_crosses_boundary",
        }
    }
}

/// The kind of a view encoded as null for its unfilled levels, by its
/// Metal texture type (`WMTTextureType`).
pub(crate) fn null_view_kind(texture_type: u32) -> Count {
    match texture_type {
        2 => Count::NullViews2d,
        1 | 3 => Count::NullViewsArray,
        5 | 6 => Count::NullViewsCube,
        7 => Count::NullViews3d,
        _ => Count::NullViewsOther,
    }
}

/// The pixel shader hashes of `VICTORY_NO_DEPTH_WRITE` (16 hex digits,
/// comma-separated, as the pipeline lines print them), lower case; others
/// are left out and returned apart, to be warned about.
fn parse_hashes(value: &str) -> (Vec<String>, Vec<&str>) {
    let (mut good, mut bad) = (Vec::new(), Vec::new());
    for hash in value.split(',').map(str::trim).filter(|hash| !hash.is_empty()) {
        if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            good.push(hash.to_ascii_lowercase());
        } else {
            bad.push(hash);
        }
    }
    (good, bad)
}

/// `VICTORY_NO_DEPTH_WRITE=<pixel shader hash>,...` (by default the bar
/// fill below; `0` or empty: none; the value halfwave50 33fb877 reads):
/// graphics pipelines whose pixel shader
/// is listed draw without depth write while a depth target is bound; the
/// depth test, its function and the stencil stay as the title set them.
/// For the blurred band above the cutscene bars: the bar fill (VS
/// `58d926085fca4999` + PS `PS_BlitColour` `edc1cad8ffb79bc9`) writes the
/// nearest depth into the bar rows, and the depth of field spreads that
/// one tile into the picture. Read once.
/// The bar fill's pixel shader (`PS_BlitColour`): video A/B of 2026-12-01
/// (picture-halfwave `phnodepth`) shows the asphalt reaching the bar.
#[cfg(windows)]
const DEFAULT_NO_DEPTH_WRITE: &str = "edc1cad8ffb79bc9";

#[cfg(windows)]
fn no_depth_write_hashes() -> &'static [String] {
    static HASHES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_NO_DEPTH_WRITE").unwrap_or_else(|_| DEFAULT_NO_DEPTH_WRITE.to_owned());
        let value = if value.trim() == "0" { String::new() } else { value };
        let (hashes, bad) = parse_hashes(&value);
        for hash in bad {
            tracing::warn!(hash, "VICTORY_NO_DEPTH_WRITE expects 16-digit pixel shader hashes");
        }
        if !hashes.is_empty() {
            tracing::info!(
                hashes = hashes.join(","),
                "VICTORY_NO_DEPTH_WRITE: pipelines with these pixel shaders draw without depth write; depth test and stencil unchanged"
            );
        }
        hashes
    })
}

/// Whether a pipeline with pixel shader `hash` (`None`: none) gets no depth
/// write (`VICTORY_NO_DEPTH_WRITE`).
#[cfg(windows)]
pub(crate) fn no_depth_write(pixel: Option<&str>) -> bool {
    let hashes = no_depth_write_hashes();
    !hashes.is_empty() && pixel.is_some_and(|hash| hashes.iter().any(|h| h.eq_ignore_ascii_case(hash)))
}

/// What the slot held before the null: its previous entry was a texture
/// (`texture`, not one of the shared null textures), a null texture, or
/// nothing (`empty`).
pub(crate) fn null_over(empty: bool, null_texture: bool) -> Count {
    match (empty, null_texture) {
        (true, _) => Count::NullOverEmpty,
        (false, true) => Count::NullOverNull,
        (false, false) => Count::NullOverTexture,
    }
}

/// A slot written with a null texture for a view of `kind` whose levels
/// are all unfilled, over what it held (see [`null_over`]).
pub(crate) fn count_null_view(kind: Count, over: Count) {
    count(kind, 1);
    count(over, 1);
}

/// The count of a heap slot encoded as null for `why` (`sampler`: the view
/// is a sampler). A contended slot keeps its previous entry: none.
#[cfg(windows)]
pub(crate) fn slot_null(why: super::metal_heap::Missing, sampler: bool) -> Option<Count> {
    use super::metal_heap::Missing;
    match why {
        Missing::NotYet if sampler => Some(Count::SlotNullSampler),
        Missing::NotYet => Some(Count::SlotNullTexture),
        Missing::Typed { .. } => Some(Count::SlotNullTyped),
        Missing::Unmapped => Some(Count::SlotNullUnmapped),
        Missing::Unreadable => Some(Count::SlotNullUnreadable),
        Missing::Contended => None,
    }
}

/// Counts a buffer range of `len` bytes at `va` left unbound until a
/// remap, asked for by a heap slot (`slot`) or a recorded command, by why;
/// the first few of each why are logged with their range.
#[cfg(windows)]
pub(crate) fn count_hole(va: u64, len: u64, slot: bool) {
    use super::title_memory::{HoleWhy, title_memory_hole_why};
    count(if slot { Count::HoleSlots } else { Count::HoleRecords }, 1);
    let why = title_memory_hole_why(va, len);
    let what = match why {
        HoleWhy::MappedThenHole => Count::HoleMappedThenHole,
        HoleWhy::ScatterTooWide => Count::HoleScatterTooWide,
        HoleWhy::HoleAtStart { partly: false } => Count::HoleAtStart,
        HoleWhy::HoleAtStart { partly: true } => Count::HoleAtStartPartly,
        HoleWhy::CrossesBoundary => Count::HoleCrossesBoundary,
        // Remapped since: bound next time.
        HoleWhy::Bound => return,
    };
    let before = COUNTERS.totals[what as usize].fetch_add(1, Relaxed);
    if before < 4 {
        tracing::info!(va = format_args!("{va:#x}"), len, slot, why = ?why, "Metal: a buffer range left unbound until a remap");
    }
}

const REPORT_INTERVAL: u64 = 120;

/// DXGI B5G5R5A1_UNORM, Metal's `BGR5A1Unorm`.
const B5G5R5A1: u32 = 86;
/// DXGI R8G8B8A8_UNORM.
const RGBA8: u32 = 28;
const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;

/// The DXGI format a texture of `format` (a PC format number) with resource
/// `flags` is made in instead, if any: R8G8B8A8_UNORM for a B5G5R5A1 one
/// with unordered access.
///
/// Apple GPUs have no shader write for the packed 16-bit formats (Metal
/// feature set tables, "Packed 16-bit pixel formats": Filter, Color, MSAA,
/// Resolve, Blend, in every Apple family; Write is not among them), so a
/// compute pass's stores to a `BGR5A1Unorm` texture are lost. halfwave50
/// 010f0f9 (from Belobug da580e4e) found the title's tiled lighting
/// multiplies the sun by such a 2560x1440 texture: zero, so no sun on
/// opaque geometry. RGBA8 holds every 5-bit level within 1/510 and the
/// 1-bit alpha exactly; views of the texture in the 16-bit format get the
/// RGBA8 storage (same channels, same order). Render-target-only textures
/// keep the 16-bit format: Apple GPUs render to it.
pub(crate) fn packed_stand_in(format: u32, flags: u32) -> Option<u32> {
    (format == B5G5R5A1 && flags & UNORDERED != 0 && flags & DEPTH == 0).then_some(RGBA8)
}

/// Whether a texture of `format` (a PC format number) with resource `flags`
/// is a B4G4R4A4 one with unordered access ([`Count::Abgr4UnorderedTextures`]).
pub(crate) fn abgr4_unordered(format: u32, flags: u32) -> bool {
    const B4G4R4A4: u32 = 115;
    format == B4G4R4A4 && flags & UNORDERED != 0 && flags & DEPTH == 0
}

/// Whether a copy between textures of these stand-in states (`None`: a
/// buffer) is left out: their bytes are not laid out alike. Counted.
pub(crate) fn packed_copy_refused(dst: Option<bool>, src: Option<bool>) -> bool {
    let refused = match (dst, src) {
        (Some(a), Some(b)) => a != b,
        (Some(stand_in), None) | (None, Some(stand_in)) => stand_in,
        (None, None) => false,
    };
    if refused {
        count(Count::PackedCopiesSkipped, 1);
    }
    refused
}

struct Counters {
    totals: [AtomicU64; Count::ALL.len()],
    /// The totals at the last line.
    reported: Mutex<[u64; Count::ALL.len()]>,
}

impl Counters {
    const fn new() -> Self {
        Self { totals: [const { AtomicU64::new(0) }; Count::ALL.len()], reported: Mutex::new([0; Count::ALL.len()]) }
    }

    fn add(&self, what: Count, n: u64) {
        self.totals[what as usize].fetch_add(n, Relaxed);
    }

    /// The line's fields (`label=window/total`) when frame `frame` is due
    /// one and anything has been counted.
    fn finish_frame(&self, frame: u64) -> Option<String> {
        if !frame.is_multiple_of(REPORT_INTERVAL) {
            return None;
        }
        let totals: [u64; Count::ALL.len()] = std::array::from_fn(|i| self.totals[i].load(Relaxed));
        if totals.iter().all(|&n| n == 0) {
            return None;
        }
        let mut reported = self.reported.lock().unwrap_or_else(|e| e.into_inner());
        let mut line = String::new();
        for (i, what) in Count::ALL.into_iter().enumerate() {
            if i != 0 {
                line.push(' ');
            }
            let _ = write!(line, "{}={}/{}", what.label(), totals[i].saturating_sub(reported[i]), totals[i]);
        }
        *reported = totals;
        Some(line)
    }
}

static COUNTERS: Counters = Counters::new();

pub(crate) fn count(what: Count, n: u64) {
    COUNTERS.add(what, n);
}

/// Called once a frame by the dropped-work report.
#[cfg(windows)]
pub(crate) fn finish_frame(frame: u64) {
    if let Some(line) = COUNTERS.finish_frame(frame) {
        tracing::info!(frame, %line, "Metal picture (window/total)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unordered_b5g5r5a1_textures_are_made_rgba8_and_only_while_on() {
        const RENDER_TARGET: u32 = 1;
        assert_eq!(packed_stand_in(86, UNORDERED), Some(28));
        assert_eq!(packed_stand_in(86, UNORDERED | RENDER_TARGET), Some(28));
        assert_eq!(packed_stand_in(86, RENDER_TARGET), None, "Apple GPUs render to BGR5A1Unorm");
        assert_eq!(packed_stand_in(86, 0), None, "title-filled: uploaded in its own bytes");
        assert_eq!(packed_stand_in(86, UNORDERED | DEPTH), None);
        for other in [28, 85, 115, 57] {
            assert_eq!(packed_stand_in(other, UNORDERED), None, "{other}");
        }
        assert!(abgr4_unordered(115, UNORDERED) && abgr4_unordered(115, UNORDERED | RENDER_TARGET));
        assert!(!abgr4_unordered(115, RENDER_TARGET) && !abgr4_unordered(115, 0) && !abgr4_unordered(86, UNORDERED));
    }

    #[test]
    fn copies_across_the_stand_in_are_left_out() {
        assert!(!packed_copy_refused(Some(true), Some(true)), "both RGBA8");
        assert!(!packed_copy_refused(Some(false), Some(false)));
        assert!(!packed_copy_refused(Some(false), None), "a buffer and a texture in its own format");
        assert!(packed_copy_refused(Some(true), Some(false)));
        assert!(packed_copy_refused(Some(false), Some(true)));
        assert!(packed_copy_refused(Some(true), None));
        assert!(packed_copy_refused(None, Some(true)));
    }

    #[test]
    fn no_depth_write_reads_the_forks_hash_list() {
        assert_eq!(parse_hashes(""), (vec![], vec![]));
        assert_eq!(parse_hashes("edc1cad8ffb79bc9"), (vec!["edc1cad8ffb79bc9".to_string()], vec![]));
        assert_eq!(
            parse_hashes(" EDC1CAD8FFB79BC9 , ,58d926085fca4999,xyz,123"),
            (vec!["edc1cad8ffb79bc9".to_string(), "58d926085fca4999".to_string()], vec!["xyz", "123"])
        );
    }

    #[test]
    fn null_views_split_by_kind_and_by_what_the_slot_held() {
        assert_eq!(null_view_kind(2), Count::NullViews2d);
        assert_eq!(null_view_kind(3), Count::NullViewsArray);
        assert_eq!(null_view_kind(1), Count::NullViewsArray);
        assert_eq!(null_view_kind(5), Count::NullViewsCube);
        assert_eq!(null_view_kind(6), Count::NullViewsCube);
        assert_eq!(null_view_kind(7), Count::NullViews3d);
        assert_eq!(null_view_kind(9), Count::NullViewsOther);
        assert_eq!(null_over(true, false), Count::NullOverEmpty);
        assert_eq!(null_over(false, true), Count::NullOverNull);
        assert_eq!(null_over(false, false), Count::NullOverTexture);
    }

    #[cfg(windows)]
    #[test]
    fn null_slots_split_by_why() {
        use super::super::metal_heap::Missing;
        assert_eq!(slot_null(Missing::NotYet, true), Some(Count::SlotNullSampler));
        assert_eq!(slot_null(Missing::NotYet, false), Some(Count::SlotNullTexture));
        assert_eq!(slot_null(Missing::Typed { va: 0, bytes: 4, format: 42 }, false), Some(Count::SlotNullTyped));
        assert_eq!(slot_null(Missing::Unmapped, false), Some(Count::SlotNullUnmapped));
        assert_eq!(slot_null(Missing::Unreadable, false), Some(Count::SlotNullUnreadable));
        assert_eq!(slot_null(Missing::Contended, false), None, "the slot keeps its entry");
    }

    #[test]
    fn labels_are_distinct() {
        let labels: std::collections::HashSet<_> = Count::ALL.iter().map(|c| c.label()).collect();
        assert_eq!(labels.len(), Count::ALL.len());
    }

    #[test]
    fn a_line_every_120_frames_once_anything_is_counted() {
        let counters = Counters::new();
        assert_eq!(counters.finish_frame(120), None, "nothing counted: no line");
        counters.add(Count::PackedTextures, 2);
        assert_eq!(counters.finish_frame(121), None);
        let line = counters.finish_frame(240).unwrap();
        assert!(line.starts_with("packed_rgba8_textures=2/2 packed_copies_skipped=0/0 null_unfilled_2d=0/0 "), "{line}");
        counters.add(Count::PackedCopiesSkipped, 3);
        counters.add(Count::NullOverTexture, 1);
        let line = counters.finish_frame(360).unwrap();
        assert!(line.starts_with("packed_rgba8_textures=0/2 packed_copies_skipped=3/3 "), "{line}");
        assert!(line.contains(" null_over_texture=1/1 null_over_null=0/0 null_over_empty=0/0 "), "{line}");
        assert!(line.contains(" no_depth_write_pipelines=0/0 no_depth_write_draws=0/0 b4g4r4a4_uav_textures=0/0 red_border_compare_samplers=0/0 red_border_plain_samplers=0/0 "), "{line}");
        assert!(line.contains(" slot_null_sampler=0/0 buffer_view_cut=0/0 buffer_view_past=0/0 "), "{line}");
        assert!(line.ends_with(" hole_at_start_partly=0/0 hole_crosses_boundary=0/0"), "{line}");
        let line = counters.finish_frame(480).unwrap();
        assert!(line.contains(" packed_copies_skipped=0/3 ") && line.contains(" null_over_texture=0/1 "), "{line}");
    }
}
