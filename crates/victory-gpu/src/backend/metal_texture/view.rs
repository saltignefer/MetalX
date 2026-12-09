use super::metal_map::{FormatProps, MtlPixelFormat, MtlTextureType as T, d3d12_resource_dimension as dim};

const TEXTURE_1D: u32 = dim::TEXTURE1D as u32;
pub(super) const TEXTURE_3D: u32 = dim::TEXTURE3D as u32;
pub(super) const DEFAULT_COMPONENT_MAPPING: u32 = 0x1688;
pub(super) const IDENTITY_SWIZZLE: [u8; 4] = [2, 3, 4, 5];

pub(super) fn same_color_storage(own: FormatProps, wanted: FormatProps) -> bool {
    !own.depth_stencil && !wanted.depth_stencil
        && own.block_size_bytes == wanted.block_size_bytes
        && own.block_width == wanted.block_width
        && own.block_height == wanted.block_height
}

pub(super) fn texture_shape(
    dimension: u32,
    depth_or_array_size: u16,
    sample_count: u32,
) -> (T, u32, u32) {
    let size = u32::from(depth_or_array_size.max(1));
    match dimension {
        TEXTURE_3D => (T::Type3D, size, 1),
        _ if dimension != TEXTURE_1D && sample_count > 1 => (T::Type2DMultisample, 1, 1),
        _ if size > 1 => (T::Type2DArray, 1, size),
        _ => (T::Type2D, 1, 1),
    }
}

// Metal Shader Converter represents DXIL 1D textures as height-one 2D textures.
pub(super) fn texture_height(dimension: u32, height: u32) -> u32 {
    if dimension == TEXTURE_1D {
        1
    } else {
        height.max(1)
    }
}

pub(super) struct ViewShape {
    pub(super) type_: T,
    pub(super) levels: (u32, u32),
    pub(super) slices: (u32, u32),
    pub(super) mapping: u32,
    pub(super) min_lod: f32,
}

/// Extract `MostDetailedMip` strictly from a `D3D12_SHADER_RESOURCE_VIEW_DESC`
/// word array (`w[4]` for mipped texture dimensions, `0` for MSAA, `None` for
/// buffers or unrecognized/short descriptions). Never uses `ResourceMinLODClamp`.
pub(crate) fn srv_most_detailed_mip(w: &[u32]) -> Option<u32> {
    if w.len() < 10 {
        return None;
    }
    match w[1] {
        2 | 3 | 4 | 5 | 8 | 9 | 10 => Some(w[4]),
        6 | 7 => Some(0),
        _ => None,
    }
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` words: format, dimension, mapping,
/// then (word 4) the dimension's fields.
pub(super) fn srv_view(w: &[u32], mips: u32) -> Option<ViewShape> {
    if w.len() < 10 {
        return None;
    }
    let mip_count = match w[5] {
        0 | u32::MAX => mips,
        count => count,
    };
    let (type_, slices, min_lod) = match w[1] {
        2 => (T::Type2D, (0, 1), w[6]),
        3 => (T::Type2DArray, (w[6], w[7]), w[8]),
        4 => (T::Type2D, (0, 1), w[7]),
        5 => (T::Type2DArray, (w[6], w[7]), w[9]),
        6 => (T::Type2DMultisample, (0, 1), 0),
        8 => (T::Type3D, (0, 1), w[6]),
        9 => (T::TypeCube, (0, 6), w[6]),
        10 => (T::TypeCubeArray, (w[6], w[7] * 6), w[8]),
        _ => return None,
    };
    Some(ViewShape {
        type_,
        levels: if type_ == T::Type2DMultisample {
            (0, 1)
        } else {
            (w[4], mip_count)
        },
        slices,
        mapping: w[2],
        min_lod: f32::from_bits(min_lod),
    })
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` words: format, dimension, then (word
/// 2) the dimension's fields, starting with the mip.
pub(super) fn uav_view(w: &[u32]) -> Option<ViewShape> {
    if w.len() < 6 {
        return None;
    }
    let (type_, slices) = match w[1] {
        2 | 4 => (T::Type2D, (0, 1)),
        3 | 5 => (T::Type2DArray, (w[3], w[4])),
        // Metal 3D views bind the full depth of the selected mip.
        8 => (T::Type3D, (0, 1)),
        _ => return None,
    };
    Some(ViewShape {
        type_,
        levels: (w[2], 1),
        slices,
        mapping: DEFAULT_COMPONENT_MAPPING,
        min_lod: 0.0,
    })
}

pub(super) fn null_view_shape(dimension: u32, unordered: bool) -> (T, u32) {
    match dimension {
        3 | 5 => (T::Type2DArray, 1),
        8 => (T::Type3D, 1),
        9 if !unordered => (T::TypeCube, 6),
        10 if !unordered => (T::TypeCubeArray, 6),
        _ => (T::Type2D, 1),
    }
}

pub(super) fn view_mips(levels: (u32, u32), mips: u32, min_lod: f32) -> ((u32, u32), f32) {
    let first = levels.0.min(mips - 1);
    let count = levels.1.min(mips - first).max(1);
    // D3D12 clamps against resource mip 0. Metal view mip 0 is `first`.
    ((first, count), (min_lod - first as f32).max(0.0))
}

/// What a sampled view of a title-filled texture shows of its levels
/// while only levels `filled..` of the texture hold the title's bytes
/// ([`uploaded_levels`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shown {
    /// Every level the view can sample is filled.
    All,
    /// The finer levels are not: the view is clamped to this LOD (relative
    /// to the view's first level), the finest filled one.
    Coarser(f32),
    /// No level of the view is filled: it shows a null texture.
    Nothing,
}

/// [`Shown`] of a view of `levels` (first, count; as [`view_mips`] gives
/// them) with `min_lod` (relative to its first level) once levels `filled..`
/// of the texture hold the title's bytes.
///
/// Levels not uploaded hold whatever the memory held: small and medium
/// textures are cut from shared heaps (`metal_texture_heap`), whose memory
/// earlier textures used, and a view of them showed those textures' bytes
/// (a checkerboard on the car seat of the opening cutscene for two seconds
/// in edsuuu/VI-BR-PORT, whose 44ead3c, `VICTORY_SHOW_AFTER`, this is the
/// Metal form of). A level is filled when its upload is committed ahead of
/// every command that can sample it (the same queue), so it is shown from
/// then on.
pub(super) fn uploaded_levels(levels: (u32, u32), min_lod: f32, filled: u32) -> Shown {
    let (first, count) = levels;
    if filled <= first {
        return Shown::All;
    }
    if filled - first >= count {
        return Shown::Nothing;
    }
    let lod = (filled - first) as f32;
    if min_lod >= lod { Shown::All } else { Shown::Coarser(lod) }
}

/// What a sampled view does with [`Shown::Coarser`]
/// (`VICTORY_METAL_COARSER_SLICE_VIEW`).
///
/// `Off` (the default) writes the finest filled level into the entry's
/// `min_lod` and binds the whole view. Apple's shader compiler ignores that
/// clamp on implicit-LOD `Sample` (its `sample_texture_*` gets a constant
/// 0), so the unfilled finer levels still show what the heap memory held
/// (BC7 garbage: bright 4x4 blocks, W12-139 `#26 shorts-blocks`). `Slice`
/// (`=1`) binds a view of the filled levels only ([`coarser_slice`]), for
/// views [`coarser_view_for`] lets it slice. `Null` (`=null`, diagnostic)
/// shows such a view as a null texture, like [`Shown::Nothing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CoarserView {
    Off,
    Slice,
    Null,
}

impl CoarserView {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1" | "on" | "slice") => Self::Slice,
            Some("null") => Self::Null,
            _ => Self::Off,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Slice => "slice",
            Self::Null => "null",
        }
    }
}

/// The mode a sampled view of Metal type `type_` gets under `mode`.
///
/// A sliced view starts at its finest filled level, so every explicit level
/// a shader names moves with it: `SampleLevel(l)`, `Load` at level `l` and
/// `GetDimensions(l)` read level `filled + l`, not `first + l`. Only implicit
/// `Sample` is right on it. The shader cannot take the shift back: the view
/// word `SampleLevel` reads is a floor (`max(l, min_lod)`), and `Load` and
/// `GetDimensions` read none. So `Slice` is kept to the views streamed
/// texture sets are made of, block-compressed 2D views (albedo, normal and
/// mask maps sampled with implicit LOD); any other view falls back to `Off`,
/// whose `min_lod` `SampleLevel` honors and whose levels are not moved.
/// `Null` moves no level and applies to every view.
pub(super) fn coarser_view_for(mode: CoarserView, type_: u32, block_compressed: bool) -> CoarserView {
    match mode {
        CoarserView::Slice if type_ != T::Type2D as u32 || !block_compressed => CoarserView::Off,
        mode => mode,
    }
}

/// [`Shown`] of a sampled view under `mode` ([`coarser_view_for`]).
///
/// `Off` is [`uploaded_levels`]. `Slice` and `Null` classify the levels the
/// view spans, not those its `min_lod` leaves: Apple's compiler drops that
/// clamp on implicit `Sample`, so a view of levels `0..8` with `min_lod` 4
/// and levels `4..` filled still samples levels 0 to 3. It is
/// `Coarser(4)`, and is tracked as provisional until they are in.
pub(super) fn shown_levels(mode: CoarserView, levels: (u32, u32), min_lod: f32, filled: u32) -> Shown {
    match mode {
        CoarserView::Off => uploaded_levels(levels, min_lod, filled),
        CoarserView::Slice | CoarserView::Null => uploaded_levels(levels, 0.0, filled),
    }
}

/// The view of `levels` (first, count; as [`view_mips`] gives them) with
/// `min_lod` (relative to its first level) that shows only levels `filled..`:
/// its first level moves to `filled` and `min_lod` is rebased onto it, kept
/// in `[0, count - 1]` of the sliced view. `None` unless some but not all of
/// the levels the view spans are filled (whatever its `min_lod`).
pub(super) fn coarser_slice(levels: (u32, u32), min_lod: f32, filled: u32) -> Option<((u32, u32), f32)> {
    let (first, count) = levels;
    let skip = filled.checked_sub(first).filter(|&skip| skip > 0 && skip < count)?;
    let count = count - skip;
    // `max` first: a NaN `min_lod` becomes 0.
    Some(((first + skip, count), (min_lod - skip as f32).max(0.0).min((count - 1) as f32)))
}

/// The Metal type and slice count of the null texture standing for a view
/// of Metal type `type_` ([`null_view_shape`] for a view the title gave no
/// description of, whose type is the resource's).
pub(super) fn null_view_shape_of_type(type_: u32) -> (T, u32) {
    match type_ {
        t if t == T::Type2DArray as u32 => (T::Type2DArray, 1),
        t if t == T::Type3D as u32 => (T::Type3D, 1),
        t if t == T::TypeCube as u32 => (T::TypeCube, 6),
        t if t == T::TypeCubeArray as u32 => (T::TypeCubeArray, 6),
        _ => (T::Type2D, 1),
    }
}

pub(super) fn is_depth_pixel(format: u32) -> bool {
    use MtlPixelFormat as P;
    [
        P::Depth16Unorm,
        P::Depth32Float,
        P::Stencil8,
        P::Depth24Unorm_Stencil8,
        P::Depth32Float_Stencil8,
        P::X32_Stencil8,
        P::X24_Stencil8,
    ]
    .iter()
    .any(|&p| p as u32 == format)
}

/// Whether a texture is a depth texture to the depth machinery (depth
/// views, attachment writes, release): the guest `DEPTH` flag, or a Metal
/// depth or stencil pixel format, as the views of it take
/// (`metal_view_format`). A depth-format render target the title made
/// without `DEPTH` is still attached as a depth-stencil target, so its
/// views must be tracked like any other depth texture's.
pub(crate) fn is_depth_texture(guest_depth: bool, pixel: u32) -> bool {
    guest_depth || is_depth_pixel(pixel)
}

pub(crate) fn g8_stencil(wanted: u32) -> bool {
    matches!(wanted, 22 | 47 | 120)
}

pub(super) fn view_plane(words: &[u32], unordered: bool) -> u32 {
    let index = match (unordered, words.get(1)) {
        (false, Some(4)) => 6,
        (false, Some(5)) => 8,
        (true, Some(4)) => 3,
        (true, Some(5)) => 5,
        _ => return 0,
    };
    words.get(index).copied().unwrap_or(0)
}

pub(super) fn depth_view_pixel(pixel: u32, wanted: u32, plane: u32) -> u32 {
    use MtlPixelFormat as P;
    if g8_stencil(wanted) || wanted == 62 || plane == 1 {
        return match pixel {
            f if f == P::Depth32Float_Stencil8 as u32 => P::X32_Stencil8 as u32,
            f if f == P::Depth24Unorm_Stencil8 as u32 => P::X24_Stencil8 as u32,
            _ => pixel,
        };
    }
    pixel
}

/// D3D12's 4-component mapping word (3 bits per channel: 0–3 a source
/// channel, 4 zero, 5 one) as Metal swizzle channels.
pub(super) fn view_swizzle(format: u32, wanted: u32, mapping: u32) -> [u8; 4] {
    use MtlPixelFormat as P;
    if g8_stencil(wanted) && (format == P::X32_Stencil8 as u32 || format == P::X24_Stencil8 as u32) {
        // Metal reads stencil in red; a G8 view exposes it in green.
        let channels = [0, 2, 0, 1];
        return std::array::from_fn(|i| match (mapping >> (3 * i)) & 7 {
            n @ 0..=3 => channels[n as usize],
            4 => 0,
            _ => 1,
        });
    }
    if is_depth_pixel(format) {
        return IDENTITY_SWIZZLE;
    }
    std::array::from_fn(|i| match (mapping >> (3 * i)) & 7 {
        n @ 0..=3 if format == MtlPixelFormat::ABGR4Unorm as u32 => [3, 4, 5, 2][n as usize],
        n @ 0..=3 => n as u8 + 2,
        4 => 0,
        _ => 1,
    })
}

/// Bit 0 of `VEntry.meta_hi` for SRV texture entries: hardware OOB `texture.read` is
/// guaranteed to return exact `(0, 0, 0, 0)` on all 4 channels (explicit true-alpha
/// Metal format, no custom-swizzle bits, and no `One` swizzle component).
pub(crate) const VENTRY_TEX_OOB_SAFE_RGBA: u32 = 1 << 0;

/// Bit 1 of `VEntry.meta_hi` for SRV texture entries: hardware OOB `texture.read` is
/// guaranteed to return exact `(0, 0, 0)` on `.rgb` (no custom-swizzle bits, valid
/// non-A8 format, and `.r/.g/.b` swizzle channels contain neither `Alpha` nor `One`).
pub(crate) const VENTRY_TEX_OOB_SAFE_RGB: u32 = 1 << 1;

/// Synthetic swizzle mask carried in `WMTPixelFormatCustomSwizzle` (`0x00ff_f000`).
const CUSTOM_SWIZZLE_MASK: u32 = 0x00ff_f000;

/// Explicit conservative whitelist of Metal pixel formats that truly store an alpha
/// channel (so Apple Silicon AGX OOB `texture.read` returns `(0, 0, 0, 0)` rather than
/// `(0, 0, 0, 1)`). Excludes `R`, `RG`, `RGB`, `Depth`, `Stencil`, `A8`, `BC1`, `BC4`,
/// `BC5`, `BC6H`, `BGRX`, and any format with `WMTPixelFormatCustomSwizzle` bits set.
pub(crate) fn format_has_true_alpha(format: u32) -> bool {
    if format & CUSTOM_SWIZZLE_MASK != 0 {
        return false;
    }
    use MtlPixelFormat as P;
    const A1BGR5: u32 = P::A1BGR5Unorm as u32;
    const ABGR4: u32 = P::ABGR4Unorm as u32;
    const BGR5A1: u32 = P::BGR5A1Unorm as u32;
    const RGBA8_UNORM: u32 = P::RGBA8Unorm as u32;
    const RGBA8_SRGB: u32 = P::RGBA8Unorm_sRGB as u32;
    const RGBA8_SNORM: u32 = P::RGBA8Snorm as u32;
    const RGBA8_UINT: u32 = P::RGBA8Uint as u32;
    const RGBA8_SINT: u32 = P::RGBA8Sint as u32;
    const BGRA8_UNORM: u32 = P::BGRA8Unorm as u32;
    const BGRA8_SRGB: u32 = P::BGRA8Unorm_sRGB as u32;
    const RGB10A2_UNORM: u32 = P::RGB10A2Unorm as u32;
    const RGB10A2_UINT: u32 = P::RGB10A2Uint as u32;
    const BGR10A2_UNORM: u32 = P::BGR10A2Unorm as u32;
    const RGBA16_UNORM: u32 = P::RGBA16Unorm as u32;
    const RGBA16_SNORM: u32 = P::RGBA16Snorm as u32;
    const RGBA16_UINT: u32 = P::RGBA16Uint as u32;
    const RGBA16_SINT: u32 = P::RGBA16Sint as u32;
    const RGBA16_FLOAT: u32 = P::RGBA16Float as u32;
    const RGBA32_UINT: u32 = P::RGBA32Uint as u32;
    const RGBA32_SINT: u32 = P::RGBA32Sint as u32;
    const RGBA32_FLOAT: u32 = P::RGBA32Float as u32;
    const BC2: u32 = P::BC2_RGBA as u32;
    const BC2_SRGB: u32 = P::BC2_RGBA_sRGB as u32;
    const BC3: u32 = P::BC3_RGBA as u32;
    const BC3_SRGB: u32 = P::BC3_RGBA_sRGB as u32;
    const BC7: u32 = P::BC7_RGBAUnorm as u32;
    const BC7_SRGB: u32 = P::BC7_RGBAUnorm_sRGB as u32;
    matches!(
        format,
        A1BGR5
            | ABGR4
            | BGR5A1
            | RGBA8_UNORM
            | RGBA8_SRGB
            | RGBA8_SNORM
            | RGBA8_UINT
            | RGBA8_SINT
            | BGRA8_UNORM
            | BGRA8_SRGB
            | RGB10A2_UNORM
            | RGB10A2_UINT
            | BGR10A2_UNORM
            | RGBA16_UNORM
            | RGBA16_SNORM
            | RGBA16_UINT
            | RGBA16_SINT
            | RGBA16_FLOAT
            | RGBA32_UINT
            | RGBA32_SINT
            | RGBA32_FLOAT
            | BC2
            | BC2_SRGB
            | BC3
            | BC3_SRGB
            | BC7
            | BC7_SRGB
    )
}

/// Computes `VEntry.meta_hi` OOB-safety bits for a real (non-null) texture descriptor entry.
/// UAVs (`unordered == true`) and null views keep `0`.
///
/// `swizzle` uses `WMTTextureSwizzle` encodings:
/// `0 = Zero, 1 = One, 2 = Red, 3 = Green, 4 = Blue, 5 = Alpha`.
pub(crate) fn srv_oob_meta_hi(format: u32, swizzle: [u8; 4], unordered: bool) -> u32 {
    if unordered || format == MtlPixelFormat::Invalid as u32 || format == MtlPixelFormat::A8Unorm as u32 {
        return 0;
    }
    if format & CUSTOM_SWIZZLE_MASK != 0 {
        return 0;
    }
    const SWIZ_ONE: u8 = 1;
    const SWIZ_ALPHA: u8 = 5;
    let mut bits = 0u32;
    if format_has_true_alpha(format) && swizzle.iter().all(|&c| c != SWIZ_ONE) {
        bits |= VENTRY_TEX_OOB_SAFE_RGBA;
    }
    if swizzle[..3].iter().all(|&c| c != SWIZ_ONE && c != SWIZ_ALPHA) {
        bits |= VENTRY_TEX_OOB_SAFE_RGB;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `D32_FLOAT` texture made with `RENDER_TARGET` but without the guest
    /// `DEPTH` flag is a depth texture by its Metal format, so
    /// `remember_depth_view` keeps its views in `DepthHeapViews` and a draw
    /// attached to it finds them (`samples_attachment`).
    #[test]
    fn a_depth_format_render_target_without_the_depth_flag_is_a_depth_texture() {
        for pixel in [MtlPixelFormat::Depth32Float, MtlPixelFormat::Depth16Unorm, MtlPixelFormat::Depth32Float_Stencil8,
            MtlPixelFormat::Stencil8, MtlPixelFormat::X32_Stencil8] {
            assert!(is_depth_texture(false, pixel as u32), "{pixel:?}");
            assert!(is_depth_texture(true, pixel as u32), "{pixel:?}");
        }
        // The guest flag alone keeps counting (typeless memory in a colour format).
        assert!(is_depth_texture(true, MtlPixelFormat::R32Float as u32));
        // A colour render target is not.
        for pixel in [MtlPixelFormat::R32Float, MtlPixelFormat::RGBA8Unorm, MtlPixelFormat::RGBA16Float] {
            assert!(!is_depth_texture(false, pixel as u32), "{pixel:?}");
        }
    }

    #[test]
    fn packed_bgra_views_compose_format_and_component_mapping() {
        let format = MtlPixelFormat::ABGR4Unorm as u32;
        assert_eq!(view_swizzle(format, 115, DEFAULT_COMPONENT_MAPPING), [3, 4, 5, 2]);
        let mapping = 3 | (4 << 3) | (5 << 6) | (1 << 9);
        assert_eq!(view_swizzle(format, 115, mapping), [2, 0, 1, 4]);
    }

    #[test]
    fn packed_light_and_integer_views_share_color_storage() {
        use crate::backend::metal_map::{dxgi_format as dx, format_props};
        let props = |format| format_props(format).unwrap();
        assert!(same_color_storage(props(dx::R32_UINT), props(dx::R9G9B9E5_SHAREDEXP)));
        assert!(same_color_storage(props(dx::R8G8B8A8_UNORM), props(dx::R8G8B8A8_UNORM_SRGB)));
        assert!(!same_color_storage(props(dx::R32_UINT), props(dx::R16_UINT)));
        assert!(!same_color_storage(props(dx::R32_UINT), props(dx::D32_FLOAT)));
    }

    #[test]
    fn one_dimensional_resources_use_height_one_2d_storage() {
        assert_eq!(texture_shape(TEXTURE_1D, 1, 1), (T::Type2D, 1, 1));
        assert_eq!(texture_shape(TEXTURE_1D, 4, 1), (T::Type2DArray, 1, 4));
        assert_eq!(texture_height(TEXTURE_1D, 32), 1);
        assert_eq!(texture_height(dim::TEXTURE2D as u32, 32), 32);
    }

    #[test]
    fn one_dimensional_views_use_2d_types_and_keep_array_slices() {
        let srv = srv_view(&[28, 2, DEFAULT_COMPONENT_MAPPING, 0, 2, 3, 0, 0, 0, 0], 6).unwrap();
        assert_eq!(
            (srv.type_, srv.levels, srv.slices),
            (T::Type2D, (2, 3), (0, 1))
        );
        let srv_array =
            srv_view(&[28, 3, DEFAULT_COMPONENT_MAPPING, 0, 2, 3, 1, 4, 0, 0], 6).unwrap();
        assert_eq!(
            (srv_array.type_, srv_array.levels, srv_array.slices),
            (T::Type2DArray, (2, 3), (1, 4))
        );

        let uav = uav_view(&[28, 2, 2, 0, 0, 0]).unwrap();
        assert_eq!(
            (uav.type_, uav.levels, uav.slices),
            (T::Type2D, (2, 1), (0, 1))
        );
        let uav_array = uav_view(&[28, 3, 2, 1, 4, 0]).unwrap();
        assert_eq!(
            (uav_array.type_, uav_array.levels, uav_array.slices),
            (T::Type2DArray, (2, 1), (1, 4))
        );

        for unordered in [false, true] {
            assert_eq!(null_view_shape(2, unordered), (T::Type2D, 1));
            assert_eq!(null_view_shape(3, unordered), (T::Type2DArray, 1));
        }
    }

    #[test]
    fn min_lod_is_relative_to_the_clamped_first_mip() {
        let words = [
            28,
            2,
            DEFAULT_COMPONENT_MAPPING,
            0,
            2,
            u32::MAX,
            3.5f32.to_bits(),
            0,
            0,
            0,
        ];
        let srv = srv_view(&words, 6).unwrap();
        assert_eq!(view_mips(srv.levels, 6, srv.min_lod), ((2, 4), 1.5));
        assert_eq!(view_mips((2, 4), 6, 1.5), ((2, 4), 0.0));
        assert_eq!(view_mips((7, 2), 4, 3.5), ((3, 1), 0.5));
        assert_eq!(view_mips((0, 4), 6, 1.5), ((0, 4), 1.5));
    }

    /// A view shows only levels whose upload is in: the finest filled one
    /// clamps it, and a view of no filled level shows nothing (VI-BR-PORT
    /// 44ead3c's stale pool memory).
    #[test]
    fn views_show_only_uploaded_levels() {
        // (first, count) of the view, its min LOD, the first filled level
        assert_eq!(uploaded_levels((0, 6), 0.0, 0), Shown::All);
        assert_eq!(uploaded_levels((2, 4), 0.0, 2), Shown::All);
        assert_eq!(uploaded_levels((2, 4), 0.0, 1), Shown::All);
        assert_eq!(uploaded_levels((0, 6), 0.0, 2), Shown::Coarser(2.0));
        assert_eq!(uploaded_levels((2, 4), 0.5, 3), Shown::Coarser(1.0));
        assert_eq!(uploaded_levels((0, 6), 1.5, 2), Shown::Coarser(2.0));
        // the view's own clamp already keeps it off the missing levels
        assert_eq!(uploaded_levels((0, 6), 2.0, 2), Shown::All);
        assert_eq!(uploaded_levels((0, 6), 3.0, 2), Shown::All);
        assert_eq!(uploaded_levels((0, 6), 0.0, 6), Shown::Nothing);
        assert_eq!(uploaded_levels((2, 1), 0.0, 3), Shown::Nothing);
        assert_eq!(uploaded_levels((0, 1), 0.0, 1), Shown::Nothing);
        assert_eq!(uploaded_levels((0, 1), 0.0, u32::MAX), Shown::Nothing);
    }

    #[test]
    fn depth_and_stencil_views_use_an_identity_swizzle() {
        use MtlPixelFormat as P;
        let mapping = 1 | (4 << 3) | (5 << 6) | (2 << 9);
        let srv = srv_view(&[41, 4, mapping, 0, 0, 1, 0, 0, 0, 0], 1).unwrap();
        let mapping = srv.mapping;
        assert_eq!(view_swizzle(P::Depth32Float as u32, 41, mapping), [2, 3, 4, 5]);
        assert_eq!(
            view_swizzle(P::Depth32Float_Stencil8 as u32, 21, mapping),
            [2, 3, 4, 5]
        );
        assert_eq!(view_swizzle(P::X32_Stencil8 as u32, 62, mapping), [2, 3, 4, 5]);
        assert_eq!(view_swizzle(P::R32Float as u32, 41, mapping), [3, 0, 1, 4]);
        assert_eq!(
            view_swizzle(P::R32Float as u32, 41, DEFAULT_COMPONENT_MAPPING),
            [2, 3, 4, 5]
        );
    }

    #[test]
    fn stencil_views_select_the_plane_and_expose_g8_in_green() {
        use MtlPixelFormat as P;
        let depth = P::Depth32Float_Stencil8 as u32;
        let stencil = P::X32_Stencil8 as u32;
        for wanted in [22, 47, 120] {
            assert_eq!(depth_view_pixel(depth, wanted, 0), stencil);
            assert_eq!(view_swizzle(stencil, wanted, DEFAULT_COMPONENT_MAPPING), [0, 2, 0, 1]);
        }
        for wanted in [21, 46, 119] {
            assert_eq!(depth_view_pixel(depth, wanted, 0), depth);
            assert_eq!(depth_view_pixel(depth, wanted, 1), stencil);
        }
        assert_eq!(depth_view_pixel(depth, 62, 0), stencil);
        assert_eq!(view_swizzle(stencil, 62, DEFAULT_COMPONENT_MAPPING), IDENTITY_SWIZZLE);
        let words = [120, 4, DEFAULT_COMPONENT_MAPPING, 0, 0, 1, 1, 0, 0, 0];
        assert_eq!(view_plane(&words, false), 1);
        let mapping = 1 | (4 << 3) | (5 << 6) | (1 << 9);
        assert_eq!(view_swizzle(stencil, 120, mapping), [2, 0, 1, 2]);
    }

    #[test]
    fn coarser_slice_view_mode_parses_off_slice_and_null() {
        assert_eq!(CoarserView::parse(None), CoarserView::Off);
        for off in ["", "0", "off", "2", "yes"] {
            assert_eq!(CoarserView::parse(Some(off)), CoarserView::Off, "{off:?}");
        }
        for slice in ["1", " 1 ", "on", "slice"] {
            assert_eq!(CoarserView::parse(Some(slice)), CoarserView::Slice, "{slice:?}");
        }
        assert_eq!(CoarserView::parse(Some("null")), CoarserView::Null);
    }

    /// `#26 shorts-blocks` (W12-139): a 10-level view with levels 3.. filled
    /// binds levels 3..10 and samples from their first, never the garbage ones.
    #[test]
    fn a_coarser_view_slices_to_its_filled_levels_and_rebases_min_lod() {
        // first = 0: view of all 10 levels, levels 3.. filled.
        assert_eq!(uploaded_levels((0, 10), 0.0, 3), Shown::Coarser(3.0));
        assert_eq!(coarser_slice((0, 10), 0.0, 3), Some(((3, 7), 0.0)));
        // first > 0: the slice and `min_lod` stay relative to the view.
        assert_eq!(uploaded_levels((2, 6), 1.5, 5), Shown::Coarser(3.0));
        assert_eq!(coarser_slice((2, 6), 1.5, 5), Some(((5, 3), 0.0)));
        // min_lod below the filled level (the Coarser case) rebases to 0.
        assert_eq!(coarser_slice((0, 8), 2.5, 4), Some(((4, 4), 0.0)));
        // min_lod above it keeps the part past the slice ...
        assert_eq!(coarser_slice((0, 8), 5.5, 4), Some(((4, 4), 1.5)));
        // ... and never passes the sliced view's last level.
        assert_eq!(coarser_slice((0, 8), 20.0, 4), Some(((4, 4), 3.0)));
        assert_eq!(coarser_slice((0, 8), f32::NAN, 4), Some(((4, 4), 0.0)));
        // Only the coarsest level filled: a one-level view of it.
        assert_eq!(coarser_slice((1, 5), 0.0, 5), Some(((5, 1), 0.0)));
    }

    #[test]
    fn a_view_with_every_or_no_level_filled_is_not_sliced() {
        // Every level filled (also the full-upload transition back to All).
        assert_eq!(uploaded_levels((2, 4), 0.0, 2), Shown::All);
        assert_eq!(coarser_slice((2, 4), 0.0, 2), None);
        assert_eq!(coarser_slice((2, 4), 0.0, 0), None);
        // No level filled: `filled >= first + count` is `Shown::Nothing`.
        assert_eq!(uploaded_levels((2, 4), 0.0, 6), Shown::Nothing);
        assert_eq!(coarser_slice((2, 4), 0.0, 6), None);
        assert_eq!(coarser_slice((2, 4), 0.0, 9), None);
        // A single-level view is either all or nothing.
        for filled in 0..4 {
            assert!(!matches!(uploaded_levels((1, 1), 0.0, filled), Shown::Coarser(_)));
            assert_eq!(coarser_slice((1, 1), 0.0, filled), None);
        }
        // A degenerate empty view never slices.
        assert_eq!(coarser_slice((0, 0), 0.0, 0), None);
    }

    /// Exhaustively over small views: `coarser_slice` is `Some` exactly when
    /// `uploaded_levels` is `Coarser`, and the sliced view is the filled
    /// suffix of the view with `min_lod` in its range.
    #[test]
    fn coarser_slice_matches_uploaded_levels_exhaustively() {
        let lods = [0.0, 0.25, 1.0, 1.5, 2.0, 3.75, 7.0, 15.0, 100.0];
        for mips in 1..=15 {
            for first in 0..mips {
                for count in 1..=mips - first {
                    for filled in 0..=mips + 1 {
                        for &raw_lod in &lods {
                            let (levels, min_lod) = view_mips((first, count), mips, raw_lod + first as f32);
                            let shown = uploaded_levels(levels, min_lod, filled);
                            let slice = coarser_slice(levels, min_lod, filled);
                            let at = (mips, first, count, filled, raw_lod);
                            match shown {
                                Shown::Coarser(lod) => {
                                    let ((s_first, s_count), s_lod) = slice.expect("Coarser slices");
                                    assert_eq!(s_first, filled, "{at:?}");
                                    assert_eq!(s_first as f32, levels.0 as f32 + lod, "{at:?}");
                                    assert_eq!(s_first + s_count, levels.0 + levels.1, "{at:?}");
                                    assert!(s_count >= 1 && s_first + s_count <= mips, "{at:?}");
                                    assert!(min_lod < lod);
                                    assert_eq!(s_lod, 0.0, "{at:?}");
                                }
                                Shown::Nothing => assert_eq!(slice, None, "{at:?}"),
                                // `min_lod` already past the unfilled levels:
                                // shown whole, never sliced by the caller.
                                Shown::All => assert_eq!(slice.is_some(), filled > levels.0, "{at:?}"),
                            }
                        }
                    }
                }
            }
        }
    }

    /// Astra P1 #1: a view of levels 0..8 with `min_lod` 4 and levels 4..
    /// filled still samples levels 0..3 with implicit LOD; `=slice` and
    /// `=null` classify it `Coarser(4)` (provisional), `=off` as before.
    #[test]
    fn slice_and_null_classify_the_levels_a_view_spans_before_min_lod() {
        assert_eq!(uploaded_levels((0, 8), 4.0, 4), Shown::All);
        assert_eq!(shown_levels(CoarserView::Off, (0, 8), 4.0, 4), Shown::All);
        for mode in [CoarserView::Slice, CoarserView::Null] {
            assert_eq!(shown_levels(mode, (0, 8), 4.0, 4), Shown::Coarser(4.0));
            assert_eq!(shown_levels(mode, (0, 8), 6.5, 4), Shown::Coarser(4.0));
            assert_eq!(shown_levels(mode, (0, 8), 0.0, 0), Shown::All);
            assert_eq!(shown_levels(mode, (0, 8), 0.0, 8), Shown::Nothing);
        }
        // The slice keeps the part of `min_lod` past the filled levels.
        assert_eq!(coarser_slice((0, 8), 4.0, 4), Some(((4, 4), 0.0)));
        assert_eq!(coarser_slice((0, 8), 6.5, 4), Some(((4, 4), 2.5)));
    }

    /// `=off` is `uploaded_levels` exactly; `=slice` / `=null` are
    /// `Coarser` exactly when some but not all of the spanned levels are
    /// filled, which is when `coarser_slice` slices.
    #[test]
    fn shown_levels_is_off_unchanged_and_physical_otherwise() {
        let lods = [0.0, 0.5, 1.0, 2.0, 3.5, 7.0, 15.0, f32::NAN];
        for mips in 1..=15u32 {
            for first in 0..mips {
                for count in 1..=mips - first {
                    for filled in 0..=mips + 1 {
                        for &lod in &lods {
                            let levels = (first, count);
                            let at = (first, count, filled, lod);
                            assert_eq!(
                                shown_levels(CoarserView::Off, levels, lod, filled),
                                uploaded_levels(levels, lod, filled),
                                "{at:?}"
                            );
                            for mode in [CoarserView::Slice, CoarserView::Null] {
                                let shown = shown_levels(mode, levels, lod, filled);
                                let partly = filled > first && filled < first + count;
                                assert_eq!(matches!(shown, Shown::Coarser(_)), partly, "{at:?}");
                                assert_eq!(coarser_slice(levels, lod, filled).is_some(), partly, "{at:?}");
                                if partly {
                                    assert_eq!(shown, Shown::Coarser((filled - first) as f32), "{at:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Astra P2 #1: the null standing for an undescribed view has the
    /// view's Metal type (a cube's six faces zeroed), not always 2D.
    #[test]
    fn a_null_of_an_undescribed_view_has_its_type() {
        assert_eq!(null_view_shape_of_type(T::Type2D as u32), (T::Type2D, 1));
        assert_eq!(null_view_shape_of_type(T::Type2DArray as u32), (T::Type2DArray, 1));
        assert_eq!(null_view_shape_of_type(T::Type3D as u32), (T::Type3D, 1));
        assert_eq!(null_view_shape_of_type(T::TypeCube as u32), (T::TypeCube, 6));
        assert_eq!(null_view_shape_of_type(T::TypeCubeArray as u32), (T::TypeCubeArray, 6));
        // As `null_view_shape` does for the D3D12 dimensions of these.
        for (dim, type_) in [(4, T::Type2D), (5, T::Type2DArray), (8, T::Type3D), (9, T::TypeCube), (10, T::TypeCubeArray)] {
            assert_eq!(null_view_shape(dim, false), null_view_shape_of_type(type_ as u32), "{dim}");
        }
        // Types a null has no form of stay 2D, as before.
        for type_ in [T::Type1D, T::Type2DMultisample] {
            assert_eq!(null_view_shape_of_type(type_ as u32), (T::Type2D, 1));
        }
    }

    /// The level a sample reads: `view.0` plus the asked level, floored at
    /// the view's `min_lod` (`SampleLevel` reads it from the view word) and
    /// kept inside the view. Implicit `Sample` on Apple gets no floor.
    fn read_level(view: (u32, u32), floor: f32, lod: f32) -> f32 {
        view.0 as f32 + lod.max(floor).clamp(0.0, (view.1 - 1) as f32)
    }

    /// Astra P1 #2: why `=slice` is kept to block-compressed 2D views.
    /// On a sliced view implicit `Sample` never reads an unfilled level,
    /// but an explicit level `l` reads `filled + l`, where the whole view
    /// with `=off`'s `min_lod` reads `first + max(l, filled - first)`
    /// (e.g. `SampleLevel(4)` of `(0, 10)` with `3..` filled: level 7
    /// sliced, level 4 whole). Every other view keeps `=off`.
    #[test]
    fn slicing_moves_explicit_levels_so_only_bc_2d_views_slice() {
        for count in 2..=10u32 {
            for first in 0..4u32 {
                for filled in first + 1..first + count {
                    let (sliced, floor) = coarser_slice((first, count), 0.0, filled).unwrap();
                    let off_floor = (filled - first) as f32;
                    for l in 0..count {
                        let l = l as f32;
                        // Implicit sample (no floor): never under `filled`.
                        assert!(read_level(sliced, 0.0, l) >= filled as f32);
                        // `=off`, explicit: right level, never under `filled`.
                        let whole = read_level((first, count), off_floor, l);
                        assert_eq!(whole, first as f32 + l.max(off_floor).min((count - 1) as f32));
                        assert!(whole >= filled as f32);
                        // Sliced, explicit: moved by the slice.
                        let moved = read_level(sliced, floor, l);
                        if l < (sliced.1 - 1) as f32 {
                            assert_eq!(moved, filled as f32 + l);
                        }
                    }
                }
            }
        }
        assert_eq!(read_level(coarser_slice((0, 10), 0.0, 3).unwrap().0, 0.0, 4.0), 7.0);
        assert_eq!(read_level((0, 10), 3.0, 4.0), 4.0);

        let bc2d = T::Type2D as u32;
        assert_eq!(coarser_view_for(CoarserView::Slice, bc2d, true), CoarserView::Slice);
        assert_eq!(coarser_view_for(CoarserView::Slice, bc2d, false), CoarserView::Off);
        for type_ in [T::Type2DArray, T::Type3D, T::TypeCube, T::TypeCubeArray, T::Type1D] {
            assert_eq!(coarser_view_for(CoarserView::Slice, type_ as u32, true), CoarserView::Off, "{type_:?}");
            assert_eq!(coarser_view_for(CoarserView::Null, type_ as u32, false), CoarserView::Null, "{type_:?}");
        }
        assert_eq!(coarser_view_for(CoarserView::Off, bc2d, true), CoarserView::Off);
    }

    #[test]
    fn srv_oob_meta_hi_classifies_formats_and_swizzles_conservatively() {
        use MtlPixelFormat as P;
        let alpha_formats = [
            P::A1BGR5Unorm as u32,
            P::ABGR4Unorm as u32,
            P::BGR5A1Unorm as u32,
            P::RGBA8Unorm as u32,
            P::RGBA8Unorm_sRGB as u32,
            P::RGBA8Snorm as u32,
            P::RGBA8Uint as u32,
            P::RGBA8Sint as u32,
            P::BGRA8Unorm as u32,
            P::BGRA8Unorm_sRGB as u32,
            P::RGB10A2Unorm as u32,
            P::RGB10A2Uint as u32,
            P::BGR10A2Unorm as u32,
            P::RGBA16Unorm as u32,
            P::RGBA16Snorm as u32,
            P::RGBA16Uint as u32,
            P::RGBA16Sint as u32,
            P::RGBA16Float as u32,
            P::RGBA32Uint as u32,
            P::RGBA32Sint as u32,
            P::RGBA32Float as u32,
            P::BC2_RGBA as u32,
            P::BC2_RGBA_sRGB as u32,
            P::BC3_RGBA as u32,
            P::BC3_RGBA_sRGB as u32,
            P::BC7_RGBAUnorm as u32,
            P::BC7_RGBAUnorm_sRGB as u32,
        ];
        for fmt in alpha_formats {
            assert!(format_has_true_alpha(fmt), "fmt {fmt} should have true alpha");
            assert_eq!(
                srv_oob_meta_hi(fmt, IDENTITY_SWIZZLE, false),
                VENTRY_TEX_OOB_SAFE_RGBA | VENTRY_TEX_OOB_SAFE_RGB,
                "fmt {fmt}"
            );
            assert_eq!(srv_oob_meta_hi(fmt, IDENTITY_SWIZZLE, true), 0, "UAV keeps 0 for {fmt}");
        }
        let non_alpha_formats = [
            P::R8Unorm as u32,
            P::R16Float as u32,
            P::R32Float as u32,
            P::R32Uint as u32,
            P::R32Sint as u32,
            P::RG8Unorm as u32,
            P::RG16Float as u32,
            P::RG32Float as u32,
            P::RG11B10Float as u32,
            P::RGB9E5Float as u32,
            P::B5G6R5Unorm as u32,
            P::BC1_RGBA as u32,
            P::BC1_RGBA_sRGB as u32,
            P::BC4_RUnorm as u32,
            P::BC4_RSnorm as u32,
            P::BC5_RGUnorm as u32,
            P::BC5_RGSnorm as u32,
            P::BC6H_RGBFloat as u32,
            P::BC6H_RGBUfloat as u32,
            P::Depth16Unorm as u32,
            P::Depth32Float as u32,
            P::Stencil8 as u32,
            P::Depth24Unorm_Stencil8 as u32,
            P::Depth32Float_Stencil8 as u32,
            P::X32_Stencil8 as u32,
            P::X24_Stencil8 as u32,
            P::GBGR422 as u32,
            P::BGRG422 as u32,
        ];
        for fmt in non_alpha_formats {
            assert!(!format_has_true_alpha(fmt), "fmt {fmt} must NOT have true alpha");
            assert_eq!(
                srv_oob_meta_hi(fmt, IDENTITY_SWIZZLE, false),
                VENTRY_TEX_OOB_SAFE_RGB,
                "fmt {fmt}"
            );
        }
        // Invalid, A8, and synthetic custom-swizzle formats (BGRX8Unorm etc.) keep 0.
        for fmt in [P::Invalid as u32, P::A8Unorm as u32, 8272, 8273, 860420, 9773317, 2404394] {
            assert!(!format_has_true_alpha(fmt), "fmt {fmt}");
            assert_eq!(srv_oob_meta_hi(fmt, IDENTITY_SWIZZLE, false), 0, "fmt {fmt}");
        }
        // Exhaustive swizzle check (6^4 = 1296 combinations) on RGBA32Float and R32Float.
        for r in 0..6u8 {
            for g in 0..6u8 {
                for b in 0..6u8 {
                    for a in 0..6u8 {
                        let swiz = [r, g, b, a];
                        let has_one_any = swiz.contains(&1);
                        let rgb_has_alpha_or_one = swiz[..3].iter().any(|&c| c == 1 || c == 5);
                        let rgba_bits = srv_oob_meta_hi(P::RGBA32Float as u32, swiz, false);
                        assert_eq!(rgba_bits & VENTRY_TEX_OOB_SAFE_RGBA != 0, !has_one_any, "{swiz:?}");
                        assert_eq!(rgba_bits & VENTRY_TEX_OOB_SAFE_RGB != 0, !rgb_has_alpha_or_one, "{swiz:?}");
                        let r32_bits = srv_oob_meta_hi(P::R32Float as u32, swiz, false);
                        assert_eq!(r32_bits & VENTRY_TEX_OOB_SAFE_RGBA, 0, "{swiz:?}");
                        assert_eq!(r32_bits & VENTRY_TEX_OOB_SAFE_RGB != 0, !rgb_has_alpha_or_one, "{swiz:?}");
                    }
                }
            }
        }
    }

}
