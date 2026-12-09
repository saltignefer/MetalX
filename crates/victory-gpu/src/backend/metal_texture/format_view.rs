//! Which guest textures are made with `MTLTextureUsagePixelFormatView`
//! (`0x10`). Apple GPUs keep a private texture losslessly compressed only
//! without that usage (and without ShaderWrite), so setting it on every
//! render target, depth buffer and G-buffer costs bandwidth on every pass.
//!
//! Modes (`VICTORY_METAL_LOSSLESS_TEX`):
//! - `0` ([`LosslessMode::Off`]): `PixelFormatView` on every texture.
//! - `1` / unset ([`LosslessMode::Conservative`], default): keep `PixelFormatView`
//!   on casts and all shader-readable color storage, as well as UAVs,
//!   `Depth32Float_Stencil8`, block-compressed, packed-float and typeless
//!   multi-family textures. Identity views in the same format or its sRGB twin
//!   work without it.
//! - `2` ([`LosslessMode::SampledTargets`], opt-in): also strip `PixelFormatView` from
//!   typed sampled colour render targets (`RenderTarget | ShaderRead` without
//!   `ShaderWrite`, without packed-float/BC/swizzled storage and without
//!   typeless multi-family DXGI formats). Swizzle-only views in the same Metal
//!   pixel format or its sRGB twin (plus mip/slice subranges and 2D<->2DArray)
//!   need no `PixelFormatView` (`winemetal_unix.c`: `to_metal_pixel_format`
//!   strips `SWIZZLE_BITS` and `to_metal_swizzle` passes the swizzle channels).
//!   If any view site later requests a format requiring `PixelFormatView` on a
//!   texture made without it, the kind is marked [`learn`]ed and the texture is
//!   recreated with `PixelFormatView` immediately (copying all mips/slices and
//!   rebinding live heap slots). Opt-in only: a pass recorded before the
//!   recreation still names the old texture (Stage 1 review, P1.1).
//!   Mode `2` also strips it from `Depth32Float_Stencil8` storage that no
//!   shader reads (`DENY_SHADER_RESOURCE`, no UAV): with no SRV there is no
//!   `X32_Stencil8` view, and the attachment, depth blits and resolves use the
//!   texture itself. Shader-readable `Depth32Float_Stencil8` keeps it, because
//!   depth storage is never recreated late ([`late_recreate_allowed`]): the
//!   recreation does not carry depth UAV planes or depth-sync state.
//!
//! Apple's lossless compression is Metal's default (`compressionType` =
//! `MTLTextureCompressionTypeLossless`); it applies to private, non-buffer
//! textures without `Unknown`, `ShaderWrite` or `PixelFormatView` usage and
//! without block compression ("Optimizing texture data"). Leaving out
//! `PixelFormatView` is the whole lever: the bridge needs no other flag.
//! [`LosslessCensus`] counts textures made without it (eligible) and why the
//! others keep it.
//!
//! Other textures get `PixelFormatView` ([`format_views_for_mode`]) when:
//! - it has ShaderWrite (a UAV that is not depth): it is not compressed
//!   anyway, and UAVs are cast (the ambient fill's R32Uint views, R32_UINT
//!   storage read through an RGB9E5 SRV);
//! - its storage is Depth32Float_Stencil8: stencil is read through an
//!   X32_Stencil8 view. Depth-only storage is only viewed as itself;
//! - its format is block-compressed: never losslessly compressed anyway;
//! - its format is a packed float (RGB9E5, RG11B10): several encodings of one
//!   value, and compressed storage can give back another than was stored to
//!   a 32-bit integer view of it;
//! - its DXGI format is typeless with members other than its sRGB twin;
//! - a view in another format was requested for a texture made like it
//!   ([`learn`]): textures made from then on get the usage.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::metal_map::{MtlPixelFormat as P, dxgi_format as dx, format_props};
use super::metal_texture_view::IDENTITY_SWIZZLE;

/// `MTLTextureUsageShaderRead`.
pub(super) const SHADER_READ: u32 = 0x1;
/// `MTLTextureUsageShaderWrite`.
pub(super) const SHADER_WRITE: u32 = 0x2;
/// `MTLTextureUsageRenderTarget`.
pub(super) const RENDER_TARGET_USAGE: u32 = 0x4;
/// `MTLTextureUsagePixelFormatView`.
pub(super) const PIXEL_FORMAT_VIEW: u32 = 0x10;
/// `MTLTextureUsageShaderAtomic`.
pub(super) const SHADER_ATOMIC: u32 = 0x20;

const RENDER_TARGET: u32 = 1;
const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;
const DENY_SHADER_RESOURCE: u32 = 8;
/// The bits of a `WMTPixelFormat` that encode a swizzle, not a Metal format
/// (`WMTPixelFormatCustomSwizzle`, winemetal.h `ORIGINAL_FORMAT`).
const SWIZZLE_BITS: u32 = 0x00ff_f000;

/// Lifetime view-class bitflags tracked per sampled colour render target.
pub(super) const RT_VIEW_SAME_IDENTITY: u8 = 1 << 0;
pub(super) const RT_VIEW_SWIZZLE_ONLY: u8 = 1 << 1;
pub(super) const RT_VIEW_SRGB_TWIN: u8 = 1 << 2;
pub(super) const RT_VIEW_CROSS_FORMAT: u8 = 1 << 3;

/// `VICTORY_METAL_LOSSLESS_TEX` operating mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LosslessMode {
    /// `0`: `PixelFormatView` on every texture.
    Off,
    /// `1`, unset or any other value (default): `PixelFormatView` for
    /// casts and shader-readable color storage.
    Conservative,
    /// `2` (opt-in): strip `PixelFormatView` from typed sampled colour render targets
    /// and from depth-stencil no shader reads; allow swizzle-only same-format /
    /// sRGB-twin views without it; recreate colour storage with
    /// `PixelFormatView` on any late cross-format view.
    SampledTargets,
}

impl LosslessMode {
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Conservative => "1",
            Self::SampledTargets => "2",
        }
    }
}

/// `VICTORY_METAL_LOSSLESS_TEX` mode for the running process.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn lossless_mode() -> LosslessMode {
    static MODE: OnceLock<LosslessMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = lossless_mode_from(std::env::var_os("VICTORY_METAL_LOSSLESS_TEX").as_deref());
        match mode {
            LosslessMode::SampledTargets => tracing::info!(
                mode = mode.as_str(),
                "Metal textures: lossless mode 2 — strip PixelFormatView from typed sampled colour RTs and unread depth-stencil, swizzle-only views allowed, late cross-format recreation for colour (VICTORY_METAL_LOSSLESS_TEX=2)"
            ),
            LosslessMode::Off | LosslessMode::Conservative => tracing::info!(
                on = mode != LosslessMode::Off,
                mode = mode.as_str(),
                "Metal textures: PixelFormatView for casts and shader-readable color textures (VICTORY_METAL_LOSSLESS_TEX)"
            ),
        }
        mode
    })
}

pub(super) fn lossless_mode_from(value: Option<&OsStr>) -> LosslessMode {
    match value.and_then(OsStr::to_str) {
        Some("0") => LosslessMode::Off,
        Some("2") => LosslessMode::SampledTargets,
        _ => LosslessMode::Conservative,
    }
}

#[cfg(test)]
fn lossless_from(value: Option<&OsStr>) -> bool {
    lossless_mode_from(value) != LosslessMode::Off
}

/// What a texture is made from: its DXGI format (console formats mapped to
/// the PC ones), its D3D12 resource flags and its Metal storage format
/// (a `WMTPixelFormat` value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Made {
    pub(super) dxgi: u32,
    pub(super) flags: u32,
    pub(super) pixel: u32,
}

impl Made {
    fn key(self) -> (u32, u32) {
        (self.dxgi, self.flags & (RENDER_TARGET | DEPTH | UNORDERED | DENY_SHADER_RESOURCE))
    }
}

/// Why a texture keeps `PixelFormatView` (and so Apple lossless compression).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PfvReason {
    /// `VICTORY_METAL_LOSSLESS_TEX=0`.
    Off,
    /// A cross-format (or placed alias) view was asked for a texture made
    /// like it ([`learn`]).
    Learned,
    /// ShaderWrite colour storage: not compressed anyway, and cast.
    Uav,
    /// `Depth32Float_Stencil8` a shader may read: stencil through `X32_Stencil8`.
    StencilView,
    /// Packed float, swizzle-encoded storage, block compression or a typeless
    /// DXGI format with more than one member family.
    Format,
    /// Shader-readable colour storage that is no render target (title- or
    /// CPU-filled: video planes, uploaded textures).
    ShaderReadStorage,
    /// Mode `1`: a sampled colour render target.
    SampledTarget,
}

/// Why a texture made as `made` keeps `PixelFormatView` under `mode`;
/// `None`: made without it, eligible for lossless compression.
pub(super) fn pfv_reason(mode: LosslessMode, made: Made, learned: bool) -> Option<PfvReason> {
    if mode == LosslessMode::Off {
        return Some(PfvReason::Off);
    }
    if learned {
        return Some(PfvReason::Learned);
    }
    let pixel = made.pixel & !SWIZZLE_BITS;
    if made.flags & UNORDERED != 0 && made.flags & DEPTH == 0 {
        return Some(PfvReason::Uav);
    }
    const D32S8: u32 = P::Depth32Float_Stencil8 as u32;
    const D24S8: u32 = P::Depth24Unorm_Stencil8 as u32;
    const D16: u32 = P::Depth16Unorm as u32;
    const D32: u32 = P::Depth32Float as u32;
    const RG11B10: u32 = P::RG11B10Float as u32;
    const RGB9E5: u32 = P::RGB9E5Float as u32;
    match pixel {
        // Stencil is read through an X32_Stencil8 (X24_Stencil8) view. Mode 2:
        // storage no shader reads has no such view.
        D32S8 | D24S8 => {
            let unread = made.flags & DENY_SHADER_RESOURCE != 0 && made.flags & UNORDERED == 0;
            return (mode != LosslessMode::SampledTargets || !unread).then_some(PfvReason::StencilView);
        }
        // Depth-only storage is only ever viewed in its own format.
        D16 | D32 => return None,
        RG11B10 | RGB9E5 => return Some(PfvReason::Format),
        _ => {}
    }
    if made.pixel & SWIZZLE_BITS != 0
        || format_props(made.dxgi as i32).is_some_and(|p| p.compressed)
        || typeless_beyond_srgb(made.dxgi as i32)
    {
        return Some(PfvReason::Format);
    }
    if made.flags & DENY_SHADER_RESOURCE != 0 {
        return None;
    }
    match mode {
        LosslessMode::Conservative if made.flags & RENDER_TARGET != 0 => Some(PfvReason::SampledTarget),
        // Mode 2 strips PixelFormatView from typed sampled colour render targets
        // (`RenderTarget | ShaderRead` without `ShaderWrite`), while keeping it
        // on non-RT shader-readable colour storage (such as title-filled R8/RG8
        // video planes).
        LosslessMode::SampledTargets if made.flags & RENDER_TARGET != 0 => None,
        _ => Some(PfvReason::ShaderReadStorage),
    }
}

/// Whether a texture made as `made` gets `PixelFormatView` under `mode`.
pub(super) fn format_views_for_mode(mode: LosslessMode, made: Made, learned: bool) -> bool {
    pfv_reason(mode, made, learned).is_some()
}

/// Whether a texture made with `flags` in storage `pixel` may be made again
/// with `PixelFormatView` for a late cross-format view (mode `2`). Depth
/// storage may not: its depth UAV planes and depth-sync state stay with the
/// old texture, so a recreation would lose depth written through a UAV.
pub(super) fn late_recreate_allowed(flags: u32, pixel: u32) -> bool {
    const DEPTH_PIXELS: [u32; 4] = [
        P::Depth16Unorm as u32,
        P::Depth32Float as u32,
        P::Depth24Unorm_Stencil8 as u32,
        P::Depth32Float_Stencil8 as u32,
    ];
    flags & DEPTH == 0 && !DEPTH_PIXELS.contains(&(pixel & !SWIZZLE_BITS))
}

/// Whether a texture made as `made` gets `PixelFormatView` (conservative / off).
#[cfg(test)]
pub(super) fn format_views(lossless: bool, made: Made, learned: bool) -> bool {
    let mode = if lossless { LosslessMode::Conservative } else { LosslessMode::Off };
    format_views_for_mode(mode, made, learned)
}

/// [`pfv_reason`] for the running process.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn made_pfv_reason(made: Made) -> Option<PfvReason> {
    let mode = lossless_mode();
    pfv_reason(mode, made, mode != LosslessMode::Off && learned(made))
}

/// A typeless DXGI format whose members are more than one format and its
/// sRGB twin (B8G8R8A8 and B8G8R8X8 have only those two).
fn typeless_beyond_srgb(dxgi: i32) -> bool {
    matches!(
        dxgi,
        dx::R32G32B32A32_TYPELESS
            | dx::R32G32B32_TYPELESS
            | dx::R16G16B16A16_TYPELESS
            | dx::R32G32_TYPELESS
            | dx::R32G8X24_TYPELESS
            | dx::R32_FLOAT_X8X24_TYPELESS
            | 22 // X32_TYPELESS_G8X24_UINT
            | dx::R10G10B10A2_TYPELESS
            | dx::R8G8B8A8_TYPELESS
            | dx::R16G16_TYPELESS
            | dx::R32_TYPELESS
            | dx::R24G8_TYPELESS
            | dx::R24_UNORM_X8_TYPELESS
            | 47 // X24_TYPELESS_G8_UINT
            | dx::R8G8_TYPELESS
            | dx::R16_TYPELESS
            | dx::R8_TYPELESS
            | dx::BC1_TYPELESS
            | dx::BC2_TYPELESS
            | dx::BC3_TYPELESS
            | dx::BC4_TYPELESS
            | dx::BC5_TYPELESS
            | dx::BC6H_TYPELESS
            | dx::BC7_TYPELESS
    )
}

/// The Metal storage of a colour texture of `dxgi` made with `flags`, whose
/// format maps to `pixel` ([`storage_pixel_for`] with native 64-bit texture
/// maxima as the translator has them, `victory_shader::emit::apple9_atomic64_no_rov`).
pub(super) fn storage_pixel(dxgi: i32, flags: u32, pixel: u32) -> u32 {
    storage_pixel_for(dxgi, flags, pixel, victory_shader::emit::apple9_atomic64_no_rov())
}

/// The Metal storage of a colour texture of `dxgi` made with `flags`, whose
/// format maps to `pixel`. `R32_TYPELESS` UAV storage is `R32Uint`, not the
/// `R32Float` twin: `ShaderAtomic` is valid only on `R32Uint` / `R32Sint` /
/// `RG32Uint` textures and a view inherits its texture's usage, so an
/// `R32_UINT` / `R32_SINT` UAV of it can take texture atomics. With `atomic64`
/// (the translator prints screen-texel 64-bit maxima as native texture atomics,
/// W12-35), `R32G32_TYPELESS` UAV storage is `RG32Uint` for the same reason, so
/// an `R32G32_UINT` UAV of it can take them. Their float views are cast views;
/// the storage keeps `PixelFormatView` (UAV, and a typeless format with more
/// than one family).
pub(super) fn storage_pixel_for(dxgi: i32, flags: u32, pixel: u32, atomic64: bool) -> u32 {
    let uav = flags & UNORDERED != 0 && flags & DEPTH == 0;
    if uav && dxgi == dx::R32_TYPELESS && pixel == P::R32Float as u32 {
        P::R32Uint as u32
    } else if uav && atomic64 && dxgi == dx::R32G32_TYPELESS && pixel == P::RG32Float as u32 {
        P::RG32Uint as u32
    } else {
        pixel
    }
}

/// The format a view of a colour texture of `dxgi` stored as `pixel` reads
/// it in when the view names none (or one it cannot take): its storage,
/// but `R32Float` for `R32_TYPELESS` UAV storage and `RG32Float` for
/// `R32G32_TYPELESS` UAV storage with native 64-bit atomics
/// ([`storage_pixel_for`]), as before that storage became an integer one.
pub(super) fn default_view_pixel(dxgi: i32, pixel: u32) -> u32 {
    if dxgi == dx::R32_TYPELESS && pixel == P::R32Uint as u32 {
        P::R32Float as u32
    } else if dxgi == dx::R32G32_TYPELESS && pixel == P::RG32Uint as u32 {
        P::RG32Float as u32
    } else {
        pixel
    }
}

/// The storage of a depth plane's UAV shadow whose views are `logical`:
/// a 32-bit float plane is stored `R32Uint`, which takes `ShaderAtomic`, so
/// its `R32_UINT` / `R32_SINT` UAVs may take texture atomics; its float views
/// are cast views. Native depth reaches it through a buffer, never a
/// texture copy, so its format is the views' business alone.
pub(super) fn depth_shadow_pixel(logical: u32) -> u32 {
    if logical == P::R32Float as u32 { P::R32Uint as u32 } else { logical }
}

/// Whether a texture copy between storage `src` and `dst` needs a format
/// view of one side: both of the 32-bit single-channel family (typeless
/// `R32` storage is `R32Uint` with a UAV, `R32Float` without) or both of the
/// 32-bit two-channel one (typeless `R32G32` UAV storage is `RG32Uint` with
/// native 64-bit atomics), but not the same format. Metal copies only between
/// matching pixel formats.
pub(super) fn copy_needs_cast(src: u32, dst: u32) -> bool {
    src != dst && cast_family(src).is_some() && cast_family(src) == cast_family(dst)
}

/// The bytes a texel of a [`copy_needs_cast`] family takes (`None`: no such
/// family): 4 for `R32`, 8 for `RG32`.
pub(super) fn cast_family(pixel: u32) -> Option<u64> {
    const R32: [P; 3] = [P::R32Float, P::R32Uint, P::R32Sint];
    const RG32: [P; 3] = [P::RG32Float, P::RG32Uint, P::RG32Sint];
    if R32.iter().any(|&p| p as u32 == pixel) {
        Some(4)
    } else if RG32.iter().any(|&p| p as u32 == pixel) {
        Some(8)
    } else {
        None
    }
}

/// How a texture copy from storage `src` to `dst` reaches matching Metal
/// formats, given whether each texture was made with `PixelFormatView`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CopyCastPlan {
    /// No cast needed ([`copy_needs_cast`]): the textures as they are.
    Direct,
    /// A format view of one side: the source in the destination's format,
    /// else the destination in the source's.
    View,
    /// A cast neither side can view (both lack `PixelFormatView`, as with
    /// `VICTORY_METAL_LOSSLESS_TEX=2`): through a staging buffer, which keeps
    /// the 32-bit raw bits and never compares the formats.
    ViaBuffer,
}

pub(super) fn copy_cast_plan(src: u32, dst: u32, src_views: bool, dst_views: bool) -> CopyCastPlan {
    if !copy_needs_cast(src, dst) {
        CopyCastPlan::Direct
    } else if src_views || dst_views {
        CopyCastPlan::View
    } else {
        CopyCastPlan::ViaBuffer
    }
}

/// Metal pixel formats that support `MTLTextureUsageShaderAtomic` on Apple
/// Silicon (`R32Uint`, `R32Sint`, `RG32Uint`).
pub(super) fn supports_shader_atomic(pixel: u32) -> bool {
    const R32_UINT: u32 = P::R32Uint as u32;
    const R32_SINT: u32 = P::R32Sint as u32;
    const RG32_UINT: u32 = P::RG32Uint as u32;
    matches!(pixel & !SWIZZLE_BITS, R32_UINT | R32_SINT | RG32_UINT)
}

/// The `MTLTextureUsage` of a guest texture: shader read; shader write (and
/// shader atomic for `R32Uint` / `R32Sint` / `RG32Uint`) for a UAV that is not
/// depth; render target for render targets, depth, and RGB9E5 UAVs (MetalFX
/// temporal scaling writes that guest UAV directly and needs ShaderRead,
/// ShaderWrite and RenderTarget); `PixelFormatView` when `format_views`.
pub(super) fn texture_usage(flags: u32, pixel: u32, format_views: bool) -> u32 {
    let mut usage = SHADER_READ;
    if flags & UNORDERED != 0 && flags & DEPTH == 0 {
        usage |= SHADER_WRITE;
        if supports_shader_atomic(pixel) {
            usage |= SHADER_ATOMIC;
        }
    }
    if flags & (RENDER_TARGET | DEPTH) != 0 || (pixel == P::RGB9E5Float as u32 && flags & UNORDERED != 0) {
        usage |= RENDER_TARGET_USAGE;
    }
    if format_views {
        usage |= PIXEL_FORMAT_VIEW;
    }
    usage
}

/// Whether the backend requires `PixelFormatView` for this cast or swizzle
/// under `mode`:
/// - `Conservative` (`1` / unset): treats any non-identity swizzle or
///   `SWIZZLE_BITS` view format as requiring `PixelFormatView` (matching
///   f11749aa).
/// - `SampledTargets` (`2`): swizzle-only views in the same Metal pixel format
///   or its sRGB twin need no `PixelFormatView` (as `winemetal_unix.c` strips
///   `SWIZZLE_BITS` via `to_metal_pixel_format` and passes swizzle channels via
///   `to_metal_swizzle`).
pub(super) fn needs_format_view_for_mode(mode: LosslessMode, own: u32, view: u32, swizzle: [u8; 4]) -> bool {
    match mode {
        LosslessMode::SampledTargets => {
            let own = own & !SWIZZLE_BITS;
            let view = view & !SWIZZLE_BITS;
            own != view && srgb_twin(own) != Some(view)
        }
        LosslessMode::Off | LosslessMode::Conservative => {
            if swizzle != IDENTITY_SWIZZLE || view & SWIZZLE_BITS != 0 {
                return true;
            }
            let own = own & !SWIZZLE_BITS;
            own != view && srgb_twin(own) != Some(view)
        }
    }
}

pub(super) fn view_allowed_for_mode(
    mode: LosslessMode,
    format_views: bool,
    own: u32,
    view: u32,
    swizzle: [u8; 4],
) -> bool {
    format_views || !needs_format_view_for_mode(mode, own, view, swizzle)
}

/// What a view in `view` of a texture made in `own` turns into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewPlan {
    /// Metal makes the view as asked.
    Direct,
    /// Mode `2`: the texture is made again with `PixelFormatView`, then viewed as asked.
    Recreate,
    /// Mode `0` / `1`: the view keeps the texture's own format (as f11749aa).
    OwnFormat,
}

pub(super) fn view_plan(mode: LosslessMode, format_views: bool, own: u32, view: u32, swizzle: [u8; 4]) -> ViewPlan {
    if view_allowed_for_mode(mode, format_views, own, view, swizzle) {
        ViewPlan::Direct
    } else if mode == LosslessMode::SampledTargets {
        ViewPlan::Recreate
    } else {
        ViewPlan::OwnFormat
    }
}

/// Serializes late cross-format recreations. Lock order: `NATIVE` (the
/// native encoding state), then `heaps`, then this. A thread holding it
/// never waits for `NATIVE` ([`upgrade_lock_held_here`] lets
/// `commit_open_metal` refuse): a recreation that must commit the open
/// native buffer first does so before it takes this lock.
static UPGRADE_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static UPGRADE_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`UPGRADE_LOCK`], held by this thread until dropped.
pub(crate) struct UpgradeGuard {
    _held: std::sync::MutexGuard<'static, ()>,
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn lock_upgrades() -> UpgradeGuard {
    let guard = UPGRADE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    UPGRADE_HELD.set(true);
    UpgradeGuard { _held: guard }
}

impl Drop for UpgradeGuard {
    fn drop(&mut self) {
        UPGRADE_HELD.set(false);
    }
}

/// Whether this thread holds [`UPGRADE_LOCK`]: it must not wait for `NATIVE`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn upgrade_lock_held_here() -> bool {
    UPGRADE_HELD.get()
}

/// When a late recreation (mode `2`) copies the old texture's contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LateCopy {
    /// Here: outside a descriptor-refresh boundary (call site or
    /// [`Self::run_late_upgrades`]), or nothing needs the GPU copy (the new
    /// texture is staged from title memory).
    Now,
    /// Deferred out of a descriptor refresh (locked or off-lock boundary
    /// pre-pass): an earlier native command buffer may still be open, and its
    /// producers may write the very texture to copy. The recreation waits for
    /// the next submission boundary ([`LateUpgrades`]), which commits that
    /// buffer first, then copies, waits and publishes, holding no heaps lock.
    Defer,
}

pub(super) fn late_copy(defer_boundary: bool, gpu_copy: bool) -> LateCopy {
    if defer_boundary && gpu_copy { LateCopy::Defer } else { LateCopy::Now }
}

/// A deferred late recreation: the cached texture's resource key, the
/// view format asked for (`WMTPixelFormat`), the call site.
pub(super) type LateUpgrade = (usize, u32, &'static str);

/// Late recreations deferred out of descriptor refreshes ([`LateCopy::Defer`]),
/// one per texture.
pub(super) struct LateUpgrades {
    pending: Mutex<Vec<LateUpgrade>>,
    any: std::sync::atomic::AtomicBool,
}

impl LateUpgrades {
    pub(super) const fn new() -> Self {
        Self { pending: Mutex::new(Vec::new()), any: std::sync::atomic::AtomicBool::new(false) }
    }

    pub(super) fn push(&self, upgrade: LateUpgrade) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.iter().any(|&(key, ..)| key == upgrade.0) {
            pending.push(upgrade);
        }
        self.any.store(true, Ordering::Release);
    }

    pub(super) fn take(&self) -> Vec<LateUpgrade> {
        if !self.any.swap(false, Ordering::AcqRel) {
            return Vec::new();
        }
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) static LATE_UPGRADES: LateUpgrades = LateUpgrades::new();

/// At a submission boundary, before its heaps lock: the deferred
/// recreations, after `commit_open` has committed the open native command
/// buffer (its producers run before each copy, on the same queue).
pub(super) fn run_late<T>(upgrades: Vec<T>, commit_open: impl FnOnce(), mut upgrade: impl FnMut(T)) {
    if upgrades.is_empty() {
        return;
    }
    commit_open();
    for one in upgrades {
        upgrade(one);
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn view_allowed(format_views: bool, own: u32, view: u32, swizzle: [u8; 4]) -> bool {
    view_allowed_for_mode(LosslessMode::Conservative, format_views, own, view, swizzle)
}

fn srgb_twin(format: u32) -> Option<u32> {
    // (linear, sRGB) Metal pixel formats.
    const PAIRS: [(u32, u32); 10] = [
        (10, 11),   // R8Unorm
        (30, 31),   // RG8Unorm
        (70, 71),   // RGBA8Unorm
        (80, 81),   // BGRA8Unorm
        (552, 553), // BGRA10_XR
        (554, 555), // BGR10_XR
        (130, 131), // BC1_RGBA
        (132, 133), // BC2_RGBA
        (134, 135), // BC3_RGBA
        (152, 153), // BC7_RGBAUnorm
    ];
    PAIRS.iter().find_map(|&(linear, srgb)| match format {
        f if f == linear => Some(srgb),
        f if f == srgb => Some(linear),
        _ => None,
    })
}

static LEARNED: Mutex<Option<HashSet<(u32, u32)>>> = Mutex::new(None);

fn learned(made: Made) -> bool {
    LEARNED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|set| set.contains(&made.key()))
}

#[cfg(all(windows, test))]
pub(super) fn is_learned(made: Made) -> bool {
    learned(made)
}

/// A view in another format was requested for a texture made as `made`:
/// textures made like it from now on get `PixelFormatView`. True the
/// first time for that kind of texture.
pub(super) fn learn(made: Made) -> bool {
    LEARNED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert(made.key())
}

/// Whether D3D12 resource flags describe a sampled colour render target
/// (`RenderTarget | ShaderRead`, not depth).
pub(super) fn is_sampled_color_rt(flags: u32) -> bool {
    flags & RENDER_TARGET != 0 && flags & DEPTH == 0 && flags & DENY_SHADER_RESOURCE == 0
}

/// Classifies a view of storage format `own` in `view` with `swizzle` into
/// lifetime RT view census bitflags (`RT_VIEW_*`).
pub(super) fn classify_rt_view(own: u32, view: u32, swizzle: [u8; 4]) -> u8 {
    let own_base = own & !SWIZZLE_BITS;
    let view_base = view & !SWIZZLE_BITS;
    let has_swizzle = swizzle != IDENTITY_SWIZZLE || (view & SWIZZLE_BITS) != 0;
    if own_base == view_base {
        if has_swizzle { RT_VIEW_SWIZZLE_ONLY } else { RT_VIEW_SAME_IDENTITY }
    } else if srgb_twin(own_base) == Some(view_base) {
        if has_swizzle { RT_VIEW_SRGB_TWIN | RT_VIEW_SWIZZLE_ONLY } else { RT_VIEW_SRGB_TWIN }
    } else {
        RT_VIEW_CROSS_FORMAT
    }
}

/// Snapshot of lifetime sampled-colour-RT view counts and late cross-format
/// recreation metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CensusSnapshot {
    pub(super) rt_sampled_created: u64,
    pub(super) rt_sampled_no_pfv: u64,
    pub(super) rt_sampled_with_pfv: u64,
    pub(super) rt_views_same_identity: u64,
    pub(super) rt_views_swizzle_only: u64,
    pub(super) rt_views_srgb_twin: u64,
    pub(super) rt_views_cross_format: u64,
    pub(super) rt_no_pfv_swizzle_only: u64,
    pub(super) rt_no_pfv_cross_format: u64,
    pub(super) lossless_late_recreated: u64,
    pub(super) lossless_late_recreated_bytes: u64,
    pub(super) lossless_late_recreated_us: u64,
}

/// Lifetime per-RT view census + late cross-format recreation counters.
pub(super) struct RtViewCensus {
    rt_sampled_created: AtomicU64,
    rt_sampled_no_pfv: AtomicU64,
    rt_sampled_with_pfv: AtomicU64,
    rt_views_same_identity: AtomicU64,
    rt_views_swizzle_only: AtomicU64,
    rt_views_srgb_twin: AtomicU64,
    rt_views_cross_format: AtomicU64,
    rt_no_pfv_swizzle_only: AtomicU64,
    rt_no_pfv_cross_format: AtomicU64,
    lossless_late_recreated: AtomicU64,
    lossless_late_recreated_bytes: AtomicU64,
    lossless_late_recreated_us: AtomicU64,
}

impl RtViewCensus {
    const fn new() -> Self {
        Self {
            rt_sampled_created: AtomicU64::new(0),
            rt_sampled_no_pfv: AtomicU64::new(0),
            rt_sampled_with_pfv: AtomicU64::new(0),
            rt_views_same_identity: AtomicU64::new(0),
            rt_views_swizzle_only: AtomicU64::new(0),
            rt_views_srgb_twin: AtomicU64::new(0),
            rt_views_cross_format: AtomicU64::new(0),
            rt_no_pfv_swizzle_only: AtomicU64::new(0),
            rt_no_pfv_cross_format: AtomicU64::new(0),
            lossless_late_recreated: AtomicU64::new(0),
            lossless_late_recreated_bytes: AtomicU64::new(0),
            lossless_late_recreated_us: AtomicU64::new(0),
        }
    }

    pub(super) fn record_rt_created(&self, format_views: bool) {
        self.rt_sampled_created.fetch_add(1, Ordering::Relaxed);
        if format_views {
            self.rt_sampled_with_pfv.fetch_add(1, Ordering::Relaxed);
        } else {
            self.rt_sampled_no_pfv.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn record_rt_view_bits(&self, added: u8, no_pfv: bool) {
        if added & RT_VIEW_SAME_IDENTITY != 0 {
            self.rt_views_same_identity.fetch_add(1, Ordering::Relaxed);
        }
        if added & RT_VIEW_SWIZZLE_ONLY != 0 {
            self.rt_views_swizzle_only.fetch_add(1, Ordering::Relaxed);
            if no_pfv {
                self.rt_no_pfv_swizzle_only.fetch_add(1, Ordering::Relaxed);
            }
        }
        if added & RT_VIEW_SRGB_TWIN != 0 {
            self.rt_views_srgb_twin.fetch_add(1, Ordering::Relaxed);
        }
        if added & RT_VIEW_CROSS_FORMAT != 0 {
            self.rt_views_cross_format.fetch_add(1, Ordering::Relaxed);
            if no_pfv {
                self.rt_no_pfv_cross_format.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn record_late_recreated(&self, bytes: u64, us: u64) -> (u64, u64, u64) {
        let count = self.lossless_late_recreated.fetch_add(1, Ordering::Relaxed) + 1;
        let total_bytes = self.lossless_late_recreated_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let total_us = self.lossless_late_recreated_us.fetch_add(us, Ordering::Relaxed) + us;
        (count, total_bytes, total_us)
    }

    pub(super) fn snapshot(&self) -> CensusSnapshot {
        CensusSnapshot {
            rt_sampled_created: self.rt_sampled_created.load(Ordering::Relaxed),
            rt_sampled_no_pfv: self.rt_sampled_no_pfv.load(Ordering::Relaxed),
            rt_sampled_with_pfv: self.rt_sampled_with_pfv.load(Ordering::Relaxed),
            rt_views_same_identity: self.rt_views_same_identity.load(Ordering::Relaxed),
            rt_views_swizzle_only: self.rt_views_swizzle_only.load(Ordering::Relaxed),
            rt_views_srgb_twin: self.rt_views_srgb_twin.load(Ordering::Relaxed),
            rt_views_cross_format: self.rt_views_cross_format.load(Ordering::Relaxed),
            rt_no_pfv_swizzle_only: self.rt_no_pfv_swizzle_only.load(Ordering::Relaxed),
            rt_no_pfv_cross_format: self.rt_no_pfv_cross_format.load(Ordering::Relaxed),
            lossless_late_recreated: self.lossless_late_recreated.load(Ordering::Relaxed),
            lossless_late_recreated_bytes: self.lossless_late_recreated_bytes.load(Ordering::Relaxed),
            lossless_late_recreated_us: self.lossless_late_recreated_us.load(Ordering::Relaxed),
        }
    }
}

static CENSUS: RtViewCensus = RtViewCensus::new();

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn record_rt_created(format_views: bool) {
    CENSUS.record_rt_created(format_views);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn record_rt_view_bits(added: u8, no_pfv: bool) {
    CENSUS.record_rt_view_bits(added, no_pfv);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn record_late_recreated(bytes: u64, us: u64) -> (u64, u64, u64) {
    CENSUS.record_late_recreated(bytes, us)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn census_snapshot() -> CensusSnapshot {
    CENSUS.snapshot()
}

/// Snapshot of [`LosslessCensus`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LosslessSnapshot {
    /// Textures made without `PixelFormatView` (lossless-eligible), lifetime.
    pub(super) created: u64,
    pub(super) created_bytes: u64,
    /// Bytes of eligible textures made and not dropped yet.
    pub(super) live_bytes: u64,
    /// Textures made with `PixelFormatView`, by [`PfvReason`].
    pub(super) skipped_off: u64,
    pub(super) skipped_aliased: u64,
    pub(super) skipped_uav: u64,
    pub(super) skipped_stencil: u64,
    pub(super) skipped_format: u64,
    pub(super) skipped_cpu: u64,
    pub(super) skipped_sampled_rt: u64,
    pub(super) skipped_bytes: u64,
}

/// Lifetime counts of textures made with and without `PixelFormatView`.
pub(super) struct LosslessCensus {
    created: AtomicU64,
    created_bytes: AtomicU64,
    live_bytes: AtomicU64,
    skipped: [AtomicU64; 7],
    skipped_bytes: AtomicU64,
}

impl LosslessCensus {
    pub(super) const fn new() -> Self {
        Self {
            created: AtomicU64::new(0),
            created_bytes: AtomicU64::new(0),
            live_bytes: AtomicU64::new(0),
            skipped: [const { AtomicU64::new(0) }; 7],
            skipped_bytes: AtomicU64::new(0),
        }
    }

    fn slot(reason: PfvReason) -> usize {
        match reason {
            PfvReason::Off => 0,
            PfvReason::Learned => 1,
            PfvReason::Uav => 2,
            PfvReason::StencilView => 3,
            PfvReason::Format => 4,
            PfvReason::ShaderReadStorage => 5,
            PfvReason::SampledTarget => 6,
        }
    }

    /// A texture of `bytes` was made; `reason`: why it has `PixelFormatView`.
    pub(super) fn record_made(&self, reason: Option<PfvReason>, bytes: u64) {
        match reason {
            None => {
                self.created.fetch_add(1, Ordering::Relaxed);
                self.created_bytes.fetch_add(bytes, Ordering::Relaxed);
                self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
            Some(reason) => {
                self.skipped[Self::slot(reason)].fetch_add(1, Ordering::Relaxed);
                self.skipped_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    /// A texture made without `PixelFormatView` was dropped.
    pub(super) fn record_dropped(&self, bytes: u64) {
        let _ = self.live_bytes.try_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
            Some(live.saturating_sub(bytes))
        });
    }

    pub(super) fn snapshot(&self) -> LosslessSnapshot {
        let skipped = |reason| self.skipped[Self::slot(reason)].load(Ordering::Relaxed);
        LosslessSnapshot {
            created: self.created.load(Ordering::Relaxed),
            created_bytes: self.created_bytes.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            skipped_off: skipped(PfvReason::Off),
            skipped_aliased: skipped(PfvReason::Learned),
            skipped_uav: skipped(PfvReason::Uav),
            skipped_stencil: skipped(PfvReason::StencilView),
            skipped_format: skipped(PfvReason::Format),
            skipped_cpu: skipped(PfvReason::ShaderReadStorage),
            skipped_sampled_rt: skipped(PfvReason::SampledTarget),
            skipped_bytes: self.skipped_bytes.load(Ordering::Relaxed),
        }
    }
}

static LOSSLESS: LosslessCensus = LosslessCensus::new();

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn record_made(reason: Option<PfvReason>, bytes: u64) {
    LOSSLESS.record_made(reason, bytes);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn record_dropped_eligible(bytes: u64) {
    LOSSLESS.record_dropped(bytes);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn log_census_summary(frames_3d: u64, reason: &'static str) {
    let s = CENSUS.snapshot();
    tracing::info!(
        mode = lossless_mode().as_str(),
        frames_3d,
        reason,
        rt_sampled_created = s.rt_sampled_created,
        rt_sampled_no_pfv = s.rt_sampled_no_pfv,
        rt_sampled_with_pfv = s.rt_sampled_with_pfv,
        rt_views_same_identity = s.rt_views_same_identity,
        rt_views_swizzle_only = s.rt_views_swizzle_only,
        rt_views_srgb_twin = s.rt_views_srgb_twin,
        rt_views_cross_format = s.rt_views_cross_format,
        rt_no_pfv_swizzle_only = s.rt_no_pfv_swizzle_only,
        rt_no_pfv_cross_format = s.rt_no_pfv_cross_format,
        lossless_late_recreated = s.lossless_late_recreated,
        lossless_late_recreated_mib = s.lossless_late_recreated_bytes >> 20,
        lossless_late_recreated_us = s.lossless_late_recreated_us,
        "Metal lossless texture RT view census (VICTORY_METAL_LOSSLESS_TEX)"
    );
    let l = LOSSLESS.snapshot();
    tracing::info!(
        mode = lossless_mode().as_str(),
        frames_3d,
        reason,
        lossless_tex_created = l.created,
        lossless_tex_mb = l.created_bytes >> 20,
        lossless_tex_live_mb = l.live_bytes >> 20,
        lossless_tex_skipped_off = l.skipped_off,
        lossless_tex_skipped_aliased = l.skipped_aliased,
        lossless_tex_skipped_uav = l.skipped_uav,
        lossless_tex_skipped_stencil = l.skipped_stencil,
        lossless_tex_skipped_format = l.skipped_format,
        lossless_tex_skipped_cpu = l.skipped_cpu,
        lossless_tex_skipped_sampled_rt = l.skipped_sampled_rt,
        lossless_tex_skipped_mb = l.skipped_bytes >> 20,
        "Metal lossless texture census: made without PixelFormatView (eligible) vs kept, by reason (VICTORY_METAL_LOSSLESS_TEX)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_upgrade_lock_is_known_to_its_holder_only() {
        assert!(!upgrade_lock_held_here());
        let guard = lock_upgrades();
        assert!(upgrade_lock_held_here(), "commit_open_metal refuses here instead of waiting for NATIVE");
        std::thread::spawn(|| assert!(!upgrade_lock_held_here())).join().unwrap();
        drop(guard);
        assert!(!upgrade_lock_held_here());
        // Taken again after a release (the order is per take, not per thread).
        let again = lock_upgrades();
        assert!(upgrade_lock_held_here());
        drop(again);
        assert!(!upgrade_lock_held_here());
    }

    #[test]
    fn a_descriptor_refresh_copies_after_the_open_producer() {
        // Under the heaps lock OR during an off-lock boundary pre-pass
        // (`defer_boundary = true`) with a GPU copy: ALWAYS deferred, never Now.
        assert_eq!(late_copy(true, true), LateCopy::Defer);
        assert_eq!(late_copy(false, true), LateCopy::Now);
        assert_eq!(late_copy(true, false), LateCopy::Now);
        assert_eq!(late_copy(false, false), LateCopy::Now);
        // A render target written by a draw still in the open buffer.
        let late = LateUpgrades::new();
        assert!(late.take().is_empty());
        let gpu: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(vec!["open: draw writes rt 7".into()]);
        let mut committed = 0;
        let mut published = Vec::new();
        // The descriptor refresh asks twice for 7 and once for 9.
        late.push((7, 70, "SRV texture view"));
        late.push((7, 70, "texture view (newTextureView fallback)"));
        late.push((9, 90, "UAV texture view"));
        // The next boundary: commit first, then each copy, then publish.
        run_late(late.take(), || {
            committed += 1;
            let mut gpu = gpu.borrow_mut();
            gpu[0] = gpu[0].replace("open", "committed");
        }, |(key, format, _)| {
            let mut gpu = gpu.borrow_mut();
            assert!(gpu.iter().all(|cb| !cb.starts_with("open")), "the producer is committed before the copy");
            gpu.push(format!("copy rt {key}"));
            published.push((key, format));
        });
        assert_eq!(committed, 1);
        assert_eq!(*gpu.borrow(), ["committed: draw writes rt 7", "copy rt 7", "copy rt 9"]);
        assert_eq!(published, [(7, 70), (9, 90)]);
        // Nothing deferred: no commit.
        run_late(late.take(), || panic!("committed with nothing to copy"), |_: LateUpgrade| unreachable!());
    }

    // WMTPixelFormatBGRX8Unorm(_sRGB): BGRA8 with an alpha-is-one swizzle.
    const BGRX8: u32 = 8272;
    const BGRX8_SRGB: u32 = 8273;

    fn made(dxgi: i32, flags: u32, pixel: P) -> Made {
        Made { dxgi: dxgi as u32, flags, pixel: pixel as u32 }
    }

    fn allowed(format_views: bool, own: u32, view: P) -> bool {
        view_allowed(format_views, own, view as u32, IDENTITY_SWIZZLE)
    }

    fn usage(flags: u32, pixel: P, format_views: bool) -> u32 {
        texture_usage(flags, pixel as u32, format_views)
    }

    fn views(m: Made) -> bool {
        format_views(true, m, false)
    }

    #[test]
    fn unsampled_typed_targets_and_depth_stay_compressible() {
        assert!(!views(made(28, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA8Unorm)));
        assert!(views(made(28, RENDER_TARGET, P::RGBA8Unorm)));
        assert!(views(made(28, 0, P::RGBA8Unorm)));
        assert!(!views(made(40, DEPTH, P::Depth32Float)));
        assert!(!views(made(39, DEPTH, P::Depth32Float)));
        assert!(!views(made(53, DEPTH, P::Depth16Unorm)));
        assert!(!views(made(55, DEPTH, P::Depth16Unorm)));
    }

    #[test]
    fn typeless_and_cast_storage_keeps_format_views() {
        assert!(views(made(27, RENDER_TARGET, P::RGBA8Unorm)));
        assert!(views(made(9, RENDER_TARGET, P::RGBA16Float)));
        assert!(views(made(23, RENDER_TARGET, P::RGB10A2Unorm)));
        assert!(views(made(39, RENDER_TARGET, P::R32Float)));
        assert!(views(made(1, 0, P::RGBA32Float)));
        assert!(views(made(33, 0, P::RG16Float)));
        // Stencil is read through an X32_Stencil8 view.
        assert!(views(made(44, DEPTH, P::Depth32Float_Stencil8)));
        assert!(views(made(45, DEPTH, P::Depth32Float_Stencil8)));
        assert!(views(made(19, DEPTH, P::Depth32Float_Stencil8)));
        assert!(views(made(20, DEPTH, P::Depth32Float_Stencil8)));
        // UAVs already have ShaderWrite: the ambient fill's R32Uint casts.
        assert!(views(made(41, UNORDERED, P::R32Float)));
        assert!(views(made(42, UNORDERED, P::R32Uint)));
        assert!(views(made(26, UNORDERED, P::RG11B10Float)));
        assert!(views(made(28, RENDER_TARGET | UNORDERED, P::RGBA8Unorm)));
        // Packed floats, typed and without a UAV.
        assert!(views(made(26, RENDER_TARGET, P::RG11B10Float)));
        assert!(views(made(67, 0, P::RGB9E5Float)));
        // Block-compressed formats are never losslessly compressed.
        assert!(views(made(71, 0, P::BC1_RGBA)));
        assert!(views(made(98, 0, P::BC7_RGBAUnorm)));
    }

    #[test]
    fn a_depth_uav_does_not_make_depth_storage_writable() {
        assert!(!views(made(40, DEPTH | UNORDERED, P::Depth32Float)));
        assert_eq!(usage(DEPTH | UNORDERED, P::Depth32Float, false), SHADER_READ | RENDER_TARGET_USAGE);
    }

    #[test]
    fn lossless_off_and_learned_kinds_get_format_views() {
        let rt = made(28, RENDER_TARGET, P::RGBA8Unorm);
        let depth = made(40, DEPTH, P::Depth32Float);
        assert!(format_views(false, rt, false));
        assert!(format_views(false, depth, false));
        assert!(format_views(true, rt, true));
        assert!(lossless_from(None));
        assert!(lossless_from(Some(OsStr::new("1"))));
        assert!(lossless_from(Some(OsStr::new(""))));
        assert!(!lossless_from(Some(OsStr::new("0"))));
    }

    #[test]
    fn usage_bits_match_the_unconditional_flag_when_format_views_are_on() {
        // (flags, pixel, usage with format_views on)
        let cases = [
            (0, P::RGBA8Unorm, 0x11),
            (RENDER_TARGET, P::RGBA16Float, 0x15),
            (DEPTH, P::Depth32Float, 0x15),
            (DEPTH | UNORDERED, P::Depth32Float, 0x15),
            (UNORDERED, P::R32Uint, 0x33),
            (RENDER_TARGET | UNORDERED, P::RG32Uint, 0x37),
            (RENDER_TARGET | UNORDERED, P::RGBA8Unorm, 0x17),
            (UNORDERED, P::RGB9E5Float, 0x17),
            (0, P::RGB9E5Float, 0x11),
        ];
        for (flags, pixel, expected) in cases {
            assert_eq!(usage(flags, pixel, true), expected, "flags {flags:#x} pixel {pixel:?}");
            assert_eq!(usage(flags, pixel, false), expected & !PIXEL_FORMAT_VIEW);
        }
    }

    #[test]
    fn shader_atomic_usage_applies_only_to_supported_non_depth_uavs() {
        for pixel in [P::R32Uint, P::R32Sint, P::RG32Uint] {
            assert!(supports_shader_atomic(pixel as u32));
            assert_eq!(
                usage(UNORDERED, pixel, true),
                0x33,
                "atomic-capable UAV {pixel:?} must include ShaderAtomic (0x20)"
            );
            assert_eq!(
                usage(RENDER_TARGET | UNORDERED, pixel, true),
                0x37,
                "atomic-capable RT+UAV {pixel:?} must include ShaderAtomic (0x20)"
            );
            assert_eq!(
                usage(0, pixel, true),
                0x11,
                "non-UAV {pixel:?} must not set ShaderAtomic"
            );
            assert_eq!(
                usage(DEPTH | UNORDERED, pixel, true),
                0x15,
                "depth UAV {pixel:?} must not set ShaderAtomic"
            );
        }
        for pixel in [P::R32Float, P::RG32Float, P::RGBA8Unorm, P::RGBA32Uint] {
            assert!(!supports_shader_atomic(pixel as u32));
            assert_eq!(usage(UNORDERED, pixel, true), 0x13, "{pixel:?} UAV must not set ShaderAtomic");
        }
    }

    #[test]
    fn default_views_of_r32_typeless_uav_storage_stay_float() {
        let storage = storage_pixel(dx::R32_TYPELESS, UNORDERED, P::R32Float as u32);
        assert_eq!(default_view_pixel(dx::R32_TYPELESS, storage), P::R32Float as u32);
        assert_eq!(default_view_pixel(dx::R32_TYPELESS, P::R32Float as u32), P::R32Float as u32);
        // An R32_UINT texture keeps its own format.
        assert_eq!(default_view_pixel(dx::R32_UINT, P::R32Uint as u32), P::R32Uint as u32);
        assert_eq!(default_view_pixel(dx::R32_FLOAT, P::R32Float as u32), P::R32Float as u32);
    }

    #[test]
    fn a_32_bit_float_depth_shadow_is_atomic_capable_storage() {
        let pixel = depth_shadow_pixel(P::R32Float as u32);
        assert_eq!(pixel, P::R32Uint as u32);
        let usage = texture_usage(UNORDERED, pixel, true);
        assert_eq!(usage & SHADER_ATOMIC, SHADER_ATOMIC);
        assert_eq!(usage & PIXEL_FORMAT_VIEW, PIXEL_FORMAT_VIEW);
        for view in [P::R32Float, P::R32Uint, P::R32Sint] {
            assert!(allowed(true, pixel, view), "{view:?} of the depth shadow");
        }
        // 16-bit and stencil shadows keep their format.
        for logical in [P::R16Unorm, P::R16Uint, P::R8Uint] {
            assert_eq!(depth_shadow_pixel(logical as u32), logical as u32);
        }
    }

    #[test]
    fn copies_between_r32_storages_of_another_format_cast() {
        let (float, uint, sint) = (P::R32Float as u32, P::R32Uint as u32, P::R32Sint as u32);
        // R32_TYPELESS UAV storage to an otherwise identical read-only one.
        assert!(copy_needs_cast(uint, float));
        assert!(copy_needs_cast(float, uint));
        assert!(copy_needs_cast(sint, uint));
        for same in [float, uint, sint] {
            assert!(!copy_needs_cast(same, same));
        }
        // Not the R32 family: copied as they are.
        assert!(!copy_needs_cast(P::RG16Float as u32, uint));
        assert!(!copy_needs_cast(P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB as u32));
        // Same format: direct whatever the views. A cast: a view when either
        // side takes one, else through a buffer (no mismatched blit).
        for (src_views, dst_views) in [(false, false), (true, false), (false, true), (true, true)] {
            assert_eq!(copy_cast_plan(uint, uint, src_views, dst_views), CopyCastPlan::Direct);
            assert_eq!(copy_cast_plan(P::RG16Float as u32, uint, src_views, dst_views), CopyCastPlan::Direct);
        }
        assert_eq!(copy_cast_plan(uint, float, true, false), CopyCastPlan::View);
        assert_eq!(copy_cast_plan(float, uint, false, true), CopyCastPlan::View);
        assert_eq!(copy_cast_plan(sint, float, true, true), CopyCastPlan::View);
        assert_eq!(copy_cast_plan(uint, float, false, false), CopyCastPlan::ViaBuffer);
        assert_eq!(copy_cast_plan(float, uint, false, false), CopyCastPlan::ViaBuffer);
        // A view in the other side's format is allowed on either storage.
        for (flags, src, dst) in [(UNORDERED, P::R32Uint, P::R32Float), (0, P::R32Float, P::R32Uint)] {
            let m = made(dx::R32_TYPELESS, flags, src);
            assert!(allowed(views(m), m.pixel, dst), "{src:?} as {dst:?}");
        }
    }

    #[test]
    fn r32_typeless_uav_storage_takes_integer_atomic_views() {
        // An R32_UINT / R32_SINT UAV of R32_TYPELESS storage may be printed as a
        // Metal texture atomic: the storage itself must be atomic-capable.
        for flags in [UNORDERED, RENDER_TARGET | UNORDERED] {
            let pixel = storage_pixel(dx::R32_TYPELESS, flags, P::R32Float as u32);
            assert_eq!(pixel, P::R32Uint as u32, "flags {flags:#x}");
            let m = Made { dxgi: dx::R32_TYPELESS as u32, flags, pixel };
            assert!(views(m), "float views of it stay cast views");
            let usage = texture_usage(flags, pixel, views(m));
            assert_eq!(usage & SHADER_ATOMIC, SHADER_ATOMIC, "flags {flags:#x}");
            assert_eq!(usage & PIXEL_FORMAT_VIEW, PIXEL_FORMAT_VIEW, "flags {flags:#x}");
            for view in [P::R32Uint, P::R32Sint, P::R32Float] {
                assert!(allowed(views(m), pixel, view), "{view:?} of R32_TYPELESS UAV storage");
            }
        }
        // Without a UAV, as depth, or in any other format: storage unchanged.
        for (dxgi, flags, pixel) in [
            (dx::R32_TYPELESS, RENDER_TARGET, P::R32Float),
            (dx::R32_TYPELESS, 0, P::R32Float),
            (dx::R32_TYPELESS, DEPTH | UNORDERED, P::Depth32Float),
            (dx::R32_FLOAT, UNORDERED, P::R32Float),
            (dx::R32G32_TYPELESS, UNORDERED, P::RG32Float),
        ] {
            assert_eq!(storage_pixel_for(dxgi, flags, pixel as u32, false), pixel as u32, "dxgi {dxgi} flags {flags:#x}");
        }
    }

    /// W12-35: with native 64-bit texture maxima, an `R32G32_UINT` UAV of `R32G32_TYPELESS`
    /// storage may be printed as a Metal 64-bit texture atomic, and a view inherits its
    /// texture's usage: the storage is `RG32Uint` with `ShaderAtomic` (which `RG32Float` may not
    /// take). Without them, or for any other texture, the storage is as before.
    #[test]
    fn rg32_typeless_uav_storage_takes_64_bit_atomic_views_with_native_atomic64() {
        for flags in [UNORDERED, RENDER_TARGET | UNORDERED] {
            let pixel = storage_pixel_for(dx::R32G32_TYPELESS, flags, P::RG32Float as u32, true);
            assert_eq!(pixel, P::RG32Uint as u32, "flags {flags:#x}");
            let m = Made { dxgi: dx::R32G32_TYPELESS as u32, flags, pixel };
            assert!(views(m), "float views of it stay cast views");
            let usage = texture_usage(flags, pixel, views(m));
            assert_eq!(usage & SHADER_ATOMIC, SHADER_ATOMIC, "flags {flags:#x}");
            assert_eq!(usage & PIXEL_FORMAT_VIEW, PIXEL_FORMAT_VIEW, "flags {flags:#x}");
            for view in [P::RG32Uint, P::RG32Sint, P::RG32Float] {
                assert!(allowed(views(m), pixel, view), "{view:?} of R32G32_TYPELESS UAV storage");
            }
            assert_eq!(default_view_pixel(dx::R32G32_TYPELESS, pixel), P::RG32Float as u32);
            assert_eq!(storage_pixel_for(dx::R32G32_TYPELESS, flags, P::RG32Float as u32, false), P::RG32Float as u32);
        }
        assert!(!supports_shader_atomic(P::RG32Float as u32));
        for (dxgi, flags, pixel) in [
            (dx::R32G32_TYPELESS, RENDER_TARGET, P::RG32Float),
            (dx::R32G32_TYPELESS, 0, P::RG32Float),
            (dx::R32G32_FLOAT, UNORDERED, P::RG32Float),
            (dx::R32G32_UINT, UNORDERED, P::RG32Uint),
        ] {
            assert_eq!(storage_pixel_for(dxgi, flags, pixel as u32, true), pixel as u32, "dxgi {dxgi} flags {flags:#x}");
        }
        assert_eq!(default_view_pixel(dx::R32G32_TYPELESS, P::RG32Float as u32), P::RG32Float as u32);
        assert_eq!(default_view_pixel(dx::R32G32_UINT, P::RG32Uint as u32), P::RG32Uint as u32);
        // Copies to and from the float storage of a read-only one cast, 8 bytes a texel.
        let (float, uint) = (P::RG32Float as u32, P::RG32Uint as u32);
        assert!(copy_needs_cast(uint, float) && copy_needs_cast(float, uint));
        assert!(!copy_needs_cast(uint, uint) && !copy_needs_cast(uint, P::R32Uint as u32));
        assert_eq!(cast_family(uint), Some(8));
        assert_eq!(cast_family(P::R32Float as u32), Some(4));
        assert_eq!(cast_family(P::RGBA16Float as u32), None);
        assert_eq!(copy_cast_plan(uint, float, true, false), CopyCastPlan::View);
    }

    #[test]
    fn unsampled_typed_targets_drop_only_the_format_view_bit() {
        let rt = made(28, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA8Unorm);
        assert_eq!(texture_usage(rt.flags, rt.pixel, views(rt)), SHADER_READ | RENDER_TARGET_USAGE);
        let depth = made(40, DEPTH, P::Depth32Float);
        assert_eq!(texture_usage(depth.flags, depth.pixel, views(depth)), SHADER_READ | RENDER_TARGET_USAGE);
        let typeless = made(27, RENDER_TARGET, P::RGBA8Unorm);
        assert_eq!(
            texture_usage(typeless.flags, typeless.pixel, views(typeless)),
            SHADER_READ | RENDER_TARGET_USAGE | PIXEL_FORMAT_VIEW
        );
    }

    #[test]
    fn identity_and_srgb_twin_views_need_no_format_view_usage() {
        assert!(allowed(false, P::RGBA8Unorm as u32, P::RGBA8Unorm));
        assert!(allowed(false, P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB));
        assert!(allowed(false, P::RGBA8Unorm_sRGB as u32, P::RGBA8Unorm));
        assert!(allowed(false, P::BGRA8Unorm as u32, P::BGRA8Unorm_sRGB));
        assert!(allowed(false, P::R8Unorm as u32, P::R8Unorm_sRGB));
        assert!(allowed(false, P::RG8Unorm_sRGB as u32, P::RG8Unorm));
        assert!(allowed(false, P::BC1_RGBA as u32, P::BC1_RGBA_sRGB));
        assert!(allowed(false, P::BC7_RGBAUnorm_sRGB as u32, P::BC7_RGBAUnorm));
    }

    #[test]
    fn swizzle_only_views_require_format_view_usage_in_the_backend() {
        for (dxgi, pixel) in [(dx::R8_UNORM, P::R8Unorm), (dx::R8G8_UNORM, P::RG8Unorm)] {
            let plane = made(dxgi, 0, pixel);
            let swizzle = [3, 2, 0, 1];
            let usage = texture_usage(plane.flags, plane.pixel, views(plane));
            assert_eq!(usage & 0x10, 0x10);
            assert!(!view_allowed(false, plane.pixel, plane.pixel, swizzle));
            assert!(view_allowed(true, plane.pixel, plane.pixel, swizzle));
        }
        // BGRX encodes alpha-is-one in the format even with identity mapping.
        for format in [BGRX8, BGRX8_SRGB] {
            assert!(!view_allowed(false, P::BGRA8Unorm as u32, format, IDENTITY_SWIZZLE));
        }
    }

    #[test]
    fn reinterpreting_views_need_format_view_usage() {
        for (own, view) in [
            (P::RGBA8Unorm, P::RGBA8Uint), (P::RGBA8Unorm, P::BGRA8Unorm),
            (P::RGBA8Unorm, P::BGRA8Unorm_sRGB), (P::R32Float, P::R32Uint),
            (P::RG11B10Float, P::R32Uint), (P::R32Uint, P::RGB9E5Float),
            (P::Depth32Float_Stencil8, P::X32_Stencil8), (P::RGBA16Float, P::RGBA16Unorm),
            (P::BC4_RUnorm, P::BC4_RSnorm),
        ] {
            assert!(!allowed(false, own as u32, view));
        }
    }

    #[test]
    fn every_cross_format_view_of_a_cast_texture_is_allowed() {
        // The air volume seen as uint; the R32_TYPELESS probe storage seen as float.
        let air = made(26, UNORDERED, P::RG11B10Float);
        assert!(allowed(views(air), air.pixel, P::R32Uint));
        let probes = made(39, UNORDERED, P::R32Uint);
        assert!(allowed(views(probes), probes.pixel, P::R32Float));
        // R32_UINT UAV storage read through an RGB9E5 SRV.
        let packed = made(42, UNORDERED, P::R32Uint);
        assert!(allowed(views(packed), packed.pixel, P::RGB9E5Float));
        // A stencil SRV of a typeless depth/stencil buffer.
        let ds = made(44, DEPTH, P::Depth32Float_Stencil8);
        assert!(allowed(views(ds), ds.pixel, P::X32_Stencil8));
        // Typeless color targets, every member of the family.
        let gbuffer = made(27, RENDER_TARGET, P::RGBA8Unorm);
        for view in [P::RGBA8Uint, P::RGBA8Snorm, P::RGBA8Sint, P::RGBA8Unorm_sRGB] {
            assert!(allowed(views(gbuffer), gbuffer.pixel, view));
        }
        let hdr = made(9, RENDER_TARGET, P::RGBA16Float);
        assert!(allowed(views(hdr), hdr.pixel, P::RGBA16Uint));
    }

    #[test]
    fn typed_textures_still_get_their_srgb_twin_view() {
        let rt = made(28, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA8Unorm);
        assert!(allowed(views(rt), rt.pixel, P::RGBA8Unorm_sRGB));
        assert!(allowed(views(rt), rt.pixel, P::RGBA8Unorm));
        assert!(!allowed(views(rt), rt.pixel, P::RGBA8Uint));
        let depth = made(40, DEPTH, P::Depth32Float);
        assert!(allowed(views(depth), depth.pixel, P::Depth32Float));
        // With the flag off every view is allowed, as before.
        assert!(allowed(format_views(false, rt, false), rt.pixel, P::RGBA8Uint));
    }

    #[test]
    fn a_refused_view_gives_textures_made_like_it_format_views() {
        // A kind no other test uses: learning is process-wide.
        let rt = made(13, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA16Unorm);
        assert!(!format_views(true, rt, learned(rt)));
        assert!(learn(rt));
        assert!(!learn(rt), "learned once");
        assert!(format_views(true, rt, learned(rt)));
        // The key ignores flags unrelated to usage.
        assert!(learned(Made { flags: rt.flags | 0x20, ..rt }));
        assert!(!learned(Made { flags: 0, ..rt }));
        assert!(!learned(Made { dxgi: 11, ..rt }));
    }

    #[test]
    fn lossless_mode_parses_0_1_unset_and_2() {
        // Unset stays 1: mode 2's late recreation leaves passes already
        // recorded with the old texture (Stage 1 review, opt-in only).
        assert_eq!(lossless_mode_from(None), LosslessMode::Conservative);
        assert_eq!(lossless_mode_from(Some(OsStr::new(""))), LosslessMode::Conservative);
        assert_eq!(lossless_mode_from(Some(OsStr::new("1"))), LosslessMode::Conservative);
        assert_eq!(lossless_mode_from(Some(OsStr::new("0"))), LosslessMode::Off);
        assert_eq!(lossless_mode_from(Some(OsStr::new("2"))), LosslessMode::SampledTargets);
        assert_eq!(lossless_mode_from(Some(OsStr::new("99"))), LosslessMode::Conservative);
    }

    #[test]
    fn mode2_strips_format_views_from_typed_sampled_color_rts() {
        let views2 = |m: Made| format_views_for_mode(LosslessMode::SampledTargets, m, false);

        // Typed sampled colour RTs lose PixelFormatView in mode 2 (usage 0x5, not 0x15),
        // while mode 1 keeps PixelFormatView (0x15) identically to f11749aa.
        for (dxgi, pixel) in [
            (dx::R8G8B8A8_UNORM, P::RGBA8Unorm),
            (dx::R8G8B8A8_UNORM_SRGB, P::RGBA8Unorm_sRGB),
            (dx::R16G16B16A16_FLOAT, P::RGBA16Float),
            (dx::R10G10B10A2_UNORM, P::RGB10A2Unorm),
            (dx::B8G8R8A8_UNORM, P::BGRA8Unorm),
            (dx::B8G8R8A8_UNORM_SRGB, P::BGRA8Unorm_sRGB),
            (dx::B8G8R8A8_TYPELESS, P::BGRA8Unorm),
            (dx::R8_UNORM, P::R8Unorm),
            (dx::R16G16_FLOAT, P::RG16Float),
            (dx::R32_FLOAT, P::R32Float),
        ] {
            let rt = made(dxgi, RENDER_TARGET, pixel);
            assert!(views(rt), "mode 1 keeps PFV on sampled RT dxgi={dxgi}");
            assert!(!views2(rt), "mode 2 strips PFV from typed sampled RT dxgi={dxgi}");
            assert_eq!(
                texture_usage(rt.flags, rt.pixel, views2(rt)),
                SHADER_READ | RENDER_TARGET_USAGE,
                "mode 2 usage drops only PIXEL_FORMAT_VIEW for dxgi={dxgi}"
            );
            // Learned kinds immediately regain PFV in mode 2 as well.
            assert!(format_views_for_mode(LosslessMode::SampledTargets, rt, true));
        }

        // Mode 2 still keeps PixelFormatView on UAVs, Depth32S8, packed floats,
        // typeless multi-family DXGI formats, BC formats, swizzled storage, and
        // non-RT shader-readable title textures (e.g. R8/RG8 video planes).
        for keep in [
            made(dx::R8G8B8A8_UNORM, RENDER_TARGET | UNORDERED, P::RGBA8Unorm),
            made(dx::R32_UINT, UNORDERED, P::R32Uint),
            made(dx::D24_UNORM_S8_UINT, DEPTH, P::Depth32Float_Stencil8),
            made(dx::D32_FLOAT_S8X24_UINT, DEPTH, P::Depth32Float_Stencil8),
            made(dx::R11G11B10_FLOAT, RENDER_TARGET, P::RG11B10Float),
            made(dx::R9G9B9E5_SHAREDEXP, RENDER_TARGET, P::RGB9E5Float),
            made(dx::R8G8B8A8_TYPELESS, RENDER_TARGET, P::RGBA8Unorm),
            made(dx::R16G16B16A16_TYPELESS, RENDER_TARGET, P::RGBA16Float),
            made(dx::R10G10B10A2_TYPELESS, RENDER_TARGET, P::RGB10A2Unorm),
            made(dx::R32_TYPELESS, RENDER_TARGET, P::R32Float),
            made(dx::BC7_UNORM, 0, P::BC7_RGBAUnorm),
            made(dx::R8_UNORM, 0, P::R8Unorm),
            made(dx::R8G8_UNORM, 0, P::RG8Unorm),
            Made { dxgi: dx::B8G8R8X8_UNORM as u32, flags: RENDER_TARGET, pixel: BGRX8 },
        ] {
            assert!(views2(keep), "mode 2 must keep PFV for {keep:?}");
        }

        // Depth-only targets remain without PFV in mode 2.
        assert!(!views2(made(dx::D32_FLOAT, DEPTH, P::Depth32Float)));
        assert!(!views2(made(dx::D16_UNORM, DEPTH, P::Depth16Unorm)));
    }

    #[test]
    fn mode2_allows_swizzle_only_and_srgb_twin_views_without_format_view_usage() {
        let swizzle = [3, 2, 0, 1];
        // Mode 2 allows swizzle-only same-format and sRGB-twin views without PFV.
        assert!(view_allowed_for_mode(
            LosslessMode::SampledTargets, false, P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, swizzle
        ));
        assert!(view_allowed_for_mode(
            LosslessMode::SampledTargets, false, P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB as u32, swizzle
        ));
        assert!(view_allowed_for_mode(
            LosslessMode::SampledTargets, false, P::BGRA8Unorm as u32, BGRX8, IDENTITY_SWIZZLE
        ));
        assert!(view_allowed_for_mode(
            LosslessMode::SampledTargets, false, P::BGRA8Unorm as u32, BGRX8_SRGB, IDENTITY_SWIZZLE
        ));
        // Mode 1 stays identical to f11749aa (requires PFV for swizzles).
        assert!(!view_allowed_for_mode(
            LosslessMode::Conservative, false, P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, swizzle
        ));
        assert!(!view_allowed_for_mode(
            LosslessMode::Conservative, false, P::BGRA8Unorm as u32, BGRX8, IDENTITY_SWIZZLE
        ));
        // Cross-format reinterpretation still requires PFV in mode 2 until upgraded.
        for (own, view) in [
            (P::RGBA8Unorm, P::RGBA8Uint),
            (P::RGBA8Unorm, P::BGRA8Unorm),
            (P::R32Float, P::R32Uint),
            (P::RGBA16Float, P::RGBA16Uint),
        ] {
            assert!(!view_allowed_for_mode(
                LosslessMode::SampledTargets, false, own as u32, view as u32, IDENTITY_SWIZZLE
            ));
            assert!(!view_allowed_for_mode(
                LosslessMode::SampledTargets, false, own as u32, view as u32, swizzle
            ));
            assert!(view_allowed_for_mode(
                LosslessMode::SampledTargets, true, own as u32, view as u32, swizzle
            ));
        }
    }

    #[test]
    fn mode2_integer_cast_view_of_an_rt_recreates_instead_of_own_format() {
        // Integer typing (51540db6) asks R32Uint / R32Float views of float /
        // integer RTs; mode 2 makes those RTs without PixelFormatView.
        let casts = [
            (dx::R32_FLOAT, P::R32Float, P::R32Uint),
            (dx::R32_UINT, P::R32Uint, P::R32Float),
            (dx::R16G16B16A16_FLOAT, P::RGBA16Float, P::RGBA16Uint),
            (dx::R8G8B8A8_UNORM, P::RGBA8Unorm, P::RGBA8Uint),
        ];
        for (dxgi, own, view) in casts {
            let rt = made(dxgi, RENDER_TARGET, own);
            let fv2 = format_views_for_mode(LosslessMode::SampledTargets, rt, false);
            assert!(!fv2, "{own:?} RT must lose PixelFormatView in mode 2");
            for swizzle in [IDENTITY_SWIZZLE, [3, 2, 1, 0]] {
                assert_eq!(
                    view_plan(LosslessMode::SampledTargets, fv2, own as u32, view as u32, swizzle),
                    ViewPlan::Recreate,
                    "{own:?} as {view:?}"
                );
            }
            // Once remade with PixelFormatView the view is made as asked.
            assert_eq!(
                view_plan(LosslessMode::SampledTargets, true, own as u32, view as u32, IDENTITY_SWIZZLE),
                ViewPlan::Direct
            );
            // Mode 1 makes the RT with PixelFormatView; without it, it keeps the own format.
            assert!(format_views_for_mode(LosslessMode::Conservative, rt, false));
            assert_eq!(
                view_plan(LosslessMode::Conservative, false, own as u32, view as u32, IDENTITY_SWIZZLE),
                ViewPlan::OwnFormat
            );
        }
        // Same-format and sRGB-twin views of a mode-2 RT stay direct.
        assert_eq!(
            view_plan(LosslessMode::SampledTargets, false, P::R32Float as u32, P::R32Float as u32, IDENTITY_SWIZZLE),
            ViewPlan::Direct
        );
        assert_eq!(
            view_plan(LosslessMode::SampledTargets, false, P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB as u32, IDENTITY_SWIZZLE),
            ViewPlan::Direct
        );
    }

    #[test]
    fn rt_view_census_classifies_and_deduplicates_per_rt_lifetime() {
        assert!(is_sampled_color_rt(RENDER_TARGET));
        assert!(is_sampled_color_rt(RENDER_TARGET | UNORDERED));
        assert!(!is_sampled_color_rt(RENDER_TARGET | DENY_SHADER_RESOURCE));
        assert!(!is_sampled_color_rt(DEPTH));
        assert!(!is_sampled_color_rt(0));
        assert!(!is_sampled_color_rt(UNORDERED));

        let swizzle = [2, 2, 2, 1];
        assert_eq!(classify_rt_view(P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, IDENTITY_SWIZZLE), RT_VIEW_SAME_IDENTITY);
        assert_eq!(classify_rt_view(P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, swizzle), RT_VIEW_SWIZZLE_ONLY);
        assert_eq!(classify_rt_view(P::BGRA8Unorm as u32, BGRX8, IDENTITY_SWIZZLE), RT_VIEW_SWIZZLE_ONLY);
        assert_eq!(classify_rt_view(P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB as u32, IDENTITY_SWIZZLE), RT_VIEW_SRGB_TWIN);
        assert_eq!(
            classify_rt_view(P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB as u32, swizzle),
            RT_VIEW_SRGB_TWIN | RT_VIEW_SWIZZLE_ONLY
        );
        assert_eq!(classify_rt_view(P::RGBA8Unorm as u32, P::RGBA8Uint as u32, IDENTITY_SWIZZLE), RT_VIEW_CROSS_FORMAT);
        assert_eq!(classify_rt_view(P::RGBA8Unorm as u32, P::RGBA8Uint as u32, swizzle), RT_VIEW_CROSS_FORMAT);

        let census = RtViewCensus::new();
        census.record_rt_created(false);
        census.record_rt_created(true);

        // Simulate one non-PFV RT receiving repeated identity + swizzle + cross-format views.
        let mut rt_bits = 0u8;
        let mut note = |own: u32, view: u32, swiz: [u8; 4], no_pfv: bool| {
            let bits = classify_rt_view(own, view, swiz);
            let added = bits & !rt_bits;
            rt_bits |= bits;
            if added != 0 {
                census.record_rt_view_bits(added, no_pfv);
            }
        };
        note(P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, IDENTITY_SWIZZLE, true);
        note(P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, IDENTITY_SWIZZLE, true);
        note(P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, swizzle, true);
        note(P::RGBA8Unorm as u32, P::RGBA8Unorm as u32, [3, 2, 0, 1], true);
        note(P::RGBA8Unorm as u32, P::RGBA8Unorm_sRGB as u32, IDENTITY_SWIZZLE, true);
        note(P::RGBA8Unorm as u32, P::RGBA8Uint as u32, IDENTITY_SWIZZLE, true);
        note(P::RGBA8Unorm as u32, P::RGBA8Sint as u32, IDENTITY_SWIZZLE, true);

        let (count, bytes, us) = census.record_late_recreated(4 << 20, 350);
        assert_eq!((count, bytes, us), (1, 4 << 20, 350));
        let (count, bytes, us) = census.record_late_recreated(2 << 20, 150);
        assert_eq!((count, bytes, us), (2, 6 << 20, 500));

        let snap = census.snapshot();
        assert_eq!(snap.rt_sampled_created, 2);
        assert_eq!(snap.rt_sampled_no_pfv, 1);
        assert_eq!(snap.rt_sampled_with_pfv, 1);
        assert_eq!(snap.rt_views_same_identity, 1);
        assert_eq!(snap.rt_views_swizzle_only, 1);
        assert_eq!(snap.rt_views_srgb_twin, 1);
        assert_eq!(snap.rt_views_cross_format, 1);
        assert_eq!(snap.rt_no_pfv_swizzle_only, 1);
        assert_eq!(snap.rt_no_pfv_cross_format, 1);
        assert_eq!(snap.lossless_late_recreated, 2);
        assert_eq!(snap.lossless_late_recreated_bytes, 6 << 20);
        assert_eq!(snap.lossless_late_recreated_us, 500);
    }

    /// The predicate before `PfvReason` (cc517533), for the equivalence check.
    fn format_views_before(mode: LosslessMode, made: Made, learned: bool) -> bool {
        if mode == LosslessMode::Off || learned {
            return true;
        }
        let pixel = made.pixel & !SWIZZLE_BITS;
        if made.flags & UNORDERED != 0 && made.flags & DEPTH == 0 {
            return true;
        }
        match pixel {
            p if p == P::Depth32Float_Stencil8 as u32 || p == P::Depth24Unorm_Stencil8 as u32 => return true,
            p if p == P::Depth16Unorm as u32 || p == P::Depth32Float as u32 => return false,
            p if p == P::RG11B10Float as u32 || p == P::RGB9E5Float as u32 => return true,
            _ => {}
        }
        if made.pixel & SWIZZLE_BITS != 0
            || format_props(made.dxgi as i32).is_some_and(|p| p.compressed)
            || typeless_beyond_srgb(made.dxgi as i32)
        {
            return true;
        }
        match mode {
            LosslessMode::Conservative => made.flags & DENY_SHADER_RESOURCE == 0,
            LosslessMode::SampledTargets => made.flags & DENY_SHADER_RESOURCE == 0 && made.flags & RENDER_TARGET == 0,
            LosslessMode::Off => unreachable!(),
        }
    }

    const PIXELS: [u32; 16] = [
        P::R8Unorm as u32,
        P::RGBA8Unorm as u32,
        P::RGBA8Unorm_sRGB as u32,
        P::BGRA8Unorm as u32,
        P::RGBA16Float as u32,
        P::RGB10A2Unorm as u32,
        P::R32Float as u32,
        P::R32Uint as u32,
        P::RG11B10Float as u32,
        P::RGB9E5Float as u32,
        P::BC1_RGBA as u32,
        P::Depth16Unorm as u32,
        P::Depth32Float as u32,
        P::Depth32Float_Stencil8 as u32,
        P::Depth24Unorm_Stencil8 as u32,
        BGRX8,
    ];

    fn is_unread_depth_stencil(m: Made) -> bool {
        let pixel = m.pixel & !SWIZZLE_BITS;
        (pixel == P::Depth32Float_Stencil8 as u32 || pixel == P::Depth24Unorm_Stencil8 as u32)
            && m.flags & DENY_SHADER_RESOURCE != 0
            && m.flags & UNORDERED == 0
    }

    #[test]
    fn modes_0_and_1_are_unchanged_and_mode_2_only_adds_unread_depth_stencil() {
        let mut checked = 0;
        for dxgi in 0..=200u32 {
            for flags in 0..16u32 {
                for pixel in PIXELS {
                    let m = Made { dxgi, flags, pixel };
                    for learned in [false, true] {
                        for mode in [LosslessMode::Off, LosslessMode::Conservative, LosslessMode::SampledTargets] {
                            let before = format_views_before(mode, m, learned);
                            let now = format_views_for_mode(mode, m, learned);
                            if mode == LosslessMode::SampledTargets && !learned && is_unread_depth_stencil(m) {
                                assert!(before && !now, "{m:?}: mode 2 strips unread depth-stencil");
                            } else {
                                assert_eq!(before, now, "{m:?} mode {mode:?} learned {learned}");
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 201 * 16 * PIXELS.len() * 2 * 3);
    }

    #[test]
    fn every_kept_format_view_has_a_reason() {
        let m2 = LosslessMode::SampledTargets;
        let m1 = LosslessMode::Conservative;
        let reason = |mode, dxgi: i32, flags, pixel: P| pfv_reason(mode, made(dxgi, flags, pixel), false);
        assert_eq!(pfv_reason(LosslessMode::Off, made(40, DEPTH, P::Depth32Float), false), Some(PfvReason::Off));
        assert_eq!(pfv_reason(m2, made(28, RENDER_TARGET, P::RGBA8Unorm), true), Some(PfvReason::Learned));
        // UAVs, with or without a render target.
        assert_eq!(reason(m2, 42, UNORDERED, P::R32Uint), Some(PfvReason::Uav));
        assert_eq!(reason(m2, 28, RENDER_TARGET | UNORDERED, P::RGBA8Unorm), Some(PfvReason::Uav));
        // Depth-stencil: sampled keeps it in both modes; unread is eligible in mode 2.
        for dxgi in [dx::R32G8X24_TYPELESS, dx::D32_FLOAT_S8X24_UINT, dx::R24G8_TYPELESS, dx::D24_UNORM_S8_UINT, 118] {
            assert_eq!(reason(m2, dxgi, DEPTH, P::Depth32Float_Stencil8), Some(PfvReason::StencilView));
            assert_eq!(
                reason(m1, dxgi, DEPTH | DENY_SHADER_RESOURCE, P::Depth32Float_Stencil8),
                Some(PfvReason::StencilView)
            );
            assert_eq!(reason(m2, dxgi, DEPTH | DENY_SHADER_RESOURCE, P::Depth32Float_Stencil8), None);
            assert_eq!(reason(m2, dxgi, DEPTH | DENY_SHADER_RESOURCE, P::Depth24Unorm_Stencil8), None);
            assert_eq!(
                reason(m2, dxgi, DEPTH | DENY_SHADER_RESOURCE | UNORDERED, P::Depth32Float_Stencil8),
                Some(PfvReason::StencilView)
            );
        }
        // Depth-only storage, sampled or not, with a depth UAV or not.
        for flags in [DEPTH, DEPTH | DENY_SHADER_RESOURCE, DEPTH | UNORDERED] {
            assert_eq!(reason(m1, dx::D32_FLOAT, flags, P::Depth32Float), None);
            assert_eq!(reason(m2, dx::D16_UNORM, flags, P::Depth16Unorm), None);
        }
        // Formats that cast or never compress.
        assert_eq!(reason(m2, 26, RENDER_TARGET, P::RG11B10Float), Some(PfvReason::Format));
        assert_eq!(reason(m2, 67, 0, P::RGB9E5Float), Some(PfvReason::Format));
        assert_eq!(reason(m2, 71, RENDER_TARGET, P::BC1_RGBA), Some(PfvReason::Format));
        assert_eq!(reason(m2, 27, RENDER_TARGET, P::RGBA8Unorm), Some(PfvReason::Format));
        assert_eq!(reason(m2, 27, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA8Unorm), Some(PfvReason::Format));
        let bgrx = Made { dxgi: 87, flags: RENDER_TARGET, pixel: BGRX8 };
        assert_eq!(pfv_reason(m2, bgrx, false), Some(PfvReason::Format));
        // Typeless with only an sRGB twin (B8G8R8A8_TYPELESS) is no cast.
        assert_eq!(reason(m2, 90, RENDER_TARGET, P::BGRA8Unorm), None);
        // Sampled colour RTs: kept in mode 1, eligible in mode 2.
        assert_eq!(reason(m1, 28, RENDER_TARGET, P::RGBA8Unorm), Some(PfvReason::SampledTarget));
        assert_eq!(reason(m2, 28, RENDER_TARGET, P::RGBA8Unorm), None);
        assert_eq!(reason(m2, 10, RENDER_TARGET, P::RGBA16Float), None);
        // Unsampled colour RTs: eligible in both.
        assert_eq!(reason(m1, 28, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA8Unorm), None);
        assert_eq!(reason(m2, 28, RENDER_TARGET | DENY_SHADER_RESOURCE, P::RGBA8Unorm), None);
        // Shader-readable storage that is no RT (title/CPU-filled): kept in both.
        assert_eq!(reason(m1, 28, 0, P::RGBA8Unorm), Some(PfvReason::ShaderReadStorage));
        assert_eq!(reason(m2, 61, 0, P::R8Unorm), Some(PfvReason::ShaderReadStorage));
    }

    #[test]
    fn unread_depth_stencil_in_mode_2_has_no_format_view_usage() {
        let flags = DEPTH | DENY_SHADER_RESOURCE;
        let m = made(dx::D32_FLOAT_S8X24_UINT, flags, P::Depth32Float_Stencil8);
        let views = format_views_for_mode(LosslessMode::SampledTargets, m, false);
        assert_eq!(usage(flags, P::Depth32Float_Stencil8, views), SHADER_READ | RENDER_TARGET_USAGE);
        // Its kind learned (a stencil view was asked for anyway): back to PixelFormatView.
        assert!(format_views_for_mode(LosslessMode::SampledTargets, m, true));
    }

    #[test]
    fn depth_storage_is_never_recreated_late() {
        for pixel in [P::Depth16Unorm, P::Depth32Float, P::Depth32Float_Stencil8, P::Depth24Unorm_Stencil8] {
            assert!(!late_recreate_allowed(DEPTH, pixel as u32), "{pixel:?}");
            assert!(!late_recreate_allowed(DEPTH | DENY_SHADER_RESOURCE, pixel as u32), "{pixel:?}");
            // Depth storage even without the flag (a typeless depth kind).
            assert!(!late_recreate_allowed(0, pixel as u32), "{pixel:?}");
        }
        assert!(!late_recreate_allowed(DEPTH, P::R32Float as u32));
        assert!(late_recreate_allowed(RENDER_TARGET, P::RGBA8Unorm as u32));
        assert!(late_recreate_allowed(RENDER_TARGET, BGRX8));
        assert!(late_recreate_allowed(0, P::R8Unorm as u32));
    }

    #[test]
    fn lossless_switch_parses_only_exact_values() {
        let mode = |v: Option<&str>| lossless_mode_from(v.map(OsStr::new));
        assert_eq!(mode(None), LosslessMode::Conservative);
        assert_eq!(mode(Some("")), LosslessMode::Conservative);
        assert_eq!(mode(Some("1")), LosslessMode::Conservative);
        assert_eq!(mode(Some("0")), LosslessMode::Off);
        assert_eq!(mode(Some("2")), LosslessMode::SampledTargets);
        for other in ["3", "02", " 2", "2 ", "on", "off", "true", "-1"] {
            assert_eq!(mode(Some(other)), LosslessMode::Conservative, "{other:?}");
        }
        for m in [LosslessMode::Off, LosslessMode::Conservative, LosslessMode::SampledTargets] {
            assert_eq!(mode(Some(m.as_str())), m);
        }
    }

    #[test]
    fn lossless_census_counts_eligible_bytes_and_reasons() {
        let census = LosslessCensus::new();
        census.record_made(None, 8 << 20);
        census.record_made(None, 4 << 20);
        census.record_made(Some(PfvReason::Uav), 1 << 20);
        census.record_made(Some(PfvReason::StencilView), 5 << 20);
        census.record_made(Some(PfvReason::Learned), 2 << 20);
        census.record_made(Some(PfvReason::Format), 1 << 20);
        census.record_made(Some(PfvReason::ShaderReadStorage), 3 << 20);
        census.record_made(Some(PfvReason::SampledTarget), 1 << 20);
        census.record_made(Some(PfvReason::Off), 1 << 20);
        census.record_dropped(4 << 20);
        let s = census.snapshot();
        assert_eq!((s.created, s.created_bytes, s.live_bytes), (2, 12 << 20, 8 << 20));
        assert_eq!(
            (s.skipped_off, s.skipped_aliased, s.skipped_uav, s.skipped_stencil),
            (1, 1, 1, 1)
        );
        assert_eq!((s.skipped_format, s.skipped_cpu, s.skipped_sampled_rt), (1, 1, 1));
        assert_eq!(s.skipped_bytes, 14 << 20);
        // A drop never takes live bytes below zero.
        census.record_dropped(100 << 20);
        assert_eq!(census.snapshot().live_bytes, 0);
    }
}
