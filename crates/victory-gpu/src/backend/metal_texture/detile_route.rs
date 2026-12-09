//! Where `stage_texture` detiles a title texture (W12-109): inline on the
//! staging thread, deferred to the batch's parallel CPU detile, or on the GPU.
//!
//! The GPU detile minimum (`VICTORY_METAL_GPU_DETILE_MIN_KIB`, legacy
//! `VICTORY_METAL_GPU_DETILE_MIN_KB`, both KiB, default 4096) only picks a
//! detiler. Eligibility is per subresource: `metal_detile::kernel_params`
//! and [`kernel_footprint_matches`] (the kernel's tight rows must be the
//! rows the blit copies). A subresource the kernel refuses goes to the CPU.
//! Textures below the minimum already detile in parallel at the batch flush
//! (`defer`).
//!
//! What stayed on the staging thread is a targeted upload (a title write
//! named the dirty mips): it read the guest bytes in place, without a
//! snapshot, so it could not leave the call. `VICTORY_METAL_TARGETED_DEFER=1`
//! (off by default) lets it leave with a *banded* snapshot: only the bytes
//! of its planned subresources (`Validity::isolated_bands`), copied at their
//! own offsets, no hash. The detile reads nothing else, so a title write
//! filling another mip at the same time is never read. An upload whose
//! bands share bytes with an unplanned subresource (a mip tail), a volume,
//! or a texture that snapshots for `refresh_on_sample` (whose snapshot is
//! hashed whole, as before) stays inline. When the banded allocation fails,
//! the upload falls back to the inline detile and its small linear slab.
#![cfg_attr(not(windows), allow(dead_code))]

use std::ops::Range;
use std::sync::OnceLock;
use victory_formats::texture::Layout;

/// Default GPU detile minimum, in KiB (F16 measurements, 0b5a754a).
pub(crate) const DEFAULT_GPU_MIN_KIB: u64 = 4096;

/// GPU detile minimum in bytes: `_MIN_KIB` (blanks trimmed), else the legacy
/// `_MIN_KB` parsed exactly as before W12-109 (untrimmed), else the default.
pub(crate) fn parse_gpu_min_bytes(kib: Option<&str>, legacy_kb: Option<&str>) -> u64 {
    kib.and_then(|v| v.trim().parse::<u64>().ok())
        .or_else(|| legacy_kb.and_then(|v| v.parse::<u64>().ok()))
        .unwrap_or(DEFAULT_GPU_MIN_KIB)
        .saturating_mul(1 << 10)
}

pub(crate) fn gpu_min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| parse_gpu_min_bytes(
        std::env::var("VICTORY_METAL_GPU_DETILE_MIN_KIB").ok().as_deref(),
        std::env::var("VICTORY_METAL_GPU_DETILE_MIN_KB").ok().as_deref(),
    ))
}

/// `VICTORY_METAL_TARGETED_DEFER`: `1` or `on`; anything else is off.
pub(crate) fn parse_targeted_defer(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

pub(crate) fn targeted_defer() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_targeted_defer(std::env::var("VICTORY_METAL_TARGETED_DEFER").ok().as_deref());
        if on {
            tracing::info!("Metal: targeted texture uploads snapshot their dirty bands and detile off the staging thread (VICTORY_METAL_TARGETED_DEFER=1)");
        }
        on
    })
}

/// Bytes a banded snapshot spans from the texture's start: the bands keep
/// their offsets, and the detile of each planned mip takes a slice of at
/// least its `Layout::bytes_from`. `None` past the readable suffix
/// (`tiled_size`): such an upload stays inline.
pub(crate) fn banded_len(bands: &[Range<u64>], bytes_from: impl IntoIterator<Item = u64>, tiled_size: u64) -> Option<u64> {
    let len = bands.iter().map(|band| band.end).chain(bytes_from).max()?;
    (len <= tiled_size).then_some(len)
}

/// Whether the GPU kernel's output for mip `mip` lands where the blit reads
/// it. The `b<N>` kernels write tight rows of `width * element_bytes` and
/// images of `height` rows (`metal_detile::DETILE_MSL`); the blit copies
/// `row` / `image` strides of the Metal format (`format_props`), `depth`
/// images. A console plane narrower than the Metal format (plane 0 of
/// R32G8X24: 4 bytes a texel, Metal 8) differs and goes to the CPU.
pub(crate) fn kernel_footprint_matches(layout: &Layout, mip: u32, row: u64, image: u64, depth: u64) -> bool {
    layout.mips.get(mip as usize).is_some_and(|m| {
        let kernel_row = u64::from(m.width) * u64::from(layout.desc.element_bytes);
        kernel_row == row && kernel_row * u64::from(m.height) == image && u64::from(m.depth.max(1)) == depth
    })
}

/// What `stage_texture` knows when it picks a detiler. Whether the GPU
/// detiler compiled is asked only after [`RouteIn::gpu`] and per-subresource
/// eligibility, so routing never compiles it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteIn {
    pub refresh: bool,
    pub targeted: bool,
    /// [`targeted_defer`], and the planned bytes snapshot alone
    /// (isolated bands within the readable suffix, no `refresh_on_sample`).
    pub banded: bool,
    /// Linear rows plus the snapshot fit one staging allocation.
    pub fits: bool,
    /// Bytes the snapshot takes: the readable suffix, or [`banded_len`].
    pub snapshot_size: u64,
    pub gpu_min_bytes: u64,
    /// The layout is tiled (swizzle mode != 0).
    pub swizzled: bool,
    /// Parallel CPU detile threads (`metal_parallel::threads`).
    pub threads: usize,
}

impl RouteIn {
    /// The upload may leave the staging thread: it snapshots its bytes.
    pub fn offloadable(&self) -> bool {
        !self.refresh && (!self.targeted || self.banded) && self.fits && self.swizzled
    }

    /// Ask the kernel for parameters of every subresource.
    pub fn gpu(&self) -> bool {
        self.offloadable() && self.snapshot_size >= self.gpu_min_bytes
    }

    /// CPU subresources (no kernel parameters) wait for the batch flush.
    pub fn defer(&self, any_cpu_sub: bool) -> bool {
        self.offloadable() && self.threads > 1 && any_cpu_sub
    }
}

/// The Z3 suite (`K/ergo-wave/d-w12-109/formal/detile_route.py`, `out/summary.txt`)
/// proves the routing invariants; these tests pin its cases on the Rust code.
#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    fn base() -> RouteIn {
        RouteIn {
            refresh: false, targeted: false, banded: false, fits: true,
            snapshot_size: 64 << 10, gpu_min_bytes: 4 << 20, swizzled: true, threads: 8,
        }
    }

    #[test]
    fn gpu_min_reads_kib_then_legacy_kb_then_default() {
        assert_eq!(parse_gpu_min_bytes(None, None), 4096 << 10);
        assert_eq!(parse_gpu_min_bytes(Some("256"), Some("1024")), 256 << 10);
        assert_eq!(parse_gpu_min_bytes(None, Some("1024")), 1024 << 10);
        assert_eq!(parse_gpu_min_bytes(Some(" 64 "), None), 64 << 10);
        assert_eq!(parse_gpu_min_bytes(Some("0"), None), 0);
        assert_eq!(parse_gpu_min_bytes(Some("x"), Some("64")), 64 << 10);
    }

    /// The legacy variable parses as before W12-109: no trimming, so a
    /// padded value is invalid and the default holds.
    #[test]
    fn legacy_kb_is_not_trimmed() {
        assert_eq!(parse_gpu_min_bytes(None, Some(" 0 ")), DEFAULT_GPU_MIN_KIB << 10);
        assert_eq!(parse_gpu_min_bytes(None, Some(" 64")), DEFAULT_GPU_MIN_KIB << 10);
        assert_eq!(parse_gpu_min_bytes(None, Some("0")), 0);
    }

    #[test]
    fn targeted_defer_is_off_unless_one_or_on() {
        assert!(!parse_targeted_defer(None));
        assert!(!parse_targeted_defer(Some("0")));
        assert!(!parse_targeted_defer(Some("shadow")));
        assert!(parse_targeted_defer(Some("1")));
        assert!(parse_targeted_defer(Some(" on ")));
    }

    /// Off (or not banded), a targeted upload stays inline exactly as before the lever.
    #[test]
    fn targeted_stays_inline_unless_banded() {
        let r = RouteIn { targeted: true, snapshot_size: 8 << 20, ..base() };
        assert!(!r.offloadable() && !r.gpu() && !r.defer(true));
    }

    #[test]
    fn banded_targeted_defers() {
        let r = RouteIn { targeted: true, banded: true, ..base() };
        assert!(r.defer(true) && !r.gpu());
        assert!(RouteIn { snapshot_size: 8 << 20, ..r }.gpu());
    }

    /// Refresh, linear layouts and oversize uploads never leave the thread.
    #[test]
    fn refresh_linear_and_oversize_stay_inline() {
        for r in [
            RouteIn { refresh: true, targeted: true, banded: true, ..base() },
            RouteIn { swizzled: false, targeted: true, banded: true, ..base() },
            RouteIn { fits: false, targeted: true, banded: true, ..base() },
        ] {
            assert!(!r.offloadable() && !r.gpu() && !r.defer(true));
        }
        assert!(!RouteIn { threads: 1, ..base() }.defer(true));
        assert!(!base().defer(false));
    }

    /// The routing before W12-109, written out: the lever off must match it
    /// (the detiler's presence is now asked after `gpu`, as its last term).
    #[test]
    fn off_matches_the_old_conditions() {
        for bits in 0u32..1 << 6 {
            let b = |i: u32| bits >> i & 1 != 0;
            let r = RouteIn {
                refresh: b(0), targeted: b(1), banded: false, fits: b(2),
                snapshot_size: if b(3) { 8 << 20 } else { 64 << 10 }, gpu_min_bytes: 4 << 20,
                swizzled: b(4), threads: if b(5) { 8 } else { 1 },
            };
            let old_gpu = !r.refresh && !r.targeted && r.fits && r.snapshot_size >= r.gpu_min_bytes && r.swizzled;
            let old_defer = !r.refresh && !r.targeted && r.fits && r.swizzled && r.threads > 1;
            assert_eq!(r.gpu(), old_gpu, "{r:?}");
            assert_eq!(r.defer(true), old_defer, "{r:?}");
        }
    }

    #[test]
    fn banded_len_covers_bands_and_bytes_from_within_the_suffix() {
        assert_eq!(banded_len(&[4096..8192], [6000], 1 << 20), Some(8192));
        assert_eq!(banded_len(&[0..4096], [65536], 1 << 20), Some(65536));
        assert_eq!(banded_len(&[0..4096], [4096], 2048), None);
        assert_eq!(banded_len(&[], [], 1 << 20), None);
    }

    fn plane0(format: u32, width: u32, height: u32) -> Layout {
        Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d, width, height, depth_or_array: 1, mips: 1, format,
            samples: 1, swizzle: Swizzle::SW_4KB_S,
        }).unwrap().planes.remove(0).layout
    }

    /// Astra P1-2: tiled shader-readable R32G8X24_TYPELESS (19), flags 0.
    /// Console plane 0 holds 4 bytes a texel; the Metal plan
    /// (`metal_map::format_props`) stages 8. The kernel's 4-byte rows must
    /// never meet the blit's 8-byte stride: the subresource goes to the CPU.
    #[test]
    fn r32g8x24_plane0_never_gpu_detiles() {
        const R32G8X24_TYPELESS: u32 = 19;
        let layout = plane0(R32G8X24_TYPELESS, 1024, 1024);
        assert_ne!(layout.desc.swizzle, Swizzle::LINEAR);
        assert_eq!(layout.desc.element_bytes, 4);
        let props = crate::backend::metal_map::format_props(R32G8X24_TYPELESS as i32).unwrap();
        assert_eq!(props.block_size_bytes, 8);
        let row = 1024 * u64::from(props.block_size_bytes);
        assert!(!kernel_footprint_matches(&layout, 0, row, row * 1024, 1));
        // The tight 4-byte footprint itself would match: the gate is the stride, not the format.
        assert!(kernel_footprint_matches(&layout, 0, 4 * 1024, 4 * 1024 * 1024, 1));
    }

    /// Formats whose console element is the Metal block keep the GPU detile.
    #[test]
    fn matching_formats_keep_the_gpu_footprint() {
        for (format, w) in [(28u32, 512u32), (71, 1024), (98, 1024)] {
            let layout = plane0(format, w, w);
            let props = crate::backend::metal_map::format_props(format as i32).unwrap();
            let (bw, bh) = (u64::from(props.block_width.max(1)), u64::from(props.block_height.max(1)));
            let row = u64::from(w).div_ceil(bw) * u64::from(props.block_size_bytes);
            let image = row * u64::from(w).div_ceil(bh);
            assert!(kernel_footprint_matches(&layout, 0, row, image, 1), "format {format}");
            assert!(!kernel_footprint_matches(&layout, 0, row, image, 2), "format {format}: depth");
            assert!(!kernel_footprint_matches(&layout, 9, row, image, 1), "format {format}: no mip 9");
        }
    }
}
