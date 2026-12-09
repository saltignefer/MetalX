//! Lossless SRV `texture.read` bounds-guard optimizations (`VICTORY_SHADER_DMSL_TEX_READ_OPT`,
//! W12-255):
//!
//! - [`TexReadOpt::Off`] (default): unchanged plain 3–4 query software bounds guard.
//! - [`TexReadOpt::Hoist`] (`hoist`, Tiers 1 + 2): when an SRV `textureLoad` uses constant
//!   `lod == 0`, omit `vm_l < vm_t.get_num_mip_levels()` (every valid Metal texture including
//!   Victory's 1x1 null views has `mipmapLevelCount >= 1`), use zero-arg `get_width()`,
//!   `get_height()`, `get_depth()`, `get_array_size()`, and cache/hoist those zero-arg
//!   dimensions in `vm_td<n>` per dominating block (capped at [`MAX_TEX_DIM_CACHE_VARS`]).
//! - [`TexReadOpt::Hw`] (`1` / `hw` / `on`, Tiers 1 + 2 + 3): adds a hardware OOB-safe fast
//!   path using `VEntry.meta_hi` bits set by `victory-gpu` (`metal_texture_view::srv_oob_meta_hi`)
//!   for 1D/2D/3D SRV `lod == 0` loads:
//!   - bit 0 (`OOB_SAFE_RGBA`, `1u`): true-alpha Metal format with no `One` swizzle (AGX OOB
//!     returns exact `(0, 0, 0, 0)` on all 4 channels);
//!   - bit 1 (`OOB_SAFE_RGB`, `2u`): `.r/.g/.b` swizzle never reads `Alpha` or `One` (AGX OOB
//!     returns exact `(0, 0, 0)` on `.rgb`, exact when `.w` is unread in IR).
//!
//! When `(vm_tex_meta(at) & mask) != 0u`, `||` short-circuits and executes `vm_t.read(vm_c, 0u)`
//! with zero metadata queries; otherwise falls back to Tier 1 zero-arg bounds. Array textures
//! (`texture2d_array`, kind 7) conservatively stay on Tiers 1 + 2.
//!
//! This file is keyed apart (`crate::TEX_READ_PATH`): only a source printed with `TexReadOpt`
//! enabled reads it, and only those keys hash it.

/// Mode of `VICTORY_SHADER_DMSL_TEX_READ_OPT`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TexReadOpt {
    #[default]
    Off,
    /// Tiers 1 + 2: `lod == 0` drops `get_num_mip_levels()` and caches zero-arg dimensions.
    Hoist,
    /// Tiers 1 + 2 + 3: adds `VEntry.meta_hi` hardware OOB-safe direct read fast path.
    Hw,
}

impl TexReadOpt {
    pub const fn is_on(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn is_hw(self) -> bool {
        matches!(self, Self::Hw)
    }

    /// Canonical mode spelling used in warm stamps and fingerprints.
    pub const fn mode_name(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Hoist => Some("hoist"),
            Self::Hw => Some("hw"),
        }
    }

    /// Archive suffix placed before `-air` (`-trh` for `Hoist`, `-tr` for `Hw`, empty off).
    pub const fn archive_suffix(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::Hoist => "-trh",
            Self::Hw => "-tr",
        }
    }
}

/// Bit 0 of `VEntry.meta_hi`: hardware OOB `texture.read` returns exact `(0, 0, 0, 0)`.
pub const VENTRY_TEX_OOB_SAFE_RGBA: u32 = 1 << 0;

/// Bit 1 of `VEntry.meta_hi`: hardware OOB `texture.read` returns exact `(0, 0, 0)` on `.rgb`.
pub const VENTRY_TEX_OOB_SAFE_RGB: u32 = 1 << 1;

/// Maximum number of `vm_td<n>` cached texture-dimension / meta variables per shader, keeping
/// register pressure bounded on shaders touching many distinct textures.
pub(super) const MAX_TEX_DIM_CACHE_VARS: usize = 32;

/// Parses `VICTORY_SHADER_DMSL_TEX_READ_OPT`: `1`/`hw`/`on` -> [`TexReadOpt::Hw`],
/// `hoist` -> [`TexReadOpt::Hoist`], everything else (including `0`/`off`/unset) -> [`TexReadOpt::Off`].
pub fn lever_mode(value: Option<&str>) -> TexReadOpt {
    let Some(raw) = value else {
        return TexReadOpt::Off;
    };
    let trimmed = raw.trim();
    if trimmed == "1" || trimmed.eq_ignore_ascii_case("hw") || trimmed.eq_ignore_ascii_case("on") {
        TexReadOpt::Hw
    } else if trimmed.eq_ignore_ascii_case("hoist") {
        TexReadOpt::Hoist
    } else {
        TexReadOpt::Off
    }
}

/// Helper appended to the MSL prelude only under [`TexReadOpt::Hw`].
/// Reads `meta_hi` as a 32-bit `uint` (matching `vm_skip`), never a 64-bit load.
pub(super) const META_HELPER: &str = concat!(
    "// SRV texture OOB-safety bits in metadata bits 32..63 (VEntry.meta_hi):\n",
    "// bit 0 = OOB_SAFE_RGBA, bit 1 = OOB_SAFE_RGB (32-bit load, never 64-bit).\n",
    "static inline uint vm_tex_meta(constant uchar* res, uint i) {\n",
    "    return ((constant VEntry*)(res + ulong(i) * 24ul))->meta_hi;\n",
    "}\n",
);

/// The prelude helper for `mode`: [`META_HELPER`] under [`TexReadOpt::Hw`], empty otherwise.
pub(super) fn helper(mode: TexReadOpt) -> &'static str {
    if mode.is_hw() { META_HELPER } else { "" }
}

/// The `VEntry.meta_hi` bitmask required for a direct hardware `texture.read`:
/// `VENTRY_TEX_OOB_SAFE_RGBA` (`1u`) when `.w` is read in IR, or
/// `VENTRY_TEX_OOB_SAFE_RGB | VENTRY_TEX_OOB_SAFE_RGBA` (`3u`) when `.w` is unread
/// (any texture whose all 4 channels are OOB-safe is also `.rgb` OOB-safe even if `.rgb`
/// swizzles `.a`).
pub(super) const fn oob_safe_mask(reads_alpha: bool) -> u32 {
    if reads_alpha {
        VENTRY_TEX_OOB_SAFE_RGBA
    } else {
        VENTRY_TEX_OOB_SAFE_RGB | VENTRY_TEX_OOB_SAFE_RGBA
    }
}

/// Whether `kind` is eligible for Tier 3 direct hardware OOB read (`1D`, `2D`, `3D`).
/// `Texture2DArray` (`kind == 7`) stays conservatively on Tiers 1 + 2 so `vm_a < get_array_size()`
/// is always enforced.
pub(super) const fn tier3_kind(kind: u32) -> bool {
    matches!(kind, 1 | 2 | 4)
}

/// Builds the Tier 1 + Tier 2 `lod == 0` bounds clauses for an SRV of `kind`, calling `cache`
/// for each zero-arg dimension query (`get_width()`, `get_height()`, `get_depth()`,
/// `get_array_size()`).
pub(super) fn lod0_hoisted_bounds(
    kind: u32,
    vm_t: &str,
    mut cache: impl FnMut(String) -> String,
) -> Vec<String> {
    let w = cache(format!("{vm_t}.get_width()"));
    let mut b = vec![format!("vm_c.x < {w}")];
    if kind != 1 {
        let h = cache(format!("{vm_t}.get_height()"));
        b.push(format!("vm_c.y < {h}"));
    }
    match kind {
        4 => {
            let d = cache(format!("{vm_t}.get_depth()"));
            b.push(format!("vm_c.z < {d}"));
        }
        7 => {
            let a = cache(format!("{vm_t}.get_array_size()"));
            b.push(format!("vm_a < {a}"));
        }
        _ => {}
    }
    b
}

/// Joins dimension bounds clauses using bitwise `&` so Metal emits a single predicate instead of
/// short-circuit CFG branch diamonds around every texel tap.
pub(super) fn branchless_bounds(bounds: &[String]) -> String {
    if bounds.len() <= 1 {
        bounds.first().cloned().unwrap_or_else(|| "true".to_string())
    } else {
        bounds.iter().map(|b| format!("({b})")).collect::<Vec<_>>().join(" & ")
    }
}

/// Builds the Tier 3 condition expression for a `lod == 0` 1D/2D/3D SRV:
/// `({meta} & {mask}u) != 0u || ({fallback_bounds})`.
/// Short-circuit `||` skips all dimension queries whenever `meta` has the required OOB-safe bit;
/// on the rare OOB-unsafe slow path, `branchless_bounds` joins the dimension checks with `&`.
pub(super) fn tier3_condition(meta: &str, reads_alpha: bool, fallback_bounds: &[String]) -> String {
    let mask = oob_safe_mask(reads_alpha);
    format!("({meta} & {mask}u) != 0u || ({})", branchless_bounds(fallback_bounds))
}
