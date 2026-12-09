//! `VICTORY_SHADER_AGX_EXCHANGE_SLIM` (Wave 12 W12-283, off by default):
//! Apple AGX (G15 / M3 Max) shader codegen wins:
//! - `tg` (Rank #3): shrink Wave64 `exchange_halves` threadgroup scratch from 64 dwords/wave
//!   to 2 dwords/wave (96.9% SRAM cut) and guard the half-leader publish store with
//!   `WaveIsFirstLane` (`simd_is_first()`, 32x fewer `threadgroup_store`s).
//! - `bcast` (Rank #4): emit `simd_broadcast(val, ushort(lane))` instead of dynamic
//!   `simd_shuffle` in Direct MSL when the lane index of `WaveReadLaneAt` is provably
//!   uniform across the SIMD-group.
//! - `bit` (Rank #7): use native Metal `extract_bits` / `insert_bits` (AGX `bfeil` / `bfi`)
//!   in `vm_ubfe` / `vm_ibfe` / `vm_bfi` with exact clamped width `min(w, 32u - o)`, and
//!   branchless `v_alignbit_b32` / `v_alignbyte_b32` lowering (AGX `extr`).
//!
//! Off by default (`0` / `off` / unset): 100% bit-identical DXIL and Direct MSL.
//! `1` / `on` / `all` enables all three parts; `tg`, `bcast`, or `bit` selects one part.

/// Active mode of `VICTORY_SHADER_AGX_EXCHANGE_SLIM`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Off,
    All,
    Tg,
    Bcast,
    Bit,
}

impl Mode {
    pub const fn is_on(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn tg(self) -> bool {
        matches!(self, Self::All | Self::Tg)
    }

    pub const fn bcast(self) -> bool {
        matches!(self, Self::All | Self::Bcast)
    }

    pub const fn bit(self) -> bool {
        matches!(self, Self::All | Self::Bit)
    }

    /// Canonical cache-key token for this mode (`None` when off).
    pub const fn key(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::All => Some("1"),
            Self::Tg => Some("tg"),
            Self::Bcast => Some("bcast"),
            Self::Bit => Some("bit"),
        }
    }
}

/// Parse `VICTORY_SHADER_AGX_EXCHANGE_SLIM` (unset: `None`), trimmed and ASCII case-insensitive.
pub fn parse(value: Option<&str>) -> Mode {
    let Some(s) = value.map(str::trim) else {
        return Mode::Off;
    };
    if s.eq_ignore_ascii_case("1")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("all")
        || s.eq_ignore_ascii_case("true")
    {
        Mode::All
    } else if s.eq_ignore_ascii_case("tg") {
        Mode::Tg
    } else if s.eq_ignore_ascii_case("bcast") {
        Mode::Bcast
    } else if s.eq_ignore_ascii_case("bit") {
        Mode::Bit
    } else {
        Mode::Off
    }
}

/// Canonical shader-cache key token for a `VICTORY_SHADER_AGX_EXCHANGE_SLIM` value (`None` when off).
pub fn key_for(value: Option<&str>) -> Option<&'static str> {
    parse(value).key()
}

/// Whether a `VICTORY_SHADER_AGX_EXCHANGE_SLIM` value enables any part.
pub fn on_for(value: Option<&str>) -> bool {
    parse(value).is_on()
}

/// Current process mode of `VICTORY_SHADER_AGX_EXCHANGE_SLIM`.
pub fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.get() {
        return m;
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_SHADER_AGX_EXCHANGE_SLIM").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with `VICTORY_SHADER_AGX_EXCHANGE_SLIM` set to `m` on this thread only.
#[cfg(test)]
pub fn with<T>(m: Mode, f: impl FnOnce() -> T) -> T {
    let prev = TEST_MODE.replace(Some(m));
    let out = f();
    TEST_MODE.set(prev);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_spellings() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("bogus")] {
            assert_eq!(parse(off), Mode::Off, "{off:?}");
            assert_eq!(key_for(off), None);
            assert!(!on_for(off));
        }
        for all in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("all"), Some("ALL"), Some("true")] {
            assert_eq!(parse(all), Mode::All, "{all:?}");
            assert_eq!(key_for(all), Some("1"));
            assert!(on_for(all));
            assert!(parse(all).tg() && parse(all).bcast() && parse(all).bit());
        }
        assert_eq!(parse(Some("tg")), Mode::Tg);
        assert_eq!(parse(Some(" TG ")), Mode::Tg);
        assert_eq!(key_for(Some("tg")), Some("tg"));
        assert!(Mode::Tg.tg() && !Mode::Tg.bcast() && !Mode::Tg.bit());

        assert_eq!(parse(Some("bcast")), Mode::Bcast);
        assert_eq!(key_for(Some("bcast")), Some("bcast"));
        assert!(!Mode::Bcast.tg() && Mode::Bcast.bcast() && !Mode::Bcast.bit());

        assert_eq!(parse(Some("bit")), Mode::Bit);
        assert_eq!(key_for(Some("bit")), Some("bit"));
        assert!(!Mode::Bit.tg() && !Mode::Bit.bcast() && Mode::Bit.bit());
    }
}
