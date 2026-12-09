//! `VICTORY_SHADER_AGX_FP16_SAT_OPT` (W12-293): Apple AGX G15 hardware-grounded
//! 16-bit packing / exact `fma(half)` / free `.abs`/`.neg` modifiers (`fp16`) and
//! free `.sat` clamp / known-bits `mul24` shift elision (`sat`).
//!
//! Default is `Off` (`0`, `off`, unset, or unrecognized).
//! Modes:
//! - `1` | `on` | `all`: both `fp16` and `sat`
//! - `fp16`: 16-bit packing (`ushort` native ops, `fma(half)`, `fabs`/`-h`) only
//! - `sat`: free `.sat` clamp fold and known-bits `u24`/`i24` shift elision only

/// Mode of `VICTORY_SHADER_AGX_FP16_SAT_OPT`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AgxFp16SatOpt {
    /// Unset, `0`, `off`, or unrecognized: identical to without the lever.
    #[default]
    Off,
    /// Part A only: native `ushort` ops, exact `fma(half, half, half)`, free `fabs`/`-h`.
    Fp16,
    /// Part B only: NaN-safe `saturate(x)` fold and known-bits `mul24` shift elision.
    Sat,
    /// Both Part A and Part B (`1`, `on`, `all`).
    All,
}

impl AgxFp16SatOpt {
    /// Parse `VICTORY_SHADER_AGX_FP16_SAT_OPT` (trimmed, ASCII case-insensitive).
    pub fn parse(value: Option<&str>) -> Self {
        let Some(raw) = value.map(str::trim) else {
            return Self::Off;
        };
        if raw.eq_ignore_ascii_case("1")
            || raw.eq_ignore_ascii_case("on")
            || raw.eq_ignore_ascii_case("all")
        {
            Self::All
        } else if raw.eq_ignore_ascii_case("fp16") {
            Self::Fp16
        } else if raw.eq_ignore_ascii_case("sat") {
            Self::Sat
        } else {
            Self::Off
        }
    }

    /// Whether any part of the lever is active.
    pub fn is_on(self) -> bool {
        self != Self::Off
    }

    /// Whether Part A (`fp16`) is active.
    pub fn fp16(self) -> bool {
        matches!(self, Self::Fp16 | Self::All)
    }

    /// Whether Part B (`sat`) is active.
    pub fn sat(self) -> bool {
        matches!(self, Self::Sat | Self::All)
    }

    /// Canonical cache key spelling when active, or `None` when `Off`.
    pub fn key(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Fp16 => Some("fp16"),
            Self::Sat => Some("sat"),
            Self::All => Some("all"),
        }
    }
}

/// Process-wide `VICTORY_SHADER_AGX_FP16_SAT_OPT` mode (with thread-local test override).
pub fn agx_fp16_sat_opt() -> AgxFp16SatOpt {
    #[cfg(test)]
    if let Some(mode) = TEST_AGX_FP16_SAT_OPT.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<AgxFp16SatOpt> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        AgxFp16SatOpt::parse(std::env::var("VICTORY_SHADER_AGX_FP16_SAT_OPT").ok().as_deref())
    })
}

/// Canonical cache key spelling for the current `VICTORY_SHADER_AGX_FP16_SAT_OPT` mode
/// (`None` when `Off`, so off spellings share the unset key).
pub fn agx_fp16_sat_opt_key() -> Option<&'static str> {
    agx_fp16_sat_opt().key()
}

/// Canonical cache key spelling for a given `VICTORY_SHADER_AGX_FP16_SAT_OPT` env value.
pub fn agx_fp16_sat_opt_key_for(value: Option<&str>) -> Option<&'static str> {
    AgxFp16SatOpt::parse(value).key()
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_AGX_FP16_SAT_OPT: std::cell::Cell<Option<AgxFp16SatOpt>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with `VICTORY_SHADER_AGX_FP16_SAT_OPT` overridden on the current thread (tests only).
#[cfg(test)]
pub fn with_agx_fp16_sat_opt<R>(mode: AgxFp16SatOpt, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<AgxFp16SatOpt>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_AGX_FP16_SAT_OPT.set(self.0);
        }
    }
    let _guard = Restore(TEST_AGX_FP16_SAT_OPT.replace(Some(mode)));
    f()
}
