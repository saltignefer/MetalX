//! `VICTORY_METAL_MESH_PSO_HINTS`: Apple9 descriptor hints on graphics
//! pipelines (`victory_metal::msc::RenderPipelineHints`). Off by default.
//!
//! When on, mesh pipelines whose reflected threadgroup is a whole number of
//! SIMD groups get `meshThreadgroupSizeIsMultipleOfThreadExecutionWidth`,
//! and the top-level argument buffer of every render and mesh stage is
//! `MTLMutabilityImmutable`. The descriptor changes, so the graphics key does
//! too ([`key_tag`]); off, the key and the descriptor are the ones built
//! before this lever, and the warm archives keep hitting.

use std::sync::atomic::{AtomicU64, Ordering};

/// The lever, read once: on for `1` or `on`, off for anything else or unset.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("VICTORY_METAL_MESH_PSO_HINTS").ok().as_deref()))
}

fn enabled_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// What the graphics key appends: nothing when off, so every existing key is
/// unchanged.
pub(crate) fn key_tag(on: bool) -> &'static str {
    if on { " apple9-pso-hints" } else { "" }
}

/// How many graphics pipelines received each hint.
pub(crate) struct HintCounts {
    mesh: AtomicU64,
    object: AtomicU64,
    immutable: AtomicU64,
}

impl HintCounts {
    const fn new() -> Self {
        Self { mesh: AtomicU64::new(0), object: AtomicU64::new(0), immutable: AtomicU64::new(0) }
    }

    /// Counts one created pipeline by the hints its descriptor carried.
    pub(crate) fn record(&self, mesh: bool, object: bool, immutable: bool) {
        for (counter, hinted) in [(&self.mesh, mesh), (&self.object, object), (&self.immutable, immutable)] {
            if hinted {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// `[mesh_tgsize, object_tgsize, immutable]` pipeline counts.
    pub(crate) fn get(&self) -> [u64; 3] {
        [&self.mesh, &self.object, &self.immutable].map(|counter| counter.load(Ordering::Relaxed))
    }
}

/// The process counts, reported on the present line as `pso_hints`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) static COUNTS: HintCounts = HintCounts::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lever_is_off_unless_set_to_one() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert!(!enabled_from(value), "{value:?}");
        }
        for value in [Some("1"), Some(" 1 "), Some("on")] {
            assert!(enabled_from(value), "{value:?}");
        }
        assert_eq!(key_tag(false), "");
        assert_ne!(key_tag(true), "");
    }

    #[test]
    fn counts_each_hint_separately() {
        let counts = HintCounts::new();
        counts.record(true, false, true);
        counts.record(false, false, true);
        counts.record(false, false, false);
        counts.record(true, true, true);
        assert_eq!(counts.get(), [2, 1, 3]);
    }
}
