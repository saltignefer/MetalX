//! `VICTORY_METAL_MESH_TG_CAP`: MSC mesh pipelines told their threadgroup size
//! (`maxTotalThreadsPerMeshThreadgroup`, and `maxTotalThreadsPerObjectThreadgroup`
//! with an object stage; `victory_metal::msc::MeshThreadgroupCaps`). Off by default.
//!
//! Without it Metal compiles every mesh function for the device limit of 1024
//! threads per group and sizes its registers for that, so a big program drawn
//! in groups of 32 to 256 spills values it could keep. On, the descriptor
//! carries the exact size of the host group every draw of the pipeline
//! dispatches (MSC's reflection, `Converted::mesh_caps`, the backend's
//! `mesh_tg`), and mesh pipelines get graphics keys of their own ([`key_tag`]),
//! mesh archive stems of their own (`-mtcap`) and recorded failures a
//! fingerprint of their own ([`fingerprint`]), so the caches of a run without
//! it are never filled or looked up with the other descriptor. Geometry
//! emulation picks its threadgroups per draw and gets no cap.
//!
//! The caps cross the bridge on a selector of their own (179,
//! `VM_NewMeshPipelineTgCap2`): `WMTMeshRenderPipelineInfo` stays the 176 bytes
//! selector 35 reads. A victorymetal.dll without that export, or a unix call
//! table or split daemon without the selector, turns the lever off here. A
//! pipeline Metal makes for fewer threads than a cap, or whose capped descriptor
//! it rejects (a mesh function's own `max_total_threads_per_threadgroup`), is
//! made again once without the caps, and that pipeline too is kept only when it
//! holds every draw's group (`MeshThreadgroupCaps::fit`, else a recorded
//! failure). `scripts/formal/mesh_tg_cap/check.py` models the mixed builds.

use std::sync::atomic::{AtomicU64, Ordering};

/// The lever, read once: on for `1` or `on` when victorymetal can carry the caps,
/// off for anything else or unset.
///
/// Every caller holds the Metal device (the graphics keys, `FailedPsos::open`,
/// the archive lookups), so the bridge is up when this is first read. Under the
/// split bridge the probe answers for the daemon too: the proxy keeps
/// `VM_THREAD_QOS_MESH_TG_CAP_E2E` only when the daemon's `SB_CTL_HELLO` says its
/// table holds selector 179 (`SB_HELLO_SEL_179`, never inferred from the table's
/// length), starting the daemon first if it is not up. So
/// with an older daemon the lever is off before any key or fingerprint takes it in.
pub(crate) fn enabled() -> bool {
    LEVER.get_or_init(read).on()
}

/// Whether the caller asked for the lever (`1` or `on`), whatever the bridge says.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn asked() -> bool {
    LEVER.get_or_init(read).asked
}

static LEVER: std::sync::OnceLock<Lever> = std::sync::OnceLock::new();

fn read() -> Lever {
    lever(std::env::var("VICTORY_METAL_MESH_TG_CAP").ok().as_deref(), bridge_carries_caps)
}

/// The lever as asked and as on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lever {
    asked: bool,
    on: bool,
}

impl Lever {
    /// Whether the descriptors carry the caps.
    pub(crate) fn on(self) -> bool {
        self.on
    }
}

/// The lever for its value and the bridge's answer; the bridge is asked only when
/// the lever is.
pub(crate) fn lever(value: Option<&str>, bridge_carries_caps: impl FnOnce() -> bool) -> Lever {
    let asked = enabled_from(value);
    let on = asked && bridge_carries_caps();
    if asked && !on {
        tracing::warn!(
            "VICTORY_METAL_MESH_TG_CAP=1 ignored: victorymetal cannot carry the caps (no VM_NewMeshPipelineTgCap2, \
             or an older unix side or split daemon)"
        );
    }
    Lever { asked, on }
}

fn enabled_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

#[cfg(windows)]
fn bridge_carries_caps() -> bool {
    victory_metal::mesh_pipeline_tg_cap_supported()
}

#[cfg(not(windows))]
fn bridge_carries_caps() -> bool {
    false
}

/// What the graphics key of a pipeline with a mesh stage (`mesh`) appends: nothing
/// when off or without a mesh stage, so every other key is unchanged.
pub(crate) fn key_tag(on: bool, mesh: bool) -> &'static str {
    if on && mesh { " mesh-tg-cap" } else { "" }
}

/// What the lever adds to the Metal PSO failure fingerprint (`pso-failed.txt`):
/// nothing when off, so a run without it keeps the fingerprint of before.
pub(crate) fn fingerprint(on: bool) -> Option<&'static [u8]> {
    on.then_some(b"VICTORY_METAL_MESH_TG_CAP=1".as_slice())
}

/// The mesh pipelines the lever left alone: `[skipped, bridge_off]`. `skipped`
/// counts those whose reflected group gets no cap (zero, dynamic, ragged, past
/// 1024), `bridge_off` those built while the lever was asked but the bridge could
/// not carry the caps.
pub(crate) struct SkipCounts([AtomicU64; 2]);

impl SkipCounts {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 2])
    }

    /// Counts one mesh pipeline made while the lever is `asked` and `on`, `capped`
    /// when its descriptor carried a cap.
    pub(crate) fn record(&self, asked: bool, on: bool, capped: bool) {
        let slot = match (asked, on) {
            (true, true) if !capped => 0,
            (true, false) => 1,
            _ => return,
        };
        self.0[slot].fetch_add(1, Ordering::Relaxed);
    }

    /// `[skipped, bridge_off]`.
    pub(crate) fn get(&self) -> [u64; 2] {
        self.0.each_ref().map(|count| count.load(Ordering::Relaxed))
    }
}

/// The process counts, reported on the present line with victorymetal's
/// (`msc::MESH_TG_CAP_COUNTS`) as `mesh_tg_cap` ([`report`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) static SKIPPED: SkipCounts = SkipCounts::new();

/// The present line's `mesh_tg_cap`: `[capped, uncapped_fallback, skipped_unknown,
/// disabled_by_bridge]` (the bridge refusing at a call counts there too).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn report(made: [u64; 3], skipped: [u64; 2]) -> [u64; 4] {
    let [capped, fallback, refused] = made;
    let [skipped, bridge_off] = skipped;
    [capped, fallback, skipped, bridge_off + refused]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lever_is_off_unless_set_to_one() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("2"), Some(" 0 ")] {
            assert!(!enabled_from(value), "{value:?}");
        }
        for value in [Some("1"), Some(" 1 "), Some("on"), Some("1\n")] {
            assert!(enabled_from(value), "{value:?}");
        }
    }

    #[test]
    fn the_bridge_is_asked_only_when_the_lever_is() {
        for value in [None, Some("0"), Some("")] {
            assert_eq!(
                lever(value, || panic!("bridge asked with the lever off")),
                Lever { asked: false, on: false }
            );
        }
        assert_eq!(lever(Some("1"), || false), Lever { asked: true, on: false }, "a bridge without 179 turns it off");
        assert_eq!(lever(Some("on"), || true), Lever { asked: true, on: true });
    }

    #[test]
    fn only_the_lever_on_changes_mesh_keys_and_the_failure_fingerprint() {
        assert_eq!(key_tag(false, true), "");
        assert_eq!(key_tag(true, false), "", "vertex pipelines keep their keys");
        assert_eq!(key_tag(true, true), " mesh-tg-cap");
        assert_eq!(fingerprint(false), None);
        assert_eq!(fingerprint(true), Some(b"VICTORY_METAL_MESH_TG_CAP=1".as_slice()));
    }

    #[test]
    fn skips_are_counted_by_cause() {
        let counts = SkipCounts::new();
        let (none, some) = (false, true);
        counts.record(false, false, none);
        counts.record(true, true, some);
        counts.record(true, true, none);
        counts.record(true, false, some);
        counts.record(true, false, none);
        assert_eq!(counts.get(), [1, 2]);
        assert_eq!(report([5, 1, 1], counts.get()), [5, 1, 1, 3]);
    }
}
