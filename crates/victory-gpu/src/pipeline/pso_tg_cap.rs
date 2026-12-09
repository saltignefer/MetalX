//! `VICTORY_METAL_PSO_TG_CAP`: MSC compute pipelines told their threadgroup
//! size (`maxTotalThreadsPerThreadgroup`, `victory_metal::msc::threadgroup_cap`).
//! Off by default.
//!
//! Without it Metal compiles every converted compute function for the device
//! limit of 1024 threads per group and sizes its registers for that, so a big
//! program run in groups of 64 or 256 spills values it could keep. On, the
//! descriptor carries the exact size of the host group every dispatch of the
//! pipeline uses (MSC's reflection, `Converted::compute_hints`; the backend
//! binds a pipeline only with the threadgroup it was made for), and MSC's
//! compute archives get stems of their own (`-tgcap`) and recorded failures a
//! fingerprint of their own ([`fingerprint`]), so the caches of a run without
//! it are never filled or looked up with the other descriptor. Direct MSL
//! compute pipelines already carry the size in their source
//! (`[[max_total_threads_per_threadgroup]]`) and are left alone.
//!
//! The cap crosses the bridge on a selector of its own
//! (`VM_NewComputePipelineTgCap2`): `WMTComputePipelineInfo` stays the 32 bytes
//! selector 29 reads. A victorymetal.dll without that export, or whose unix
//! call table lacks the selector, turns the lever off here; an older split
//! daemon turns it off at the first pipeline, which is made through selector
//! 29 like every one after it. A pipeline Metal makes for fewer threads than
//! the cap is made again without it (`victory_metal::msc::capped_pipeline_fits`).
//! `scripts/formal/pso_tg_cap/check.py` models the mixed builds.

/// The lever, read once: on for `1` or `on` when victorymetal can carry the cap,
/// off for anything else or unset.
///
/// Every caller holds the Metal device (`FailedPsos::open`, the archive
/// lookups), so the bridge is up when this is first read. Under the split
/// bridge the probe answers for the daemon too: the proxy keeps
/// `VM_THREAD_QOS_TG_CAP_E2E` only when the daemon's `SB_CTL_HELLO` names a
/// table holding selector 178, starting the daemon first if it is not up. So
/// with an older daemon the lever is off before the failure fingerprint takes
/// it in, and a capped failure an earlier run recorded is never honored for a
/// pipeline this run makes uncapped. The refusal of selector 178 at the first
/// pipeline stays as the fallback.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lever(std::env::var("VICTORY_METAL_PSO_TG_CAP").ok().as_deref(), bridge_carries_cap))
}

/// `enabled` for the lever's value and the bridge's answer; the bridge is asked
/// only when the lever is.
pub(crate) fn lever(value: Option<&str>, bridge_carries_cap: impl FnOnce() -> bool) -> bool {
    let asked = enabled_from(value);
    let on = asked && bridge_carries_cap();
    if asked && !on {
        tracing::warn!(
            "VICTORY_METAL_PSO_TG_CAP=1 ignored: victorymetal cannot carry the cap (no VM_NewComputePipelineTgCap2, \
             or an older unix side or split daemon)"
        );
    }
    on
}

fn enabled_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

#[cfg(windows)]
fn bridge_carries_cap() -> bool {
    victory_metal::compute_pipeline_tg_cap_supported()
}

#[cfg(not(windows))]
fn bridge_carries_cap() -> bool {
    false
}

/// What the lever adds to the Metal PSO failure fingerprint (`pso-failed.txt`):
/// nothing when off, so a run without it keeps the fingerprint of before.
pub(crate) fn fingerprint(on: bool) -> Option<&'static [u8]> {
    on.then_some(b"VICTORY_METAL_PSO_TG_CAP=1".as_slice())
}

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
    }

    #[test]
    fn the_bridge_is_asked_only_when_the_lever_is() {
        assert!(!lever(None, || panic!("bridge asked with the lever unset")));
        assert!(!lever(Some("1"), || false), "a bridge that cannot carry the cap turns it off");
        assert!(lever(Some("1"), || true));
    }

    #[test]
    fn only_the_lever_on_changes_the_failure_fingerprint() {
        assert_eq!(fingerprint(false), None);
        assert_eq!(fingerprint(true), Some(b"VICTORY_METAL_PSO_TG_CAP=1".as_slice()));
    }
}
