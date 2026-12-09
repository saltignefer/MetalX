//! `VICTORY_METAL_HS_STAGE_UNLOCKED`: the boundary's pending title slots
//! (`MetalBackend::boundary_slots`) are taken and their records decoded
//! before the descriptor `heaps` lock, and the textures they name that
//! still need making, regrowing or staging (tex_stage hash, detile, upload
//! commit) get it there too. Under the lock the slots are written as before;
//! a slot whose record key is still the one decoded keeps that decoding.
//! heaps-convoy census: in mid stall frames metal-submit holds `heaps` ~58 ms
//! in the boundary while title threads wait on it.
//!
//! - unset, `0`: pending slots taken and resolved under the lock, as before.
//! - `shadow`: the pre-pass runs and makes every slot's entry without the
//!   lock; under the lock each slot is decoded and made again: the decoded
//!   record (what `1` keeps) is compared (`hsu_compared`, `hsu_mismatch` with
//!   WARN on the first 8, must be 0), and entries made in full on both sides
//!   that differ are counted (`hsu_entry_diff`, information: `1` does not use
//!   them, and a remap or release in between is a legitimate difference).
//! - `1`: the pre-pass stages only textures that need it; under the lock a
//!   slot keeps its decoded record while its key is unchanged and its record
//!   live (`hsu_carried`).
//!
//! Both: `hsu_skipped` counts slots the pre-pass did not cover (key changed,
//! or queued after it), `hsu_warmed` entries made before the lock,
//! `hsu_prepass_us` the pre-pass time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("shadow") => Mode::Shadow,
        Some("1" | "on") => Mode::On,
        _ => Mode::Off,
    }
}

/// The mode now: the side's value under `VICTORY_AB`, which may change at
/// every 3D present, else the variable's.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn mode() -> Mode {
    if let Some(value) = crate::ab::value(crate::ab::Lever::HsStageUnlocked) {
        return parse(Some(value));
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_HS_STAGE_UNLOCKED").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal: boundary pending slots staged before the heaps lock (VICTORY_METAL_HS_STAGE_UNLOCKED)");
        }
        mode
    })
}

/// In `shadow`, a slot made without the lock came out different from the
/// locked one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn mismatch(heap: usize, index: u32, what: &'static str, unlocked: &dyn std::fmt::Debug, locked: &dyn std::fmt::Debug) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(heap = format_args!("{heap:#x}"), index, what, ?unlocked, ?locked,
            "Metal: hs stage unlocked mismatch: the slot made before the heaps lock differs from the locked one (VICTORY_METAL_HS_STAGE_UNLOCKED=shadow)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
        assert_eq!(parse(Some(" 1 ")), Mode::On);
        assert_eq!(parse(Some("on")), Mode::On);
        assert_eq!(parse(Some("2")), Mode::Off);
    }
}
