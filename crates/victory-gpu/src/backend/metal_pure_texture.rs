//! `VICTORY_METAL_PURE_TEXTURE` (`goal-33ms/REFRESH-REST.md`, lever 1): the
//! pure slot pass writes texture slots whose entry the encoded records
//! cache (`HeapViews::records`) already holds, instead of leaving them to
//! the general path.
//!
//! The general path takes such a slot's entry from the same cache (keyed
//! by the title record) and spends some 2.8 us on the way around it: the
//! heap lookup, three resolutions of the record, eight profile scopes and
//! the general bookkeeping. The pass resolves the record once and does the
//! bookkeeping a texture slot needs, in the general path's order
//! (`MetalBackend::texture_write`); the stamp is published with the general
//! path's scope (`resource_slot_scope`: the texture's bucket and epoch, or
//! global). Anything not in the cache (a texture not made yet, a
//! provisional one, a sampler, a dead record) stays with the general path.
//!
//! Values: `1` writes; `shadow` lets the general path write first,
//! compares the entry and the depth and writeback views the slot was left
//! with, then writes the pass's answer (a no-op where they agree) and
//! publishes as `1` would. Unset or empty: `1` (the default). `0`, `off`
//! or anything else: off.
//!
//! `VICTORY_METAL_PURE_TEXTURE_FORCE=<n>` (a test): at 3D frame `n` and
//! every 60 on, every title and twin slot naming a texture is checked
//! against the texture cell index (`HeapViews::texture_cells`) through
//! which a texture's release or remap finds the slots to clear: a slot the
//! index misses would keep naming a released texture (`forced_left`, which
//! must be 0). Nothing is changed.
//!
//! `VICTORY_METAL_PURE_TEX_FAST` ([`fast`]): on by default (unset, empty or `1`);
//! explicit `0`, `off` or `false` off (for ABBA baseline). On, a texture slot the pass writes asks the backend's depth
//! and writeback view maps' ID filters (`metal_view_ids`) before taking
//! either map's lock, and skips the lock where the filter rules the ID out:
//! the same views either way (`side_skipped` counts the locks skipped).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Texture {
    Off,
    Shadow,
    On,
}

pub(crate) fn setting_for(value: Option<&str>) -> Texture {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => Texture::On,
        Some("shadow") => Texture::Shadow,
        _ => Texture::Off,
    }
}

/// The switch, read once.
/// The switch now: the side's value under `VICTORY_AB`, which may change at
/// every 3D present, else the variable's, read once.
pub(crate) fn setting() -> Texture {
    if let Some(value) = crate::ab::value(crate::ab::Lever::PureTexture) {
        return setting_for(Some(value));
    }
    static SETTING: AtomicU8 = AtomicU8::new(0);
    match SETTING.load(Ordering::Relaxed) {
        1 => Texture::Off,
        2 => Texture::Shadow,
        3 => Texture::On,
        _ => {
            let texture = setting_for(std::env::var("VICTORY_METAL_PURE_TEXTURE").ok().as_deref());
            SETTING.store(match texture { Texture::Off => 1, Texture::Shadow => 2, Texture::On => 3 }, Ordering::Relaxed);
            if texture != Texture::Off {
                tracing::info!(mode = ?texture, "Metal: the pure slot pass writes cached texture slots (VICTORY_METAL_PURE_TEXTURE)");
            }
            texture
        }
    }
}

/// `VICTORY_METAL_PURE_TEX_FAST`: on by default (Wave 6/7 packs); `0`,
/// `off` or `false` turns it off ([`super::metal_switch::default_on`]).
pub(crate) fn fast_for(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// Whether texture writes ask the view maps' ID filters first
/// (`VICTORY_METAL_PURE_TEX_FAST`, on unless `0`), read once.
pub(crate) fn fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = fast_for(std::env::var("VICTORY_METAL_PURE_TEX_FAST").ok().as_deref());
        if on {
            tracing::info!("Metal: pure texture writes skip the depth and writeback view locks for IDs their filters rule out (VICTORY_METAL_PURE_TEX_FAST)");
        }
        on
    })
}

/// `VICTORY_METAL_PURE_TEXTURE_FORCE=<n>`: the index check's first 3D frame.
pub(crate) fn force_frame() -> Option<u64> {
    static FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAME.get_or_init(|| {
        let frame = super::metal_pure_slots::force_retire_setting(std::env::var("VICTORY_METAL_PURE_TEXTURE_FORCE").ok().as_deref());
        if let Some(frame) = frame {
            tracing::warn!(frame, every = super::metal_pure_slots::FORCE_RETIRE_EVERY,
                "Metal: TEST: texture slots checked against the texture cell index from this 3D frame (VICTORY_METAL_PURE_TEXTURE_FORCE)");
        }
        frame
    })
}

/// What is counted, per present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Texture slots the pass answered from the cache (shadow: computed),
    /// and of those the ones whose entry changed.
    Answered,
    Written,
    /// Texture or other non-buffer slots left to the general path: not in
    /// the records cache.
    NotCached,
    /// Shadow: compared; the same entry and views; another entry (an
    /// error); the same entry with other depth or writeback views (an
    /// error); raced (the heap epoch or the cached entry moved).
    Compared,
    Same,
    MismatchEntry,
    MismatchViews,
    Raced,
    /// `VICTORY_METAL_PURE_TEX_FAST`: depth or writeback view lookups of
    /// written texture slots answered by the ID filter without the lock.
    SideSkipped,
    /// The index check: texture slots checked, and those the texture cell
    /// index misses (must be 0).
    ForcedChecks,
    ForcedChecked,
    ForcedLeft,
}

const COUNTS: usize = 12;
const NAMES: [&str; COUNTS] = [
    "answered", "written", "not_cached", "compared", "same", "mismatch_entry", "mismatch_views", "raced",
    "side_skipped", "forced_checks", "forced_checked", "forced_left",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

/// The counters now, by [`Count`] (tests: what a flush added).
#[cfg(test)]
pub(crate) fn snapshot_for_tests() -> [u64; COUNTS] {
    std::array::from_fn(|i| COUNTERS[i].load(Ordering::Relaxed))
}

pub(crate) fn fields(counts: [u64; COUNTS]) -> String {
    NAMES.iter().zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}

/// The present line (`MetalPureTexture`), while the switch is on.
#[cfg(windows)]
pub(crate) fn log_present(frame: u64) {
    let counts = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    let mode = if setting() == Texture::On { "on" } else { "shadow" };
    tracing::info!("MetalPureTexture frame={frame} mode={mode} {}", fields(counts));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_one_or_shadow() {
        // on by default; `0` (or `off`, or anything unknown) turns it off
        assert_eq!(setting_for(None), Texture::On);
        assert_eq!(setting_for(Some("")), Texture::On);
        assert_eq!(setting_for(Some("on")), Texture::On);
        assert_eq!(setting_for(Some("0")), Texture::Off);
        assert_eq!(setting_for(Some(" off ")), Texture::Off);
        assert_eq!(setting_for(Some("yes")), Texture::Off);
        assert_eq!(setting_for(Some("1")), Texture::On);
        assert_eq!(setting_for(Some(" shadow")), Texture::Shadow);
    }

    #[test]
    fn the_fast_switch_is_on_unless_turned_off() {
        assert!(fast_for(None), "on by default");
        assert!(fast_for(Some("1")));
        assert!(fast_for(Some(" 1 ")));
        assert!(!fast_for(Some("0")));
        assert!(!fast_for(Some(" off ")));
    }

    #[test]
    fn the_present_line_names_every_count() {
        let mut counts = [0; COUNTS];
        counts[Count::ForcedLeft as usize] = 2;
        let line = fields(counts);
        assert!(line.starts_with("answered=0 written=0 not_cached=0 compared=0"));
        assert!(line.contains(" raced=0 side_skipped=0 forced_checks=0 "));
        assert!(line.ends_with("forced_checked=0 forced_left=2"));
        assert_eq!(line.matches('=').count(), COUNTS);
    }
}
