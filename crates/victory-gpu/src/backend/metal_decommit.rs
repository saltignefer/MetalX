//! `VICTORY_METAL_DECOMMIT_RETIRE` (on by default; `0` turns it off):
//! the title's `VirtualFree(MEM_DECOMMIT)` retires the Metal wrappers over
//! the pages first, as a release does.
//!
//! Wine decommits private pages by mapping fresh ones over them. A no-copy
//! wrapper made before keeps the old physical pages, so after a commit of
//! the same range the GPU would read and write the old pages while the
//! title sees the new ones: a silent divergence, no fault. Before this
//! switch a decommit went straight to Wine and the chunk wrappers over it
//! stayed cached. Now `victory-hle`'s `VirtualFree` asks
//! [`title_memory_decommit_with`](super::title_memory::title_memory_decommit_with):
//! the range is marked releasing in the title memory registry (nothing
//! wraps it again meanwhile), the wrappers and title directory entries
//! over it are retired behind a drain of the GPU (`release_direct_title_memory`
//! → `retire_title_backing`, which nulls the slots naming them), then Wine
//! decommits and the marker goes. A decommit nothing wraps costs a registry
//! write and one scan of the resident wrappers.
//!
//! `shadow` does the same and also scans every heap slot after each
//! retirement for entries still naming a retired wrapper (`left`, which
//! must be 0; they are nulled).
//!
//! One line per present when anything was counted (`MetalDecommit`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decommit {
    Off,
    On,
    Shadow,
}

pub(crate) fn setting_for(value: Option<&str>) -> Decommit {
    match value.map(str::trim) {
        Some("0") => Decommit::Off,
        Some("shadow") => Decommit::Shadow,
        _ => Decommit::On,
    }
}

/// The switch, read once.
pub(crate) fn setting() -> Decommit {
    static SETTING: AtomicU8 = AtomicU8::new(0);
    match SETTING.load(Ordering::Relaxed) {
        1 => Decommit::Off,
        2 => Decommit::On,
        3 => Decommit::Shadow,
        _ => {
            let value = std::env::var("VICTORY_METAL_DECOMMIT_RETIRE").ok();
            let setting = setting_for(value.as_deref());
            SETTING.store(match setting { Decommit::Off => 1, Decommit::On => 2, Decommit::Shadow => 3 }, Ordering::Relaxed);
            if value.is_some() {
                tracing::info!(mode = ?setting, "Metal: decommits retire the wrappers over their pages (VICTORY_METAL_DECOMMIT_RETIRE)");
            }
            setting
        }
    }
}

/// What is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Decommits seen, and their KiB.
    Decommits,
    Kib,
    /// Of those, the ones some wrapper or directory entry overlapped
    /// (drained and retired first), and the wrappers then resident there.
    Wrapped,
    Wrappers,
    /// Decommits refused: the drain did not complete (as a release is).
    Refused,
    /// Shadow: retirements scanned, and slots found still naming a retired
    /// wrapper after (must be 0).
    Scanned,
    Left,
    /// Decommits of size 0 (the allocation from the address), and the OS
    /// regions asked to size them (`VirtualQuery`, linear in pages on big
    /// Wine views: a size-0 decommit in 3D would show as a pause).
    SizeZero,
    Regions,
}

const COUNTS: usize = 9;
const NAMES: [&str; COUNTS] = ["decommits", "kib", "wrapped", "wrappers", "refused", "scanned", "left", "size_zero", "regions"];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

pub(crate) fn fields(counts: [u64; COUNTS]) -> String {
    NAMES.iter().zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}

/// The present line, when anything was counted since the last one.
#[cfg(windows)]
pub(crate) fn log_present(frame: u64) {
    let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    if counts.iter().all(|&n| n == 0) { return; }
    tracing::info!("MetalDecommit frame={frame} {}", fields(counts));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fix_is_on_unless_zero() {
        assert_eq!(setting_for(None), Decommit::On);
        assert_eq!(setting_for(Some("1")), Decommit::On);
        assert_eq!(setting_for(Some(" 0")), Decommit::Off);
        assert_eq!(setting_for(Some("shadow")), Decommit::Shadow);
    }

    #[test]
    fn the_present_line_names_every_count() {
        assert_eq!(fields([4, 87040, 1, 3, 0, 1, 0, 1, 12]),
            "decommits=4 kib=87040 wrapped=1 wrappers=3 refused=0 scanned=1 left=0 size_zero=1 regions=12");
    }
}
