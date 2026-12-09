//! Counts that size five levers seen upstream (board tasks 1230–1238,
//! `upstream-triage/DELTA-2026-12-02.md`), with `VICTORY_METAL_FRAME_PROFILE=1`
//! only. Off, every entry point is one cached flag check. Counting only:
//! nothing here changes what the backend does.
//!
//! One `UpPerfCensus` line follows each `MetalFrameProfile` window, with the
//! window's sums:
//! - `dup_texture_makes`: texture makes whose cache insert replaced a live
//!   texture another thread made meanwhile (Aoody743/MetalVI@cad74a9).
//! - `top_packs`, `top_bytes`: stage argument buffers packed, and the bytes
//!   copied from the stage's buffer into the packed one (@eaffca6).
//! - `refresh_adds`, `refresh_dup_head`, `refresh_more`, `refresh_dup_more`:
//!   ranges added to a submission's refresh batch; of those, the ones inside
//!   the copy's span already; the ones kept apart (sparse); and of those, the
//!   ones inside an earlier range when the batch is flushed (@616ceec).
//! - `xmem_loops`, `xmem_lookups`, `xmem_lookup_ns`: the per-page view
//!   lookup loops of page-mapping calls (before they map), their lookups,
//!   and the time of those loops (@6b51407).
//!
//! The `placed_*` columns are the last walk of the placed-texture table
//! (every [`WALK_EVERY_3D`] 3D presents, on a thread of its own): textures
//! placed in title memory, those whose bytes a placed texture made later
//! overlaps (displaced), of those the ones that still hold a Metal texture
//! and its bytes, those bytes not looked up for 30 s and 60 s, the host
//! copies they hold, and the walk's time (@4760c17).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// 3D presents between walks of the placed-texture table.
pub const WALK_EVERY_3D: u64 = 120;

/// Whether `VICTORY_METAL_FRAME_PROFILE=1`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_FRAME_PROFILE").is_some_and(|v| v == "1"))
}

/// A summed count of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count {
    DupTextureMakes,
    TopPacks,
    TopBytes,
    RefreshAdds,
    RefreshDupHead,
    RefreshMore,
    RefreshDupMore,
    XmemLoops,
    XmemLookups,
    XmemLookupNs,
}

const COUNTS: usize = 10;
const NAMES: [&str; COUNTS] = [
    "dup_texture_makes",
    "top_packs",
    "top_bytes",
    "refresh_adds",
    "refresh_dup_head",
    "refresh_more",
    "refresh_dup_more",
    "xmem_loops",
    "xmem_lookups",
    "xmem_lookup_ns",
];

static WINDOW: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Adds `n` to `count`, with the census on.
pub fn add(count: Count, n: u64) {
    if enabled() {
        WINDOW[count as usize].fetch_add(n, Relaxed);
    }
}

/// The last walk of the placed-texture table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    pub walks: u64,
    pub live: u64,
    pub displaced: u64,
    pub displaced_metal: u64,
    pub displaced_metal_bytes: u64,
    pub displaced_idle30_bytes: u64,
    pub displaced_idle60_bytes: u64,
    pub displaced_host_copies: u64,
    pub displaced_host_bytes: u64,
    pub walk_us: u64,
}

static PLACED: std::sync::Mutex<Placed> = std::sync::Mutex::new(Placed {
    walks: 0,
    live: 0,
    displaced: 0,
    displaced_metal: 0,
    displaced_metal_bytes: 0,
    displaced_idle30_bytes: 0,
    displaced_idle60_bytes: 0,
    displaced_host_copies: 0,
    displaced_host_bytes: 0,
    walk_us: 0,
});

/// Stores a finished walk.
pub fn set_placed(mut walk: Placed) {
    let mut placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    walk.walks = placed.walks + 1;
    *placed = walk;
}

/// Placed textures by `(address, bytes, made, id)`, `made` in the order
/// they were made: the `id` of each one whose bytes one made later
/// overlaps. Visits each overlapping pair once (sorted by address, a range
/// meets only those that start before it ends).
pub fn displaced(entries: &mut [(u64, u64, u64, usize)]) -> Vec<usize> {
    entries.sort_unstable();
    let mut out = vec![false; entries.len()];
    for i in 0..entries.len() {
        let (at, bytes, made, _) = entries[i];
        let end = at.saturating_add(bytes.max(1));
        for j in i + 1..entries.len() {
            let (other_at, _, other_made, _) = entries[j];
            if other_at >= end {
                break;
            }
            if other_made > made { out[i] = true } else { out[j] = true }
        }
    }
    entries.iter().zip(out).filter(|&(_, d)| d).map(|(e, _)| e.3).collect()
}

static FRAMES_3D: AtomicU64 = AtomicU64::new(0);
static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// After a 3D present (`metal_render`): with the census on, the walker
/// thread starts once and sees the count. Off: nothing at all.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn presented_3d(frames_3d: u64) {
    if !enabled() {
        return;
    }
    FRAMES_3D.store(frames_3d, Relaxed);
    if !STARTED.swap(true, Relaxed) {
        #[cfg(windows)]
        start();
    }
}

#[cfg(windows)]
fn start() {
    let spawned = std::thread::Builder::new().name("up-perf-census".into()).spawn(|| {
        let mut last = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            let frames_3d = FRAMES_3D.load(Relaxed);
            if frames_3d < last + WALK_EVERY_3D {
                continue;
            }
            last = frames_3d;
            if let Some(backend) = crate::backend::metal::backend() {
                backend.placed_displaced_census();
            }
        }
    });
    if let Err(error) = spawned {
        tracing::warn!(%error, "up-perf census: walker thread did not start");
    }
}

/// The window's line, with the census on (`frames`: presents in the window).
pub fn take_line(frame: u64, frames: u64) -> Option<String> {
    use std::fmt::Write;
    if !enabled() {
        return None;
    }
    let mut line = format!("UpPerfCensus frame={frame} frames={frames}");
    for (name, value) in NAMES.iter().zip(&WINDOW) {
        let _ = write!(line, " {name}={}", value.swap(0, Relaxed));
    }
    let p = *PLACED.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(
        line,
        " placed_walks={} placed_live={} placed_displaced={} placed_displaced_metal={} placed_displaced_metal_bytes={} \
         placed_displaced_idle30_bytes={} placed_displaced_idle60_bytes={} placed_displaced_host_copies={} \
         placed_displaced_host_bytes={} placed_walk_us={}",
        p.walks, p.live, p.displaced, p.displaced_metal, p.displaced_metal_bytes, p.displaced_idle30_bytes,
        p.displaced_idle60_bytes, p.displaced_host_copies, p.displaced_host_bytes, p.walk_us,
    );
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_older_of_two_overlapping_placed_textures_is_displaced() {
        // (address, bytes, made, id)
        let mut entries =
            vec![(0x1000, 0x2000, 1, 10), (0x2000, 0x1000, 2, 20), (0x8000, 0x1000, 3, 30), (0x9000, 0x1000, 4, 40)];
        assert_eq!(displaced(&mut entries), vec![10], "only the first is overlapped, by one made later; neighbours do not");
    }

    #[test]
    fn of_three_at_one_address_only_the_newest_is_not_displaced() {
        let mut entries = vec![(0x4000, 0x1000, 7, 70), (0x4000, 0x1000, 2, 20), (0x4000, 0x800, 5, 50)];
        let mut out = displaced(&mut entries);
        out.sort_unstable();
        assert_eq!(out, vec![20, 50]);
    }
}
