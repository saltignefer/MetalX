//! W12-260 `VICTORY_METAL_PENDING_OFFLOCK_V2` (`1` by default; `0`/`off` turns it off, `1`/`on`, `stage`, `shadow`):
//! pure runtime-only optimization for `submit_heap_sync_ms` (`hs_pending` + `hs_aliases`):
//!
//! 1. **Off-lock pending texture premake, regrow & staging**: before acquiring `HeapsGuard`
//!    at a submit boundary, snapshot/drain pending texture views (`View::Shader`,
//!    `View::Unordered`, `View::Placed` textures) needing creation, regrow (`first_mip < alloc_first_mip`),
//!    or mip staging, create/stage/upload them off-lock, and commit `uploads.finish()` BEFORE
//!    `HeapsGuard` and before any draw/dispatch in the submission. Under `HeapsGuard`, revalidate
//!    slot key, record liveness, `texture_remap_seq`, and per-texture generation; on any race,
//!    fall back cleanly to the locked path.
//! 2. **Exact per-texture generation (`PerTextureGen`)**: eliminates 4096-bucket hash collisions
//!    and global `aliases_clean` false misses in `ViewGuard::Texture`. Every texture lifecycle
//!    event (insert, remove, evict, forget, regrow, format upgrade, alias/color-target change)
//!    bumps the exact key's monotonic generation; bulk purge/decommit bumps `bulk_gen`,
//!    invalidating all texture guards immediately.
//! 3. **No-op `heap_epoch` elision in `refresh_texture_aliases_locked`**: when `encoded.invalidate`
//!    removes 0 records and every heap has 0 affected alias cells (`rewritten == 0`), elide the
//!    global `heap_epoch` bump so unrelated `ViewGuard`s and provisional slots are not woken.
//! 4. **`BufferPool` remains excluded**: `GuardKind::BufferPool` keeps
//!    unconditional `MissReason::PoolExcluded` in `Mode::On` (per commit
//!    `023be766`), so `PENDING_OFFLOCK_V2=1` never bypasses pool exclusion.
//!
//! Telemetry: `[vm-pending-offlock-v2]` on present:
//! `offlock_staged`, `offlock_raced`, `noop_alias_epoch_elided`, `tex_gen_hits`,
//! `pool_excl_saved` (reserved 0 while `BufferPool` stays excluded), `mismatches`.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

// `PerTextureGen` takes its atomics, locks and spin wait from loom under
// `--cfg loom`, so `metal_pending_offlock_v2_loom.rs` can explore every
// interleaving of the production code. Nothing else in this file changes.
#[cfg(not(loom))]
use std::sync::{Mutex, RwLock, atomic::AtomicU64 as GenAtomic};

#[cfg(loom)]
use loom::sync::{Mutex, RwLock, atomic::AtomicU64 as GenAtomic};

#[inline]
fn spin_wait() {
    #[cfg(not(loom))]
    std::hint::spin_loop();
    #[cfg(loom)]
    loom::thread::yield_now();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Shadow,
    /// W12-260b: opt-in off-lock pending texture staging (`pending_before_lock`)
    /// in addition to `PerTextureGen` + no-op alias epoch elision.
    Stage,
}

impl Mode {
    /// `true` for `On` and `Stage` (enables `PerTextureGen` + no-op alias epoch elision).
    #[inline]
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn is_active(self) -> bool {
        matches!(self, Mode::On | Mode::Stage)
    }

    /// `true` only for `Stage` (opt-in off-lock `pending_before_lock` staging).
    #[inline]
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn stages_offlock(self) -> bool {
        self == Mode::Stage
    }
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => Mode::On,
        Some("stage") => Mode::Stage,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// `VICTORY_METAL_PENDING_OFFLOCK_V2`, read once per process.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn mode() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::On,
        3 => Mode::Shadow,
        4 => Mode::Stage,
        _ => {
            let mode = parse(std::env::var("VICTORY_METAL_PENDING_OFFLOCK_V2").ok().as_deref());
            MODE.store(
                match mode {
                    Mode::Off => 1,
                    Mode::On => 2,
                    Mode::Shadow => 3,
                    Mode::Stage => 4,
                },
                Ordering::Relaxed,
            );
            match mode {
                Mode::Off => {}
                Mode::On => tracing::info!(
                    "Metal: per-texture gen + no-op alias epoch elision (VICTORY_METAL_PENDING_OFFLOCK_V2=1)"
                ),
                Mode::Stage => tracing::info!(
                    "Metal: off-lock pending texture staging + per-texture gen + no-op alias epoch elision (VICTORY_METAL_PENDING_OFFLOCK_V2=stage)"
                ),
                Mode::Shadow => tracing::info!(
                    "Metal: baseline shadow verification for per-texture gen + no-op alias epoch elision (VICTORY_METAL_PENDING_OFFLOCK_V2=shadow)"
                ),
            }
            mode
        }
    }
}

/// Fast startup-invariant check: `true` iff `VICTORY_METAL_PENDING_OFFLOCK_V2`
/// is `1`/`on` or `shadow`. When `false` (`0`/`off`, default), all `PerTextureGen`
/// bumps and snapshots are strict zero-overhead no-ops.
#[inline]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn is_enabled_or_shadow() -> bool {
    mode() != Mode::Off
}

/// Exact per-texture generation table with linearizable bulk invalidation.
///
/// Each texture resource key (and alias address) gets an exact `u64` generation
/// from a monotonic global counter (`next_gen`), avoiding 4096-bucket hash
/// collisions. Bulk purge/decommit (or shard cap overflow) bumps `bulk_gen`
/// before and after clearing shards so every prior `TexGenStamp` is immediately
/// invalidated with zero race window. `bulk_writer` serializes bulk invalidations:
/// overlapping calls would make `bulk_gen` even while shards are still being cleared.
pub(crate) struct PerTextureGen {
    next_gen: GenAtomic,
    bulk_gen: GenAtomic,
    bulk_writer: Mutex<()>,
    shards: [RwLock<crate::fx::Map<usize, u64>>; Self::SHARDS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TexGenStamp {
    pub(crate) bulk: u64,
    pub(crate) seq: u64,
}

impl PerTextureGen {
    // Under loom, 4 shards bound the model: each shard lock is a scheduling point.
    pub(crate) const SHARDS: usize = if cfg!(loom) { 4 } else { 64 };
    pub(crate) const SHARD_CAP: usize = 4096;

    pub(crate) fn new() -> Self {
        Self {
            next_gen: GenAtomic::new(1),
            bulk_gen: GenAtomic::new(2),
            bulk_writer: Mutex::new(()),
            shards: std::array::from_fn(|_| RwLock::new(crate::fx::Map::default())),
        }
    }

    #[inline]
    fn shard_idx(key: usize) -> usize {
        ((key ^ (key >> 12) ^ (key >> 24)) >> 4) & (Self::SHARDS - 1)
    }

    /// Linearizable snapshot of `(bulk_gen, key_gen)` for `key`.
    /// `Acquire` loads on `bulk_gen` are provably linearizable with `bulk_invalidate`
    /// because both sides acquire/release the shard `RwLock` (establishing a
    /// happens-before edge from `bulk_invalidate`'s odd bump to `b2`).
    pub(crate) fn snapshot(&self, key: usize) -> TexGenStamp {
        let shard = &self.shards[Self::shard_idx(key)];
        loop {
            let b1 = self.bulk_gen.load(Ordering::Acquire);
            if b1 & 1 != 0 {
                spin_wait();
                continue;
            }
            let seq = shard.read().unwrap_or_else(|e| e.into_inner()).get(&key).copied().unwrap_or(0);
            let b2 = self.bulk_gen.load(Ordering::Acquire);
            if b1 == b2 {
                return TexGenStamp { bulk: b1, seq };
            }
            spin_wait();
        }
    }

    /// Returns `true` iff `key` has not been mutated and no bulk invalidation
    /// occurred since `stamp` was captured.
    pub(crate) fn holds(&self, key: usize, stamp: TexGenStamp) -> bool {
        if stamp.bulk == 0 || (stamp.bulk & 1) != 0 {
            return false;
        }
        if self.bulk_gen.load(Ordering::Acquire) != stamp.bulk {
            return false;
        }
        let seq = self.shards[Self::shard_idx(key)]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .copied()
            .unwrap_or(0);
        seq == stamp.seq && self.bulk_gen.load(Ordering::Acquire) == stamp.bulk
    }

    /// Bump the exact generation for `key`, invalidating only guards for `key`.
    pub(crate) fn bump(&self, key: usize) -> u64 {
        let g = self.next_gen.fetch_add(1, Ordering::AcqRel);
        let idx = Self::shard_idx(key);
        let mut overflow = false;
        {
            let mut map = self.shards[idx].write().unwrap_or_else(|e| e.into_inner());
            if map.len() >= Self::SHARD_CAP && !map.contains_key(&key) {
                overflow = true;
            } else {
                map.insert(key, g);
            }
        }
        if overflow {
            self.bulk_invalidate();
            let mut map = self.shards[idx].write().unwrap_or_else(|e| e.into_inner());
            map.insert(key, g);
        }
        g
    }

    /// Invalidate all texture guards globally (bulk purge / decommit / shard cap).
    /// Bumps `bulk_gen` to an odd transitioning value before clearing all shards,
    /// then to the next even value after clearing.
    pub(crate) fn bulk_invalidate(&self) -> u64 {
        let _writer = self.bulk_writer.lock().unwrap_or_else(|e| e.into_inner());
        let _start = self.bulk_gen.fetch_add(1, Ordering::SeqCst);
        for shard in &self.shards {
            shard.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.bulk_gen.fetch_add(1, Ordering::SeqCst) + 1
    }
}

impl Default for PerTextureGen {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_TEX_GEN: LazyLock<PerTextureGen> = LazyLock::new(PerTextureGen::new);

#[inline]
pub(crate) fn snapshot_texture_gen(key: usize) -> TexGenStamp {
    GLOBAL_TEX_GEN.snapshot(key)
}

#[inline]
pub(crate) fn texture_gen_holds(key: usize, stamp: TexGenStamp) -> bool {
    GLOBAL_TEX_GEN.holds(key, stamp)
}

#[inline]
pub(crate) fn bump_texture_gen(key: usize) -> u64 {
    GLOBAL_TEX_GEN.bump(key)
}

#[inline]
#[allow(dead_code)]
pub(crate) fn bulk_invalidate_textures() -> u64 {
    GLOBAL_TEX_GEN.bulk_invalidate()
}

/// Decision for revalidating an off-lock pre-staged pending slot once
/// `HeapsGuard` is re-acquired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OfflockValidation {
    /// Slot key, liveness, remap sequence, and texture generation are unchanged:
    /// safe to carry the pre-decoded record and use the off-lock staged texture.
    Valid,
    /// Concurrent mutation detected while off-lock: discard pre-staged state
    /// and fall back cleanly to the locked resolution path.
    Raced,
}

/// Pure revalidation predicate for off-lock pending texture staging.
/// Every condition must hold for `Valid`:
/// - slot was not re-queued in `late` while off-lock
/// - slot's current descriptor key matches the off-lock snapshot key
/// - record is still live (if key is `Some`)
/// - `texture_remap_seq` did not move since staging completed
/// - per-texture generation for the staged resource still holds
#[inline]
pub(crate) fn validate_offlock_pre(
    requeued: bool,
    key_matches: bool,
    record_live: bool,
    remap_seq_matches: bool,
    tex_gen_holds: bool,
) -> OfflockValidation {
    if !requeued && key_matches && record_live && remap_seq_matches && tex_gen_holds {
        OfflockValidation::Valid
    } else {
        OfflockValidation::Raced
    }
}

/// Whether `refresh_texture_aliases_locked` must bump `heap_epoch`.
/// - `Mode::Off` / `Mode::Shadow`: always bumps (non-invasive in `Shadow`).
/// - `Mode::On`: elides the bump iff zero encoded records were invalidated AND
///   zero heap alias cells were rewritten.
#[inline]
pub(crate) fn should_bump_alias_epoch(mode: Mode, invalidated: usize, rewritten: usize) -> bool {
    match mode {
        Mode::Off | Mode::Shadow => true,
        Mode::On | Mode::Stage => invalidated != 0 || rewritten != 0,
    }
}

/// Whether a `refresh_texture_aliases_locked` call is a no-op for `heap_epoch`.
#[inline]
pub(crate) fn is_noop_alias_refresh(invalidated: usize, rewritten: usize) -> bool {
    invalidated == 0 && rewritten == 0
}

/// Whether a pending texture needs off-lock creation, regrow, or mip staging.
///
/// Covers all three texture view families (`Shader`, `Unordered`, `Placed`):
/// - If `needs_format_recreate` (`ViewPlan::Recreate` under `LOSSLESS_TEX=2`),
///   returns `false` so the slot falls through to the locked `LateCopy::Defer` path.
/// - Not yet present in `self.textures` (`cached == None`) -> needs creation + staging
/// - Present and `has_title_memory && (dirty || has_regrow_src)` -> needs mip staging / regrow copy
/// - Present and `requested_first_mip < alloc_first_mip` -> needs mip regrow
#[inline]
pub(crate) fn texture_needs_offlock_stage(
    cached: bool,
    has_title_memory: bool,
    dirty: bool,
    has_regrow_src: bool,
    requested_first_mip: u32,
    alloc_first_mip: u32,
    needs_format_recreate: bool,
) -> bool {
    if needs_format_recreate {
        return false;
    }
    if !cached {
        return true;
    }
    if has_title_memory && (dirty || has_regrow_src) {
        return true;
    }
    requested_first_mip < alloc_first_mip
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Count {
    OfflockStaged = 0,
    OfflockRaced = 1,
    NoopAliasEpochElided = 2,
    TexGenHits = 3,
    #[allow(dead_code)] // Reserved 0 while GuardKind::BufferPool stays excluded (P1-2).
    PoolExclSaved = 4,
    Mismatches = 5,
}

pub(crate) const COUNTS: usize = 6;
const NAMES: [&str; COUNTS] = [
    "offlock_staged",
    "offlock_raced",
    "noop_alias_epoch_elided",
    "tex_gen_hits",
    "pool_excl_saved",
    "mismatches",
];

static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
pub(crate) fn count(what: Count, n: u64) {
    if n != 0 {
        COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// Batch accumulator flushed once per boundary to avoid per-slot atomic RMWs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchCounts {
    pub(crate) counts: [u64; COUNTS],
}

impl BatchCounts {
    #[inline]
    pub(crate) fn add(&mut self, what: Count, n: u64) {
        self.counts[what as usize] += n;
    }

    pub(crate) fn flush(&mut self) {
        for (i, n) in self.counts.iter_mut().enumerate() {
            if *n != 0 {
                COUNTERS[i].fetch_add(std::mem::take(n), Ordering::Relaxed);
            }
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn shadow_mismatch(
    heap: usize,
    index: u32,
    what: &'static str,
    predicted: &dyn std::fmt::Debug,
    locked: &dyn std::fmt::Debug,
) {
    count(Count::Mismatches, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(
            heap = format_args!("{heap:#x}"),
            index,
            what,
            ?predicted,
            ?locked,
            "Metal: pending offlock v2 shadow mismatch (VICTORY_METAL_PENDING_OFFLOCK_V2=shadow)"
        );
    }
}

pub(crate) fn format_fields(counts: [u64; COUNTS]) -> String {
    NAMES
        .iter()
        .zip(counts)
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn log_present(frame: u64) {
    let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    if counts.iter().all(|&n| n == 0) {
        return;
    }
    tracing::info!("[vm-pending-offlock-v2] frame={frame} {}", format_fields(counts));
}

#[cfg(all(test, not(loom)))]
#[path = "metal_pending_offlock_v2_tests.rs"]
mod tests;

#[cfg(all(test, loom))]
#[path = "metal_pending_offlock_v2_loom.rs"]
mod loom_tests;
