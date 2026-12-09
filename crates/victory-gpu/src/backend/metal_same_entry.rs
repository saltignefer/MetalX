//! Same-entry short-circuit for title slot writes
//! (`VICTORY_METAL_SAME_ENTRY_SHORTCUT`, on by default; `0` turns it off).
//!
//! Most invalidated slots resolve to the descriptor entry they already
//! hold (SAVANT-HIGH-SYNC-HEAP §3.2: 77-82 % of invalidated pending slots).
//! `finish_write_record` still runs its whole side-table bookkeeping for
//! them before it notices `old == entry`. When the entry is unchanged and
//! every side table already holds the slot in the shape the full path would
//! leave it (same ranges, same membership), the only state the full path
//! changes is the record key in the tables that store one. [`check`] proves
//! that per slot and [`apply`] replaces just those keys in place.
//!
//! Anything else takes the full path: a changed or null entry, no record
//! key, a missing/provisional/denied resolution, a slot tracked as
//! provisional, evicted, awaiting a texture retry or as a pool range, or a
//! range, alias address or texture record that differs from what the full
//! path would write.
//!
//! - `off` (default): the full path, as before.
//! - `shadow`: [`check`] runs, the full path runs, and the state it leaves
//!   is compared with [`predict`]; differences count as mismatches.
//! - `1`: the eligible slots take [`apply`].
//!
//! Counts gather per thread and reach process totals at the end of each
//! boundary refresh (`flush`), or every 4096 writes on other threads. With
//! the mode on or `shadow`, every `SUMMARY_EVERY` flushes log one
//! `tracing::info!` summary and the first 8 shadow mismatches a
//! `tracing::warn!`; `off` logs nothing.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_alias_slots::AliasSlots;
use super::metal_pending_fast::SlotSnapshot;
use super::metal_provisional::ProvisionalSlots;
use super::metal_pure_slots::PoolRanges;
use super::metal_retire::GuestSlots;
use super::metal_submit_plan::RetrySlots;
use super::metal_tex_evict::SlotKeys;
use super::metal_texture_heap::TextureRetries;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

/// On by default; `0`, `off` or any other unknown value turns it off, `shadow` checks it.
pub(crate) fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_METAL_SAME_ENTRY_SHORTCUT").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal: same-entry slot write short-circuit (VICTORY_METAL_SAME_ENTRY_SHORTCUT)");
        }
        mode
    })
}

/// What the full path is about to write to one title slot. Entries are
/// `[gpu_va, texture_view_id, metadata]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Write {
    pub(super) key: Option<[u32; 2]>,
    pub(super) old: [u64; 3],
    pub(super) entry: [u64; 3],
    pub(super) sampled_address: Option<u64>,
    pub(super) guest_range: Option<(u64, u64)>,
    pub(super) missing: bool,
    pub(super) provisional: bool,
    pub(super) denied: bool,
}

/// Why a slot takes the full path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Skip {
    /// The entry changes (or the slot was null): not a candidate.
    Changed,
    /// No record key, or a missing, provisional or denied resolution, or the
    /// slot is tracked as provisional, evicted or awaiting a texture retry.
    State,
    /// A pool range, or a guest/GPU range, alias address or texture record
    /// other than what the full path writes.
    Tables,
}

/// The key replacements that leave the side tables exactly as the full path does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub(super) key: [u32; 2],
    pub(super) guest_range: Option<(u64, u64)>,
    pub(super) gpu_range: Option<(u64, u64)>,
    pub(super) alias: Option<u64>,
    pub(super) texture: bool,
}

/// The side tables `finish_write_record` writes for a title slot.
pub(super) struct SideTables<'a, T> {
    pub(super) guest_slots: &'a mut GuestSlots,
    pub(super) gpu_slots: &'a mut GuestSlots,
    pub(super) pool_ranges: &'a PoolRanges,
    pub(super) provisional: &'a ProvisionalSlots,
    pub(super) provisional_tokens: &'a crate::fx::Map<u32, T>,
    pub(super) evicted_slots: &'a RetrySlots,
    pub(super) texture_retries: &'a TextureRetries,
    pub(super) aliases: &'a mut AliasSlots,
    pub(super) texture_keys: &'a mut SlotKeys,
}

const NULL: [u64; 3] = [0; 3];

fn is_texture(entry: [u64; 3]) -> bool {
    entry[0] == 0 && entry[1] != 0
}

/// Whether every side-table write of the full path for `write` at `index`
/// is either a no-op or a key replacement in place, and which.
///
/// The full path, for an unchanged non-null entry with a key and no
/// missing/provisional/denied resolution, does (`finish_write_record`):
/// - `provisional.update(None)`, `provisional_tokens.remove`: no-op when
///   the slot is in neither;
/// - `guest_slots.update(range.zip(key))`: a key replacement when the slot
///   holds that range (no-op without one);
/// - `pool_ranges.set(None)`: no-op when the slot has no pool range;
/// - `gpu_slots.update`: as `guest_slots`, with `(gpu_va, gpu_va + 1)`
///   for buffers and nothing otherwise;
/// - `evicted_slots.remove` (no retry: nothing is missing), and
///   `texture_retries.clear` (not denied): no-op when absent;
/// - `aliases.record(key, sampled_address)`: a key replacement when the
///   slot records that address (no-op without one);
/// - `texture_keys.rewrite(key, t, t)`: a key replacement for a texture
///   entry already recorded, nothing for another entry;
/// - `texture_cells.replace(id, id)`: no-op.
pub(super) fn check<T>(tables: &SideTables<'_, T>, index: u32, write: &Write) -> Result<Plan, Skip> {
    if write.old != write.entry || write.entry == NULL {
        return Err(Skip::Changed);
    }
    let Some(key) = write.key else { return Err(Skip::State) };
    if write.missing
        || write.provisional
        || write.denied
        || tables.provisional.contains(index)
        || tables.provisional_tokens.contains_key(&index)
        || tables.evicted_slots.contains(index)
        || tables.texture_retries.get(index).is_some()
    {
        return Err(Skip::State);
    }
    let gpu_range = (write.entry[0] != 0).then(|| (write.entry[0], write.entry[0].saturating_add(1)));
    let texture = is_texture(write.entry);
    if tables.pool_ranges.get(index).is_some()
        || tables.guest_slots.bounds(index) != write.guest_range
        || tables.gpu_slots.bounds(index) != gpu_range
        || tables.aliases.sampled_address(index) != write.sampled_address
        || (texture && tables.texture_keys.get(index).is_none())
    {
        return Err(Skip::Tables);
    }
    Ok(Plan { key, guest_range: write.guest_range, gpu_range, alias: write.sampled_address, texture })
}

/// Replaces the record key where the full path would rewrite it.
pub(super) fn apply<T>(tables: &mut SideTables<'_, T>, index: u32, plan: &Plan) {
    if let Some(range) = plan.guest_range {
        let ok = tables.guest_slots.replace_key(index, range, plan.key);
        debug_assert!(ok, "guest_slots range checked");
    }
    if let Some(range) = plan.gpu_range {
        let ok = tables.gpu_slots.replace_key(index, range, plan.key);
        debug_assert!(ok, "gpu_slots range checked");
    }
    if let Some(address) = plan.alias {
        let ok = tables.aliases.replace_key(index, address, plan.key);
        debug_assert!(ok, "alias address checked");
    }
    if plan.texture {
        let ok = tables.texture_keys.replace_key(index, plan.key);
        debug_assert!(ok, "texture record checked");
    }
}

/// The slot state the full path leaves for an eligible slot, from the
/// state before it: the planned keys, and the min-LOD clamp word it writes
/// (`None` without view tables).
pub(super) fn predict(before: &SlotSnapshot, plan: &Plan, min_lod_word: Option<u32>) -> SlotSnapshot {
    let mut expected = *before;
    if plan.guest_range.is_some() {
        expected.guest_key = Some(plan.key);
    }
    if plan.gpu_range.is_some() {
        expected.gpu_key = Some(plan.key);
    }
    if let Some(address) = plan.alias {
        expected.alias = Some((address, plan.key));
    }
    if plan.texture {
        expected.texture_key = Some(plan.key);
    }
    if let Some(word) = min_lod_word {
        expected.table_min_lod_word = word;
    }
    expected
}

const HITS: usize = 0;
const MISMATCH: usize = 1;
const SKIP_CHANGED: usize = 2;
const SKIP_STATE: usize = 3;
const SKIP_TABLES: usize = 4;
const FLUSH_AT: u64 = 4096;

thread_local! {
    static COUNTS: Cell<[u64; 5]> = const { Cell::new([0; 5]) };
}

fn bump(at: usize) {
    COUNTS.with(|cell| {
        let mut counts = cell.get();
        counts[at] += 1;
        cell.set(counts);
        if counts.iter().sum::<u64>() >= FLUSH_AT {
            flush();
        }
    });
}

pub(super) fn note_hit() {
    bump(HITS);
}

pub(super) fn note_skip(skip: Skip) {
    bump(match skip {
        Skip::Changed => SKIP_CHANGED,
        Skip::State => SKIP_STATE,
        Skip::Tables => SKIP_TABLES,
    });
}

/// Counts a shadow comparison; logs the first 8 mismatches with their fields.
pub(super) fn note_shadow(index: u32, expected: &SlotSnapshot, actual: &SlotSnapshot) {
    bump(HITS);
    if expected == actual {
        return;
    }
    bump(MISMATCH);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        let diff = expected.diff_fields(actual);
        tracing::warn!(slot = index, ?diff, ?expected, ?actual,
            "same-entry shortcut shadow: full path left other state (VICTORY_METAL_SAME_ENTRY_SHORTCUT)");
    }
}

static TOTALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static FLUSHES: AtomicU64 = AtomicU64::new(0);
const SUMMARY_EVERY: u64 = 1024;

/// Adds this thread's counts to the process totals; every
/// `SUMMARY_EVERY` calls with the mode not `off`, logs the totals.
pub(super) fn flush() {
    if mode() == Mode::Off {
        return;
    }
    let counts = COUNTS.with(|cell| cell.replace([0; 5]));
    for (total, count) in TOTALS.iter().zip(counts) {
        if count != 0 {
            total.fetch_add(count, Ordering::Relaxed);
        }
    }
    if (FLUSHES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(SUMMARY_EVERY) {
        let total = |at: usize| TOTALS[at].load(Ordering::Relaxed);
        tracing::info!(
            hits = total(HITS),
            skips_changed = total(SKIP_CHANGED),
            skips_state = total(SKIP_STATE),
            skips_tables = total(SKIP_TABLES),
            mismatch = total(MISMATCH),
            "same-entry shortcut totals (VICTORY_METAL_SAME_ENTRY_SHORTCUT)"
        );
    }
}

#[cfg(test)]
mod tests;
