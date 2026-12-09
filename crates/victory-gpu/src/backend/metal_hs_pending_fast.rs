//! W12-167 `VICTORY_METAL_HS_PENDING_FAST` (off by default; `1`, `shadow`):
//! the boundary's pending drain (`hs_pending`) takes the answers title
//! threads prepared for live *table* records of pool alias buffer views
//! (`VICTORY_METAL_CBV_WRITE_THROUGH=1`, W12-58), as it already takes them
//! for constant records (W12-39).
//!
//! Without it, a pending table record of a pool buffer view goes the
//! general path: the views lock, a `View` clone, the view-same guard (pool
//! guards are excluded: `vs_miss_pool_excl`), `encode_slot_indexed` and the
//! full side-table bookkeeping. With it, a ready answer costs a cell read and
//! the checks the deferred pure pass makes before taking the same answer
//! (`prepared_answer` / `cbv_wt::judge`): the record key the slot holds now,
//! no pool section began retiring since it resolved, and the range's
//! `SlotMemory::for_pool_range` unchanged; plus, because table records can
//! die, the key live now. It is then written by `pure_write` and published
//! with its Pool stamp exactly as a taken constant answer is.
//!
//! - unset, `0`, anything else: off; the drain takes constant records only,
//!   nothing else is read (one relaxed load per pending slot).
//! - `1`: table answers taken as above.
//! - `shadow`: nothing taken; every answer `1` would take is resolved again
//!   by the pass's own `pure_resolve` and compared (entry, pool range, pool
//!   memory, view table, sampled address); the slot then goes the general
//!   path as with the lever off. `shadow_mismatch` must stay 0 (a WARN
//!   names the first ones whatever the log level).
//!
//! Telemetry: `[vm-hs-pending-fast]` on the present line.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Shadow,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1" | "on") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// `VICTORY_METAL_HS_PENDING_FAST`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::On,
        3 => Mode::Shadow,
        _ => {
            let mode = parse(std::env::var("VICTORY_METAL_HS_PENDING_FAST").ok().as_deref());
            MODE.store(match mode { Mode::Off => 1, Mode::On => 2, Mode::Shadow => 3 }, Ordering::Relaxed);
            match mode {
                Mode::Off => {}
                Mode::On => tracing::info!(
                    "Metal: the pending drain takes prepared table buffer view answers (VICTORY_METAL_HS_PENDING_FAST=1)"),
                Mode::Shadow => tracing::info!(
                    "Metal: prepared table buffer view answers compared at the pending drain, none taken (VICTORY_METAL_HS_PENDING_FAST=shadow)"),
            }
            mode
        }
    }
}

/// What the pending drain does with a slot's record before looking for an
/// answer (`cbv_wt_pending`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Not looked up: the general path writes the slot.
    General,
    /// Looked up, taken when ready (constant records, and table records with `1`).
    Take,
    /// Looked up and compared, never taken (`shadow`, table records).
    Compare,
}

/// The route of a pending slot holding record `key` facts: `constant`
/// (`record_is_constant`), `table` (`record_is_table`), `live`
/// (`record_is_live`, read only for table records). A constant record is
/// always live; a dead or non-table record is the general path's.
pub(crate) fn route(mode: Mode, constant: bool, table: bool, live: impl FnOnce() -> bool) -> Route {
    if constant {
        return Route::Take;
    }
    if mode == Mode::Off || !table || !live() {
        return Route::General;
    }
    if mode == Mode::On { Route::Take } else { Route::Compare }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Count {
    /// Table records looked up at the drain.
    Looked,
    /// Of those, answers ready.
    Ready,
    /// Taken (`1`).
    Taken,
    /// Compared (`shadow`), and differing (must be 0).
    Compared,
    Mismatch,
    /// Table records left to the general path because the key was dead.
    Dead,
}

const COUNTS: usize = 6;
const NAMES: [&str; COUNTS] = ["looked", "ready", "taken", "compared", "shadow_mismatch", "dead"];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 {
        COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// The first shadow mismatches, as a WARN (shown with INFO off).
pub(crate) fn mismatch(slot: u32, key: [u32; 2], prepared: &dyn std::fmt::Debug, own: &dyn std::fmt::Debug) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    count(Count::Mismatch, 1);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(slot, ?key, ?prepared, ?own,
            "Metal: hs_pending fast shadow mismatch: a prepared table answer differs from the pass's own (VICTORY_METAL_HS_PENDING_FAST)");
    }
}

fn fields(counts: [u64; COUNTS]) -> String {
    NAMES.iter().zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}

/// The present line, when anything was counted since the last one.
pub(crate) fn log_present(frame: u64) {
    let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    if counts.iter().all(|&n| n == 0) { return; }
    tracing::info!("[vm-hs-pending-fast] frame={frame} {}", fields(counts));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_asked() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("true")), Mode::Off);
        assert_eq!(parse(Some("2")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some(" on ")), Mode::On);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
        assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
    }

    /// Every (mode, constant, table, live) the drain can meet.
    #[test]
    fn routes_are_the_base_off_and_take_table_records_only_live_and_on() {
        for mode in [Mode::Off, Mode::On, Mode::Shadow] {
            for constant in [false, true] {
                for table in [false, true] {
                    for live in [false, true] {
                        let mut asked = false;
                        let got = route(mode, constant, table, || { asked = true; live });
                        let want = if constant {
                            Route::Take
                        } else if mode == Mode::Off || !table || !live {
                            Route::General
                        } else if mode == Mode::On {
                            Route::Take
                        } else {
                            Route::Compare
                        };
                        assert_eq!(got, want, "{mode:?} constant={constant} table={table} live={live}");
                        // Off reads nothing past the constant test (the base's cost).
                        if mode == Mode::Off || constant || !table {
                            assert!(!asked, "{mode:?} constant={constant} table={table}");
                        }
                        // Shadow never takes a table record.
                        if mode == Mode::Shadow && !constant {
                            assert_ne!(got, Route::Take);
                        }
                    }
                }
            }
        }
    }

    /// Devbox model of the drain's per-slot work for a pending pool table
    /// buffer view (`VICTORY_HSPF_BENCH=1`, release; skipped otherwise).
    /// The side tables, stamp, prepared cell, `judge` and `SlotMemory` are
    /// the backend's own types; the views lock, buffer facts, title memory
    /// registry and pool section lookups are modelled by a mutex, maps and
    /// B-trees of the same shape (the real ones are Windows-only). Off: the
    /// general path (view read + clone, facts twice, view-same miss, encode
    /// lookups, full bookkeeping, view-same record). `1`: liveness, cell
    /// read, `judge`, and the pure pass's write with its Pool stamp.
    #[test]
    fn bench_pending_table_answers() {
        use std::collections::{BTreeMap, HashMap};
        use std::hint::black_box;
        use std::sync::atomic::AtomicU32;
        use std::sync::{Mutex, RwLock};
        use std::time::Instant;

        use crate::backend::metal_alias_slots::AliasSlots;
        use crate::backend::metal_memory::{ViewTables, Words};
        use crate::backend::metal_pure_slots::{PoolRanges, SlotBits};
        use crate::backend::metal_record_prep2::{PrepCell, Prepared};
        use crate::backend::metal_retire::GuestSlots;
        use crate::backend::metal_tex_evict::SlotKeys;
        use crate::backend::metal_view_same::{HeapViewSame, SlotViewEntry, ViewGuard};
        use crate::descriptor::{SlotMemory, SlotStamp, View};

        if std::env::var_os("VICTORY_HSPF_BENCH").is_none_or(|v| v != "1") {
            return;
        }
        const HEAP: u32 = 65_536;
        const VIEWS: usize = 200_000;
        // Pending pool table slots per frame (W12-130 census p50 `vs_miss_pool_excl` 445-453).
        let per_frame: usize = std::env::var("VICTORY_HSPF_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(453);
        let frames: usize = std::env::var("VICTORY_HSPF_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(301);
        const POOL: u64 = 0x10_0000_0000;

        struct Heap {
            entries: Vec<[u64; 3]>,
            stamps: Vec<SlotStamp>,
            guest: GuestSlots,
            gpu: GuestSlots,
            pool: PoolRanges,
            pool_marked: SlotBits,
            tables: ViewTables,
            aliases: AliasSlots,
            texture_keys: SlotKeys,
            view_same: HeapViewSame,
            cells: Vec<PrepCell>,
        }
        let new_heap = || Heap {
            entries: vec![[0; 3]; HEAP as usize],
            stamps: (0..HEAP).map(|_| SlotStamp::default()).collect(),
            guest: GuestSlots::new(),
            gpu: GuestSlots::new(),
            pool: PoolRanges::default(),
            pool_marked: SlotBits::default(),
            tables: ViewTables::new(Words::owned(ViewTables::bytes(HEAP) / 4), HEAP),
            aliases: AliasSlots::default(),
            texture_keys: SlotKeys::default(),
            view_same: HeapViewSame::default(),
            cells: (0..HEAP).map(|_| PrepCell::default()).collect(),
        };
        // Views table: resource and generation (`descriptor::VIEWS` model).
        let views: Mutex<Vec<(View, u32)>> = Mutex::new((0..VIEWS).map(|i| (View::Shader(0x7000_0000 + i * 64, Some([i as u32; 10])), 1)).collect());
        let live: Vec<AtomicU32> = (0..VIEWS).map(|_| AtomicU32::new(1)).collect();
        // Buffer resources: data pointer and width (`resource::buffer_bytes` model).
        let buffers: HashMap<usize, (usize, u64)> = (0..VIEWS).map(|i| (0x7000_0000 + i * 64, (0x2_0000_0000 + i * 4096, 4096))).collect();
        // Title memory registry (alias pages) and pool sections.
        let registry: RwLock<BTreeMap<u64, (u64, u64)>> = RwLock::new((0..4096u64).map(|i| (0x2_0000_0000 + i * (1 << 20), (0x2_0000_0000 + (i + 1) * (1 << 20), POOL + i * (1 << 20)))).collect());
        let sections: BTreeMap<u64, u64> = (0..256u64).map(|i| (POOL + i * (16 << 20), POOL + (i + 1) * (16 << 20))).collect();
        let retires = AtomicU64::new(3);

        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
        // Pending slots are a set per heap (`DirtyCells`): distinct indices.
        let mut slots_of = |frame: usize| -> Vec<(u32, usize)> {
            let mut seen = std::collections::HashSet::new();
            let mut slots = Vec::with_capacity(per_frame);
            while slots.len() < per_frame {
                let index = (next() % u64::from(HEAP)) as u32;
                if seen.insert(index) { slots.push((index, (next() as usize).wrapping_add(frame) % VIEWS)); }
            }
            slots
        };

        let resolve = |view_i: usize| -> (u64, u64, u64) {
            let data = buffers.get(&(0x7000_0000 + view_i * 64)).copied().unwrap();
            let reg = registry.read().unwrap();
            let (&start, &(end, alias)) = reg.range(..=data.0 as u64).next_back().unwrap();
            let alias = if (data.0 as u64) < end { alias + (data.0 as u64 - start) } else { 0 };
            let section = sections.range(..=alias).next_back().map(|(&s, &e)| (s, e));
            (alias, data.1, section.map_or(0, |(s, _)| s))
        };

        // Off: the general path.
        let base = |heap: &mut Heap, slots: &[(u32, usize)], generation: u32| {
            let mut encoded: HashMap<[u32; 2], [u64; 3]> = HashMap::new();
            for &(index, view_i) in slots {
                let key = [view_i as u32, generation];
                // record.resolve(): the views lock, a View clone; facts.
                let view = {
                    let views = views.lock().unwrap();
                    let (view, current) = &views[view_i];
                    (*current == live[view_i].load(Ordering::Acquire)).then(|| view.clone())
                };
                let view = black_box(view.unwrap());
                let facts = buffers.get(&(0x7000_0000 + view_i * 64)).copied();
                // View same: a pool guard is excluded.
                black_box(heap.view_same.get(index));
                // PreGuard::capture: buffer facts again.
                black_box(buffers.get(&(0x7000_0000 + view_i * 64)));
                black_box(encoded.get(&key));
                // encode_slot_indexed: alias page, section, slot memory.
                let (alias, bytes, _section) = resolve(view_i);
                let memory = SlotMemory::for_range(alias, bytes);
                let entry = [alias, 0, bytes];
                // finish_write_record bookkeeping.
                heap.stamps[index as usize].invalidate();
                heap.guest.update(index, Some(((alias, alias + bytes), key)));
                heap.pool.set(index, None);
                heap.gpu.update(index, Some(((alias, alias + 1), key)));
                heap.tables.set_if_changed(index, alias, 16);
                heap.tables.set_min_lod(index, 0.0);
                heap.aliases.record(index, Some(key), None);
                heap.texture_keys.rewrite(index, Some(key), false, false);
                if heap.entries[index as usize] != entry { heap.entries[index as usize] = entry; }
                // record_view_same_slot.
                heap.view_same.set(index, SlotViewEntry {
                    key, view, entry, table_as: (alias, 16), sampled_address: None, guest_range: Some((alias, alias + bytes)),
                    guard: ViewGuard::Buffer { check_at: alias, check_len: bytes, memory, resource_buf: facts.map(|(d, w)| (0, d, w)), is_pool: true },
                });
                encoded.insert(key, entry);
            }
        };
        // Title threads prepare (not timed: off the submit thread).
        let prepare = |heap: &mut Heap, slots: &[(u32, usize)], generation: u32| {
            for &(index, view_i) in slots {
                let (alias, bytes, _) = resolve(view_i);
                heap.cells[index as usize].write(&Prepared {
                    key: [view_i as u32, generation], entry: [alias, 0, bytes], va: alias, bytes,
                    pool_memory: SlotMemory::for_pool_range(alias, bytes), retires: retires.load(Ordering::Acquire),
                    table: (alias, 16), sampled: None,
                });
            }
        };
        // `1`: live, cell read, judge, pure_write + Pool stamp.
        let fast = |heap: &mut Heap, slots: &[(u32, usize)], generation: u32| {
            for &(index, view_i) in slots {
                let key = [view_i as u32, generation];
                if live[view_i].load(Ordering::Acquire) == 0 { continue; }
                let (answer, _) = crate::backend::metal_cbv_wt::judge(Some(heap.cells[index as usize].read(key)),
                    retires.load(Ordering::Acquire), SlotMemory::for_pool_range);
                let answer = answer.unwrap();
                if heap.guest.key(index).is_some() { heap.guest.update(index, None); }
                heap.pool.set(index, Some(((answer.va, answer.va + answer.bytes), key)));
                if heap.gpu.key(index).is_some() { heap.gpu.update(index, None); }
                heap.pool_marked.set(index);
                heap.tables.set_if_changed(index, answer.table.0, answer.table.1);
                heap.tables.set_min_lod_if_changed(index, 0.0);
                heap.aliases.record(index, Some(key), None);
                heap.texture_keys.rewrite(index, Some(key), false, false);
                if heap.entries[index as usize] != answer.entry { heap.entries[index as usize] = answer.entry; }
                heap.stamps[index as usize].publish(key, 1, Some(answer.pool_memory));
            }
        };

        let (mut heap_base, mut heap_fast) = (new_heap(), new_heap());
        let (mut t_base, mut t_fast) = (Vec::new(), Vec::new());
        for frame in 0..frames {
            let slots = slots_of(frame);
            let generation = 2 + frame as u32;
            prepare(&mut heap_fast, &slots, generation);
            // Interleaved, alternating which goes first.
            let mut run = |which: bool| {
                let started = Instant::now();
                if which { fast(&mut heap_fast, &slots, generation) } else { base(&mut heap_base, &slots, generation) }
                started.elapsed().as_nanos() as f64 / 1000.0
            };
            let (a, b) = if frame % 2 == 0 { let a = run(false); (a, run(true)) } else { let b = run(true); (run(false), b) };
            if frame >= 20 { t_base.push(a); t_fast.push(b); }
        }
        let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
        let (mb, mf) = (median(&mut t_base), median(&mut t_fast));
        println!("hspf_bench slots/frame={per_frame} frames={} base_us={mb:.1} fast_us={mf:.1} ratio={:.2}x saved_us={:.1} per_slot_base_ns={:.0} per_slot_fast_ns={:.0}",
            t_base.len(), mb / mf, mb - mf, mb * 1000.0 / per_frame as f64, mf * 1000.0 / per_frame as f64);
    }

    #[test]
    fn counts_are_named_once_each() {
        let names: std::collections::HashSet<_> = NAMES.into_iter().collect();
        assert_eq!(names.len(), COUNTS);
        assert_eq!(Count::Dead as usize + 1, COUNTS);
        assert_eq!(fields([1, 2, 3, 4, 0, 5]), "looked=1 ready=2 taken=3 compared=4 shadow_mismatch=0 dead=5");
    }
}
