//! `VICTORY_METAL_EVICTED_FAST` (off by default; on Series S
//! without native RT unset means `2`, see [`mode_for`]): a provisional slot whose
//! texture only waits for its title memory to be mapped is parked, so the
//! boundary's evicted and provisional pass (`hs_evicted_us`) does not check
//! it again at every `heap_epoch` move.
//!
//! W12-159 census (M3 Max, Wave 12.4b, 3D frames): `hs_evicted_us` is
//! 1.6 ms per frame with `hs_evicted_cells` 0.01 and `hs_provisional_cells`
//! 0.05. The evicted and texture-retry lists are empty (O(1) already); the
//! time is the full check (`TextureUploads::provisional_unchanged`) of
//! ~1,430 provisional tokens a frame (`hs_prov_skip`), 1,346 of them null
//! (`hs_prov_skip_null`): each queues its texture again, takes the title
//! mapping gate, probes the hole and locks the content, to keep the slot
//! as it was. `VICTORY_METAL_PROVISIONAL_INDEX` parks a kept slot only on
//! a quiet texture and refuses one with a hole (`Refusal::MipHole`): the
//! event that fills it, title memory mapped, is no texture change.
//!
//! With the switch a slot whose only refusal is the hole is parked under
//! its texture, as the index parks it, and under a [`HoleKey`]: the
//! range from the texture's memory to the end of what its staging needs,
//! with that range's mapping epoch (`watch::overlap_epoch`) and the
//! reservation tables' generation (`host_pages::generation`), both read
//! before the readable extent. It parks only when
//! - the extent ends short of what is needed, at an address in an xmem
//!   host-mapped reservation (`host_pages::find`). There the one change
//!   that makes a page readable, xmem's `host_map` (`set_mapped`), runs
//!   under `changing_views`, whose drop notes the range before the mapping
//!   gate opens: the epoch of every range over that page moves. Elsewhere a
//!   commit through `kernel.rs` or Win32 moves no epoch: never parked
//!   ([`Refusal::Untracked`]). A reservation released (and its range
//!   committed through `kernel.rs`) moves the generation;
//! - a staging of that extent would queue nothing: its finest readable
//!   level is no finer than the one published, it is not kept refreshing,
//!   and (in mode `1`) the texture is not dirty — or (in mode `2`) no
//!   subresource at `mip >= first` needs upload ([`dirty_hole_stages_nothing`]).
//!   Pages before the extent's end are readable already; it grows only when
//!   that page is mapped. A smaller extent stages no finer level.
//!
//! Everything else the full check reads is the texture's, woken as the
//! index wakes it (`TextureWake`), `keep_refreshing` included.
//!
//! At every boundary [`HoleWatch::due`] reads the mapping changes
//! (`watch::epoch_changes`, `None` while one is under way) and the tables'
//! generation: equal to what the last look read, no epoch moved since and
//! the pass is O(1). Otherwise every slot parked on a hole whose key no
//! longer holds is put back, due at the next move as a woken slot is.
//!
//! - unset, `0`: as before.
//! - `shadow`: nothing more is parked; the slots `1` would park (and the
//!   index's, when off) are noted and woken alike, and the full check of
//!   one still noted must keep it (`skipped`; `mismatch` otherwise, WARN on
//!   the first 8, must stay 0).
//! - `1`: parked.
//! - `2` (`DirtyHoles`): as `1`, and also parks a dirty texture with a hole
//!   when every dirty or uninitialized subresource lies finer than the
//!   readable mip boundary (`dirty_hole_stages_nothing`).
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
    /// E5-b (`VICTORY_METAL_EVICTED_FAST=2`): as `On`, and also parks a dirty
    /// texture with a hole when every dirty/uninitialized subresource lies
    /// finer than the readable mip boundary (staging would build an empty plan).
    DirtyHoles,
}

impl Mode {
    pub(crate) fn parks(self) -> bool {
        matches!(self, Self::On | Self::DirtyHoles)
    }

    pub(crate) fn allows_dirty_hole(self) -> bool {
        self == Self::DirtyHoles
    }
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("shadow") => Mode::Shadow,
        Some("1" | "on") => Mode::On,
        Some("2") => Mode::DirtyHoles,
        _ => Mode::Off,
    }
}

/// Resolves `VICTORY_METAL_EVICTED_FAST` for `(console, rt)`: unset (or empty)
/// defaults to [`Mode::DirtyHoles`] (mode `2`, E5-b) on Series S
/// (`VICTORY_CONSOLE=series-s`) without native ray tracing (`VICTORY_RT != native`),
/// while any explicit value keeps priority and Series X or native RT stay
/// [`Mode::Off`] by default.
pub(crate) fn mode_for(
    value: Option<&str>,
    console: crate::console::Console,
    rt: crate::rt::Mode,
) -> Mode {
    let trimmed = value.map(str::trim).filter(|v| !v.is_empty());
    match trimmed {
        Some(v) => parse(Some(v)),
        None if super::metal_async_queue::series_default(None, console, rt) => Mode::DirtyHoles,
        None => Mode::Off,
    }
}

/// Read once per process.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_for(
            std::env::var("VICTORY_METAL_EVICTED_FAST").ok().as_deref(),
            crate::console::current(),
            crate::rt::mode(),
        );
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal: provisional slots waiting for mapped title memory parked (VICTORY_METAL_EVICTED_FAST)");
            super::metal_lever_telemetry::activate(super::metal_lever_telemetry::Lever::EvictedFast);
        }
        mode
    })
}

/// E5-b (`VICTORY_METAL_EVICTED_FAST=2`): whether a dirty texture whose
/// finest readable mip is `first` (with `published_first` already published)
/// would build an empty upload plan — no readable mip finer than what is
/// already published, and no subresource at `mip >= first` needing upload.
#[cfg(any(windows, test))]
pub(super) fn dirty_hole_stages_nothing(
    validity: &super::metal_texture_content::Validity,
    first: u32,
    published_first: u32,
    mips: u32,
    slices: u32,
) -> bool {
    first >= published_first && !validity.any_upload(first, mips, slices, false)
}

/// What a slot parked on a hole waits for: `[memory, memory + len)`, its
/// mapping epoch `epoch` and the tables' generation `tables`, read before
/// the extent that ends in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HoleKey {
    pub(crate) memory: usize,
    pub(crate) len: usize,
    pub(crate) epoch: u64,
    pub(crate) tables: u64,
}

impl HoleKey {
    /// Whether nothing that could map the hole moved: the tables as they
    /// were, and `epoch_now` of the range as read.
    pub(crate) fn holds(&self, tables: u64, epoch_now: impl Fn(usize, usize) -> u64) -> bool {
        self.tables == tables && epoch_now(self.memory, self.len) == self.epoch
    }
}

/// Why a slot refused only for its hole was not parked on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Its levels read whole now: the full check stages them next time.
    Readable,
    /// The extent ends outside a host-mapped reservation (or no table
    /// answered the same throughout).
    Untracked,
    /// A staging of the extent would queue levels (finer than published,
    /// dirty or kept refreshing).
    WouldStage,
}

/// The [`HoleKey`] to park a slot under, given its texture's `memory` and
/// the bytes its staging needs (`needed`, more than 0), with the reads as
/// closures: `tables` (the reservation tables' generation), `epoch` (a
/// range's mapping epoch), `extent` (how far readable memory runs from an
/// address, at most a length), `tracked` (whether an address lies in a
/// host-mapped reservation) and `stages_nothing` (whether a staging of an
/// extent queues nothing). The generation and the epoch are read before
/// the extent; the generation again after the reservation is looked up.
pub(crate) fn hole_key(memory: usize, needed: usize, tables: impl Fn() -> u64, epoch: impl FnOnce(usize, usize) -> u64,
    extent: impl FnOnce(usize, usize) -> usize, tracked: impl FnOnce(usize) -> bool,
    stages_nothing: impl FnOnce(usize) -> bool) -> Result<HoleKey, Refusal> {
    let generation = tables();
    let epoch = epoch(memory, needed);
    let readable = extent(memory, needed);
    if readable >= needed { return Err(Refusal::Readable); }
    if !tracked(memory + readable) || tables() != generation { return Err(Refusal::Untracked); }
    if !stages_nothing(readable) { return Err(Refusal::WouldStage); }
    Ok(HoleKey { memory, len: needed, epoch, tables: generation })
}

/// The mapping changes and tables' generation the last look at the slots
/// parked on holes read before it looked.
#[derive(Debug, Default)]
pub(crate) struct HoleWatch {
    seen: Option<(u64, u64)>,
}

impl HoleWatch {
    /// At a boundary, with `changes` (`watch::epoch_changes`) and `tables`
    /// read now, before any slot of this boundary is checked or parked:
    /// whether the slots parked on holes must be looked at. False only when
    /// both equal what the last look read before it looked: no epoch moved
    /// and no table came or went since, so every key that held then holds.
    /// True takes these as the new reads: the caller looks at every heap.
    pub(crate) fn due(&mut self, changes: Option<u64>, tables: u64) -> bool {
        let now = changes.map(|changes| (changes, tables));
        if now.is_some() && now == self.seen { return false; }
        self.seen = now;
        true
    }
}

static WATCH: Mutex<HoleWatch> = Mutex::new(HoleWatch { seen: None });

/// [`HoleWatch::due`] on the backend's one watch (taken under the heaps lock).
pub(crate) fn due(changes: Option<u64>, tables: u64) -> bool {
    WATCH.lock().unwrap_or_else(std::sync::PoisonError::into_inner).due(changes, tables)
}

/// Counts a refusal of the hole park.
pub(crate) fn note_refusal(why: Refusal) {
    use super::metal_lever_telemetry::{Count, add};
    add(match why {
        Refusal::Readable => Count::EfRefusedReadable,
        Refusal::Untracked => Count::EfRefusedUntracked,
        Refusal::WouldStage => Count::EfRefusedWouldStage,
    }, 1);
}

/// `shadow`: the full check of a slot `1` would have left parked kept it
/// (`kept`), or did not: a slot `1` would have missed.
pub(crate) fn note_shadow(kept: bool, slot: u32, key: [u32; 2]) {
    use super::metal_lever_telemetry::{Count, add};
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);
    if kept {
        add(Count::EfShadowSkipped, 1);
        return;
    }
    add(Count::EfShadowMismatch, 1);
    if MISMATCHES.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(slot, ?key, "Metal: VICTORY_METAL_EVICTED_FAST=shadow: a slot it would have kept parked was made again");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn the_switch_parses_off_shadow_and_on() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("yes")), Mode::Off);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
        assert_eq!(parse(Some(" 1 ")), Mode::On);
        assert_eq!(parse(Some("on")), Mode::On);
        assert_eq!(parse(Some("2")), Mode::DirtyHoles);
        assert_eq!(parse(Some(" 2 ")), Mode::DirtyHoles);
        assert!(!Mode::Off.parks() && !Mode::Shadow.parks());
        assert!(Mode::On.parks() && !Mode::On.allows_dirty_hole());
        assert!(Mode::DirtyHoles.parks() && Mode::DirtyHoles.allows_dirty_hole());
    }

    #[test]
    fn evicted_fast_defaults_dirty_holes_for_series_s_non_native_only() {
        use crate::console::Console::{SeriesS, SeriesX};
        use crate::rt::Mode::{Log, Native, Off};

        assert_eq!(mode_for(None, SeriesS, Off), Mode::DirtyHoles);
        assert_eq!(mode_for(None, SeriesS, Log), Mode::DirtyHoles);
        assert_eq!(mode_for(Some("  "), SeriesS, Off), Mode::DirtyHoles);
        assert_eq!(mode_for(None, SeriesS, Native), Mode::Off);
        assert_eq!(mode_for(None, SeriesX, Off), Mode::Off);
        assert_eq!(mode_for(None, SeriesX, Log), Mode::Off);
        assert_eq!(mode_for(None, SeriesX, Native), Mode::Off);
        assert_eq!(mode_for(Some("0"), SeriesS, Off), Mode::Off);
        assert_eq!(mode_for(Some("off"), SeriesS, Off), Mode::Off);
        assert_eq!(mode_for(Some("shadow"), SeriesS, Off), Mode::Shadow);
        assert_eq!(mode_for(Some("1"), SeriesS, Off), Mode::On);
        assert_eq!(mode_for(Some("2"), SeriesX, Native), Mode::DirtyHoles);
        assert_eq!(mode_for(Some("2"), SeriesS, Native), Mode::DirtyHoles);
    }

    /// E5-b (`VICTORY_METAL_EVICTED_FAST=2`):
    /// - `dirty_hole_stages_nothing` rejects `first < published_first` and any
    ///   dirty/uninitialized subresource at `mip >= first` (including non-zero slices);
    /// - a dirty texture whose dirty subresources all lie finer than the
    ///   readable mip boundary parks on its hole;
    /// - a title write via `ChangeCounted::watched` + `lock_mut` into the
    ///   readable part wakes the parked slot automatically (without manual
    ///   `wake.changed()`) and causes `hole_key` + `dirty_hole_stages_nothing`
    ///   to refuse re-parking with `WouldStage`;
    /// - a range epoch move wakes it;
    /// - a commit outside xmem (`tracked == false`) refuses with `Untracked`.
    #[test]
    fn dirty_hole_parks_wakes_on_readable_write_or_epoch_and_refuses_untracked() {
        use super::super::metal_provisional::{
            ChangeCounted, ProvisionalSlots, Refusal as ProvRefusal, TextureFacts, TextureWake,
            WakeQueue, only_the_hole, only_the_hole_or_dirty, park_or_refusal, refusal,
        };
        use super::super::metal_texture_content::Validity;
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

        // 5 mips, 2 slices; mips 0..2 are unreadable (finer than readable first = 2).
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 2,
            mips: 5,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        let mut validity = Validity::new(&layout, 2);
        // Publish mips 2..5 across both slices as initialized & clean.
        for slice in 0..2 {
            for mip in 2..5 {
                validity.uploaded(mip, slice, 1);
            }
        }
        // Title writes only into mip 0, slice 0 (unreadable, < first = 2).
        let mip0 = validity.sub_range(0, 0).unwrap();
        assert!(validity.written(mip0.start..mip0.start + 16));
        assert!(validity.dirty_from(0));

        // Direct checks of the production predicate `dirty_hole_stages_nothing`:
        assert!(
            dirty_hole_stages_nothing(&validity, 2, 2, 5, 2),
            "first == published_first with only unreadable mip 0 dirty stages nothing"
        );
        assert!(
            !dirty_hole_stages_nothing(&validity, 1, 2, 5, 2),
            "first < published_first would stage a finer mip"
        );
        // Even when mip 1 is already clean in `validity` (`any_upload(1, ..) == false`),
        // `first < published_first` must still return false so the finer mip is published.
        let mut clean_finer = Validity::new(&layout, 2);
        for slice in 0..2 {
            for mip in 1..5 {
                clean_finer.uploaded(mip, slice, 1);
            }
        }
        assert!(!clean_finer.any_upload(1, 5, 2, false));
        assert!(
            !dirty_hole_stages_nothing(&clean_finer, 1, 2, 5, 2),
            "clean mip finer than published_first must still fail first >= published_first"
        );
        // Dirtying slice 1 at mip 2 must be detected when slices == 2.
        let mip2_s1 = validity.sub_range(2, 1).unwrap();
        assert!(validity.written(mip2_s1.start..mip2_s1.start + 16));
        assert!(
            !dirty_hole_stages_nothing(&validity, 2, 2, 5, 2),
            "dirty slice 1 at readable mip 2 must not stage nothing"
        );
        validity.uploaded(2, 1, 2);
        assert!(dirty_hole_stages_nothing(&validity, 2, 2, 5, 2));

        let woken = std::sync::Arc::new(WakeQueue::default());
        let wake = TextureWake::new_watching(&woken);
        let content = ChangeCounted::watched(validity, &wake);
        let published_first = 2u32;

        let read_facts = || {
            content.quiet_read(|changes| TextureFacts {
                changes,
                evicted: false,
                dirty: true,
                remap_kept: false,
                fully_uploaded: false,
                mip_hole: true,
                requested_mip: 0,
                alloc_first_mip: 0,
            })
        };
        let (observed, facts) = read_facts().expect("quiet read when no writer active");
        assert_eq!(refusal(observed, published_first, facts), Some(ProvRefusal::Dirty));
        assert!(!only_the_hole(observed, published_first, facts), "EVICTED_FAST=1 refuses dirty+hole");
        assert!(only_the_hole_or_dirty(observed, published_first, facts), "EVICTED_FAST=2 admits dirty+hole");

        // 1. Arm `wake` via `park_or_refusal`, then park on the hole using the production check.
        assert_eq!(
            park_or_refusal(&wake, || refusal(observed, published_first, facts)),
            Err(ProvRefusal::Dirty)
        );
        let stages_nothing = |_readable: usize| {
            let guard = content.lock().unwrap();
            dirty_hole_stages_nothing(&guard, 2, published_first, 5, 2)
        };
        let key = hole_key(0x2000, 5568, || 3, |_, _| 9, |_, _| 5120, |_| true, &stages_nothing)
            .expect("dirty texture with only unreadable dirty mips must park on its hole");

        let mut slots = ProvisionalSlots::default();
        slots.park_hole(7, [1, 2], wake.id(), 10, key);
        assert!(slots.take_stale(11).is_none(), "parked slot is skipped at epoch moves");
        assert!(woken.take().is_empty(), "no wake before a content mutation");

        // 2. Title write into the readable part (mip 2) through `ChangeCounted::lock_mut`
        //    automatically wakes `wake` and causes `hole_key` to refuse with `WouldStage`.
        {
            let mut guard = content.lock_mut().unwrap();
            let mip2 = guard.sub_range(2, 0).unwrap();
            assert!(guard.written(mip2.start..mip2.start + 16));
        }
        let woke_ids = woken.take();
        assert_eq!(slots.wake(&woke_ids), 1, "lock_mut write into readable part wakes the parked slot");
        assert!(slots.take_stale(12).is_some());
        assert_eq!(
            hole_key(0x2000, 5568, || 3, |_, _| 9, |_, _| 5120, |_| true, &stages_nothing),
            Err(Refusal::WouldStage),
            "dirty readable mip must refuse hole parking"
        );

        // 3. Re-clean mip 2 via `lock_mut`, re-arm and park again, and verify range epoch move wakes it.
        {
            let mut guard = content.lock_mut().unwrap();
            guard.uploaded(2, 0, 2);
        }
        let _ = woken.take();
        assert!(stages_nothing(5120));
        let (observed2, facts2) = read_facts().unwrap();
        assert_eq!(
            park_or_refusal(&wake, || refusal(observed2, published_first, facts2)),
            Err(ProvRefusal::Dirty)
        );
        slots.park_hole(7, [1, 2], wake.id(), 12, key);
        assert_eq!(slots.wake_holes(|k| k.holds(3, |_, _| 9)), (0, 0));
        assert_eq!(slots.wake_holes(|k| k.holds(3, |_, _| 10)), (1, 0), "epoch move wakes hole-parked slot");
        assert!(slots.take_stale(13).is_some());

        // 4. Commit outside xmem (untracked address) refuses with `Untracked`.
        assert_eq!(
            hole_key(0x2000, 5568, || 3, |_, _| 9, |_, _| 5120, |_| false, &stages_nothing),
            Err(Refusal::Untracked),
            "commit outside xmem must refuse with Untracked"
        );
    }

    #[test]
    fn the_watch_is_o1_only_while_nothing_moved() {
        let mut watch = HoleWatch::default();
        assert!(watch.due(Some(4), 1), "the first boundary looks");
        assert!(!watch.due(Some(4), 1), "nothing moved: O(1)");
        assert!(!watch.due(Some(4), 1));
        assert!(watch.due(Some(5), 1), "a mapping change");
        assert!(!watch.due(Some(5), 1));
        assert!(watch.due(Some(5), 2), "a table came or went");
        assert!(!watch.due(Some(5), 2));
        // A change under way: looked at now and at the next boundary too.
        assert!(watch.due(None, 2));
        assert!(watch.due(None, 2));
        assert!(watch.due(Some(6), 2));
        assert!(!watch.due(Some(6), 2));
    }

    fn key() -> HoleKey {
        HoleKey { memory: 0x1000, len: 0x4000, epoch: 9, tables: 3 }
    }

    #[test]
    fn a_key_holds_until_its_range_or_the_tables_move() {
        let key = key();
        assert!(key.holds(3, |at, len| { assert_eq!((at, len), (0x1000, 0x4000)); 9 }));
        assert!(!key.holds(3, |_, _| 10), "its range was mapped or unmapped");
        assert!(!key.holds(4, |_, _| 9), "a reservation came or went");
    }

    #[test]
    fn a_hole_in_a_reservation_whose_staging_queues_nothing_is_keyed() {
        let got = hole_key(0x1000, 0x4000, || 3, |_, _| 9, |_, _| 0x3000, |at| at == 0x4000, |readable| readable == 0x3000);
        assert_eq!(got, Ok(key()));
    }

    #[test]
    fn every_refusal_of_the_hole_park() {
        let tracked = |_| true;
        assert_eq!(hole_key(0x1000, 0x4000, || 3, |_, _| 9, |_, len| len, tracked, |_| true), Err(Refusal::Readable));
        assert_eq!(hole_key(0x1000, 0x4000, || 3, |_, _| 9, |_, _| 0, |_| false, |_| true), Err(Refusal::Untracked));
        assert_eq!(hole_key(0x1000, 0x4000, || 3, |_, _| 9, |_, _| 0, tracked, |_| false), Err(Refusal::WouldStage));
        // A table registered or released between the reads: no answer to trust.
        let generation = Cell::new(3);
        let moving = || { let g = generation.get(); generation.set(g + 1); g };
        assert_eq!(hole_key(0x1000, 0x4000, moving, |_, _| 9, |_, _| 0, tracked, |_| true), Err(Refusal::Untracked));
    }

    #[test]
    fn the_generation_and_epoch_are_read_before_the_extent() {
        let order = std::cell::RefCell::new(Vec::new());
        let _ = hole_key(0, 8, || { order.borrow_mut().push("tables"); 1 }, |_, _| { order.borrow_mut().push("epoch"); 1 },
            |_, _| { order.borrow_mut().push("extent"); 0 }, |_| { order.borrow_mut().push("tracked"); true },
            |_| { order.borrow_mut().push("stages"); true });
        assert_eq!(*order.borrow(), ["tables", "epoch", "extent", "tracked", "tables", "stages"]);
    }

    /// W12-159 micro-benchmark (`--ignored`, release): one boundary's pass
    /// over 1,430 provisional tokens in 8 heaps, all kept, none evicted.
    /// Before: every token taken by `take_stale` and kept again (`update`),
    /// with a stand-in for its full check (a content mutex lock and an
    /// atomic version read; the real one also queues the texture and
    /// probes the hole). After: all parked on holes, nothing moved: the
    /// watch says not due, every heap's `take_stale` is empty.
    #[test]
    #[ignore]
    fn bench_evicted_pass_1430_tokens() {
        use super::super::metal_provisional::ProvisionalSlots;
        use std::time::Instant;
        const HEAPS: usize = 8;
        const TOKENS: u32 = 1430;
        let content: Vec<Mutex<u64>> = (0..TOKENS).map(|_| Mutex::new(0)).collect();
        let version = AtomicU64::new(0);
        let mut heaps: Vec<ProvisionalSlots> = (0..HEAPS).map(|_| ProvisionalSlots::default()).collect();
        for slot in 0..TOKENS { heaps[slot as usize % HEAPS].update(slot, Some(([slot, 1], 1))); }
        let rounds = 2000u64;
        let start = Instant::now();
        for epoch in 2..2 + rounds {
            for heap in &mut heaps {
                for (slot, key) in heap.take_stale(epoch).into_iter().flatten() {
                    let kept = *content[slot as usize].lock().unwrap() == version.load(Ordering::Acquire);
                    std::hint::black_box(kept);
                    heap.update(slot, Some((key, epoch)));
                }
            }
        }
        let before = start.elapsed().as_nanos() as f64 / rounds as f64;
        let key = HoleKey { memory: 0x10_000, len: 0x4000, epoch: 5, tables: 1 };
        for heap in &mut heaps {
            let slots: Vec<_> = heap.take_stale(u64::MAX).into_iter().flatten().collect();
            for (slot, k) in slots { heap.park_hole(slot, k, u64::from(slot), 0, key); }
        }
        let mut watch = HoleWatch::default();
        assert!(watch.due(Some(7), 1));
        let start = Instant::now();
        let mut visited = 0usize;
        for epoch in 2..2 + rounds {
            if watch.due(std::hint::black_box(Some(7)), 1) {
                for heap in &mut heaps { heap.wake_holes(|k| k.holds(1, |_, _| 5)); }
            }
            for heap in &mut heaps { visited += heap.take_stale(epoch).map_or(0, |s| s.len()); }
        }
        let after = start.elapsed().as_nanos() as f64 / rounds as f64;
        assert_eq!(visited, 0);
        // Something moved (one key compare pass over every parked slot).
        let start = Instant::now();
        for changes in 0..rounds {
            if watch.due(Some(100 + changes), 1) {
                for heap in &mut heaps { heap.wake_holes(|k| k.holds(1, |_, _| 5)); }
            }
        }
        let moved = start.elapsed().as_nanos() as f64 / rounds as f64;
        println!("W12-159 bench: {TOKENS} tokens / {HEAPS} heaps per boundary: before {before:.0} ns, \
            after (nothing moved) {after:.0} ns, after (mapping moved, keys hold) {moved:.0} ns, x{:.0}", before / after);
    }
}
