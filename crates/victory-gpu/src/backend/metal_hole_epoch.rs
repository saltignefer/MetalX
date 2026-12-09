//! `VICTORY_METAL_HOLE_EPOCH` (off by default): the mip-hole probe of a
//! provisional slot's texture (`VICTORY_METAL_PROBE_MIP_HOLE=1`,
//! `stage_texture`) keeps its last negative answer while the title mapping
//! epoch of the texture's range (`watch::range_epoch`) stays where it was
//! read before that query.
//!
//! W12-127 census (Wave 12.2 base, 3D frames): `hs_evicted_us` is 2.7 ms
//! (Series S) / 2.1 ms (Series X RT) per frame and fits `hs_prov_tokens` at
//! ~1 µs per token (R² 0.98). 98 % of those tokens show nothing: the
//! texture's memory is not committed, so `PROVISIONAL_GEN_SKIP` and
//! `PROVISIONAL_INDEX` refuse them (`mip_hole`), and at every `heap_epoch`
//! move each one queries `VirtualQuery` again (Wine `virtual_mutex`).
//!
//! A cached answer only ever vetoes a staging, never authorizes a read.
//! Coverage: only a probe whose address lies in an xmem host-mapped
//! reservation (`host_pages::find`) is cached. There `confirmed_hole`
//! answers from the reservation's table, and the one change that makes a
//! page readable, xmem's `host_map` (`set_mapped`), runs under
//! `changing_views` (a `Remapping`), whose drop notes the range after the
//! OS call and so moves `range_epoch` of every range it overlaps. The
//! title's own `VirtualAlloc` / `VirtualProtect` (`kernel.rs`) never touch
//! that table, and its `VirtualFree` there goes to xmem (`host_free`),
//! which only unmaps. Elsewhere Wine answers, and a commit or protection
//! change through `kernel.rs` or Win32 moves no epoch: those probes always
//! query and keep nothing (`Probe::Untracked`). The reservation is looked
//! up before the epoch is read and again after, and must be the same table
//! both times: a reservation released and the range committed through
//! `kernel.rs` in between moves no epoch (TLC `MutGateOnlyBefore`).
//! So a hole confirmed after the epoch was read is still a hole while that
//! epoch has not moved and the address stays in the same reservation.
//!
//! - unset, `0`: every probe queries, as before.
//! - `shadow`: queries every time; counts the probes the cache would have
//!   answered (`hits`) and those where the query found the hole gone
//!   (`stale`, WARN on the first 8; must stay 0).
//! - `1`: a probe whose epoch matches is answered from the cache.
//!
//! Counts log at power-of-two probe totals (`Metal hole epoch`).
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Read once per process.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_HOLE_EPOCH").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal: mip-hole probes answered while the range's mapping epoch stays (VICTORY_METAL_HOLE_EPOCH)");
        }
        mode
    })
}

/// No confirmed hole cached. `range_epoch` is never 0 (`Epochs::mix`).
const NONE: u64 = 0;

/// The `range_epoch` read before the last query that confirmed the
/// texture's hole at `last_mip_hole`. Written only under the texture upload
/// batch guard, as `last_mip_hole` is; [`Self::forget`] whenever that moves.
#[derive(Default)]
pub(crate) struct HoleEpoch(AtomicU64);

/// The host-mapped reservation a probe's address lies in
/// (`host_pages::find`): equal only to the same table. The first lookup is
/// held across the second, so its address is not reused in between.
#[cfg(windows)]
pub(crate) struct Table(pub(crate) std::sync::Arc<victory_core::host_pages::HostPages>);

#[cfg(windows)]
impl PartialEq for Table {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// What one probe did, for the counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Probe {
    /// Queried; the cache had no matching epoch.
    Queried,
    /// Queried: the address is in no host-mapped reservation, whose
    /// commits move no epoch. Nothing kept.
    Untracked,
    /// Answered from the cache (`1`), or would have been (`shadow`).
    Hit,
    /// `shadow`: the cache would have answered a hole the query found gone.
    Stale,
}

impl HoleEpoch {
    pub(crate) fn forget(&self) {
        self.0.store(NONE, Ordering::Relaxed);
    }

    /// Whether the hole is still there. `reservation` names the
    /// host-mapped reservation the address lies in, if any (equal only to
    /// itself while held); `epoch` reads the range's mapping epoch; `query`
    /// asks the OS. With `Off` this is `query()` exactly.
    pub(crate) fn confirmed<R: PartialEq>(&self, mode: Mode, reservation: impl Fn() -> Option<R>,
        epoch: impl FnOnce() -> u64, query: impl FnOnce() -> bool) -> (bool, Probe) {
        if mode == Mode::Off {
            return (query(), Probe::Queried);
        }
        // Read before the query: a change noted after it moves the epoch.
        // The same reservation throughout the epoch read: none released
        // (and the range committed unnoted) in between.
        let now = reservation().and_then(|before| {
            let now = epoch();
            reservation().is_some_and(|after| after == before).then_some(now)
        });
        let Some(now) = now else {
            self.forget();
            return (query(), Probe::Untracked);
        };
        let cached = now != NONE && self.0.load(Ordering::Relaxed) == now;
        if cached && mode == Mode::On {
            return (true, Probe::Hit);
        }
        let hole = query();
        self.0.store(if hole { now } else { NONE }, Ordering::Relaxed);
        let probe = match (cached, hole) {
            (true, true) => Probe::Hit,
            (true, false) => Probe::Stale,
            (false, _) => Probe::Queried,
        };
        (hole, probe)
    }
}

static PROBES: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);
static UNTRACKED: AtomicU64 = AtomicU64::new(0);

/// Counts one probe (not called with the switch off).
pub(crate) fn note(probe: Probe, address: u64) {
    UNTRACKED.fetch_add(u64::from(probe == Probe::Untracked), Ordering::Relaxed);
    let hits = HITS.fetch_add(u64::from(probe == Probe::Hit), Ordering::Relaxed) + u64::from(probe == Probe::Hit);
    if probe == Probe::Stale {
        let n = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 {
            tracing::warn!(address = format_args!("{address:#x}"), stale = n,
                "Metal hole epoch: a cached hole was committed at an unchanged mapping epoch");
        }
    }
    let probes = PROBES.fetch_add(1, Ordering::Relaxed) + 1;
    if probes.is_power_of_two() && probes >= 1024 {
        tracing::info!(probes, hits, stale = STALE.load(Ordering::Relaxed),
            untracked = UNTRACKED.load(Ordering::Relaxed), "Metal hole epoch");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A range with a mapping epoch and a commit state, noted as the
    /// runtime does: the OS change first, then the epoch bump.
    /// `tracked`: the generation of the reservation holding the range, if any.
    struct Range { epoch: Cell<u64>, hole: Cell<bool>, queries: Cell<u32>, tracked: Cell<Option<u32>> }

    impl Range {
        fn new() -> Self {
            Self { epoch: Cell::new(1), hole: Cell::new(true), queries: Cell::new(0), tracked: Cell::new(Some(1)) }
        }
        fn commit(&self) { self.hole.set(false); self.epoch.set(self.epoch.get() + 1); }
        fn decommit(&self) { self.hole.set(true); self.epoch.set(self.epoch.get() + 1); }
        fn probe(&self, cache: &HoleEpoch, mode: Mode) -> (bool, Probe) {
            cache.confirmed(mode, || self.tracked.get(), || self.epoch.get(),
                || { self.queries.set(self.queries.get() + 1); self.hole.get() })
        }
    }

    #[test]
    fn parse_modes() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some(" 1 ")), Mode::On);
        assert_eq!(parse(Some("on")), Mode::On);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
        assert_eq!(parse(Some("2")), Mode::Off);
    }

    /// TLC `MutOffCaches` (`he_m6`), default-off parity: every probe
    /// queries and returns the query.
    #[test]
    fn off_always_queries() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        for step in 0..6 {
            if step == 3 { range.commit(); }
            assert_eq!(range.probe(&cache, Mode::Off), (range.hole.get(), Probe::Queried));
        }
        assert_eq!(range.queries.get(), 6);
        assert_eq!(cache.0.load(Ordering::Relaxed), NONE, "off never writes the cache");
    }

    #[test]
    fn on_answers_while_the_epoch_stays() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried));
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Hit));
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Hit));
        assert_eq!(range.queries.get(), 1);
    }

    /// TLC `MutIgnoreEpoch` (`he_m1`): a commit noted after the cached query
    /// is never answered from the cache.
    #[test]
    fn tlc_commit_after_cache_queries_again() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        range.probe(&cache, Mode::On);
        range.commit();
        assert_eq!(range.probe(&cache, Mode::On), (false, Probe::Queried));
        assert_eq!(range.queries.get(), 2);
    }

    /// TLC `MutStoreAlways` (`he_m3`): a probe that finds the hole gone
    /// clears the cache instead of storing its epoch.
    #[test]
    fn tlc_negative_query_clears() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        range.probe(&cache, Mode::On);
        range.commit();
        range.probe(&cache, Mode::On);
        assert_eq!(cache.0.load(Ordering::Relaxed), NONE);
        range.decommit();
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried));
    }

    /// TLC `MutEpochAfterQuery` (`he_m2`): the epoch is read before the query. A
    /// commit and its note landing between the query and a late epoch read
    /// would cache the old answer under the new epoch.
    #[test]
    fn tlc_epoch_read_before_query() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        let (hole, _) = cache.confirmed(Mode::On, || Some(()), || range.epoch.get(), || {
            let hole = range.hole.get();
            range.commit(); // lands right after the OS answered
            hole
        });
        assert!(hole);
        assert_eq!(range.probe(&cache, Mode::On), (false, Probe::Queried), "the moved epoch forces a query");
    }

    /// The cache belongs to one hole position; `forget` (called when
    /// `last_mip_hole` moves) drops it.
    #[test]
    fn tlc_forget_on_new_hole_position() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        range.probe(&cache, Mode::On);
        cache.forget();
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried));
    }

    /// TLC `MutNoteBeforeChange` (`he_m4`): the lever relies on every
    /// change being noted after the OS call (`Remapping` drop, xmem after
    /// `VirtualAlloc`). A note landing first lets a probe in between cache
    /// the old hole under the new epoch: this pins that dependency.
    #[test]
    fn tlc_note_before_change_is_the_hazard() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        range.epoch.set(range.epoch.get() + 1); // note first
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried));
        range.hole.set(false); // then the OS change
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Hit), "stale: why notes must follow the change");
        assert_eq!(range.probe(&cache, Mode::Shadow), (false, Probe::Stale), "shadow reports it");
    }

    /// TLC `MutCacheUntracked` (`he_m8`): an address in no host-mapped
    /// reservation (committed through `kernel.rs` `VirtualAlloc`, which
    /// moves no epoch) is never answered from the cache, in any mode.
    #[test]
    fn tlc_untracked_address_always_queries() {
        for mode in [Mode::On, Mode::Shadow] {
            let (range, cache) = (Range::new(), HoleEpoch::default());
            range.tracked.set(None);
            assert_eq!(range.probe(&cache, mode), (true, Probe::Untracked));
            assert_eq!(cache.0.load(Ordering::Relaxed), NONE, "nothing kept");
            range.hole.set(false); // a kernel.rs commit: no epoch move
            assert_eq!(range.probe(&cache, mode), (false, Probe::Untracked));
            assert_eq!(range.queries.get(), 2);
        }
        // A hole cached while tracked is not answered once untracked (the
        // reservation released, its range now Wine's), and is dropped.
        let (range, cache) = (Range::new(), HoleEpoch::default());
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried));
        range.tracked.set(None);
        range.hole.set(false);
        assert_eq!(range.probe(&cache, Mode::On), (false, Probe::Untracked));
        assert_eq!(cache.0.load(Ordering::Relaxed), NONE);
        range.tracked.set(Some(2));
        range.hole.set(true);
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried), "no hit carried across");
    }

    /// TLC `MutGateOnlyBefore` (`he_m9`): the reservation is released and
    /// the range committed through `kernel.rs` (no epoch move) between the
    /// lookup and the epoch read. The second lookup sees it and queries.
    #[test]
    fn tlc_reservation_released_during_the_epoch_read_queries() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        assert_eq!(range.probe(&cache, Mode::On), (true, Probe::Queried));
        let lookups = Cell::new(0);
        let reservation = || {
            lookups.set(lookups.get() + 1);
            if lookups.get() == 1 { Some(1) } else { range.tracked.get() }
        };
        let probe = |cache: &HoleEpoch| cache.confirmed(Mode::On, reservation, || {
            // Released, then committed by the title: no note.
            range.tracked.set(None);
            range.hole.set(false);
            range.epoch.get()
        }, || range.hole.get());
        assert_eq!(probe(&cache), (false, Probe::Untracked));
        // Released and a new reservation made there (a new table).
        let (range, cache) = (Range::new(), HoleEpoch::default());
        range.probe(&cache, Mode::On);
        let lookups = Cell::new(0);
        let (hole, probe) = cache.confirmed(Mode::On, || {
            lookups.set(lookups.get() + 1);
            Some(lookups.get())
        }, || range.epoch.get(), || range.hole.get());
        assert_eq!((hole, probe), (true, Probe::Untracked), "another table: no hit");
    }

    /// TLC `MutShadowAnswersCache` (`he_m7`).
    #[test]
    fn shadow_queries_and_flags_stale() {
        let (range, cache) = (Range::new(), HoleEpoch::default());
        assert_eq!(range.probe(&cache, Mode::Shadow), (true, Probe::Queried));
        assert_eq!(range.probe(&cache, Mode::Shadow), (true, Probe::Hit));
        // An unreported commit: the epoch does not move.
        range.hole.set(false);
        assert_eq!(range.probe(&cache, Mode::Shadow), (false, Probe::Stale));
        assert_eq!(range.queries.get(), 3);
        assert_eq!(cache.0.load(Ordering::Relaxed), NONE);
    }

    /// Random walk: `On` answers exactly as `Off` whenever every change is
    /// noted, and queries no more often.
    #[test]
    fn on_matches_off_with_noted_changes() {
        let mut seed = 0x9e37_79b9_u64;
        let (a, b) = (Range::new(), Range::new());
        let (on, off) = (HoleEpoch::default(), HoleEpoch::default());
        for _ in 0..20_000 {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            match seed % 8 {
                0 => { a.commit(); b.commit(); }
                1 => { a.decommit(); b.decommit(); }
                2 => { a.epoch.set(a.epoch.get() + 1); b.epoch.set(b.epoch.get() + 1); }
                3 => on.forget(),
                _ => {
                    let (x, _) = a.probe(&on, Mode::On);
                    let (y, _) = b.probe(&off, Mode::Off);
                    assert_eq!(x, y);
                }
            }
        }
        assert!(a.queries.get() < b.queries.get());
    }
}
