//! The policy of `VICTORY_METAL_VIEW_CACHE_V2` (off by default), apart from
//! Metal so host tests run it: when a plain view made outside the
//! descriptor path is taken from, made into, or kept out of the backend's
//! allocation view cache (`MetalBackend::views`). The Metal side is
//! `metal_texture::view_cache_v2::plain_view`.
//!
//! The cap contract: the cache is shared with the descriptor path
//! (`texture_entry`, `whole_view`), which owns it and inserts without a
//! limit. [`PER_PARENT_CAP`] bounds only this switch's insertions: once an
//! allocation holds that many views (made by either path) this switch
//! inserts no more of them and hands its view out uncached, never evicting
//! or replacing a view the descriptor path cached.

use std::hash::Hash;
use std::sync::{Mutex, OnceLock};

use super::metal_lever_telemetry as lever;
use super::metal_retire::ViewCache;

/// The views of one allocation past which this switch inserts no more.
pub(crate) const PER_PARENT_CAP: usize = 32;

fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// Whether `VICTORY_METAL_VIEW_CACHE_V2` is on (read once).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_VIEW_CACHE_V2").ok().as_deref());
        if on { lever::activate(lever::Lever::ViewCacheV2); }
        on
    })
}

/// What [`through`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Off: made by `make`, the cache untouched.
    Off,
    /// Found cached: `make` not called.
    Hit,
    /// Made by `make` and cached.
    Made,
    /// Made by `make`, not cached: the allocation holds [`PER_PARENT_CAP`] views.
    Capped,
    /// Made by `make`, not cached: `cacheable` refused it.
    Uncached,
    /// `make` made nothing.
    Failed,
}

/// The view `key` of allocation `parent`: from `cache` when `on`, else (or
/// on a miss) from `make`. A made view is cached only when `cacheable`
/// takes it and the allocation holds fewer than [`PER_PARENT_CAP`] views;
/// otherwise it is still handed out, uncached. The cache lock is held
/// across `make`, as the descriptor path does, so two threads never make
/// the same view twice.
pub(crate) fn through<K: Hash + Eq, V: Clone>(
    on: bool,
    cache: &Mutex<ViewCache<K, V>>,
    parent: u64,
    key: K,
    make: impl FnOnce() -> Option<V>,
    cacheable: impl FnOnce(&V) -> bool,
) -> (Option<V>, Outcome) {
    if !on {
        return (make(), Outcome::Off);
    }
    let mut views = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(view) = views.get(parent, &key) {
        return (Some(view.clone()), Outcome::Hit);
    }
    let Some(view) = make() else { return (None, Outcome::Failed) };
    if !cacheable(&view) {
        return (Some(view), Outcome::Uncached);
    }
    if views.values(parent).count() >= PER_PARENT_CAP {
        return (Some(view), Outcome::Capped);
    }
    views.insert(parent, key, view.clone());
    (Some(view), Outcome::Made)
}

/// Counts `outcome` for the lever's periodic INFO line (`metal_lever_telemetry`).
pub(crate) fn note(outcome: Outcome) {
    let count = match outcome {
        Outcome::Off => return,
        Outcome::Hit => lever::Count::ViewHits,
        Outcome::Made => lever::Count::ViewMade,
        Outcome::Capped => lever::Count::ViewCapped,
        Outcome::Uncached => lever::Count::ViewUncached,
        Outcome::Failed => lever::Count::ViewFailed,
    };
    lever::add(count, 1);
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::Mutex;

    use super::super::metal_retire::ViewCache;
    use super::{Outcome, PER_PARENT_CAP, parse, through};

    /// (format, levels, slices, swizzle): the shape `TextureViewKey` keys by.
    type Key = (u32, (u16, u16), (u16, u16), [u8; 4]);
    type Cache = Mutex<ViewCache<Key, u64>>;

    const IDENTITY: [u8; 4] = [2, 3, 4, 5];

    fn plain(format: u32) -> Key {
        (format, (0, 1), (0, 1), IDENTITY)
    }

    /// `through` with a maker that hands out 1, 2, 3, … and counts its calls.
    struct Maker(Cell<u64>);
    impl Maker {
        fn new() -> Self { Self(Cell::new(0)) }
        fn get(&self, on: bool, cache: &Cache, parent: u64, key: Key) -> (Option<u64>, Outcome) {
            through(on, cache, parent, key, || { self.0.set(self.0.get() + 1); Some(self.0.get()) }, |_| true)
        }
        fn calls(&self) -> u64 { self.0.get() }
    }

    #[test]
    fn only_an_explicit_on_turns_the_switch_on() {
        for on in ["1", " 1 ", "on", "TRUE"] { assert!(parse(Some(on)), "{on:?}"); }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2"), Some("shadow")] { assert!(!parse(off), "{off:?}"); }
    }

    #[test]
    fn a_repeat_view_is_the_cached_handle_without_a_new_make() {
        let cache = Cache::default();
        let maker = Maker::new();
        assert_eq!(maker.get(true, &cache, 0xA, plain(70)), (Some(1), Outcome::Made));
        for _ in 0..5 {
            assert_eq!(maker.get(true, &cache, 0xA, plain(70)), (Some(1), Outcome::Hit));
        }
        assert_eq!(maker.calls(), 1);
    }

    #[test]
    fn distinct_shapes_and_parents_never_alias() {
        let cache = Cache::default();
        let maker = Maker::new();
        let shapes = [
            plain(70),
            plain(80),                          // format
            (70, (1, 1), (0, 1), IDENTITY),     // first level
            (70, (0, 2), (0, 1), IDENTITY),     // level count
            (70, (0, 1), (1, 1), IDENTITY),     // first slice
            (70, (0, 1), (0, 2), IDENTITY),     // slice count
            (70, (0, 1), (0, 1), [5, 4, 3, 2]), // swizzle
        ];
        let mut seen = Vec::new();
        for (i, shape) in shapes.into_iter().enumerate() {
            let (view, outcome) = maker.get(true, &cache, 0xA, shape);
            assert_eq!(outcome, Outcome::Made, "shape {i}");
            assert!(!seen.contains(&view), "shape {i} aliased an earlier view");
            seen.push(view);
        }
        // The same shape of another allocation is its own view.
        assert_eq!(maker.get(true, &cache, 0xB, plain(70)), (Some(8), Outcome::Made));
        assert_eq!(maker.get(true, &cache, 0xA, plain(70)), (Some(1), Outcome::Hit));
        assert_eq!(maker.get(true, &cache, 0xA, plain(80)), (Some(2), Outcome::Hit));
    }

    #[test]
    fn a_released_allocation_leaves_no_view_behind() {
        let cache = Cache::default();
        let maker = Maker::new();
        maker.get(true, &cache, 0xA, plain(70));
        maker.get(true, &cache, 0xA, plain(80));
        maker.get(true, &cache, 0xB, plain(70));
        // What `release_retired_with_heaps` does with a released allocation.
        let mut gone = cache.lock().unwrap().take(0xA);
        gone.sort_unstable();
        assert_eq!(gone, vec![1, 2]);
        // The handle reused by a new allocation: no stale view comes back.
        assert_eq!(maker.get(true, &cache, 0xA, plain(70)), (Some(4), Outcome::Made));
        assert_eq!(maker.get(true, &cache, 0xB, plain(70)), (Some(3), Outcome::Hit));
    }

    #[test]
    fn the_cap_bounds_only_this_switchs_insertions() {
        let cache = Cache::default();
        let maker = Maker::new();
        // Views the descriptor path cached count toward the allocation's cap.
        for format in 0..PER_PARENT_CAP as u32 - 1 {
            cache.lock().unwrap().insert(0xA, plain(1000 + format), 100 + u64::from(format));
        }
        assert_eq!(maker.get(true, &cache, 0xA, plain(0)), (Some(1), Outcome::Made));
        for format in 1..9 {
            let (view, outcome) = maker.get(true, &cache, 0xA, plain(format));
            assert_eq!(outcome, Outcome::Capped);
            assert!(view.is_some(), "a capped view is still handed out");
        }
        assert_eq!(cache.lock().unwrap().len(), PER_PARENT_CAP);
        // A capped shape is made afresh each time, never cached.
        assert_eq!(maker.get(true, &cache, 0xA, plain(1)).1, Outcome::Capped);
        // Nothing the descriptor path cached was evicted or replaced.
        for format in 0..PER_PARENT_CAP as u32 - 1 {
            assert_eq!(cache.lock().unwrap().get(0xA, &plain(1000 + format)), Some(&(100 + u64::from(format))));
        }
        // The descriptor path may still insert past the cap: it owns the cache.
        cache.lock().unwrap().insert(0xA, plain(2000), 7);
        assert_eq!(cache.lock().unwrap().len(), PER_PARENT_CAP + 1);
        // Cached ones still hit; another allocation has its own budget.
        assert_eq!(maker.get(true, &cache, 0xA, plain(0)).1, Outcome::Hit);
        assert_eq!(maker.get(true, &cache, 0xA, plain(2000)), (Some(7), Outcome::Hit));
        assert_eq!(maker.get(true, &cache, 0xB, plain(0)).1, Outcome::Made);
    }

    #[test]
    fn an_uncacheable_view_is_handed_out_but_not_cached() {
        let cache = Cache::default();
        // A valid view `cacheable` refuses (a zero GPU resource ID).
        for _ in 0..3 {
            assert_eq!(through(true, &cache, 0xA, plain(70), || Some(0u64), |&id| id != 0), (Some(0), Outcome::Uncached));
        }
        assert_eq!(cache.lock().unwrap().len(), 0);
        // A later cacheable one of that shape is cached as usual.
        assert_eq!(through(true, &cache, 0xA, plain(70), || Some(9u64), |&id| id != 0), (Some(9), Outcome::Made));
        assert_eq!(through(true, &cache, 0xA, plain(70), || Some(0u64), |&id| id != 0), (Some(9), Outcome::Hit));
    }

    #[test]
    fn a_failed_make_caches_nothing() {
        let cache = Cache::default();
        assert_eq!(through(true, &cache, 0xA, plain(70), || None::<u64>, |_| true), (None, Outcome::Failed));
        assert_eq!(cache.lock().unwrap().len(), 0);
    }

    #[test]
    fn off_makes_every_view_and_leaves_the_cache_alone() {
        let cache = Cache::default();
        let maker = Maker::new();
        maker.get(true, &cache, 0xA, plain(70));
        for expected in 2..6 {
            assert_eq!(maker.get(false, &cache, 0xA, plain(70)), (Some(expected), Outcome::Off));
        }
        assert_eq!(maker.calls(), 5);
        assert_eq!(cache.lock().unwrap().len(), 1);
    }
}
