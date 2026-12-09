//! `VICTORY_METAL_RESOLVE_VIEW_CACHE=1` (default off): keep the texture views
//! and scratch textures [`ClearResolve::resolve`] makes, instead of making
//! and releasing them on every resolve (each a unix call to make and one to
//! release).
//!
//! Lifetime:
//! - A view retains its parent texture, so a view entry is keyed on the
//!   parent's handle *and* the generation its owner gave it
//!   ([`ClearResolve::resolve_identified`]); generation 0 is never cached.
//!   The owner calls [`forget_parent`] when it lets the parent go (before
//!   its allocation is retired), so no entry keeps a retired texture alive.
//!   A parent seen under a new generation drops the old generation's views
//!   first, so a recycled handle never finds a view of its previous life.
//! - Both caches are bounded (entry count, and bytes for scratch) and evict
//!   the least recently used entry, before a new scratch texture is made.
//!   A failed scratch allocation drops every kept scratch texture and tries
//!   once more. Evicted and forgotten textures are released outside the lock.
//! - Scratch is a tracked private texture: Metal orders its reuse across
//!   encoders and command buffers of *one* queue only. A resolve may be
//!   encoded on any queue (the async compute lane takes private ops too), so
//!   scratch is keyed on the command buffer's queue
//!   ([`CommandBuffer::queue_id`]); queue 0 (the unscoped
//!   [`ClearResolve::resolve`]) is never cached.
//! - Scratch bytes are the payload (width × height × texel), not Metal's
//!   `allocatedSize`: the bridge has no per-texture `allocatedSize` call.
//!   Alignment and padding make the real size somewhat larger, so the byte
//!   cap is a bound on payload, not on memory.
//!   A failed unscoped allocation also drops kept scratch and retries once.
//! - [`drain`] drops everything kept and closes both caches; shutdown and
//!   device loss call it. A view or scratch texture whose `make` was in
//!   flight across the drain is handed to its caller but never kept.
//!
//! [`ClearResolve::resolve`]: super::ClearResolve::resolve
//! [`ClearResolve::resolve_identified`]: super::ClearResolve::resolve_identified
//! [`CommandBuffer::queue_id`]: crate::CommandBuffer::queue_id

/// A view of one subresource range of a parent texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewKey {
    pub parent: u64,
    pub generation: u64,
    pub format: u32,
    pub texture_type: u32,
    /// First mip and count.
    pub levels: (u16, u16),
    /// First slice and count.
    pub slices: (u16, u16),
}

/// A scratch texture a cropped or non-renderable resolve goes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScratchKey {
    /// The queue it is used on; 0 = unscoped, never cached.
    pub queue: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub usage: u64,
}

/// Views kept at most.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const VIEW_CAP: usize = 64;
/// Scratch textures kept at most, and their bytes.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const SCRATCH_CAP: usize = 8;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const SCRATCH_BYTE_CAP: u64 = 128 << 20;

struct Entry<K, V> {
    key: K,
    value: V,
    bytes: u64,
    used: u64,
}

/// A small least-recently-used map, bounded by entries and bytes.
pub(crate) struct Bounded<K, V> {
    entries: Vec<Entry<K, V>>,
    cap: usize,
    byte_cap: u64,
    bytes: u64,
    clock: u64,
    /// Set by [`Self::close`]: nothing is kept any more.
    closed: bool,
}

impl<K: Copy + Eq, V: Clone> Bounded<K, V> {
    pub(crate) const fn new(cap: usize, byte_cap: u64) -> Self {
        Self { entries: Vec::new(), cap, byte_cap, bytes: 0, clock: 0, closed: false }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<V> {
        self.clock += 1;
        let clock = self.clock;
        let entry = self.entries.iter_mut().find(|entry| entry.key == *key)?;
        entry.used = clock;
        Some(entry.value.clone())
    }

    fn keeps(&self, bytes: u64) -> bool {
        !self.closed && self.cap != 0 && bytes <= self.byte_cap
    }

    /// Removes every entry and keeps nothing from now on; returns them.
    pub(crate) fn close(&mut self) -> Vec<V> {
        self.closed = true;
        self.remove_where(|_| true)
    }

    /// Evicts the least recently used entries until one of `bytes` fits;
    /// returns them. Nothing is evicted for a value that would not be kept.
    pub(crate) fn make_room(&mut self, bytes: u64) -> Vec<V> {
        let mut evicted = Vec::new();
        if !self.keeps(bytes) {
            return evicted;
        }
        while self.entries.len() >= self.cap || self.bytes + bytes > self.byte_cap {
            let Some(oldest) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i) else {
                break;
            };
            let entry = self.entries.swap_remove(oldest);
            self.bytes -= entry.bytes;
            evicted.push(entry.value);
        }
        evicted
    }

    /// Keeps `value` under `key`, unless it alone exceeds the byte cap, the
    /// cache is closed, or another thread kept one first (that one is
    /// returned, and `value` dropped by the caller). Returns the value to use
    /// and what was evicted to make room.
    pub(crate) fn insert(&mut self, key: K, value: V, bytes: u64) -> (V, Vec<V>) {
        if let Some(kept) = self.get(&key) {
            return (kept, vec![value]);
        }
        if !self.keeps(bytes) {
            return (value, Vec::new());
        }
        let evicted = self.make_room(bytes);
        self.clock += 1;
        self.bytes += bytes;
        self.entries.push(Entry { key, value: value.clone(), bytes, used: self.clock });
        (value, evicted)
    }

    /// Removes the entries `drop` names; returns their values.
    pub(crate) fn remove_where(&mut self, mut drop: impl FnMut(&K) -> bool) -> Vec<V> {
        let mut removed = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            if drop(&self.entries[i].key) {
                let entry = self.entries.swap_remove(i);
                self.bytes -= entry.bytes;
                removed.push(entry.value);
            } else {
                i += 1;
            }
        }
        removed
    }
}

/// Views of `key.parent` kept under another generation than `key`'s.
pub(crate) fn stale_generation(key: &ViewKey) -> impl Fn(&ViewKey) -> bool + '_ {
    move |other| other.parent == key.parent && other.generation != key.generation
}

fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What [`scratch_in`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScratchSource {
    /// Queue 0: made for this use only, never kept.
    Unscoped,
    Hit,
    Made,
}

/// `make`; if it fails while scratch is kept, all of it is dropped
/// (released outside the lock) and `make` runs once more. Returns the value
/// and how many entries were dropped.
fn make_or_drain_retry<V: Clone, E>(
    cache: &std::sync::Mutex<Bounded<ScratchKey, V>>,
    make: &mut impl FnMut() -> Result<V, E>,
) -> Result<(V, usize), E> {
    match make() {
        Ok(value) => Ok((value, 0)),
        Err(error) => {
            let drained = lock(cache).remove_where(|_| true);
            if drained.is_empty() {
                return Err(error);
            }
            let dropped = drained.len();
            drop(drained);
            Ok((make()?, dropped))
        }
    }
}

/// The scratch texture kept in `cache` for `key`, or the one `make` makes
/// (kept if it can be). Room is made before `make` runs; if `make` fails
/// while scratch is kept, all of it is dropped and `make` runs once more
/// (for queue 0 too, whose scratch is never kept). Returns the value, where
/// it came from, and how many entries were evicted. Everything dropped is
/// released outside the lock.
pub(crate) fn scratch_in<V: Clone, E>(
    cache: &std::sync::Mutex<Bounded<ScratchKey, V>>,
    key: ScratchKey,
    bytes: u64,
    mut make: impl FnMut() -> Result<V, E>,
) -> Result<(V, ScratchSource, usize), E> {
    if key.queue == 0 {
        let (value, evicted) = make_or_drain_retry(cache, &mut make)?;
        return Ok((value, ScratchSource::Unscoped, evicted));
    }
    let room = {
        let mut cache = lock(cache);
        if let Some(value) = cache.get(&key) {
            return Ok((value, ScratchSource::Hit, 0));
        }
        cache.make_room(bytes)
    };
    let mut evicted = room.len();
    drop(room);
    let (made, drained) = make_or_drain_retry(cache, &mut make)?;
    evicted += drained;
    // A drain that ran while `make` did closed the cache: `made` is not kept.
    let (value, dropped) = lock(cache).insert(key, made, bytes);
    evicted += dropped.len();
    drop(dropped);
    Ok((value, ScratchSource::Made, evicted))
}

#[cfg(windows)]
pub use global::{ResolveCacheStats, drain, forget_parent, stats};
#[cfg(windows)]
pub(crate) use global::{enabled, scratch, view};

#[cfg(windows)]
mod global {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use super::{
        Bounded, SCRATCH_BYTE_CAP, SCRATCH_CAP, ScratchKey, ScratchSource, VIEW_CAP, ViewKey, lock, scratch_in,
        stale_generation,
    };
    use crate::Result;
    use crate::texture::Texture;

    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_METAL_RESOLVE_VIEW_CACHE").as_deref() == Ok("1"))
    }

    static VIEWS: Mutex<Bounded<ViewKey, Texture>> = Mutex::new(Bounded::new(VIEW_CAP, u64::MAX));
    static SCRATCH: Mutex<Bounded<ScratchKey, Texture>> = Mutex::new(Bounded::new(SCRATCH_CAP, SCRATCH_BYTE_CAP));
    /// Views kept: [`forget_parent`] takes no lock while it is 0.
    static VIEWS_KEPT: AtomicUsize = AtomicUsize::new(0);

    static VIEW_HITS: AtomicU64 = AtomicU64::new(0);
    static VIEW_MADE: AtomicU64 = AtomicU64::new(0);
    static SCRATCH_HITS: AtomicU64 = AtomicU64::new(0);
    static SCRATCH_MADE: AtomicU64 = AtomicU64::new(0);
    static FORGOTTEN: AtomicU64 = AtomicU64::new(0);
    static EVICTED: AtomicU64 = AtomicU64::new(0);

    /// The kept view for `key`, or the one `make` makes (kept if it can be).
    pub(crate) fn view(key: ViewKey, make: impl FnOnce() -> Result<Texture>) -> Result<Texture> {
        if key.generation == 0 {
            return make();
        }
        if let Some(view) = lock(&VIEWS).get(&key) {
            VIEW_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(view);
        }
        // Made unlocked: a racing thread's view is dropped below.
        let made = make()?;
        VIEW_MADE.fetch_add(1, Ordering::Relaxed);
        let (view, released) = {
            // A drain that ran while `make` did closed the cache: `made`
            // is not kept.
            let mut views = lock(&VIEWS);
            let mut released = views.remove_where(stale_generation(&key));
            let (view, evicted) = views.insert(key, made, 0);
            EVICTED.fetch_add(evicted.len() as u64, Ordering::Relaxed);
            released.extend(evicted);
            VIEWS_KEPT.store(views.len(), Ordering::Release);
            (view, released)
        };
        drop(released);
        Ok(view)
    }

    /// The kept scratch texture for `key`, or the one `make` makes
    /// ([`scratch_in`]; queue 0 is never kept).
    pub(crate) fn scratch(key: ScratchKey, bytes: u64, make: impl FnMut() -> Result<Texture>) -> Result<Texture> {
        let (texture, source, evicted) = scratch_in(&SCRATCH, key, bytes, make)?;
        match source {
            ScratchSource::Hit => SCRATCH_HITS.fetch_add(1, Ordering::Relaxed),
            ScratchSource::Made | ScratchSource::Unscoped => SCRATCH_MADE.fetch_add(1, Ordering::Relaxed),
        };
        EVICTED.fetch_add(evicted as u64, Ordering::Relaxed);
        Ok(texture)
    }

    /// Drops every kept view and scratch texture and keeps none from now on
    /// (shutdown, device loss).
    pub fn drain() {
        let views = {
            let mut views = lock(&VIEWS);
            let released = views.close();
            VIEWS_KEPT.store(0, Ordering::Release);
            released
        };
        let scratch = lock(&SCRATCH).close();
        drop((views, scratch));
    }

    /// Drops every view of the texture `parent` (a handle). Its owner calls
    /// this when it lets the texture go, before the allocation is retired.
    pub fn forget_parent(parent: u64) {
        if VIEWS_KEPT.load(Ordering::Acquire) == 0 {
            return;
        }
        let released = {
            let mut views = lock(&VIEWS);
            let released = views.remove_where(|key| key.parent == parent);
            VIEWS_KEPT.store(views.len(), Ordering::Release);
            released
        };
        FORGOTTEN.fetch_add(released.len() as u64, Ordering::Relaxed);
    }

    /// Counters of the resolve cache since start.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct ResolveCacheStats {
        pub view_hits: u64,
        pub view_made: u64,
        pub scratch_hits: u64,
        pub scratch_made: u64,
        pub forgotten: u64,
        pub evicted: u64,
        pub views_kept: usize,
        pub scratch_bytes: u64,
    }

    pub fn stats() -> ResolveCacheStats {
        ResolveCacheStats {
            view_hits: VIEW_HITS.load(Ordering::Relaxed),
            view_made: VIEW_MADE.load(Ordering::Relaxed),
            scratch_hits: SCRATCH_HITS.load(Ordering::Relaxed),
            scratch_made: SCRATCH_MADE.load(Ordering::Relaxed),
            forgotten: FORGOTTEN.load(Ordering::Relaxed),
            evicted: EVICTED.load(Ordering::Relaxed),
            views_kept: VIEWS_KEPT.load(Ordering::Relaxed),
            scratch_bytes: lock(&SCRATCH).bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    fn key(parent: u64, generation: u64) -> ViewKey {
        ViewKey { parent, generation, format: 70, texture_type: 4, levels: (0, 1), slices: (0, 1) }
    }

    /// A value whose liveness the test can see, standing in for a texture.
    fn tracked() -> Rc<()> {
        Rc::new(())
    }

    #[test]
    fn a_second_lookup_of_the_same_key_hits() {
        let mut cache = Bounded::new(4, u64::MAX);
        assert!(cache.get(&key(1, 1)).is_none());
        let made = tracked();
        let (used, dropped) = cache.insert(key(1, 1), made.clone(), 0);
        assert!(Rc::ptr_eq(&used, &made) && dropped.is_empty());
        assert!(Rc::ptr_eq(&cache.get(&key(1, 1)).unwrap(), &made));
    }

    #[test]
    fn format_mip_slice_type_and_generation_are_part_of_the_key() {
        let mut cache = Bounded::new(16, u64::MAX);
        let base = key(1, 1);
        cache.insert(base, tracked(), 0);
        let others = [
            ViewKey { format: 71, ..base },
            ViewKey { texture_type: 2, ..base },
            ViewKey { levels: (1, 1), ..base },
            ViewKey { slices: (3, 1), ..base },
            ViewKey { generation: 2, ..base },
            ViewKey { parent: 2, ..base },
        ];
        for other in others {
            assert!(cache.get(&other).is_none(), "{other:?} must miss");
        }
        assert!(cache.get(&base).is_some());
    }

    #[test]
    fn forgetting_a_parent_releases_all_its_views_and_only_those() {
        let mut cache = Bounded::new(16, u64::MAX);
        let a = [tracked(), tracked()];
        let b = tracked();
        cache.insert(key(1, 1), a[0].clone(), 0);
        cache.insert(ViewKey { levels: (2, 1), ..key(1, 1) }, a[1].clone(), 0);
        cache.insert(key(2, 7), b.clone(), 0);
        let released = cache.remove_where(|k| k.parent == 1);
        assert_eq!(released.len(), 2);
        drop(released);
        assert!(a.iter().all(|v| Rc::strong_count(v) == 1), "the cache holds nothing of the forgotten parent");
        assert_eq!(Rc::strong_count(&b), 2, "other parents stay kept");
        assert!(cache.get(&key(1, 1)).is_none());
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn a_recycled_parent_under_a_new_generation_drops_its_old_views() {
        let mut cache = Bounded::new(16, u64::MAX);
        let old = tracked();
        cache.insert(key(1, 1), old.clone(), 0);
        let fresh = key(1, 2);
        assert!(cache.get(&fresh).is_none(), "a recycled handle misses");
        let stale = cache.remove_where(stale_generation(&fresh));
        assert_eq!(stale.len(), 1);
        drop(stale);
        assert_eq!(Rc::strong_count(&old), 1);
        cache.insert(fresh, tracked(), 0);
        assert!(cache.get(&key(1, 1)).is_none());
        assert!(cache.get(&fresh).is_some());
    }

    #[test]
    fn the_entry_cap_evicts_the_least_recently_used() {
        let mut cache = Bounded::new(2, u64::MAX);
        let values = [tracked(), tracked(), tracked()];
        cache.insert(key(1, 1), values[0].clone(), 0);
        cache.insert(key(2, 1), values[1].clone(), 0);
        assert!(cache.get(&key(1, 1)).is_some(), "1 is now the most recent");
        let (_, evicted) = cache.insert(key(3, 1), values[2].clone(), 0);
        assert_eq!(evicted.len(), 1);
        assert!(Rc::ptr_eq(&evicted[0], &values[1]), "2 was least recently used");
        drop(evicted);
        assert_eq!(Rc::strong_count(&values[1]), 1, "evicted values are released");
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&key(1, 1)).is_some() && cache.get(&key(3, 1)).is_some());
    }

    #[test]
    fn the_byte_cap_evicts_and_refuses_oversized_scratch() {
        let scratch = |w| ScratchKey { queue: 1, format: 70, width: w, height: 1, usage: 4 };
        let mut cache = Bounded::new(8, 100);
        cache.insert(scratch(1), tracked(), 60);
        let (_, evicted) = cache.insert(scratch(2), tracked(), 50);
        assert_eq!(evicted.len(), 1, "60 + 50 > 100");
        assert_eq!(cache.bytes(), 50);
        let big = tracked();
        let (used, evicted) = cache.insert(scratch(3), big.clone(), 101);
        assert!(Rc::ptr_eq(&used, &big) && evicted.is_empty());
        assert!(cache.get(&scratch(3)).is_none(), "larger than the cap: used once, not kept");
        assert_eq!(cache.bytes(), 50);
    }

    fn shape(queue: u64) -> ScratchKey {
        ScratchKey { queue, format: 70, width: 64, height: 64, usage: 4 }
    }

    fn scratch_cache(cap: usize, byte_cap: u64) -> std::sync::Mutex<Bounded<ScratchKey, Rc<()>>> {
        std::sync::Mutex::new(Bounded::new(cap, byte_cap))
    }

    fn take(
        cache: &std::sync::Mutex<Bounded<ScratchKey, Rc<()>>>,
        key: ScratchKey,
        bytes: u64,
    ) -> (Rc<()>, ScratchSource) {
        let (value, source, _) = scratch_in::<_, ()>(cache, key, bytes, || Ok(tracked())).unwrap();
        (value, source)
    }

    #[test]
    fn scratch_of_one_shape_is_never_shared_across_queues() {
        let cache = scratch_cache(8, u64::MAX);
        let (a, made_a) = take(&cache, shape(0x10), 16);
        let (b, made_b) = take(&cache, shape(0x20), 16);
        assert_eq!((made_a, made_b), (ScratchSource::Made, ScratchSource::Made));
        assert!(!Rc::ptr_eq(&a, &b), "two queues never share a scratch texture");
        let (a2, hit_a) = take(&cache, shape(0x10), 16);
        let (b2, hit_b) = take(&cache, shape(0x20), 16);
        assert_eq!((hit_a, hit_b), (ScratchSource::Hit, ScratchSource::Hit));
        assert!(Rc::ptr_eq(&a, &a2) && Rc::ptr_eq(&b, &b2), "each queue reuses only its own");
    }

    #[test]
    fn unscoped_scratch_is_never_cached() {
        let cache = scratch_cache(8, u64::MAX);
        let (a, first) = take(&cache, shape(0), 16);
        let (b, second) = take(&cache, shape(0), 16);
        assert_eq!((first, second), (ScratchSource::Unscoped, ScratchSource::Unscoped));
        assert!(!Rc::ptr_eq(&a, &b));
        assert_eq!(Rc::strong_count(&a), 1, "the cache holds no unscoped scratch");
        assert_eq!(lock(&cache).len(), 0);
        assert_eq!(lock(&cache).bytes(), 0);
    }

    #[test]
    fn room_is_made_before_the_new_scratch_is_allocated() {
        let cache = scratch_cache(8, 100);
        let (old, _) = take(&cache, ScratchKey { width: 1, ..shape(1) }, 60);
        let mut live_at_make = None;
        let (_, source, evicted) = scratch_in::<_, ()>(&cache, shape(1), 50, || {
            live_at_make = Some(Rc::strong_count(&old));
            Ok(tracked())
        })
        .unwrap();
        assert_eq!(source, ScratchSource::Made);
        assert_eq!(evicted, 1);
        assert_eq!(live_at_make, Some(1), "the evicted scratch was released before make ran");
        assert_eq!(lock(&cache).bytes(), 50);
    }

    #[test]
    fn a_failed_allocation_drains_kept_scratch_and_retries_once() {
        let cache = scratch_cache(8, u64::MAX);
        let (kept, _) = take(&cache, ScratchKey { width: 1, ..shape(1) }, 16);
        let mut calls = 0;
        let (_, source, evicted) = scratch_in(&cache, shape(1), 16, || {
            calls += 1;
            if calls == 1 { Err("out of memory") } else { Ok(tracked()) }
        })
        .unwrap();
        assert_eq!((calls, source, evicted), (2, ScratchSource::Made, 1));
        assert_eq!(Rc::strong_count(&kept), 1, "kept scratch was released for the retry");

        let empty = scratch_cache(8, u64::MAX);
        let mut calls = 0;
        let failed = scratch_in::<Rc<()>, _>(&empty, shape(1), 16, || {
            calls += 1;
            Err("out of memory")
        });
        assert!(failed.is_err());
        assert_eq!(calls, 1, "nothing kept to drain: no retry");
    }

    #[test]
    fn unscoped_scratch_drains_kept_scratch_and_retries_once_on_failure() {
        let cache = scratch_cache(8, u64::MAX);
        let (kept, _) = take(&cache, shape(1), 16);
        let mut calls = 0;
        let (made, source, evicted) = scratch_in(&cache, shape(0), 16, || {
            calls += 1;
            if calls == 1 { Err("out of memory") } else { Ok(tracked()) }
        })
        .unwrap();
        assert_eq!((calls, source, evicted), (2, ScratchSource::Unscoped, 1));
        assert_eq!(Rc::strong_count(&kept), 1, "kept scratch was released for the retry");
        assert_eq!(Rc::strong_count(&made), 1, "the retried unscoped scratch is not kept");
        assert_eq!(lock(&cache).len(), 0);

        let mut calls = 0;
        let failed = scratch_in::<Rc<()>, _>(&cache, shape(0), 16, || {
            calls += 1;
            Err("out of memory")
        });
        assert!(failed.is_err());
        assert_eq!(calls, 1, "nothing kept to drain: no retry");
    }

    #[test]
    fn a_drain_during_make_keeps_the_made_scratch_out_of_the_cache() {
        let cache = scratch_cache(8, u64::MAX);
        let (kept, _) = take(&cache, ScratchKey { width: 1, ..shape(1) }, 16);
        let (made, source, _) = scratch_in::<_, ()>(&cache, shape(1), 16, || {
            // The drain runs while this allocation is in flight.
            drop(lock(&cache).close());
            Ok(tracked())
        })
        .unwrap();
        assert_eq!(source, ScratchSource::Made);
        assert_eq!(Rc::strong_count(&made), 1, "the caller holds the only reference");
        assert_eq!(Rc::strong_count(&kept), 1, "the drain released kept scratch");
        let (len, bytes) = {
            let cache = lock(&cache);
            (cache.len(), cache.bytes())
        };
        assert_eq!((len, bytes), (0, 0));
        drop(made);
        let (again, source) = take(&cache, shape(1), 16);
        assert_eq!(source, ScratchSource::Made, "a closed cache never hits");
        assert_eq!(Rc::strong_count(&again), 1);
        assert_eq!(lock(&cache).len(), 0, "and never fills again");
    }

    #[test]
    fn a_closed_view_cache_never_keeps_a_view_made_across_the_drain() {
        let mut cache = Bounded::new(4, u64::MAX);
        let old = tracked();
        cache.insert(key(1, 1), old.clone(), 0);
        let released = cache.close();
        assert_eq!(released.len(), 1);
        drop(released);
        assert_eq!(Rc::strong_count(&old), 1);
        let made = tracked();
        let (used, dropped) = cache.insert(key(1, 1), made.clone(), 0);
        assert!(Rc::ptr_eq(&used, &made) && dropped.is_empty());
        drop(used);
        assert_eq!(Rc::strong_count(&made), 1, "the in-flight view goes to its caller only");
        assert_eq!(cache.len(), 0);
        assert!(cache.get(&key(1, 1)).is_none());
    }

    #[test]
    fn a_racing_insert_keeps_the_first_value() {
        let mut cache = Bounded::new(4, u64::MAX);
        let first = tracked();
        let second = tracked();
        cache.insert(key(1, 1), first.clone(), 0);
        let (used, dropped) = cache.insert(key(1, 1), second.clone(), 0);
        assert!(Rc::ptr_eq(&used, &first));
        assert_eq!(dropped.len(), 1);
        assert_eq!(cache.len(), 1);
    }
}
