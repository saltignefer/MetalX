//! The backend's depth and writeback views by texture ID
//! (`MetalBackend::depth_views`, `writeback_views`), each map behind its
//! mutex with a counting filter over its IDs beside it.
//!
//! `VICTORY_METAL_PURE_TEX_FAST=1` ([`super::metal_pure_texture::fast`]):
//! the pure pass's texture write (`MetalBackend::texture_write`) asks the
//! filter before it takes a map's mutex. Each written texture slot asks
//! both maps; most textures are neither depth nor writeback, so their IDs
//! are in neither map and both locks are skipped.
//!
//! Lossless. Every change to a map goes through [`ViewsById`]'s methods,
//! under its mutex: an ID's bucket count goes up before the ID goes in and
//! down after it comes out. So at every instant each bucket's count is at
//! least the number of IDs of that bucket in the map (exactly that number
//! between changes), and a count read as 0 means the ID was not in the map
//! at the moment of the read. The locked lookup answers what the map holds
//! at the moment of the lock; a lookup racing a change could have been
//! ordered either way under the lock too. Where the count is not 0 the
//! lookup takes the lock as before. With the switch off nothing is asked:
//! every lookup takes the lock, as before.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

const BUCKET_BITS: u32 = 14;
const BUCKETS: usize = 1 << BUCKET_BITS;

/// The filter bucket of `id` (Fibonacci hashing: `gpuResourceID`s are
/// close together, so their low bits alone would crowd).
fn bucket(id: u64) -> usize {
    (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - BUCKET_BITS)) as usize
}

/// Views of type `V` by texture ID, with a counting filter over the IDs.
pub(crate) struct ViewsById<V> {
    map: Mutex<HashMap<u64, V>>,
    /// By [`bucket`]: how many IDs of that bucket the map holds (see the
    /// module notes for the order of changes).
    counts: Box<[AtomicU32]>,
}

impl<V> Default for ViewsById<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> ViewsById<V> {
    pub(crate) fn new() -> Self {
        Self { map: Mutex::new(HashMap::new()), counts: (0..BUCKETS).map(|_| AtomicU32::new(0)).collect() }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<u64, V>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds `make()` as `id`'s view unless `id` has one (`entry().or_insert_with()`).
    pub(crate) fn insert_with(&self, id: u64, make: impl FnOnce() -> V) {
        self.insert_if(id, || true, make);
    }

    /// Adds `make()` as `id`'s view if `allow()` holds under the map lock and
    /// `id` is vacant, serializing the check against concurrent `extract_if`.
    pub(crate) fn insert_if(&self, id: u64, allow: impl FnOnce() -> bool, make: impl FnOnce() -> V) {
        let mut map = self.lock();
        if !allow() {
            return;
        }
        if let Entry::Vacant(vacant) = map.entry(id) {
            // Before the ID goes in: a count is never below the map's.
            self.counts[bucket(id)].fetch_add(1, Ordering::SeqCst);
            vacant.insert(make());
        }
    }

    /// Takes out every view `take` picks; their IDs (`extract_if`).
    pub(crate) fn extract_if(&self, mut take: impl FnMut(&V) -> bool) -> Vec<u64> {
        let mut map = self.lock();
        let ids: Vec<u64> = map.extract_if(|_, view| take(&*view)).map(|(id, _)| id).collect();
        // After the IDs came out, still under the lock.
        for &id in &ids {
            self.counts[bucket(id)].fetch_sub(1, Ordering::SeqCst);
        }
        ids
    }

    /// Whether `id` has a view (under the lock).
    pub(crate) fn contains(&self, id: u64) -> bool {
        self.lock().contains_key(&id)
    }

    /// `false` only if `id` had no view at the moment of the read. No lock.
    pub(crate) fn may_hold(&self, id: u64) -> bool {
        self.counts[bucket(id)].load(Ordering::SeqCst) != 0
    }

    /// `id`'s view (under the lock).
    pub(crate) fn get_cloned(&self, id: u64) -> Option<V>
    where
        V: Clone,
    {
        self.lock().get(&id).cloned()
    }

    /// `id`'s view, as [`Self::get_cloned`]. `fast`: the filter is asked
    /// first, and where it rules `id` out the lock is skipped (`skipped`
    /// counts those).
    pub(crate) fn lookup(&self, id: u64, fast: bool, skipped: &mut u64) -> Option<V>
    where
        V: Clone,
    {
        if fast && !self.may_hold(id) {
            *skipped += 1;
            return None;
        }
        self.get_cloned(id)
    }

    /// For a slot rewritten with the texture ID it already holds: `id`'s
    /// view if `id` gained one after the slot was last synced. That happens
    /// when an SRV slot's view becomes the first writeback UAV, or when a
    /// released texture's ID is reused. `held` reports whether the slot
    /// already has a view from this map. Without a view in the slot, the
    /// lock is taken only if the filter admits `id`.
    pub(crate) fn gained(&self, id: u64, held: impl FnOnce() -> bool) -> Option<V>
    where
        V: Clone,
    {
        if !self.may_hold(id) || held() {
            return None;
        }
        self.get_cloned(id)
    }

    /// Tests: whether every bucket's count is exactly the number of IDs of
    /// that bucket in the map (holds between changes).
    #[cfg(test)]
    pub(crate) fn counts_match(&self) -> bool {
        let map = self.lock();
        let mut want = vec![0u32; BUCKETS];
        for &id in map.keys() {
            want[bucket(id)] += 1;
        }
        want.iter().zip(self.counts.iter()).all(|(&want, have)| have.load(Ordering::SeqCst) == want)
    }

    /// Tests: the IDs held, sorted.
    #[cfg(test)]
    pub(crate) fn ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.lock().keys().copied().collect();
        ids.sort_unstable();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    /// A texture as the side-view maps see it: an identity (the `Arc`
    /// `forget_texture` compares by pointer) and whether it is a depth or
    /// writeback texture.
    #[derive(Debug)]
    struct Tex {
        depth: bool,
        writeback: bool,
    }

    #[derive(Clone, Debug)]
    struct SideView {
        texture: Arc<Tex>,
        tag: u64,
    }

    impl PartialEq for SideView {
        fn eq(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.texture, &other.texture) && self.tag == other.tag
        }
    }

    /// One heap's slots and their side views, as `texture_write` leaves
    /// them: the entry's texture ID, and the slot's depth and writeback
    /// views (`heap.depth_views`, `heap.writeback_views`).
    #[derive(Default, PartialEq, Debug)]
    struct Heap {
        entries: BTreeMap<u32, Option<u64>>,
        depth: BTreeMap<u32, SideView>,
        writeback: BTreeMap<u32, SideView>,
        /// `view_snapshots.invalidate` calls.
        invalidations: u64,
    }

    impl Heap {
        /// `texture_write`'s tail for slot `index` with entry `texture`
        /// (`None`: a buffer or null entry; `texture_write` only ever gets
        /// texture entries, the general path's `write_slot` the rest and
        /// does the same here).
        fn write(&mut self, index: u32, texture: Option<u64>, maps: &Maps, fast: bool, skipped: &mut u64) {
            let old = self.entries.insert(index, texture).flatten();
            if old == texture {
                // `old == entry` (the real check compares the whole entry):
                // only the views the ID gained since (`adopt_gained_views`).
                let Some(id) = texture else { return };
                let depth = maps.depth.gained(id, || self.depth.contains_key(&index));
                let writeback = maps.writeback.gained(id, || self.writeback.contains_key(&index));
                if depth.is_none() && writeback.is_none() {
                    return;
                }
                if let Some(view) = depth {
                    self.depth.insert(index, view);
                }
                if let Some(view) = writeback {
                    self.writeback.insert(index, view);
                }
                self.invalidations += 1;
                return;
            }
            let depth = texture.and_then(|id| maps.depth.lookup(id, fast, skipped));
            if let Some(view) = depth {
                self.depth.insert(index, view);
                self.invalidations += 1;
            } else if self.depth.contains_key(&index) {
                self.depth.remove(&index);
                self.invalidations += 1;
            }
            let writeback = texture.and_then(|id| maps.writeback.lookup(id, fast, skipped));
            if let Some(view) = writeback {
                self.writeback.insert(index, view);
                self.invalidations += 1;
            } else if self.writeback.contains_key(&index) {
                self.writeback.remove(&index);
                self.invalidations += 1;
            }
        }

        /// `forget_heap_views`: slots holding a taken ID lose the views.
        fn forget(&mut self, ids: &[u64]) {
            let named: Vec<u32> = self.entries.iter().filter(|(_, id)| id.is_some_and(|id| ids.contains(&id))).map(|(&slot, _)| slot).collect();
            for slot in named {
                if self.depth.remove(&slot).is_some() { self.invalidations += 1; }
                if self.writeback.remove(&slot).is_some() { self.invalidations += 1; }
            }
        }
    }

    #[derive(Default)]
    struct Maps {
        depth: ViewsById<SideView>,
        writeback: ViewsById<SideView>,
    }

    impl Maps {
        /// `remember_depth_view` and `remember_writeback_view` for view `id` of `texture`.
        fn remember(&self, id: u64, texture: &Arc<Tex>, unordered: bool, tag: u64) {
            if texture.depth {
                self.depth.insert_with(id, || SideView { texture: Arc::clone(texture), tag });
            }
            if unordered && texture.writeback {
                self.writeback.insert_with(id, || SideView { texture: Arc::clone(texture), tag });
            }
        }

        /// `forget_texture`: the texture's views go from both maps; their IDs.
        fn forget(&self, texture: &Arc<Tex>) -> Vec<u64> {
            let mut ids = Vec::new();
            if texture.writeback {
                ids.extend(self.writeback.extract_if(|view| Arc::ptr_eq(&view.texture, texture)));
            }
            if texture.depth {
                ids.extend(self.depth.extract_if(|view| Arc::ptr_eq(&view.texture, texture)));
            }
            ids
        }
    }

    fn rng(mut state: u64) -> impl FnMut() -> u64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// The switch on and off, side by side over the same random history
    /// of view registrations, texture releases and slot writes (texture to
    /// texture, buffer to texture, texture to buffer, depth and writeback
    /// textures, IDs reused after a release): every slot's entry, depth
    /// view and writeback view, every snapshot invalidation and both maps
    /// are the same after every step, and the counts match the maps.
    #[test]
    fn the_filtered_lookup_leaves_every_slot_as_the_locked_one() {
        for seed in 1..=40u64 {
            let mut next = rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
            let (slow, fast) = (Maps::default(), Maps::default());
            let (mut slow_heap, mut fast_heap) = (Heap::default(), Heap::default());
            // Live textures and their view IDs; IDs come from a small pool so they are reused.
            let mut live: Vec<(Arc<Tex>, Vec<u64>)> = Vec::new();
            let (mut skipped_slow, mut skipped_fast) = (0u64, 0u64);
            let id_pool = 1 + next() % 600;
            for step in 0..4_000u32 {
                match next() % 16 {
                    // A new texture: about 1 in 8 depth, 1 in 8 writeback.
                    0 | 1 => {
                        let kind = next() % 8;
                        live.push((Arc::new(Tex { depth: kind == 0, writeback: kind == 1 }), Vec::new()));
                    }
                    // A view of a live texture: registered as the backend would.
                    2..=4 if !live.is_empty() => {
                        let at = (next() % live.len() as u64) as usize;
                        let id = 0x1_0000_0000 + next() % id_pool;
                        let unordered = next() % 2 == 0;
                        let tag = next();
                        let (texture, ids) = &mut live[at];
                        slow.remember(id, texture, unordered, tag);
                        fast.remember(id, texture, unordered, tag);
                        ids.push(id);
                    }
                    // A release: views go from the maps, then from the slots.
                    5 if !live.is_empty() => {
                        let at = (next() % live.len() as u64) as usize;
                        let (texture, _) = live.swap_remove(at);
                        let (mut a, mut b) = (slow.forget(&texture), fast.forget(&texture));
                        a.sort_unstable();
                        b.sort_unstable();
                        assert_eq!(a, b, "seed {seed} step {step}");
                        slow_heap.forget(&a);
                        fast_heap.forget(&b);
                    }
                    // Texture to buffer (or null).
                    6 | 7 => {
                        let slot = (next() % 256) as u32;
                        slow_heap.write(slot, None, &slow, false, &mut skipped_slow);
                        fast_heap.write(slot, None, &fast, true, &mut skipped_fast);
                    }
                    // A texture write: an ID some view has (live, released or never registered).
                    _ => {
                        let slot = (next() % 256) as u32;
                        let id = match (next() % 4, live.is_empty()) {
                            (0, _) | (_, true) => 0x1_0000_0000 + next() % (id_pool + 64),
                            _ => {
                                let ids = &live[(next() % live.len() as u64) as usize].1;
                                if ids.is_empty() { 0x1_0000_0000 + next() % id_pool } else { ids[(next() % ids.len() as u64) as usize] }
                            }
                        };
                        slow_heap.write(slot, Some(id), &slow, false, &mut skipped_slow);
                        fast_heap.write(slot, Some(id), &fast, true, &mut skipped_fast);
                        // A written slot holds exactly its ID's views, same entry or not.
                        assert_eq!(fast_heap.depth.get(&slot), fast.depth.get_cloned(id).as_ref(), "seed {seed} step {step}");
                        assert_eq!(fast_heap.writeback.get(&slot), fast.writeback.get_cloned(id).as_ref(), "seed {seed} step {step}");
                    }
                }
                assert_eq!(slow_heap, fast_heap, "seed {seed} step {step}");
                assert_eq!(slow.depth.ids(), fast.depth.ids(), "seed {seed} step {step}");
                assert_eq!(slow.writeback.ids(), fast.writeback.ids(), "seed {seed} step {step}");
                assert!(fast.depth.counts_match() && fast.writeback.counts_match(), "seed {seed} step {step}");
            }
            assert_eq!(skipped_slow, 0, "off: every lookup takes the lock");
            assert!(skipped_fast > 0, "seed {seed}: the filter never skipped a lock");
        }
    }

    /// An SRV slot rewritten as the view's first writeback UAV: the same
    /// texture ID, so the same entry bytes. The slot joins the writeback
    /// map and the view snapshots are invalidated, so the next dispatch
    /// reads the UAV back. Then a UAV -> SRV rewrite of the same bytes keeps
    /// the slot (the maps go by ID, not by role) without another invalidation.
    #[test]
    fn an_srv_slot_rewritten_as_the_first_writeback_uav_joins_the_writeback_map() {
        for fast in [false, true] {
            let maps = Maps::default();
            let mut heap = Heap::default();
            let mut skipped = 0;
            let texture = Arc::new(Tex { depth: false, writeback: true });
            let id = 0x1_0000_0042;
            // SRV: `remember_writeback_view` registers nothing for a sampled view.
            maps.remember(id, &texture, false, 1);
            heap.write(5, Some(id), &maps, fast, &mut skipped);
            assert!(heap.writeback.is_empty());
            let before = heap.invalidations;
            // First UAV of the same view: same ID, same entry.
            maps.remember(id, &texture, true, 1);
            heap.write(5, Some(id), &maps, fast, &mut skipped);
            assert_eq!(heap.writeback.get(&5), maps.writeback.get_cloned(id).as_ref(), "fast {fast}");
            assert!(heap.writeback.contains_key(&5), "fast {fast}");
            assert_eq!(heap.invalidations, before + 1, "fast {fast}");
            // UAV -> SRV of the same bytes: nothing left to adopt.
            heap.write(5, Some(id), &maps, fast, &mut skipped);
            assert!(heap.writeback.contains_key(&5));
            assert_eq!(heap.invalidations, before + 1, "fast {fast}");
        }
    }

    /// A released texture's ID reused by a depth texture: a slot still
    /// holding that ID's entry is rewritten with the same bytes and gains
    /// the depth view.
    #[test]
    fn a_slot_rewritten_with_a_reused_id_gains_its_new_depth_view() {
        let maps = Maps::default();
        let mut heap = Heap::default();
        let mut skipped = 0;
        let id = 0x1_0000_0077;
        let color = Arc::new(Tex { depth: false, writeback: false });
        maps.remember(id, &color, false, 1);
        heap.write(9, Some(id), &maps, true, &mut skipped);
        heap.forget(&maps.forget(&color));
        let depth = Arc::new(Tex { depth: true, writeback: false });
        maps.remember(id, &depth, false, 2);
        let before = heap.invalidations;
        heap.write(9, Some(id), &maps, true, &mut skipped);
        assert_eq!(heap.depth.get(&9), maps.depth.get_cloned(id).as_ref());
        assert!(heap.depth.contains_key(&9));
        assert_eq!(heap.invalidations, before + 1);
    }

    /// `gained`: no view without a lock where the filter rules the ID out
    /// or the slot already has one; otherwise the map's view.
    #[test]
    fn gained_answers_only_for_a_slot_without_the_view() {
        let views: ViewsById<u32> = ViewsById::new();
        assert_eq!(views.gained(3, || panic!("filtered out: the slot is not asked")), None);
        views.insert_with(3, || 30);
        assert_eq!(views.gained(3, || true), None);
        assert_eq!(views.gained(3, || false), Some(30));
    }

    /// The filter's one-way promise, against the map itself: wherever
    /// `may_hold` says no, the map does not hold the ID; and every ID the
    /// map holds is let through.
    #[test]
    fn may_hold_is_never_wrong_about_a_held_id() {
        let mut next = rng(0xD1B5_4A32_D192_ED03);
        let views: ViewsById<u64> = ViewsById::new();
        let mut model = std::collections::HashSet::new();
        for _ in 0..50_000 {
            let id = next() % 3_000;
            if next() % 3 == 0 {
                let taken = views.extract_if(|&v| v == id);
                assert_eq!(taken.is_empty(), !model.remove(&id));
            } else {
                views.insert_with(id, || id);
                model.insert(id);
            }
            let probe = next() % 3_000;
            if !views.may_hold(probe) { assert!(!views.contains(probe)); }
            assert!(model.iter().all(|&held| views.may_hold(held)));
        }
        assert!(views.counts_match());
    }

    /// `insert_with` keeps the first view of an ID (`or_insert_with`) and
    /// counts it once; `extract_if` counts down only what it took.
    #[test]
    fn an_id_is_counted_once_however_often_it_is_remembered() {
        let views: ViewsById<u32> = ViewsById::new();
        for n in 0..5 { views.insert_with(7, || n); }
        assert_eq!(views.get_cloned(7), Some(0));
        assert!(views.counts_match());
        assert_eq!(views.extract_if(|&v| v == 1), Vec::<u64>::new());
        assert!(views.may_hold(7));
        assert_eq!(views.extract_if(|&v| v == 0), vec![7]);
        // The only ID: its bucket is empty again.
        assert!(!views.may_hold(7));
        assert!(views.counts_match());
        let mut skipped = 0;
        assert_eq!(views.lookup(7, true, &mut skipped), None);
        assert_eq!(views.lookup(7, false, &mut skipped), None);
        assert_eq!(skipped, 1);
    }

    /// Racing registrations and releases on other threads never make
    /// `may_hold` deny an ID that stays in the map throughout, and the
    /// counts match the map once they stop.
    #[test]
    fn may_hold_never_denies_a_held_id_under_racing_changes() {
        let views: Arc<ViewsById<u64>> = Arc::new(ViewsById::new());
        let kept: Vec<u64> = (0..256).map(|i| i * 7_919).collect();
        for &id in &kept { views.insert_with(id, || id); }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let churn: Vec<_> = (0..3u64).map(|t| {
            let (views, stop) = (Arc::clone(&views), Arc::clone(&stop));
            std::thread::spawn(move || {
                let mut next = rng(0xA076_1D64_78BD_642F ^ (t + 1));
                // IDs the kept set never uses, sharing its buckets now and then.
                while !stop.load(Ordering::Relaxed) {
                    let id = 1 + 2 * (next() % 100_000) + 3_000_000 * (t + 1);
                    views.insert_with(id, || id);
                    views.extract_if(|&v| v == id);
                }
            })
        }).collect();
        for _ in 0..200 {
            for &id in &kept { assert!(views.may_hold(id), "{id} denied while held"); }
        }
        stop.store(true, Ordering::Relaxed);
        for thread in churn { thread.join().unwrap(); }
        assert!(views.counts_match());
        assert_eq!(views.ids(), { let mut k = kept.clone(); k.sort_unstable(); k });
    }
}
