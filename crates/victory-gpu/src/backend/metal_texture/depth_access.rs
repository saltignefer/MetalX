//! The depth subresources a run of draws or dispatches names, kept in O(1)
//! per command.
//!
//! A shader's depth access is the subresources its heap's depth views name:
//! native reads, shadow reads and shadow writes. Ring-buffered descriptor
//! heaps hold many slots naming the same few views. Unresolved slots can
//! name the whole heap, but a draw's explicit texture layouts can rule out
//! some UAV writes. [`DepthResolver`] deduplicates each selection once per
//! submission. A [`DepthBatch`] merges each distinct part once per pass.
//!
//! A subresource key holds its texture's Metal handle, so every view naming
//! a key names the same texture: merging a part again changes nothing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;
use std::sync::{Arc, OnceLock, Weak};

use super::metal_depth_sync::{
    DepthMap, DepthPass, DepthSparse, DepthSubresource, DepthWriteKinds, SPARSE_MIN_PART, depth_sparse,
    sparse_counts::{self, Count as SparseCount},
};

pub(super) type DepthTargetsOf<T> = BTreeMap<DepthSubresource, T>;

pub(crate) type DepthWriteExclusions<T> = BTreeMap<usize, Weak<T>>;

/// Within one command list, the texture instances whose last explicit
/// layout forbids shader writes through a UAV.
pub(crate) struct DepthWriteScope<T>(Option<Arc<DepthWriteExclusions<T>>>);

impl<T> Default for DepthWriteScope<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> DepthWriteScope<T> {
    pub(crate) fn snapshot(&self) -> Option<Arc<DepthWriteExclusions<T>>> {
        self.0.clone()
    }

    pub(crate) fn forget(&mut self) {
        self.0 = None;
    }

    pub(crate) fn transition(&mut self, resource: usize, excluded: Option<Weak<T>>) {
        let previous = self.0.as_deref().and_then(|scope| scope.get(&resource));
        if let Some(texture) = excluded {
            if !previous.is_some_and(|previous| Weak::ptr_eq(previous, &texture)) {
                Arc::make_mut(self.0.get_or_insert_with(Arc::default)).insert(resource, texture);
            }
        } else if previous.is_some() {
            let scope = Arc::make_mut(self.0.as_mut().unwrap());
            scope.remove(&resource);
            if scope.is_empty() {
                self.forget();
            }
        }
    }
}

pub(crate) fn depth_write_excluded<T>(
    scope: &DepthWriteExclusions<T>,
    resource: usize,
    texture: &Arc<T>,
) -> bool {
    scope.get(&resource).is_some_and(|excluded| excluded.as_ptr() == Arc::as_ptr(texture))
}

/// Explicit texture states that forbid UAV access. COMMON and console
/// extension bits provide no proof about what follows.
pub(crate) fn legacy_depth_excludes_uav(state: u32) -> bool {
    const EXCLUSIVE: u32 = 0x10 | 0x20 | 0x40 | 0x80 | 0x400 | 0x800 | 0x1000 | 0x2000;
    state != 0 && state & !EXCLUSIVE == 0
}

pub(crate) enum DepthTransitionRange {
    Subresource(u32),
    Region { first: [u32; 3], count: [u32; 3] },
}

impl DepthTransitionRange {
    pub(crate) fn covers(self, extent: [u32; 3]) -> bool {
        match self {
            Self::Subresource(index) => index == u32::MAX || (index == 0 && extent == [1; 3]),
            Self::Region { first, count } => first == [0; 3] && count == extent,
        }
    }
}

/// One depth view in a descriptor heap.
pub(super) trait DepthHeapView<'a> {
    type Target: Copy;

    fn shadow(&self) -> bool;
    fn write_kind(&self) -> DepthWriteKinds;

    /// Every mip and slice of the view.
    fn add_targets(&'a self, targets: &mut DepthTargetsOf<Self::Target>);
}

/// The views of `heap` at `slots`; `None` names every view in the heap.
fn each_view<'a, V>(heap: &'a BTreeMap<u32, V>, slots: Option<&[u32]>, visit: impl FnMut(&'a V)) {
    match slots {
        Some(slots) => slots
            .iter()
            .filter_map(|slot| heap.get(slot))
            .for_each(visit),
        None => heap.values().for_each(visit),
    }
}

/// The deduplicated subresources the read views of one access name.
#[derive(Clone)]
pub(super) struct DepthReads<T> {
    native: Vec<(DepthSubresource, T)>,
    shadow: Vec<(DepthSubresource, T)>,
    /// `VICTORY_METAL_DEPTH_SPARSE`, built at the first ask: the shadow
    /// keys (held past the submission by the shadow ordering), and where in
    /// `native` each run of one target starts (the title encoder's
    /// textures). Neither names `T`, so the part stays covariant in it.
    shadow_keys: OnceLock<Arc<[DepthSubresource]>>,
    native_targets: OnceLock<Vec<u32>>,
}

impl<T> Default for DepthReads<T> {
    fn default() -> Self {
        Self::from_lists(Vec::new(), Vec::new())
    }
}

impl<T> DepthReads<T> {
    fn from_lists(native: Vec<(DepthSubresource, T)>, shadow: Vec<(DepthSubresource, T)>) -> Self {
        Self { native, shadow, shadow_keys: OnceLock::new(), native_targets: OnceLock::new() }
    }

    fn shadow_keys(&self) -> Arc<[DepthSubresource]> {
        self.shadow_keys.get_or_init(|| self.shadow.iter().map(|&(key, _)| key).collect()).clone()
    }
}

impl<T: Copy> DepthReads<T> {
    pub(super) fn of<'a, V: DepthHeapView<'a, Target = T>>(
        heap: &'a BTreeMap<u32, V>,
        slots: Option<&[u32]>,
    ) -> Self {
        let (mut native, mut shadow) = (BTreeMap::new(), BTreeMap::new());
        each_view(heap, slots, |view| {
            view.add_targets(if view.shadow() {
                &mut shadow
            } else {
                &mut native
            })
        });
        Self::from_lists(native.into_iter().collect(), shadow.into_iter().collect())
    }
}

/// The deduplicated shadow subresources the write views of one access name.
#[derive(Clone)]
pub(super) struct DepthWrites<T> {
    shadow: Vec<(DepthSubresource, T)>,
    /// Named by resolved slots, not by every view of the heap.
    resolved: bool,
}

impl<T> Default for DepthWrites<T> {
    fn default() -> Self {
        Self { shadow: Vec::new(), resolved: true }
    }
}

impl<T: Copy> DepthWrites<T> {
    pub(super) fn of<'a, V: DepthHeapView<'a, Target = T>>(
        heap: &'a BTreeMap<u32, V>,
        slots: Option<&[u32]>,
        kinds: DepthWriteKinds,
        writable: impl Fn(&V) -> bool,
    ) -> Self {
        let mut shadow = BTreeMap::new();
        each_view(heap, slots, |view| {
            if view.shadow() && kinds.includes(view.write_kind()) && writable(view) {
                view.add_targets(&mut shadow);
            }
        });
        Self {
            shadow: shadow.into_iter().collect(),
            resolved: slots.is_some(),
        }
    }
}

impl<T: Copy> DepthReads<T> {
    /// The same subresources and targets (`same`), in the same order.
    pub(super) fn same(&self, other: &Self, same: impl Fn(T, T) -> bool) -> bool {
        same_list(&self.native, &other.native, &same) && same_list(&self.shadow, &other.shadow, &same)
    }
}

impl<T: Copy> DepthWrites<T> {
    pub(super) fn same(&self, other: &Self, same: impl Fn(T, T) -> bool) -> bool {
        self.resolved == other.resolved && same_list(&self.shadow, &other.shadow, &same)
    }
}

impl<T: Copy> DepthReads<T> {
    /// The same part with each target mapped.
    pub(super) fn map<U>(&self, f: impl Fn(T) -> U) -> DepthReads<U> {
        DepthReads::from_lists(map_list(&self.native, &f), map_list(&self.shadow, &f))
    }

    /// Subresources it names.
    pub(super) fn len(&self) -> usize {
        self.native.len() + self.shadow.len()
    }
}

impl<T: Copy> DepthWrites<T> {
    pub(super) fn map<U>(&self, f: impl Fn(T) -> U) -> DepthWrites<U> {
        DepthWrites { shadow: map_list(&self.shadow, &f), resolved: self.resolved }
    }

    pub(super) fn len(&self) -> usize {
        self.shadow.len()
    }
}

fn map_list<T: Copy, U>(list: &[(DepthSubresource, T)], f: &impl Fn(T) -> U) -> Vec<(DepthSubresource, U)> {
    list.iter().map(|&(key, target)| (key, f(target))).collect()
}

/// What one slot's view put into a [`WholeParts`]: its signature (what
/// [`DepthReads::of`] and [`DepthWrites::of`] read of it) and the keys.
struct SlotPart<S> {
    sig: S,
    shadow: bool,
    kind: DepthWriteKinds,
    keys: Vec<DepthSubresource>,
}

/// The parts of every view of one heap (unresolved slots), kept up to date
/// across changes of the heap's views instead of built again
/// (`VICTORY_METAL_PART_CACHE=2`).
///
/// Per subresource the slots naming it, in slot order, with their targets
/// (and, for shadow views, their write kind): a part takes the last one,
/// as a fresh build does (later views overwrite earlier ones in its map),
/// and removing one slot's view leaves the others. [`Self::patch`] finds
/// the changed slots by comparing each slot's view signature with the one
/// recorded, so no change of the views can go unseen.
pub(super) struct WholeParts<T, S> {
    slots: BTreeMap<u32, SlotPart<S>>,
    native: BTreeMap<DepthSubresource, Vec<(u32, T)>>,
    shadow: BTreeMap<DepthSubresource, Vec<(u32, T, DepthWriteKinds)>>,
}

impl<T, S> Default for WholeParts<T, S> {
    fn default() -> Self {
        Self { slots: BTreeMap::new(), native: BTreeMap::new(), shadow: BTreeMap::new() }
    }
}

impl<T: Copy, S: Copy + Eq> WholeParts<T, S> {
    /// Brings the parts to `heap`'s views: the slots whose view changed,
    /// appeared or went away. `sig` must tell apart any two views whose
    /// targets differ; `keep` turns a view's target into a kept one.
    /// Returns the number of slots changed.
    pub(super) fn patch<'a, V: DepthHeapView<'a>>(
        &mut self,
        heap: &'a BTreeMap<u32, V>,
        sig: impl Fn(&V) -> S,
        keep: impl Fn(V::Target) -> T,
    ) -> usize {
        let mut changed: Vec<(u32, Option<&'a V>)> = Vec::new();
        let mut recorded = self.slots.iter().peekable();
        for (&slot, view) in heap {
            while let Some((&old, _)) = recorded.next_if(|&(&old, _)| old < slot) {
                changed.push((old, None));
            }
            let same = recorded.next_if(|&(&old, _)| old == slot).is_some_and(|(_, part)| {
                part.sig == sig(view) && part.shadow == view.shadow() && part.kind == view.write_kind()
            });
            if !same {
                changed.push((slot, Some(view)));
            }
        }
        changed.extend(recorded.map(|(&old, _)| (old, None)));
        for &(slot, view) in &changed {
            self.remove(slot);
            if let Some(view) = view {
                self.add(slot, view, &sig, &keep);
            }
        }
        changed.len()
    }

    /// [`Self::patch`] of only `slots` (sorted, deduplicated):
    /// `VICTORY_METAL_PART_CACHE_DELTA`, when every slot whose view can
    /// differ from the recorded one is among them. Each slot is compared
    /// and changed as `patch` does, so the parts and the count come out the
    /// same as `patch`'s.
    pub(super) fn patch_slots<'a, V: DepthHeapView<'a>>(
        &mut self,
        heap: &'a BTreeMap<u32, V>,
        slots: &[u32],
        sig: impl Fn(&V) -> S,
        keep: impl Fn(V::Target) -> T,
    ) -> usize {
        let mut changed = 0;
        for &slot in slots {
            let view = heap.get(&slot);
            let same = match (self.slots.get(&slot), view) {
                (None, None) => true,
                (Some(part), Some(view)) => part.sig == sig(view) && part.shadow == view.shadow() && part.kind == view.write_kind(),
                _ => false,
            };
            if !same {
                self.remove(slot);
                if let Some(view) = view {
                    self.add(slot, view, &sig, &keep);
                }
                changed += 1;
            }
        }
        changed
    }

    /// Element for element the same record (the shadow check of
    /// `VICTORY_METAL_PART_CACHE_DELTA`); the first difference, if any.
    pub(super) fn diff(&self, other: &Self) -> Option<String>
    where
        T: PartialEq + std::fmt::Debug,
        S: std::fmt::Debug,
    {
        if self.slots.len() != other.slots.len() {
            return Some(format!("slots {} vs {}", self.slots.len(), other.slots.len()));
        }
        for ((&a, x), (&b, y)) in self.slots.iter().zip(&other.slots) {
            if a != b || x.sig != y.sig || x.shadow != y.shadow || x.kind != y.kind || x.keys != y.keys {
                return Some(format!("slot {a} ({:?}) vs slot {b} ({:?})", x.sig, y.sig));
            }
        }
        if self.native != other.native {
            let at = self.native.iter().zip(&other.native).find(|(x, y)| x != y).map(|(x, _)| *x.0);
            return Some(format!("native lists ({} vs {}), first at {at:?}", self.native.len(), other.native.len()));
        }
        if self.shadow != other.shadow {
            let at = self.shadow.iter().zip(&other.shadow).find(|(x, y)| x != y).map(|(x, _)| *x.0);
            return Some(format!("shadow lists ({} vs {}), first at {at:?}", self.shadow.len(), other.shadow.len()));
        }
        None
    }

    fn remove(&mut self, slot: u32) {
        let Some(part) = self.slots.remove(&slot) else { return };
        for key in part.keys {
            if part.shadow {
                if let Some(list) = self.shadow.get_mut(&key) {
                    list.retain(|entry| entry.0 != slot);
                    if list.is_empty() {
                        self.shadow.remove(&key);
                    }
                }
            } else if let Some(list) = self.native.get_mut(&key) {
                list.retain(|entry| entry.0 != slot);
                if list.is_empty() {
                    self.native.remove(&key);
                }
            }
        }
    }

    fn add<'a, V: DepthHeapView<'a>>(&mut self, slot: u32, view: &'a V, sig: &impl Fn(&V) -> S, keep: &impl Fn(V::Target) -> T) {
        let mut targets = BTreeMap::new();
        view.add_targets(&mut targets);
        let (shadow, kind) = (view.shadow(), view.write_kind());
        for (&key, &target) in &targets {
            let target = keep(target);
            if shadow {
                let list = self.shadow.entry(key).or_default();
                let at = list.partition_point(|entry| entry.0 < slot);
                list.insert(at, (slot, target, kind));
            } else {
                let list = self.native.entry(key).or_default();
                let at = list.partition_point(|entry| entry.0 < slot);
                list.insert(at, (slot, target));
            }
        }
        self.slots.insert(slot, SlotPart { sig: sig(view), shadow, kind, keys: targets.into_keys().collect() });
    }

    /// The reads of every view: [`DepthReads::of`] with no slots.
    pub(super) fn reads(&self) -> DepthReads<T> {
        let last = |list: &Vec<(u32, T)>| list.last().map(|entry| entry.1);
        DepthReads::from_lists(
            self.native.iter().filter_map(|(&key, list)| last(list).map(|t| (key, t))).collect(),
            self.shadow.iter().filter_map(|(&key, list)| list.last().map(|entry| (key, entry.1))).collect(),
        )
    }

    /// The unscoped writes of every view of `kinds`: [`DepthWrites::of`]
    /// with no slots.
    pub(super) fn writes(&self, kinds: DepthWriteKinds) -> DepthWrites<T> {
        DepthWrites {
            shadow: self.shadow.iter().filter_map(|(&key, list)| {
                list.iter().rev().find(|entry| kinds.includes(entry.2)).map(|entry| (key, entry.1))
            }).collect(),
            resolved: false,
        }
    }

    /// Views recorded.
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }
}

fn same_list<T: Copy>(a: &[(DepthSubresource, T)], b: &[(DepthSubresource, T)], same: &impl Fn(T, T) -> bool) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.0 == y.0 && same(x.1, y.1))
}

/// Where a resolver gets a part it has not resolved in this submission: built
/// from the views (`build`), or from a cache that kept an equal one.
pub(super) trait PartVia<T> {
    fn reads(&mut self, heap: u64, slots: Option<&[u32]>, build: &mut dyn FnMut() -> DepthReads<T>) -> DepthReads<T>;
    /// `scoped`: the writes depend on a draw's write scope too.
    fn writes(&mut self, heap: u64, slots: Option<&[u32]>, kinds: DepthWriteKinds, scoped: bool,
        build: &mut dyn FnMut() -> DepthWrites<T>) -> DepthWrites<T>;
}

/// Always builds.
#[cfg(test)]
pub(super) struct Build;

#[cfg(test)]
impl<T> PartVia<T> for Build {
    fn reads(&mut self, _: u64, _: Option<&[u32]>, build: &mut dyn FnMut() -> DepthReads<T>) -> DepthReads<T> {
        build()
    }

    fn writes(&mut self, _: u64, _: Option<&[u32]>, _: DepthWriteKinds, _: bool, build: &mut dyn FnMut() -> DepthWrites<T>) -> DepthWrites<T> {
        build()
    }
}

/// Parts of one kind resolved in a submission. The heap snapshot is fixed for
/// the submission, so the same descriptor selection resolves to the same part.
struct DepthParts<K, P> {
    ids: HashMap<K, usize>,
    /// `VICTORY_METAL_CHEAP_JOIN=1`: the ids by a word hash of the same keys
    /// (the slot lists are hashed for every command). Ids are handed out in
    /// the same order either way.
    fast_ids: WordMap<K, usize>,
    fast: bool,
    parts: Vec<P>,
}

impl<K, P: Default> DepthParts<K, P> {
    fn new(fast: bool) -> Self {
        // Part 0 is the empty access of a heap without depth views.
        Self {
            ids: HashMap::new(),
            fast_ids: HashMap::default(),
            fast,
            parts: vec![P::default()],
        }
    }
}

type WordMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<WordHasher>>;

/// A multiply-rotate hash taking byte runs (a slot list) eight bytes at a
/// time: `crate::fx` takes them one byte at a time.
#[derive(Default)]
struct WordHasher(u64);

impl WordHasher {
    fn word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.word(u64::from_le_bytes(chunk.try_into().expect("8 bytes")));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            // The length tells a short tail from zero bytes.
            self.word(u64::from_le_bytes(last) ^ ((rest.len() as u64) << 59));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.word(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.word(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.word(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.word(value as u64);
    }
}

impl<K: Eq + Hash, P> DepthParts<K, P> {
    fn resolve(&mut self, key: K, build: impl FnOnce() -> P) -> usize {
        let parts = &mut self.parts;
        let add = move || {
            parts.push(build());
            parts.len() - 1
        };
        if self.fast {
            *self.fast_ids.entry(key).or_insert_with(add)
        } else {
            *self.ids.entry(key).or_insert_with(add)
        }
    }
}

/// The resolved depth access of one command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct DepthAccessId {
    reads: usize,
    writes: usize,
}

impl DepthAccessId {
    /// A command whose heap holds no depth views.
    pub(super) const EMPTY: Self = Self {
        reads: 0,
        writes: 0,
    };
}

/// Resolves and remembers the depth access of each (heap, slots) in one
/// submission.
pub(super) struct DepthResolver<'k, T> {
    /// Shared, so a sparse pass can keep a part by reference.
    reads: DepthParts<(u64, Option<&'k [u32]>), Arc<DepthReads<T>>>,
    writes: DepthParts<(u64, Option<&'k [u32]>, DepthWriteKinds, usize), DepthWrites<T>>,
}

impl<T> Default for DepthResolver<'_, T> {
    fn default() -> Self {
        Self::with_fast_ids(cheap_join() == CheapJoin::On)
    }
}

impl<T> DepthResolver<'_, T> {
    /// `fast`: part ids by a word hash (`VICTORY_METAL_CHEAP_JOIN=1`).
    pub(super) fn with_fast_ids(fast: bool) -> Self {
        Self {
            reads: DepthParts::new(fast),
            writes: DepthParts::new(fast),
        }
    }
}

impl<'k, T: Copy> DepthResolver<'k, T> {
    #[cfg(test)]
    fn resolve<'a, V: DepthHeapView<'a, Target = T>>(
        &mut self,
        heap: Option<(u64, &'a BTreeMap<u32, V>)>,
        reads: Option<&'k [u32]>,
        writes: Option<&'k [u32]>,
        write_kinds: DepthWriteKinds,
    ) -> DepthAccessId {
        self.resolve_scoped(heap, reads, writes, write_kinds, None::<&()>, |_, _| true)
    }

    /// Resolve the bound heap's read and write slots. For an unbounded write,
    /// the immutable scope is an additional bound and part of the cache key.
    #[cfg(test)]
    pub(super) fn resolve_scoped<'a, V: DepthHeapView<'a, Target = T>, S>(
        &mut self,
        heap: Option<(u64, &'a BTreeMap<u32, V>)>,
        reads: Option<&'k [u32]>,
        writes: Option<&'k [u32]>,
        write_kinds: DepthWriteKinds,
        scope: Option<&'k S>,
        writable: impl Fn(&S, &V) -> bool,
    ) -> DepthAccessId {
        self.resolve_scoped_via(heap, reads, writes, write_kinds, scope, writable, &mut Build)
    }

    /// [`Self::resolve_scoped`], parts this submission has not resolved yet
    /// taken through `via`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_scoped_via<'a, V: DepthHeapView<'a, Target = T>, S>(
        &mut self,
        heap: Option<(u64, &'a BTreeMap<u32, V>)>,
        reads: Option<&'k [u32]>,
        writes: Option<&'k [u32]>,
        write_kinds: DepthWriteKinds,
        scope: Option<&'k S>,
        writable: impl Fn(&S, &V) -> bool,
        via: &mut dyn PartVia<T>,
    ) -> DepthAccessId {
        self.resolve_scoped_via_opt(
            heap,
            reads,
            writes,
            write_kinds,
            scope,
            writable,
            via,
            super::metal_plan_pso_depth_fast::is_on(),
        )
    }

    /// [`Self::resolve_scoped_via`] with explicit `empty_fast` control.
    ///
    /// Safety invariant: ONLY `Some(&[])` (known empty slot slice) short-circuits
    /// to part `0` (`DepthReads::default()` / `DepthWrites::default()`). `None`
    /// means unbounded (every view in the heap) and NEVER short-circuits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_scoped_via_opt<'a, V: DepthHeapView<'a, Target = T>, S>(
        &mut self,
        heap: Option<(u64, &'a BTreeMap<u32, V>)>,
        reads: Option<&'k [u32]>,
        writes: Option<&'k [u32]>,
        write_kinds: DepthWriteKinds,
        scope: Option<&'k S>,
        writable: impl Fn(&S, &V) -> bool,
        via: &mut dyn PartVia<T>,
        empty_fast: bool,
    ) -> DepthAccessId {
        let Some((handle, views)) = heap else {
            return DepthAccessId::EMPTY;
        };
        // Exact slots have already proved their reachability. A dynamic
        // write can only target depth views of its shader's texture type.
        let kinds = if writes.is_some() { DepthWriteKinds::ALL } else { write_kinds };
        let scope = scope.filter(|_| writes.is_none());
        let scope_id = scope.map_or(0, |scope| std::ptr::from_ref(scope) as usize);
        let reads_id = if empty_fast && reads.is_some_and(<[u32]>::is_empty) {
            0
        } else {
            self.reads
                .resolve((handle, reads), || Arc::new(via.reads(handle, reads, &mut || DepthReads::of(views, reads))))
        };
        let writes_id = if empty_fast && writes.is_some_and(<[u32]>::is_empty) {
            0
        } else {
            self.writes
                .resolve((handle, writes, kinds, scope_id), || {
                    via.writes(handle, writes, kinds, scope.is_some(), &mut || {
                        DepthWrites::of(views, writes, kinds, |view| scope.is_none_or(|scope| writable(scope, view)))
                    })
                })
        };
        DepthAccessId {
            reads: reads_id,
            writes: writes_id,
        }
    }

    pub(super) fn access<'r>(
        &'r self,
        id: DepthAccessId,
        attachment: Option<AttachedDepth>,
        extra_native: Option<&'r DepthTargetsOf<T>>,
    ) -> DepthAccess<'r, T> {
        DepthAccess {
            id,
            reads: &self.reads.parts[id.reads],
            writes: &self.writes.parts[id.writes],
            attachment,
            extra_native,
        }
    }
}

/// The mip and slice of a render pass's depth attachment. During the pass the
/// attachment is authoritative for them; other mips and slices of the same
/// texture can be UAVs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct AttachedDepth {
    pub(super) texture: u64,
    pub(super) level: u16,
    pub(super) slice: u16,
}

impl AttachedDepth {
    fn covers(self, key: &DepthSubresource) -> bool {
        key.texture == self.texture && key.level == self.level && key.slice == self.slice
    }
}

/// The depth access of one command.
#[derive(Clone, Copy)]
pub(super) struct DepthAccess<'r, T> {
    id: DepthAccessId,
    reads: &'r Arc<DepthReads<T>>,
    writes: &'r DepthWrites<T>,
    /// Shadow reads and writes of this subresource are the attachment's.
    attachment: Option<AttachedDepth>,
    /// Native reads outside the heap (the ambient helper's depth).
    extra_native: Option<&'r DepthTargetsOf<T>>,
}

impl<T: Copy> DepthAccess<'_, T> {
    /// Every subresource the command's access names, with its target
    /// (`VICTORY_METAL_DEPTH_CENSUS`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn named(&self) -> impl Iterator<Item = (DepthSubresource, T)> + '_ {
        self.reads.native.iter().chain(&self.reads.shadow).chain(&self.writes.shadow).copied()
            .chain(self.extra_native.into_iter().flat_map(|extra| extra.iter().map(|(&key, &target)| (key, target))))
    }

    /// Whether a native read, a shadow read or a shadow write of the command
    /// names a subresource `hit` takes. Unlike the pass maps, this keeps the
    /// attachment's own subresources: a read-only run asks whether a draw
    /// may sample the attachment it renders to
    /// (`MergeDraw::samples_attachment`).
    pub(super) fn names_any(&self, mut hit: impl FnMut(&DepthSubresource, T) -> bool) -> bool {
        self.reads.native.iter().chain(&self.reads.shadow).chain(&self.writes.shadow).any(|&(key, target)| hit(&key, target))
    }

    /// The command writes a depth subresource through a shadow view (not its
    /// own attachment's).
    pub(super) fn has_shadow_writes(&self) -> bool {
        self.writes.shadow.iter().any(|(key, _)| !self.attachment.is_some_and(|attached| attached.covers(key)))
    }

    fn add_shadow(&self, pass: &mut DepthPass<T>) {
        let kept = |&&(key, _): &&(DepthSubresource, T)| {
            !self
                .attachment
                .is_some_and(|attached| attached.covers(&key))
        };
        pass.shadow
            .extend(self.reads.shadow.iter().filter(kept).copied());
    }

    fn add_writes(&self, pass: &mut DepthPass<T>) {
        let kept = |&&(key, _): &&(DepthSubresource, T)| {
            !self
                .attachment
                .is_some_and(|attached| attached.covers(&key))
        };
        pass.writes
            .extend(self.writes.shadow.iter().filter(kept).copied());
        if self.writes.resolved {
            pass.resolved_writes
                .extend(self.writes.shadow.iter().filter(kept).map(|&(key, _)| key));
        }
    }
}

/// A read part a sparse pass keeps by reference
/// (`VICTORY_METAL_DEPTH_SPARSE`) instead of merging its subresources into
/// the pass maps: the native reads, and the shadow reads not covered by the
/// command's attachment (as [`DepthAccess::add_shadow`] filters them).
#[derive(Clone)]
pub(super) struct ReadPart<T> {
    reads: Arc<DepthReads<T>>,
    attachment: Option<AttachedDepth>,
    /// Some shadow read is not the attachment's.
    has_shadow: bool,
}

/// The entries of `list` (sorted by key, so by texture first) of `texture`.
fn texture_range<T>(list: &[(DepthSubresource, T)], texture: u64) -> &[(DepthSubresource, T)] {
    let start = list.partition_point(|(key, _)| key.texture < texture);
    let len = list[start..].partition_point(|(key, _)| key.texture == texture);
    &list[start..start + len]
}

fn listed<T>(list: &[(DepthSubresource, T)], key: &DepthSubresource) -> bool {
    list.binary_search_by(|(k, _)| k.cmp(key)).is_ok()
}

impl<T: Copy> ReadPart<T> {
    fn new(reads: &Arc<DepthReads<T>>, attachment: Option<AttachedDepth>) -> Self {
        let has_shadow = reads.shadow.iter().any(|(key, _)| !attachment.is_some_and(|attached| attached.covers(key)));
        Self { reads: Arc::clone(reads), attachment, has_shadow }
    }

    fn covered(&self, key: &DepthSubresource) -> bool {
        self.attachment.is_some_and(|attached| attached.covers(key))
    }

    pub(super) fn reads_native(&self, key: &DepthSubresource) -> bool {
        listed(&self.reads.native, key)
    }

    pub(super) fn reads_shadow(&self, key: &DepthSubresource) -> bool {
        !self.covered(key) && listed(&self.reads.shadow, key)
    }

    /// The native reads of `texture`.
    fn native_of(&self, texture: u64) -> &[(DepthSubresource, T)] {
        texture_range(&self.reads.native, texture)
    }

    /// The shadow reads of `texture`.
    fn shadow_of(&self, texture: u64) -> impl Iterator<Item = (DepthSubresource, T)> + '_ {
        texture_range(&self.reads.shadow, texture).iter().filter(|(key, _)| !self.covered(key)).copied()
    }

    /// Every native read, as the expanded pass map would hold it.
    #[cfg(test)]
    fn native(&self) -> impl Iterator<Item = (DepthSubresource, T)> + '_ {
        self.reads.native.iter().copied()
    }

    /// Every shadow read, as the expanded pass map would hold it.
    #[cfg(test)]
    fn shadow(&self) -> impl Iterator<Item = (DepthSubresource, T)> + '_ {
        self.reads.shadow.iter().filter(|(key, _)| !self.covered(key)).copied()
    }

    /// The shadow reads, without targets, for the shadow ordering.
    pub(super) fn shadow_part(&self) -> ShadowPart {
        ShadowPart { keys: self.reads.shadow_keys(), attachment: self.attachment }
    }
}

impl<T: MergeTarget> ReadPart<T> {
    /// The targets of the native reads, consecutive repeats collapsed: the
    /// set of `native` values ([`DepthBatch::native_targets`]).
    fn native_targets(&self) -> impl Iterator<Item = &T> + '_ {
        let native = &self.reads.native;
        let starts = self.reads.native_targets.get_or_init(|| {
            (0..native.len()).filter(|&at| at == 0 || native[at].1.id() != native[at - 1].1.id()).map(|at| at as u32).collect()
        });
        starts.iter().map(move |&at| &native[at as usize].1)
    }
}

/// The shadow reads of a [`ReadPart`] the shadow ordering keeps until its
/// next barrier (past the submission whose resolver owns the part).
#[derive(Clone)]
pub(super) struct ShadowPart {
    keys: Arc<[DepthSubresource]>,
    attachment: Option<AttachedDepth>,
}

impl ShadowPart {
    pub(super) fn reads(&self, key: &DepthSubresource) -> bool {
        !self.attachment.is_some_and(|attached| attached.covers(key)) && self.keys.binary_search(key).is_ok()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.keys, &other.keys) && self.attachment == other.attachment
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = DepthSubresource> + '_ {
        self.keys.iter().copied().filter(|key| !self.attachment.is_some_and(|attached| attached.covers(key)))
    }
}

/// The subresources a sparse copy plan looks at on one side: every entry of
/// `explicit`, and the entries `parts` name (`shadow`: their shadow reads,
/// else their native reads) of the textures in `dirty`, in key order, each
/// key once. A copy plan by planes looks only into textures whose dirty flag
/// is set; with `dirty` holding at least those, it plans the same copies in
/// the same order from this as from the expanded map.
pub(super) fn sparse_candidates<T: Copy>(explicit: &DepthMap<T>, parts: &[ReadPart<T>], shadow: bool, dirty: &[u64]) -> DepthMap<T> {
    let mut out: Vec<(DepthSubresource, T)> = explicit.iter().map(|(&key, &target)| (key, target)).collect();
    let explicit_len = out.len();
    if !parts.is_empty() {
        for &texture in dirty {
            for part in parts {
                if shadow {
                    out.extend(part.shadow_of(texture));
                } else {
                    out.extend_from_slice(part.native_of(texture));
                }
            }
        }
        sparse_counts::add(SparseCount::DirtyWalk, (dirty.len() * parts.len()) as u64);
        sparse_counts::add(SparseCount::DirtyTaken, (out.len() - explicit_len) as u64);
    }
    if out.len() != explicit_len {
        // Equal keys name the same texture (module doc): any one is kept.
        out.sort_by_key(|&(key, _)| key);
        out.dedup_by_key(|&mut (key, _)| key);
    }
    DepthMap::Sorted(out)
}

/// What a depth synchronization and the shadow ordering read of a settled
/// pass ([`DepthBatch::view`]).
pub(super) struct PassView<'b, T> {
    pub(super) pass: &'b DepthPass<T>,
    /// Read parts kept by reference (`VICTORY_METAL_DEPTH_SPARSE`); empty
    /// for an expanded pass.
    pub(super) parts: &'b [ReadPart<T>],
    /// `compare`: the sparse twin's pass and parts.
    pub(super) twin: Option<(&'b DepthPass<T>, &'b [ReadPart<T>])>,
}

/// A read part a batch merged.
#[derive(Clone, Copy)]
struct MergedReads {
    id: usize,
    attachment: Option<AttachedDepth>,
    /// The size the batch's writes had when its native reads were last found
    /// disjoint from them. Writes only grow, so the same size is the same set.
    disjoint_at: Option<usize>,
}

/// How many of the latest parts a batch looks up before merging a part again.
/// Merging again is correct, only slower.
const MERGED_WINDOW: usize = 8;

/// `VICTORY_METAL_LEAN_MERGE`: how a [`DepthBatch`] merges parts.
/// - `Off` (only the reference batch of `compare`): each part's subresources go into the
///   pass maps one by one, a part merged again outside the last
///   [`MERGED_WINDOW`] merged again;
/// - unset or anything but `compare`: `On` (lean-merge 2026-12-01: mid merge
///   6.96 -> 2.61 ms), native and shadow reads are appended to flat vectors
///   and become the pass maps at [`DepthBatch::settled`] (sorted, collapsed,
///   built in one go); every part merged in the batch is known, not only the
///   last eight. Writes stay per element: the conflict check reads them;
/// - `compare`: `On`, with an `Off` batch beside it fed the same accesses.
///   Every call compares the decision; the first [`DepthBatch::settled`]
///   compares the whole pass (native, shadow, writes, resolved writes, with
///   targets) and hands out the `Off` batch's pass on a mismatch;
/// - `Cheap` (never parsed): the batch of `VICTORY_METAL_CHEAP_JOIN=1`
///   ([`CheapJoin`]), `On` with cheaper checks and settles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LeanMerge {
    Off,
    On,
    Compare,
    Cheap,
}

pub(crate) fn lean_merge_for(value: Option<&str>) -> LeanMerge {
    match value.map(str::trim) {
        Some("compare") => LeanMerge::Compare,
        _ => LeanMerge::On,
    }
}

pub(crate) fn lean_merge() -> LeanMerge {
    static MODE: std::sync::OnceLock<LeanMerge> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| lean_merge_for(std::env::var("VICTORY_METAL_LEAN_MERGE").ok().as_deref()))
}

/// Counters of the lean merge, per present ([`lean_merge_line`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MergeCount {
    Calls,
    Refused,
    ReadsNew,
    ReadsAgain,
    /// Of `ReadsAgain`: merged more than [`MERGED_WINDOW`] parts ago (the
    /// `Off` merge would have merged them again).
    ReadsBeyondWindow,
    WritesNew,
    WritesAgain,
    /// Subresources appended to the flat vectors.
    Appended,
    Settles,
    /// Subresources in the maps the settles built.
    Settled,
    Compared,
    DecisionMismatch,
    PassMismatch,
}

const MERGE_COUNTS: [(MergeCount, &str); 13] = [
    (MergeCount::Calls, "calls"),
    (MergeCount::Refused, "refused"),
    (MergeCount::ReadsNew, "reads_new"),
    (MergeCount::ReadsAgain, "reads_again"),
    (MergeCount::ReadsBeyondWindow, "reads_beyond_window"),
    (MergeCount::WritesNew, "writes_new"),
    (MergeCount::WritesAgain, "writes_again"),
    (MergeCount::Appended, "appended"),
    (MergeCount::Settles, "settles"),
    (MergeCount::Settled, "settled"),
    (MergeCount::Compared, "compared"),
    (MergeCount::DecisionMismatch, "mismatch_decision"),
    (MergeCount::PassMismatch, "mismatch_pass"),
];

static MERGE_TOTALS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

/// Whether the counters count: `compare` always (its gate is the mismatch
/// counts), `On` under the frame profile only (`VICTORY_METAL_FRAME_PROFILE=1`),
/// as the part cache's. The merge reads no clock in any mode.
fn merge_counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match lean_merge() {
        LeanMerge::Off => false,
        LeanMerge::On | LeanMerge::Cheap => frame_profile_on(),
        LeanMerge::Compare => true,
    })
}

/// The frame profile exists on the Windows target only.
#[cfg(windows)]
fn frame_profile_on() -> bool {
    super::metal_frame_profile::enabled()
}

#[cfg(not(windows))]
fn frame_profile_on() -> bool {
    false
}

#[cfg(test)]
thread_local! {
    /// Every `merge_count` of this thread, whether or not the counters
    /// count: tests cannot turn [`merge_counting`] on.
    static MERGE_TRIED: std::cell::Cell<[u64; 13]> = const { std::cell::Cell::new([0; 13]) };
}

fn merge_count(count: MergeCount, n: u64) {
    #[cfg(test)]
    MERGE_TRIED.with(|tried| {
        let mut counts = tried.get();
        counts[count as usize] += n;
        tried.set(counts);
    });
    join_fast::tape(join_fast::Counted::Merge(count, n));
    if merge_counting() {
        MERGE_TOTALS[count as usize].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One `MetalLeanMerge` line per present while the counters count
/// ([`merge_counting`]); the counts since the last line.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn lean_merge_line(frame: u64) -> Option<String> {
    use std::fmt::Write;
    if !merge_counting() {
        return None;
    }
    let mode = match lean_merge() {
        LeanMerge::Off => return None,
        LeanMerge::On | LeanMerge::Cheap => "on",
        LeanMerge::Compare => "compare",
    };
    let mut out = format!("MetalLeanMerge frame={frame} mode={mode}");
    for (count, key) in MERGE_COUNTS {
        let n = MERGE_TOTALS[count as usize].swap(0, std::sync::atomic::Ordering::Relaxed);
        let _ = write!(out, " {key}={n}");
    }
    Some(out)
}

/// `VICTORY_METAL_DEPTHPASS_VEC`: what a lean [`DepthBatch`] settles its
/// native and shadow reads into ([`DepthMap`]).
/// - `0`, `off` or anything else: `Off`, `BTreeMap`s (`DepthMap::Tree`), as before;
/// - unset, empty, `1` or `on` (the default): `On`, the sorted, deduplicated vector the settle already
///   builds becomes the map (`DepthMap::Sorted`): no node allocations, no
///   tree walk; a later settle merges in one pass, an insert keeps the order;
/// - `shadow`: `Off` decides; each settle also builds the `On` map from the
///   same entries and compares keys and targets (`mismatch`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PassVec {
    Off,
    On,
    Shadow,
}

/// `VICTORY_METAL_CHEAP_JOIN`: how the submit thread joins commands into a
/// pass's depth batch.
/// - `0`, `off` or anything else: `Off`, the lean merge as before;
/// - unset, empty, `1` or `on` (the default): `On`, the same decisions and passes for less work:
///   - part ids are hashed by words, not by SipHash
///     ([`DepthResolver::with_fast_ids`]), and so are the batch's indexes of merged parts;
///   - the check of a part's native reads against the batch's shadow
///     writes walks the smaller side and searches the other
///     ([`sorted_overlaps`]): a whole-heap part names thousands of
///     subresources, a pass writes two or three;
///   - a settle merges the sorted runs it was given ([`settle_runs`]):
///     one run is taken as it is, several are merged by a stable,
///     run-adaptive sort instead of an unstable one;
/// - `shadow`: `Off` drives the passes; an `On` batch beside each one is fed
///   the same accesses. Every refusal is compared, and the settled pass at
///   the first settle. `join_mismatch` on the `MetalCheapJoin` line (both
///   kinds) must stay 0.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CheapJoin {
    Off,
    On,
    Shadow,
}

pub(crate) fn pass_vec_for(value: Option<&str>) -> PassVec {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "1" | "on") => PassVec::On,
        Some("shadow") => PassVec::Shadow,
        _ => PassVec::Off,
    }
}

pub(crate) fn pass_vec() -> PassVec {
    static MODE: std::sync::OnceLock<PassVec> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = pass_vec_for(std::env::var("VICTORY_METAL_DEPTHPASS_VEC").ok().as_deref());
        if mode != PassVec::Off {
            tracing::info!(?mode, "Metal depth pass reads settle into sorted vectors (VICTORY_METAL_DEPTHPASS_VEC)");
        }
        mode
    })
}

impl CheapJoin {
    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Shadow => "shadow",
        }
    }
}

pub(crate) fn cheap_join_for(value: Option<&str>) -> CheapJoin {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => CheapJoin::On,
        Some("shadow") => CheapJoin::Shadow,
        _ => CheapJoin::Off,
    }
}

/// The mode of the next resolver or batch: the side's value under
/// `VICTORY_AB`, which may change at every 3D present (both values give the
/// same passes), else the variable's.
pub(crate) fn cheap_join() -> CheapJoin {
    if let Some(value) = crate::ab::value(crate::ab::Lever::CheapJoin) {
        return cheap_join_for(Some(value));
    }
    cheap_join_env()
}

fn cheap_join_env() -> CheapJoin {
    static MODE: std::sync::OnceLock<CheapJoin> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = cheap_join_for(std::env::var("VICTORY_METAL_CHEAP_JOIN").ok().as_deref());
        if mode != CheapJoin::Off {
            tracing::info!(mode = mode.name(), "Metal: cheap depth join (VICTORY_METAL_CHEAP_JOIN)");
        }
        mode
    })
}

/// Counters of the settles, per present ([`pass_vec_line`]).
#[derive(Clone, Copy)]
enum VecCount {
    /// Settles with entries to move (native and shadow each count).
    Settles,
    /// Entries they moved.
    Settled,
    /// Settles into a map that already held entries.
    Merges,
    /// Nanoseconds in the settles of `DepthBatch::settled`: sort, dedup and
    /// the move into the maps (the shadow's twin and compare excluded).
    SettleNs,
    Compared,
    Mismatch,
}

const VEC_COUNTS: [(VecCount, &str); 6] = [
    (VecCount::Settles, "settles"),
    (VecCount::Settled, "settled"),
    (VecCount::Merges, "merges"),
    (VecCount::SettleNs, "settle_ns"),
    (VecCount::Compared, "compared"),
    (VecCount::Mismatch, "mismatch"),
];

static VEC_TOTALS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// `shadow` always counts (its gate is the mismatch count); `Off` and `On`
/// under the frame profile only, so the timing arms of both sides carry the
/// same settle clock.
fn vec_counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pass_vec() == PassVec::Shadow || frame_profile_on())
}

fn vec_count(count: VecCount, n: u64) {
    VEC_TOTALS[count as usize].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// One `MetalDepthPassVec` line per present while the counters count
/// ([`vec_counting`]); the counts since the last line.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pass_vec_line(frame: u64) -> Option<String> {
    use std::fmt::Write;
    if !vec_counting() {
        return None;
    }
    let mode = match pass_vec() {
        PassVec::Off => "off",
        PassVec::On => "on",
        PassVec::Shadow => "shadow",
    };
    let mut out = format!("MetalDepthPassVec frame={frame} mode={mode}");
    for (count, key) in VEC_COUNTS {
        let n = VEC_TOTALS[count as usize].swap(0, std::sync::atomic::Ordering::Relaxed);
        let _ = write!(out, " {key}={n}");
    }
    Some(out)
}

/// Counters of the cheap join, per present ([`cheap_join_line`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JoinCount {
    /// Extends of an `On` batch (its own or a shadow's).
    Calls,
    /// Native-read checks that walked the writes and searched the reads.
    IndexedChecks,
    /// Native-read checks skipped: the batch had no shadow writes.
    EmptyWrites,
    Settles,
    /// Of `Settles`: one sorted run, taken without a sort.
    OneRunSettles,
    /// Shadow: decisions and settled passes compared, and how many differed.
    Compared,
    DecisionMismatch,
    PassesCompared,
    PassMismatch,
}

const JOIN_COUNTS: [(JoinCount, &str); 9] = [
    (JoinCount::Calls, "calls"),
    (JoinCount::IndexedChecks, "indexed_checks"),
    (JoinCount::EmptyWrites, "empty_writes"),
    (JoinCount::Settles, "settles"),
    (JoinCount::OneRunSettles, "one_run_settles"),
    (JoinCount::Compared, "compared"),
    (JoinCount::DecisionMismatch, "decision_mismatch"),
    (JoinCount::PassesCompared, "passes_compared"),
    (JoinCount::PassMismatch, "pass_mismatch"),
];

static JOIN_TOTALS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// `shadow` always counts (its gate is the mismatch counts), `On` and a
/// `VICTORY_AB` switch of the join under the frame profile only.
fn join_counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if crate::ab::value(crate::ab::Lever::CheapJoin).is_some() {
        return frame_profile_on();
    }
    *ON.get_or_init(|| match cheap_join_env() {
        CheapJoin::Off => false,
        CheapJoin::On => frame_profile_on(),
        CheapJoin::Shadow => true,
    })
}

fn join_count(count: JoinCount, n: u64) {
    join_fast::tape(join_fast::Counted::Join(count, n));
    if join_counting() {
        JOIN_TOTALS[count as usize].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One `MetalCheapJoin` line per present while the counters count; the
/// counts since the last line. `join_mismatch` = decision + pass mismatches.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn cheap_join_line(frame: u64) -> Option<String> {
    use std::fmt::Write;
    if !join_counting() {
        return None;
    }
    let mut out = format!("MetalCheapJoin frame={frame} mode={}", cheap_join().name());
    let mut mismatch = 0;
    for (count, key) in JOIN_COUNTS {
        let n = JOIN_TOTALS[count as usize].swap(0, std::sync::atomic::Ordering::Relaxed);
        if matches!(count, JoinCount::DecisionMismatch | JoinCount::PassMismatch) {
            mismatch += n;
        }
        let _ = write!(out, " {key}={n}");
    }
    let _ = write!(out, " join_mismatch={mismatch}");
    Some(out)
}

fn warn_join_mismatch(what: &str, base: bool, cheap: bool) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::warn!(what, base, cheap, "Metal: the cheap depth join differs from the lean merge (VICTORY_METAL_CHEAP_JOIN=shadow)");
    }
}

/// Whether `reads` (sorted by key, as every part's lists are) names a key of
/// `writes`. The smaller side is walked and the other searched; writes
/// outside the reads' key range are not looked at.
fn sorted_overlaps<T, U>(reads: &[(DepthSubresource, T)], writes: &BTreeMap<DepthSubresource, U>) -> bool {
    let (Some((first, _)), Some((last, _))) = (reads.first(), reads.last()) else { return false };
    if writes.is_empty() {
        join_count(JoinCount::EmptyWrites, 1);
        return false;
    }
    debug_assert!(reads.is_sorted_by_key(|&(key, _)| key), "part lists are sorted by key");
    // `first <= last` always holds for a sorted list; checked, `range` would panic.
    if writes.len() < reads.len() && first <= last {
        join_count(JoinCount::IndexedChecks, 1);
        writes.range(*first..=*last).any(|(key, _)| reads.binary_search_by_key(key, |&(k, _)| k).is_ok())
    } else {
        reads.iter().any(|(key, _)| writes.contains_key(key))
    }
}

/// Whether two maps share a key: the smaller is walked.
fn maps_overlap<T, U>(a: &BTreeMap<DepthSubresource, T>, b: &BTreeMap<DepthSubresource, U>) -> bool {
    if a.len() <= b.len() {
        a.keys().any(|key| b.contains_key(key))
    } else {
        b.keys().any(|key| a.contains_key(key))
    }
}

/// `pending` is `runs` sorted runs of keys without repeats; moves it into
/// `map` sorted, equal keys collapsed (an equal key names the same texture,
/// module doc). One run needs no sort; several are merged by the stable
/// sort, which finds and merges runs.
fn settle_runs<T>(map: &mut DepthMap<T>, pending: &mut Vec<(DepthSubresource, T)>, runs: usize) -> u64 {
    if pending.is_empty() {
        return 0;
    }
    if runs > 1 {
        pending.sort_by_key(|&(key, _)| key);
        pending.dedup_by_key(|&mut (key, _)| key);
    } else {
        debug_assert!(pending.is_sorted_by_key(|&(key, _)| key) && pending.windows(2).all(|w| w[0].0 != w[1].0));
    }
    let n = pending.len() as u64;
    map.settle(pending);
    n
}

/// A target whose identity the compare checks (the texture a key names).
pub(super) trait MergeTarget: Copy {
    fn same_target(self, other: Self) -> bool;
    /// Equal for the same target ([`Self::same_target`]).
    fn id(self) -> usize;
}

impl<X> MergeTarget for &X {
    fn same_target(self, other: Self) -> bool {
        std::ptr::eq(self, other)
    }

    fn id(self) -> usize {
        std::ptr::from_ref(self) as usize
    }
}

impl MergeTarget for u64 {
    fn same_target(self, other: Self) -> bool {
        self == other
    }

    fn id(self) -> usize {
        self as usize
    }
}

#[derive(Default)]
struct LocalDepthCounts {
    merge: [u64; 13],
    join: [u64; 9],
    empty_fast: u64,
    mru_hits: u64,
}

impl LocalDepthCounts {
    fn flush(&mut self) {
        if self.empty_fast != 0 {
            super::metal_plan_pso_depth_fast::add_depth_empty_fast(self.empty_fast);
            self.empty_fast = 0;
        }
        if self.mru_hits != 0 {
            super::metal_plan_pso_depth_fast::add_depth_mru_hits(self.mru_hits);
            self.mru_hits = 0;
        }
        for (i, n) in self.merge.iter_mut().enumerate() {
            if *n != 0 {
                merge_count(MERGE_COUNTS[i].0, *n);
                *n = 0;
            }
        }
        for (i, n) in self.join.iter_mut().enumerate() {
            if *n != 0 {
                join_count(JOIN_COUNTS[i].0, *n);
                *n = 0;
            }
        }
    }
}

impl Drop for LocalDepthCounts {
    fn drop(&mut self) {
        self.flush();
    }
}

/// The depth access of one encoder's run of commands. Its pass is read
/// through [`Self::settled`] (all of it) or [`Self::writes`] (the writes,
/// always current); the native and shadow maps of a lean merge are valid
/// only after a settle.
pub(super) struct DepthBatch<T> {
    pass: DepthPass<T>,
    reads: Vec<MergedReads>,
    writes: Vec<(usize, Option<AttachedDepth>)>,
    mode: LeanMerge,
    /// What the settles build ([`PassVec`]); `Off` for the `Off` merge.
    vec: PassVec,
    /// Lean: where each read part merged in the batch is in `reads`.
    read_index: HashMap<(usize, Option<AttachedDepth>), usize>,
    /// Lean: every write part merged in the batch.
    write_seen: HashSet<(usize, Option<AttachedDepth>)>,
    /// Lean: native and shadow reads not yet in the pass maps.
    pending_native: Vec<(DepthSubresource, T)>,
    pending_shadow: Vec<(DepthSubresource, T)>,
    /// Compare: the `Off` batch fed the same accesses, until the first settle.
    reference: Option<Box<DepthBatch<T>>>,
    /// Cheap: `read_index` and `write_seen` by a word hash.
    fast_read_index: WordMap<(usize, Option<AttachedDepth>), usize>,
    fast_write_seen: HashSet<(usize, Option<AttachedDepth>), std::hash::BuildHasherDefault<WordHasher>>,
    /// Cheap: sorted runs in `pending_native` and `pending_shadow`.
    native_runs: usize,
    shadow_runs: usize,
    /// Cheap: counts the lean merge's counters too (not a shadow's twin).
    counts_merge: bool,
    /// `VICTORY_METAL_CHEAP_JOIN=shadow`: the `Cheap` batch fed the same
    /// accesses, until the first settle or a refusal that differs.
    twin: Option<Box<DepthBatch<T>>>,
    /// `VICTORY_METAL_DEPTH_SPARSE`: a new read part naming at least this
    /// many subresources is kept by reference in `read_parts`, not merged
    /// into the pass maps.
    sparse: Option<usize>,
    read_parts: Vec<ReadPart<T>>,
    /// `VICTORY_METAL_DEPTH_SPARSE=compare`: the sparse batch fed the same
    /// accesses, kept for the pass's readers to compare (until a decision
    /// differs).
    sparse_twin: Option<Box<DepthBatch<T>>>,
    /// A twin that leaves the merge counters to the batch it twins.
    quiet: bool,
    /// `VICTORY_METAL_JOIN_RESOLVE_FAST`: the last join, while repeating it
    /// is a no-op ([`join_fast`]).
    last_join: Option<join_fast::LastJoin>,
    /// `VICTORY_METAL_PLAN_PSO_DEPTH_FAST`: inline `<= 8` small tables,
    /// `EMPTY`/1-entry MRU fast paths, and batched telemetry counters.
    fast_path: bool,
    mru: Option<(DepthAccessId, Option<AttachedDepth>, usize)>,
    mru_prev: Option<(DepthAccessId, Option<AttachedDepth>, usize)>,
    inline_read_index: super::metal_plan_pso_depth_fast::SmallInlineMap<
        (usize, Option<AttachedDepth>),
        std::hash::BuildHasherDefault<WordHasher>,
    >,
    inline_write_seen: super::metal_plan_pso_depth_fast::SmallInlineSet<
        (usize, Option<AttachedDepth>),
        std::hash::BuildHasherDefault<WordHasher>,
    >,
    local_counts: LocalDepthCounts,
}

impl<T> Default for DepthBatch<T> {
    fn default() -> Self {
        let lean = lean_merge();
        if lean == LeanMerge::Compare {
            return Self::with_mode(lean);
        }
        let join = cheap_join();
        let batch = Self::for_join(join);
        match depth_sparse() {
            DepthSparse::Off => batch,
            DepthSparse::On => batch.sparse(SPARSE_MIN_PART),
            DepthSparse::Compare => batch.sparse_compared(Self::for_join(join), SPARSE_MIN_PART),
        }
    }
}

impl<T> DepthBatch<T> {
    pub(super) fn with_mode(mode: LeanMerge) -> Self {
        Self::with_modes(mode, if mode == LeanMerge::Off { PassVec::Off } else { pass_vec() })
    }

    pub(super) fn with_modes(mode: LeanMerge, vec: PassVec) -> Self {
        Self {
            pass: DepthPass::with_maps(|| if vec == PassVec::On { DepthMap::Sorted(Vec::new()) } else { DepthMap::default() }),
            reads: Vec::new(),
            writes: Vec::new(),
            mode,
            vec,
            read_index: HashMap::new(),
            write_seen: HashSet::new(),
            pending_native: Vec::new(),
            pending_shadow: Vec::new(),
            reference: (mode == LeanMerge::Compare).then(|| Box::new(Self::with_mode(LeanMerge::Off))),
            fast_read_index: WordMap::default(),
            fast_write_seen: HashSet::default(),
            native_runs: 0,
            shadow_runs: 0,
            counts_merge: mode == LeanMerge::Cheap,
            twin: None,
            sparse: None,
            read_parts: Vec::new(),
            sparse_twin: None,
            quiet: false,
            last_join: None,
            fast_path: super::metal_plan_pso_depth_fast::is_on(),
            mru: None,
            mru_prev: None,
            inline_read_index: super::metal_plan_pso_depth_fast::SmallInlineMap::new(),
            inline_write_seen: super::metal_plan_pso_depth_fast::SmallInlineSet::new(),
            local_counts: LocalDepthCounts::default(),
        }
    }

    /// Enable or disable the `VICTORY_METAL_PLAN_PSO_DEPTH_FAST` fast paths
    /// explicitly (for benchmarks and unit tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn with_fast_path(mut self, on: bool) -> Self {
        self.fast_path = on;
        self
    }

    /// Flush batched non-atomic telemetry counters once per encoder/frame.
    pub(super) fn flush_local_counts(&mut self) {
        self.local_counts.flush();
    }

    /// Whether this batch can be recycled via [`Self::reset`] across encoders.
    /// Compare/shadow modes consume `reference`/`twin` on `settled()` and must
    /// construct a fresh `DepthBatch::default()` each encoder.
    #[inline]
    pub(super) fn can_reuse(&self) -> bool {
        self.mode != LeanMerge::Compare
            && cheap_join() != CheapJoin::Shadow
            && depth_sparse() != DepthSparse::Compare
    }

    /// Reset the batch for reuse on the next encoder without freeing heap buffers.
    pub(super) fn reset(&mut self) {
        self.flush_local_counts();
        self.pass.clear();
        self.reads.clear();
        self.writes.clear();
        if !self.read_index.is_empty() {
            self.read_index.clear();
        }
        if !self.write_seen.is_empty() {
            self.write_seen.clear();
        }
        self.pending_native.clear();
        self.pending_shadow.clear();
        if !self.fast_read_index.is_empty() {
            self.fast_read_index.clear();
        }
        if !self.fast_write_seen.is_empty() {
            self.fast_write_seen.clear();
        }
        self.inline_read_index.clear();
        self.inline_write_seen.clear();
        self.native_runs = 0;
        self.shadow_runs = 0;
        self.read_parts.clear();
        self.last_join = None;
        self.mru = None;
        self.mru_prev = None;
        if let Some(reference) = self.reference.as_deref_mut() {
            reference.reset();
        }
        if let Some(twin) = self.twin.as_deref_mut() {
            twin.reset();
        }
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            sparse.reset();
        }
    }

    /// A batch that counts nothing (no `MetalLeanMerge`, join or sparse
    /// counter): the `Off` merge, whose decisions every mode shares
    /// (`compare` checks them). For diagnostics that only ask whether an
    /// access would join.
    pub(super) fn silent() -> Self {
        Self::with_modes(LeanMerge::Off, PassVec::Off)
    }

    /// Keeps read parts of at least `min` subresources by reference
    /// (`VICTORY_METAL_DEPTH_SPARSE=1`).
    pub(super) fn sparse(mut self, min: usize) -> Self {
        self.sparse = Some(min);
        self
    }

    /// `VICTORY_METAL_DEPTH_SPARSE=compare`: `twin`, made sparse, is fed the
    /// same accesses.
    pub(super) fn sparse_compared(mut self, mut twin: Self, min: usize) -> Self {
        twin.quiet = true;
        twin.counts_merge = false;
        self.sparse_twin = Some(Box::new(twin.sparse(min)));
        self
    }

    /// The batch of a `VICTORY_METAL_CHEAP_JOIN` mode.
    pub(super) fn for_join(join: CheapJoin) -> Self {
        match join {
            CheapJoin::Off => Self::with_mode(LeanMerge::On),
            CheapJoin::On => Self::with_mode(LeanMerge::Cheap),
            CheapJoin::Shadow => {
                let mut twin = Self::with_mode(LeanMerge::Cheap);
                twin.counts_merge = false;
                let mut batch = Self::with_mode(LeanMerge::On);
                batch.twin = Some(Box::new(twin));
                batch
            }
        }
    }

    /// The batch's shadow writes, current at any time (the conflict checks
    /// read them while grouping).
    pub(super) fn writes(&self) -> &BTreeMap<DepthSubresource, T> {
        &self.pass.writes
    }
}

/// Sorts `pending`, collapses equal keys (an equal key names the same
/// texture, module doc) and moves it into `map` ([`DepthMap::settle`]).
/// `shadow` ([`PassVec::Shadow`]): the `On` map is built beside it from
/// the same entries and compared.
fn settle_into<T: MergeTarget>(map: &mut DepthMap<T>, pending: &mut Vec<(DepthSubresource, T)>, shadow: bool) -> u64 {
    if pending.is_empty() {
        return 0;
    }
    pending.sort_unstable_by_key(|&(key, _)| key);
    pending.dedup_by_key(|&mut (key, _)| key);
    let n = pending.len() as u64;
    if !map.is_empty() && vec_counting() {
        vec_count(VecCount::Merges, 1);
    }
    let twin = shadow.then(|| {
        let mut twin = DepthMap::Sorted(map.iter().map(|(&key, &target)| (key, target)).collect());
        twin.settle(&mut pending.clone());
        twin
    });
    map.settle(pending);
    if let Some(twin) = twin {
        vec_count(VecCount::Compared, 1);
        if !same_map(map, &twin) {
            vec_count(VecCount::Mismatch, 1);
            warn_vec_mismatch(map.len(), twin.len());
        }
    }
    n
}

fn warn_vec_mismatch(tree: usize, sorted: usize) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::warn!(tree, sorted, "Metal: the sorted depth pass map differs from the tree (VICTORY_METAL_DEPTHPASS_VEC=shadow); the tree decides");
    }
}

/// The same keys with the same targets, in the same order.
fn same_entries<'m, T: MergeTarget + 'm>(
    a: impl IntoIterator<Item = (&'m DepthSubresource, &'m T)>,
    b: impl IntoIterator<Item = (&'m DepthSubresource, &'m T)>,
) -> bool {
    let (mut a, mut b) = (a.into_iter(), b.into_iter());
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some((ka, ta)), Some((kb, tb))) if ka == kb && MergeTarget::same_target(*ta, *tb) => {}
            _ => return false,
        }
    }
}

fn same_map<T: MergeTarget>(a: &DepthMap<T>, b: &DepthMap<T>) -> bool {
    a.len() == b.len() && same_entries(a, b)
}

fn same_pass<T: MergeTarget>(a: &DepthPass<T>, b: &DepthPass<T>) -> bool {
    same_map(&a.native, &b.native) && same_map(&a.shadow, &b.shadow)
        && a.writes.len() == b.writes.len() && same_entries(&a.writes, &b.writes)
        && a.resolved_writes == b.resolved_writes
}

impl<T: MergeTarget> DepthBatch<T> {
    #[cfg(test)]
    fn new(first: DepthAccess<'_, T>) -> Self {
        let mut batch = Self::default();
        let joined = batch.try_extend(first);
        debug_assert!(joined, "an empty batch takes any access");
        batch
    }

    /// Adds `next` unless it natively reads a subresource the batch writes
    /// through a shadow: native views cannot see shadow writes until a blit
    /// runs. A refused access leaves the batch as it was.
    pub(super) fn try_extend(&mut self, next: DepthAccess<'_, T>) -> bool {
        if self.fast_path
            && self.reference.is_none()
            && self.twin.is_none()
            && self.sparse_twin.is_none()
            && next.extra_native.is_none()
        {
            if next.id == DepthAccessId::EMPTY {
                self.local_counts.empty_fast += 1;
                return true;
            }
            let mru_key = (next.id, next.attachment, self.pass.writes.len());
            if self.mru == Some(mru_key) || self.mru_prev == Some(mru_key) {
                self.local_counts.mru_hits += 1;
                return true;
            }
        }
        match self.mode {
            LeanMerge::Off => self.extend_merged(next),
            LeanMerge::On | LeanMerge::Cheap => {
                let lean = self.extend_lean(next);
                if let Some(twin) = self.twin.as_mut() {
                    let cheap = twin.extend_lean(next);
                    join_count(JoinCount::Compared, 1);
                    if cheap != lean {
                        join_count(JoinCount::DecisionMismatch, 1);
                        warn_join_mismatch("decision", lean, cheap);
                        self.twin = None;
                    }
                }
                if let Some(sparse) = self.sparse_twin.as_mut() {
                    let decided = sparse.try_extend(next);
                    sparse_counts::compared(SparseCount::ConflictCompared, SparseCount::ConflictMismatch, decided == lean, "decision");
                    if decided != lean {
                        self.sparse_twin = None;
                    }
                }
                lean
            }
            LeanMerge::Compare => {
                let lean = self.extend_lean(next);
                if let Some(reference) = self.reference.as_mut() {
                    let merged = reference.extend_merged(next);
                    merge_count(MergeCount::Compared, 1);
                    if merged != lean {
                        merge_count(MergeCount::DecisionMismatch, 1);
                        warn_mismatch("decision", merged, lean);
                    }
                }
                lean
            }
        }
    }

    /// `Off`: each part into the pass maps one subresource at a time.
    fn extend_merged(&mut self, next: DepthAccess<'_, T>) -> bool {
        let writes_before = self.pass.writes.len();
        let window = self.reads.len().saturating_sub(MERGED_WINDOW);
        let merged = self.reads[window..]
            .iter()
            .rposition(|merged| merged.id == next.id.reads && merged.attachment == next.attachment)
            .map(|at| window + at);
        let disjoint = merged.is_some_and(|at| self.reads[at].disjoint_at == Some(writes_before));
        if !disjoint
            && next
                .reads
                .native
                .iter()
                .any(|(key, _)| self.pass.writes.contains_key(key))
        {
            return false;
        }
        if let Some(extra) = next.extra_native
            && extra.keys().any(|key| self.pass.writes.contains_key(key))
        {
            return false;
        }

        if merged.is_none() {
            self.pass.native.extend(next.reads.native.iter().copied());
            next.add_shadow(&mut self.pass);
        }
        let writes_window = self.writes.len().saturating_sub(MERGED_WINDOW);
        if !self.writes[writes_window..].contains(&(next.id.writes, next.attachment)) {
            next.add_writes(&mut self.pass);
            self.writes.push((next.id.writes, next.attachment));
        }
        if let Some(extra) = next.extra_native {
            self.pass
                .native
                .extend(extra.iter().map(|(&key, &target)| (key, target)));
        }

        // Known disjoint from the writes before; still so if they did not grow.
        let disjoint_at = (self.pass.writes.len() == writes_before).then_some(writes_before);
        match merged {
            Some(at) => self.reads[at].disjoint_at = disjoint_at,
            None => self.reads.push(MergedReads {
                id: next.id.reads,
                attachment: next.attachment,
                disjoint_at,
            }),
        }
        true
    }

    /// `On`: the same decision as [`Self::extend_merged`], from the same
    /// checks against the writes (kept per element), every merged part known;
    /// native and shadow reads appended for the next settle. All checks come
    /// before the first change, so a refusal leaves the batch as it was.
    ///
    /// `Cheap` takes the same decision and fills the same pass: word-hashed
    /// indexes, the native-read checks by [`sorted_overlaps`] and
    /// [`maps_overlap`], and the appended sorted runs counted for
    /// [`settle_runs`].
    fn extend_lean(&mut self, next: DepthAccess<'_, T>) -> bool {
        self.extend_lean_at(next).is_some()
    }

    /// [`Self::extend_lean`], with where the access's read part is in
    /// `reads` when it joined.
    fn extend_lean_at(&mut self, next: DepthAccess<'_, T>) -> Option<usize> {
        let fast = self.fast_path;
        let is_cheap = self.mode == LeanMerge::Cheap;
        let cheap = is_cheap || fast;
        let batch_counts = fast && !join_fast::is_taping();
        // A shadow's twin leaves the lean merge's counters to the batch it twins.
        let counts = !self.quiet && (!is_cheap || self.counts_merge);
        let add_merge = |what: MergeCount, n: u64, local: &mut [u64; 13]| {
            if counts {
                if batch_counts {
                    local[what as usize] += n;
                } else {
                    merge_count(what, n);
                }
            }
        };
        if is_cheap && !self.quiet {
            if batch_counts {
                self.local_counts.join[JoinCount::Calls as usize] += 1;
            } else {
                join_count(JoinCount::Calls, 1);
            }
        }
        add_merge(MergeCount::Calls, 1, &mut self.local_counts.merge);
        let writes_before = self.pass.writes.len();
        let key = (next.id.reads, next.attachment);
        let merged = if fast {
            self.inline_read_index.get(&key)
        } else if cheap {
            self.fast_read_index.get(&key).copied()
        } else {
            self.read_index.get(&key).copied()
        };
        let disjoint = merged.is_some_and(|at| self.reads[at].disjoint_at == Some(writes_before));
        let native_conflict = |native: &[(DepthSubresource, T)], writes: &BTreeMap<DepthSubresource, T>| {
            if cheap { sorted_overlaps(native, writes) } else { native.iter().any(|(key, _)| writes.contains_key(key)) }
        };
        if !disjoint && native_conflict(&next.reads.native, &self.pass.writes) {
            add_merge(MergeCount::Refused, 1, &mut self.local_counts.merge);
            return None;
        }
        let extra_conflict = next.extra_native.is_some_and(|extra| {
            if cheap { maps_overlap(extra, &self.pass.writes) } else { extra.keys().any(|key| self.pass.writes.contains_key(key)) }
        });
        if extra_conflict {
            add_merge(MergeCount::Refused, 1, &mut self.local_counts.merge);
            return None;
        }

        let appended = self.pending_native.len() + self.pending_shadow.len();
        match merged {
            None if self.sparse.is_some_and(|min| next.reads.len() >= min) => {
                self.read_parts.push(ReadPart::new(next.reads, next.attachment));
                // Only sparse batches keep parts: a `compare` twin counts them too.
                sparse_counts::add(SparseCount::Parts, 1);
                add_merge(MergeCount::ReadsNew, 1, &mut self.local_counts.merge);
            }
            None => {
                self.pending_native.extend_from_slice(&next.reads.native);
                let shadow_before = self.pending_shadow.len();
                let attachment = next.attachment;
                self.pending_shadow.extend(
                    next.reads.shadow.iter().filter(|(key, _)| !attachment.is_some_and(|attached| attached.covers(key))).copied(),
                );
                self.native_runs += usize::from(!next.reads.native.is_empty());
                self.shadow_runs += usize::from(self.pending_shadow.len() != shadow_before);
                add_merge(MergeCount::ReadsNew, 1, &mut self.local_counts.merge);
            }
            Some(at) => {
                add_merge(MergeCount::ReadsAgain, 1, &mut self.local_counts.merge);
                if at + MERGED_WINDOW < self.reads.len() {
                    add_merge(MergeCount::ReadsBeyondWindow, 1, &mut self.local_counts.merge);
                }
            }
        }
        let write_key = (next.id.writes, next.attachment);
        let new_writes = if fast {
            self.inline_write_seen.insert(write_key)
        } else if cheap {
            self.fast_write_seen.insert(write_key)
        } else {
            self.write_seen.insert(write_key)
        };
        if new_writes {
            next.add_writes(&mut self.pass);
            add_merge(MergeCount::WritesNew, 1, &mut self.local_counts.merge);
        } else {
            add_merge(MergeCount::WritesAgain, 1, &mut self.local_counts.merge);
        }
        if let Some(extra) = next.extra_native {
            self.pending_native.extend(extra.iter().map(|(&key, &target)| (key, target)));
            self.native_runs += usize::from(!extra.is_empty());
        }
        add_merge(
            MergeCount::Appended,
            (self.pending_native.len() + self.pending_shadow.len() - appended) as u64,
            &mut self.local_counts.merge,
        );

        let disjoint_at = (self.pass.writes.len() == writes_before).then_some(writes_before);
        if fast {
            let prev = self.mru;
            self.mru = if disjoint_at.is_some() && next.extra_native.is_none() {
                Some((next.id, next.attachment, writes_before))
            } else {
                None
            };
            self.mru_prev = if self.mru.is_some() && prev != self.mru { prev } else { None };
        }
        match merged {
            Some(at) => {
                self.reads[at].disjoint_at = disjoint_at;
                Some(at)
            }
            None => {
                let at = self.reads.len();
                if fast {
                    self.inline_read_index.insert(key, at);
                } else if cheap {
                    self.fast_read_index.insert(key, at);
                } else {
                    self.read_index.insert(key, at);
                }
                self.reads.push(MergedReads { id: next.id.reads, attachment: next.attachment, disjoint_at });
                Some(at)
            }
        }
    }

    /// The pass, with the native and shadow reads of a lean merge moved into
    /// its maps. The first settle of a compared batch compares the whole pass
    /// with the `Off` batch's and keeps the `Off` pass on a mismatch.
    ///
    /// The first settle of a shadowed batch (`VICTORY_METAL_CHEAP_JOIN=shadow`)
    /// compares the pass with its `Cheap` twin's; this batch's pass is kept.
    pub(super) fn settled(&mut self) -> &mut DepthPass<T> {
        // The pass is handed out mutable: the next join is checked in full.
        self.last_join = None;
        self.mru = None;
        self.mru_prev = None;
        self.flush_local_counts();
        if self.mode == LeanMerge::Cheap {
            if !(self.pending_native.is_empty() && self.pending_shadow.is_empty()) {
                let counts = self.counts_merge && !self.quiet;
                if counts {
                    merge_count(MergeCount::Settles, 1);
                }
                join_count(JoinCount::Settles, 1);
                join_count(JoinCount::OneRunSettles, u64::from(self.native_runs <= 1 && self.shadow_runs <= 1));
                let n = settle_runs(&mut self.pass.native, &mut self.pending_native, self.native_runs)
                    + settle_runs(&mut self.pass.shadow, &mut self.pending_shadow, self.shadow_runs);
                if counts {
                    merge_count(MergeCount::Settled, n);
                }
            }
            self.native_runs = 0;
            self.shadow_runs = 0;
        } else if self.mode != LeanMerge::Off && !(self.pending_native.is_empty() && self.pending_shadow.is_empty()) {
            if !self.quiet {
                merge_count(MergeCount::Settles, 1);
            }
            let counting = vec_counting() && !self.quiet;
            let settles = u64::from(!self.pending_native.is_empty()) + u64::from(!self.pending_shadow.is_empty());
            let shadow = self.vec == PassVec::Shadow;
            let start = crate::clock_diet::start(counting && !shadow);
            let n = settle_into(&mut self.pass.native, &mut self.pending_native, shadow)
                + settle_into(&mut self.pass.shadow, &mut self.pending_shadow, shadow);
            if !self.quiet {
                merge_count(MergeCount::Settled, n);
            }
            if counting {
                vec_count(VecCount::Settles, settles);
                vec_count(VecCount::Settled, n);
                if let Some(start) = start {
                    vec_count(VecCount::SettleNs, start.elapsed().as_nanos() as u64);
                }
            }
        }
        if let Some(reference) = self.reference.take() {
            let reference = *reference;
            if !same_pass(&self.pass, &reference.pass) {
                merge_count(MergeCount::PassMismatch, 1);
                warn_mismatch("pass", true, true);
                self.pass = reference.pass;
            }
        }
        if let Some(mut twin) = self.twin.take() {
            join_count(JoinCount::PassesCompared, 1);
            if !same_pass(&self.pass, twin.settled()) {
                join_count(JoinCount::PassMismatch, 1);
                warn_join_mismatch("pass", true, true);
            }
        }
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            sparse.settled();
        }
        &mut self.pass
    }

    /// Replaces the pass (the executed accesses of a pass that ran). The
    /// read parts kept by reference go: the executed pass holds every read.
    pub(super) fn replace_pass(&mut self, pass: DepthPass<T>) {
        self.last_join = None;
        self.mru = None;
        self.mru_prev = None;
        self.pending_native.clear();
        self.pending_shadow.clear();
        self.native_runs = 0;
        self.shadow_runs = 0;
        self.reference = None;
        self.twin = None;
        self.read_parts.clear();
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            sparse.replace_pass(pass.clone());
        }
        self.pass = pass;
    }

    /// The native reads of the batch include `key`.
    pub(super) fn reads_natively(&mut self, key: &DepthSubresource) -> bool {
        let found = self.settled().native.contains_key(key) || self.read_parts.iter().any(|part| part.reads_native(key));
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            let sparse = sparse.reads_natively(key);
            sparse_counts::compared(SparseCount::ConflictCompared, SparseCount::ConflictMismatch, sparse == found, "native read");
        }
        found
    }

    /// The batch reads a depth subresource through a shadow view (not its
    /// attachment's): `!settled().shadow.is_empty()` of an expanded pass.
    pub(super) fn has_shadow_reads(&mut self) -> bool {
        let found = !self.settled().shadow.is_empty() || self.read_parts.iter().any(|part| part.has_shadow);
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            let sparse = sparse.has_shadow_reads();
            sparse_counts::compared(SparseCount::ConflictCompared, SparseCount::ConflictMismatch, sparse == found, "shadow reads");
        }
        found
    }

    /// Calls `f` with the native map of the pass (and of a `compare` twin):
    /// an insert reaches every form of the pass.
    pub(super) fn each_native(&mut self, mut f: impl FnMut(&mut DepthMap<T>)) {
        f(&mut self.settled().native);
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            f(&mut sparse.settled().native);
        }
    }

    /// The targets of the native reads, as `settled().native.values()` of an
    /// expanded pass (a part's repeats collapsed): the textures an
    /// independent title encoder names. `compare`: the sets are compared.
    pub(super) fn native_targets(&mut self) -> impl Iterator<Item = &T> + '_ {
        self.settled();
        if let Some(sparse) = self.sparse_twin.as_deref_mut() {
            let expanded = target_ids(self.pass.native.values());
            let sparse = target_ids(sparse.native_targets());
            sparse_counts::compared(SparseCount::TexturesCompared, SparseCount::TexturesMismatch, expanded == sparse, "title textures");
        }
        self.pass.native.values().chain(self.read_parts.iter().flat_map(|part| part.native_targets()))
    }

    /// The settled pass, its read parts kept by reference, and a `compare`
    /// twin's.
    pub(super) fn view(&mut self) -> PassView<'_, T> {
        self.settled();
        PassView {
            pass: &self.pass,
            parts: &self.read_parts,
            twin: self.sparse_twin.as_deref().map(|sparse| (&sparse.pass, &sparse.read_parts[..])),
        }
    }
}

/// The distinct targets of `targets`, by [`MergeTarget::id`].
fn target_ids<'t, T: MergeTarget + 't>(targets: impl Iterator<Item = &'t T>) -> Vec<usize> {
    let mut ids: Vec<usize> = targets.map(|&target| target.id()).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn warn_mismatch(what: &str, merged: bool, lean: bool) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::warn!(what, merged, lean, "Metal: the lean depth merge differs from the per-element merge (VICTORY_METAL_LEAN_MERGE=compare)");
    }
}

/// The shadow reads and writes of the commands that ran, each distinct part
/// merged once. Native reads are left out.
pub(super) fn executed_shadow<'r, T: Copy + 'r>(
    accesses: impl IntoIterator<Item = DepthAccess<'r, T>>,
) -> DepthPass<T> {
    let mut pass = DepthPass::default();
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();
    for access in accesses {
        if reads.insert((access.id.reads, access.attachment)) {
            access.add_shadow(&mut pass);
        }
        if writes.insert((access.id.writes, access.attachment)) {
            access.add_writes(&mut pass);
        }
    }
    pass
}

#[path = "join_fast.rs"]
pub(super) mod join_fast;
/// The join decisions of [`DepthBatch::silent`] without its pass maps
/// (`VICTORY_METAL_MERGE_PLAN_FAST`): a diagnostic that only asks whether an
/// access joins needs the batch's shadow writes, nothing else. The silent
/// batch refuses an access whose native reads (or extra native reads) meet
/// a shadow write it holds, and otherwise adds the access's shadow writes
/// its attachment does not cover; its window of merged parts only skips
/// checks whose answer is known (writes only grow, so the same size is the
/// same set). It also copies every new part's native and shadow reads into
/// its maps: a whole-heap part names thousands of subresources, the writes
/// are a few. Proof: `scripts/formal/merge_plan_fast_z3.py`.
///
/// Like the batch's write window, a write part already merged with the same
/// attachment is not walked again: its shadow writes are held, and the
/// probe lives for one pass (the caller starts a new one per pass).
#[derive(Default)]
pub(super) struct DepthJoinProbe {
    writes: std::collections::BTreeSet<DepthSubresource>,
    /// Write parts merged, with their attachment.
    merged_writes: HashSet<(usize, Option<AttachedDepth>)>,
}

impl DepthJoinProbe {
    /// [`DepthBatch::try_extend`] of a silent batch fed the same accesses.
    pub(super) fn try_extend<T: Copy>(&mut self, next: DepthAccess<'_, T>) -> bool {
        if !self.writes.is_empty() {
            let held = |key: &DepthSubresource| self.writes.contains(key);
            if probe_overlaps(&next.reads.native, &self.writes)
                || next.extra_native.is_some_and(|extra| extra.keys().any(held)) {
                return false;
            }
        }
        let attachment = next.attachment;
        if self.merged_writes.insert((next.id.writes, attachment)) {
            self.writes.extend(next.writes.shadow.iter().map(|&(key, _)| key)
                .filter(|key| !attachment.is_some_and(|attached| attached.covers(key))));
        }
        true
    }

    /// Write parts walked so far (tests check repeats are skipped).
    #[cfg(test)]
    pub(super) fn merged_write_parts(&self) -> usize {
        self.merged_writes.len()
    }

    /// The shadow writes held, in order (tests compare them with the batch's).
    #[cfg(test)]
    pub(super) fn writes(&self) -> impl Iterator<Item = &DepthSubresource> {
        self.writes.iter()
    }
}

/// Whether sorted `reads` share a key with `writes`, walking the smaller
/// side ([`sorted_overlaps`] without its `MetalCheapJoin` counters).
fn probe_overlaps<T>(reads: &[(DepthSubresource, T)], writes: &std::collections::BTreeSet<DepthSubresource>) -> bool {
    let (Some((first, _)), Some((last, _))) = (reads.first(), reads.last()) else { return false };
    if writes.len() < reads.len() && first <= last {
        writes.range(*first..=*last).any(|key| reads.binary_search_by_key(key, |&(k, _)| k).is_ok())
    } else {
        reads.iter().any(|(key, _)| writes.contains(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::metal_depth_sync::merge_sorted;

    /// A depth view naming `levels` x `slices` of `texture`'s `plane`.
    #[derive(Clone)]
    struct View {
        texture: u64,
        shadow: bool,
        plane: usize,
        levels: (u16, u16),
        slices: (u16, u16),
    }

    impl<'a> DepthHeapView<'a> for View {
        type Target = u64;

        fn shadow(&self) -> bool {
            self.shadow
        }

        fn write_kind(&self) -> DepthWriteKinds {
            if self.slices.1 == 1 { DepthWriteKinds::D2 } else { DepthWriteKinds::D2_ARRAY }
        }

        fn add_targets(&'a self, targets: &mut DepthTargetsOf<u64>) {
            for level in self.levels.0..self.levels.0 + self.levels.1 {
                for slice in self.slices.0..self.slices.0 + self.slices.1 {
                    targets.insert(
                        DepthSubresource {
                            texture: self.texture,
                            level,
                            slice,
                            plane: self.plane,
                        },
                        self.texture,
                    );
                }
            }
        }
    }

    type Heap = BTreeMap<u32, View>;

    /// The per-command access `DepthAccess::shaders`/`compute` built before
    /// the resolver: three maps rebuilt from every named view.
    fn reference(
        heap: Option<&Heap>,
        reads: Option<&[u32]>,
        writes: Option<&[u32]>,
        attachment: Option<AttachedDepth>,
        extra_native: Option<&DepthTargetsOf<u64>>,
    ) -> DepthPass<u64> {
        let mut access = DepthPass::default();
        let (mut native, mut shadow) = (BTreeMap::new(), BTreeMap::new());
        if let Some(heap) = heap {
            each_view(heap, reads, |view| {
                view.add_targets(if view.shadow {
                    &mut shadow
                } else {
                    &mut native
                });
            });
            each_view(heap, writes, |view| {
                if view.shadow {
                    view.add_targets(&mut access.writes);
                }
            });
            if let Some(target) = attachment {
                shadow.retain(|key, _| !target.covers(key));
                access.writes.retain(|key, _| !target.covers(key));
            }
            if writes.is_some() {
                access.resolved_writes.extend(access.writes.keys().copied());
            }
        }
        if let Some(extra) = extra_native {
            native.extend(extra.iter().map(|(&key, &texture)| (key, texture)));
        }
        (access.native, access.shadow) = (native.into(), shadow.into());
        access
    }

    #[derive(Clone)]
    struct Command {
        heap: Option<u64>,
        reads: Option<Vec<u32>>,
        writes: Option<Vec<u32>>,
        attachment: Option<AttachedDepth>,
        extra_native: Option<DepthTargetsOf<u64>>,
    }

    fn command(heap: u64, reads: Option<&[u32]>, writes: Option<&[u32]>) -> Command {
        Command {
            heap: Some(heap),
            reads: reads.map(<[u32]>::to_vec),
            writes: writes.map(<[u32]>::to_vec),
            attachment: None,
            extra_native: None,
        }
    }

    fn snapshot(pass: &DepthPass<u64>) -> [Vec<(DepthSubresource, u64)>; 4] {
        let resolved = pass.resolved_writes.iter().map(|&key| (key, 0)).collect();
        let [native, shadow] = [&pass.native, &pass.shadow].map(|map| map.iter().map(|(&k, &v)| (k, v)).collect());
        let writes = pass.writes.iter().map(|(&k, &v)| (k, v)).collect();
        [native, shadow, writes, resolved]
    }

    /// Splits `commands` into passes the reference way and the resolver way
    /// and asserts the same passes with the same maps.
    fn assert_same_passes(heaps: &HashMap<u64, Heap>, commands: &[Command]) -> Vec<usize> {
        let heap = |cmd: &Command| cmd.heap.and_then(|handle| heaps.get(&handle));
        let old_access = |cmd: &Command| {
            reference(
                heap(cmd),
                cmd.reads.as_deref(),
                cmd.writes.as_deref(),
                cmd.attachment,
                cmd.extra_native.as_ref(),
            )
        };
        let mut old = Vec::new();
        let mut i = 0;
        while i < commands.len() {
            let mut pass = old_access(&commands[i]);
            let start = i;
            i += 1;
            while i < commands.len() && pass.try_extend(old_access(&commands[i])) {
                i += 1;
            }
            old.push((i - start, snapshot(&pass)));
        }

        let mut resolver = DepthResolver::default();
        let ids: Vec<_> = commands
            .iter()
            .map(|cmd| {
                let views = cmd
                    .heap
                    .and_then(|handle| heaps.get(&handle).map(|views| (handle, views)));
                resolver.resolve(views, cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL)
            })
            .collect();
        // VICTORY_METAL_CHEAP_JOIN=1 resolves to the same ids.
        let mut fast = DepthResolver::with_fast_ids(true);
        for (cmd, id) in commands.iter().zip(&ids) {
            let views = cmd.heap.and_then(|handle| heaps.get(&handle).map(|views| (handle, views)));
            let fast_id = fast.resolve(views, cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL);
            assert_eq!((fast_id.reads, fast_id.writes), (id.reads, id.writes), "fast part ids");
        }
        let access = |n: usize| {
            resolver.access(
                ids[n],
                commands[n].attachment,
                commands[n].extra_native.as_ref(),
            )
        };
        // Every merge mode (VICTORY_METAL_LEAN_MERGE), settle target
        // (VICTORY_METAL_DEPTHPASS_VEC) and cheap join
        // (VICTORY_METAL_CHEAP_JOIN) splits and fills the passes as the
        // reference does.
        let mut batches: Vec<(String, Box<dyn Fn() -> DepthBatch<u64>>)> = MODES.iter()
            .map(|&(mode, vec)| (format!("{mode:?} {vec:?}"), Box::new(move || DepthBatch::with_modes(mode, vec)) as Box<dyn Fn() -> _>))
            .collect();
        batches.push(("cheap".into(), Box::new(|| DepthBatch::with_modes(LeanMerge::Cheap, PassVec::Off))));
        batches.push(("cheap vec".into(), Box::new(|| DepthBatch::with_modes(LeanMerge::Cheap, PassVec::On))));
        batches.push(("join shadow".into(), Box::new(|| DepthBatch::for_join(CheapJoin::Shadow))));
        batches.push(("join on".into(), Box::new(|| DepthBatch::for_join(CheapJoin::On))));
        for (mode, batch) in &batches {
            let mut new = Vec::new();
            let mut i = 0;
            while i < commands.len() {
                let mut batch = batch();
                assert!(batch.try_extend(access(i)), "an empty batch takes any access");
                let start = i;
                i += 1;
                while i < commands.len() && batch.try_extend(access(i)) {
                    i += 1;
                }
                // A shadow's twin took every decision as the batch (a
                // differing one drops it) and fills the same pass.
                let twin = batch.twin.as_mut().map(|twin| snapshot(twin.settled()));
                assert_eq!(twin.is_some(), mode == "join shadow", "twin kept ({mode})");
                let pass = snapshot(batch.settled());
                if let Some(twin) = twin {
                    assert_eq!(twin, pass, "twin pass ({mode})");
                }
                new.push((i - start, pass));
            }
            assert_eq!(new.len(), old.len(), "pass count ({mode})");
            for (n, (new, old)) in new.iter().zip(&old).enumerate() {
                assert_eq!(new, old, "pass {n} ({mode})");
            }
        }
        old.into_iter().map(|(len, _)| len).collect()
    }

    const GBUFFER: u64 = 10;
    const HIZ: u64 = 11;
    const CASCADES: u64 = 12;

    /// A ring-buffered heap: `copies` slots for each of a GBuffer depth SRV,
    /// a HiZ pyramid (one native view per mip), shadow cascade UAVs and a
    /// shadow view of the GBuffer depth.
    fn ring_heap(copies: u32) -> Heap {
        let mut heap = Heap::new();
        let mut slot = 0;
        for _ in 0..copies {
            let mut put = |view| {
                heap.insert(slot, view);
                slot += 1;
            };
            put(View {
                texture: GBUFFER,
                shadow: false,
                plane: 0,
                levels: (0, 1),
                slices: (0, 1),
            });
            for mip in 0..6 {
                put(View {
                    texture: HIZ,
                    shadow: false,
                    plane: 0,
                    levels: (mip, 1),
                    slices: (0, 1),
                });
            }
            put(View {
                texture: CASCADES,
                shadow: true,
                plane: 0,
                levels: (0, 1),
                slices: (0, 4),
            });
            put(View {
                texture: GBUFFER,
                shadow: true,
                plane: 1,
                levels: (0, 1),
                slices: (0, 1),
            });
        }
        heap
    }

    #[test]
    fn dynamic_2d_store_skips_array_copies_and_retains_compatible_shadow_views() {
        let heap = ring_heap(400);
        let mut resolver = DepthResolver::default();
        let views = Some((1, &heap));
        let all = resolver.resolve(views, None, None, DepthWriteKinds::ALL);
        let two_d = resolver.resolve(views, None, None, DepthWriteKinds::D2);
        let array = resolver.resolve(views, None, None, DepthWriteKinds::D2_ARRAY);
        let fixed = resolver.resolve(views, None, Some(&[7]), DepthWriteKinds::D2);
        let writes = |id| executed_shadow([resolver.access(id, None, None)]).writes;
        let bytes = |id| {
            writes(id).keys().map(|key| match key.texture {
                GBUFFER => 1706 * 960,
                CASCADES => 768 * 768 * 4,
                _ => panic!("unexpected writable depth view"),
            }).sum::<u64>()
        };

        assert_eq!(bytes(all), 11_074_944);
        assert_eq!(bytes(two_d), 1_637_760);
        assert_eq!(bytes(array), 9_437_184);
        assert_eq!(writes(two_d).keys().map(|k| (k.texture, k.plane, k.slice)).collect::<Vec<_>>(),
            [(GBUFFER, 1, 0)]);
        assert_eq!(writes(array).keys().map(|k| k.slice).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(writes(fixed), writes(array));
    }

    #[test]
    fn a_pass_keeps_apart_the_writes_of_resolved_slots() {
        let heap = ring_heap(4);
        let mut resolver = DepthResolver::default();
        let views = Some((1, &heap));
        let unresolved = resolver.resolve(views, None, None, DepthWriteKinds::ALL);
        let cascades = resolver.resolve(views, None, Some(&[7]), DepthWriteKinds::ALL);
        let keys = |pass: &DepthPass<u64>| pass.resolved_writes.iter().map(|k| (k.texture, k.slice)).collect::<Vec<_>>();

        let mut batch = DepthBatch::new(resolver.access(unresolved, None, None));
        assert_eq!(batch.pass.writes.len(), 5, "every shadow view of the heap");
        assert!(batch.pass.resolved_writes.is_empty());
        assert!(batch.try_extend(resolver.access(cascades, None, None)));
        assert_eq!(batch.pass.writes.len(), 5);
        assert_eq!(keys(&batch.pass), [(CASCADES, 0), (CASCADES, 1), (CASCADES, 2), (CASCADES, 3)]);

        let executed = executed_shadow([unresolved, cascades].map(|id| resolver.access(id, None, None)));
        assert_eq!(keys(&executed), keys(&batch.pass));
    }

    #[test]
    fn duplicate_ring_views_merge_to_the_reference_sets() {
        let heaps = HashMap::from([(1, ring_heap(400))]);
        let commands = vec![command(1, None, Some(&[])); 300];
        assert_eq!(assert_same_passes(&heaps, &commands), [300]);

        let mut resolver = DepthResolver::default();
        let views = Some((1, &heaps[&1]));
        let first = resolver.resolve(views, None, Some(&[]), DepthWriteKinds::ALL);
        let again = resolver.resolve(views, None, Some(&[]), DepthWriteKinds::ALL);
        assert_eq!((first.reads, first.writes), (again.reads, again.writes));
        let access = resolver.access(first, None, None);
        // 3,600 slots name 1 + 6 native and 4 + 1 shadow subresources.
        assert_eq!(
            (access.reads.native.len(), access.reads.shadow.len()),
            (7, 5)
        );
        let mut batch = DepthBatch::new(access);
        assert!(batch.reads_natively(&DepthSubresource {
            texture: HIZ,
            level: 5,
            slice: 0,
            plane: 0
        }));
        assert!(!batch.reads_natively(&DepthSubresource {
            texture: CASCADES,
            level: 0,
            slice: 0,
            plane: 0
        }));
    }

    #[test]
    fn resolved_and_unresolved_slots_match_the_reference() {
        let heaps = HashMap::from([(1, ring_heap(8)), (2, ring_heap(2))]);
        let slots =
            |copy: u32, offsets: &[u32]| offsets.iter().map(|o| copy * 9 + o).collect::<Vec<_>>();
        let mut commands = Vec::new();
        for copy in 0..8 {
            commands.push(command(1, Some(&slots(copy, &[0, 3])), Some(&[])));
            commands.push(command(
                1,
                Some(&slots(copy, &[1, 2, 3])),
                Some(&slots(copy, &[])),
            ));
            commands.push(command(2, None, Some(&[])));
            commands.push(command(1, Some(&slots(copy, &[0])), None));
            // Slots outside the heap name nothing.
            commands.push(command(1, Some(&[9_000]), Some(&[9_001])));
            commands.push(Command {
                heap: None,
                ..command(1, None, None)
            });
            commands.push(Command {
                heap: Some(3),
                ..command(1, None, None)
            });
        }
        assert_same_passes(&heaps, &commands);
    }

    #[test]
    fn a_native_read_of_a_shadow_write_ends_the_pass_like_the_reference() {
        let heaps = HashMap::from([(1, ring_heap(4))]);
        let cascades = 7; // the cascade UAV of the first copy
        let hiz_mip = 2;
        let gbuffer_shadow = 8;
        let commands = vec![
            command(1, Some(&[hiz_mip]), Some(&[])),
            command(1, Some(&[hiz_mip]), Some(&[cascades])),
            command(1, Some(&[cascades + 9]), Some(&[cascades])),
            command(1, Some(&[hiz_mip]), Some(&[])),
            // The GBuffer's native plane 0 read does not conflict with its
            // plane 1 shadow write.
            command(1, Some(&[0]), Some(&[gbuffer_shadow])),
            command(1, Some(&[0]), Some(&[gbuffer_shadow])),
            // Reading everything natively reads nothing written: the written
            // views are all shadows.
            command(1, None, None),
            command(1, None, None),
        ];
        assert_same_passes(&heaps, &commands);
    }

    /// A view both read natively and written through its shadow: a command
    /// repeating it conflicts with its own earlier write.
    #[test]
    fn a_self_conflicting_access_splits_every_repeat_like_the_reference() {
        let mut heap = Heap::new();
        heap.insert(
            0,
            View {
                texture: 5,
                shadow: false,
                plane: 0,
                levels: (0, 2),
                slices: (0, 1),
            },
        );
        heap.insert(
            1,
            View {
                texture: 5,
                shadow: true,
                plane: 0,
                levels: (1, 1),
                slices: (0, 1),
            },
        );
        heap.insert(
            2,
            View {
                texture: 6,
                shadow: true,
                plane: 0,
                levels: (0, 1),
                slices: (0, 1),
            },
        );
        let heaps = HashMap::from([(1, heap)]);
        let mut commands = vec![command(1, None, None); 5];
        commands.push(command(1, Some(&[2]), Some(&[2])));
        commands.extend(vec![command(1, Some(&[0]), Some(&[2])); 4]);
        commands.extend(vec![command(1, Some(&[2]), None); 3]);
        let passes = assert_same_passes(&heaps, &commands);
        assert_eq!(passes[..4], [1, 1, 1, 1]);
    }

    #[test]
    fn the_attachment_is_filtered_per_command_like_the_reference() {
        let mut heap = Heap::new();
        heap.insert(
            0,
            View {
                texture: 5,
                shadow: true,
                plane: 0,
                levels: (0, 3),
                slices: (0, 2),
            },
        );
        heap.insert(
            1,
            View {
                texture: 5,
                shadow: false,
                plane: 1,
                levels: (0, 3),
                slices: (0, 2),
            },
        );
        heap.insert(
            2,
            View {
                texture: 7,
                shadow: true,
                plane: 0,
                levels: (0, 1),
                slices: (0, 1),
            },
        );
        let heaps = HashMap::from([(1, heap)]);
        let attached = |level, slice| {
            Some(AttachedDepth {
                texture: 5,
                level,
                slice,
            })
        };
        let mut commands = Vec::new();
        for attachment in [
            attached(0, 0),
            attached(0, 0),
            attached(1, 1),
            None,
            attached(2, 0),
            attached(1, 1),
        ] {
            for _ in 0..3 {
                commands.push(Command {
                    attachment,
                    ..command(1, None, None)
                });
                commands.push(Command {
                    attachment,
                    ..command(1, Some(&[0, 2]), Some(&[0]))
                });
            }
        }
        assert_same_passes(&heaps, &commands);
    }

    #[test]
    fn extra_native_reads_conflict_and_merge_like_the_reference() {
        let heaps = HashMap::from([(1, ring_heap(3))]);
        let cascade = |slice| DepthSubresource {
            texture: CASCADES,
            level: 0,
            slice,
            plane: 0,
        };
        let ambient = |slice| Some(DepthTargetsOf::from([(cascade(slice), CASCADES)]));
        let hiz = Some(DepthTargetsOf::from([(
            DepthSubresource {
                texture: HIZ,
                level: 0,
                slice: 0,
                plane: 0,
            },
            HIZ,
        )]));
        let commands = vec![
            Command {
                extra_native: hiz.clone(),
                ..command(1, Some(&[]), Some(&[7]))
            },
            Command {
                extra_native: hiz.clone(),
                ..command(1, Some(&[]), Some(&[]))
            },
            Command {
                extra_native: ambient(3),
                ..command(1, Some(&[]), Some(&[]))
            },
            Command {
                extra_native: ambient(3),
                ..command(1, Some(&[]), Some(&[16]))
            },
            Command {
                extra_native: ambient(3),
                heap: None,
                ..command(1, None, None)
            },
        ];
        assert_eq!(assert_same_passes(&heaps, &commands), [2, 2, 1]);
    }

    /// Many distinct parts push merged parts out of the lookup window; a part
    /// merged again must not change the result.
    #[test]
    fn parts_beyond_the_merged_window_merge_again_identically() {
        let heaps = HashMap::from([(1, ring_heap(32))]);
        let mut commands = Vec::new();
        for round in 0..3 {
            for copy in 0..(MERGED_WINDOW as u32 * 2) {
                let base = copy * 9;
                commands.push(command(
                    1,
                    Some(&[base, base + 1 + round]),
                    Some(&[base + 7]),
                ));
                commands.push(command(1, None, Some(&[base + 8])));
            }
        }
        commands.push(command(1, Some(&[16]), Some(&[])));
        commands.push(command(1, Some(&[27]), Some(&[35])));
        assert_same_passes(&heaps, &commands);
    }

    /// A refused access leaves a lean batch exactly as it was: accept,
    /// refuse, accept gives the per-element merge's decisions and pass.
    #[test]
    fn a_refusal_leaves_a_lean_batch_untouched() {
        let mut heap = Heap::new();
        heap.insert(0, View { texture: 5, shadow: false, plane: 0, levels: (0, 2), slices: (0, 1) });
        heap.insert(1, View { texture: 5, shadow: true, plane: 0, levels: (1, 1), slices: (0, 1) });
        heap.insert(2, View { texture: 6, shadow: true, plane: 0, levels: (0, 1), slices: (0, 1) });
        heap.insert(3, View { texture: 7, shadow: false, plane: 0, levels: (0, 1), slices: (0, 1) });
        let heaps = HashMap::from([(1, heap)]);
        let commands = [
            command(1, Some(&[3, 2]), Some(&[1])), // writes texture 5 mip 1 through its shadow: accepted
            command(1, Some(&[3]), Some(&[2])),    // accepted
            command(1, Some(&[0]), Some(&[])),     // reads texture 5 mips 0-1 natively: refused
            command(1, Some(&[2, 3]), Some(&[2])), // accepted again
        ];
        let mut resolver = DepthResolver::default();
        let ids: Vec<_> = commands.iter().map(|cmd| {
            resolver.resolve(cmd.heap.and_then(|h| heaps.get(&h).map(|v| (h, v))), cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL)
        }).collect();
        let access = |n: usize| resolver.access(ids[n], None, None);
        let mut lean = DepthBatch::with_mode(LeanMerge::On);
        let mut merged = DepthBatch::with_mode(LeanMerge::Off);
        let mut cheap = DepthBatch::with_mode(LeanMerge::Cheap);
        let state = |b: &DepthBatch<u64>| (b.pending_native.clone(), b.pending_shadow.clone(), b.reads.len(),
            b.read_index.len(), b.write_seen.len(), b.fast_read_index.len(), b.fast_write_seen.len(),
            b.native_runs, b.shadow_runs, snapshot(&b.pass));
        let mut decisions = Vec::new();
        for n in 0..commands.len() {
            let (before, cheap_before) = (state(&lean), state(&cheap));
            let (l, m, c) = (lean.try_extend(access(n)), merged.try_extend(access(n)), cheap.try_extend(access(n)));
            assert_eq!((l, c), (m, m), "decision {n}");
            if !l {
                assert!(state(&lean) == before, "a refused access changed the lean batch");
                assert!(state(&cheap) == cheap_before, "a refused access changed the cheap batch");
            }
            decisions.push(l);
        }
        assert_eq!(decisions, [true, true, false, true]);
        assert_eq!(snapshot(lean.settled()), snapshot(merged.settled()));
        assert_eq!(snapshot(cheap.settled()), snapshot(merged.settled()));
    }

    /// A part merged long before (beyond the window) is known to a lean
    /// batch: it is not appended again, and a grown write set still makes it
    /// check its native reads again.
    #[test]
    fn a_lean_batch_knows_every_merged_part() {
        let heaps = HashMap::from([(1, ring_heap(32))]);
        let mut commands = Vec::new();
        for copy in 0..(MERGED_WINDOW as u32 * 2) {
            commands.push(command(1, Some(&[copy * 9]), Some(&[])));
        }
        commands.push(command(1, Some(&[0]), Some(&[])));
        let mut resolver = DepthResolver::default();
        let ids: Vec<_> = commands.iter().map(|cmd| {
            resolver.resolve(cmd.heap.and_then(|h| heaps.get(&h).map(|v| (h, v))), cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL)
        }).collect();
        let mut lean = DepthBatch::with_mode(LeanMerge::On);
        for &id in &ids[..ids.len() - 1] {
            assert!(lean.try_extend(resolver.access(id, None, None)));
        }
        let appended = lean.pending_native.len() + lean.pending_shadow.len();
        assert!(lean.try_extend(resolver.access(ids[ids.len() - 1], None, None)));
        assert_eq!(lean.pending_native.len() + lean.pending_shadow.len(), appended, "a known part is not appended again");
        assert_same_passes(&heaps, &commands);
    }

    /// An edit of the settled native map (as `add_native_depth` makes for a
    /// render pass's attachment) survives later settles, with or without
    /// parts appended in between: a settle merges into the maps, it never
    /// rebuilds them over an edit.
    #[test]
    fn a_settle_keeps_edits_of_the_settled_maps() {
        let heaps = HashMap::from([(1, ring_heap(4))]);
        let commands = [command(1, Some(&[0, 2]), Some(&[])), command(1, Some(&[10, 11]), Some(&[]))];
        let mut resolver = DepthResolver::default();
        let ids: Vec<_> = commands.iter().map(|cmd| {
            resolver.resolve(cmd.heap.and_then(|h| heaps.get(&h).map(|v| (h, v))), cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL)
        }).collect();
        let attachment = DepthSubresource { texture: 99, level: 0, slice: 0, plane: 0 };
        for (mode, vec) in MODES {
            let mut batch = DepthBatch::with_modes(mode, vec);
            assert!(batch.try_extend(resolver.access(ids[0], None, None)));
            batch.settled().native.insert(attachment, 99);
            let once = snapshot(batch.settled());
            assert!(once[0].contains(&(attachment, 99)), "edit kept by a second settle ({mode:?})");
            // A part appended after the settle (no path in metal_render does
            // this, but the type allows it) merges into the edited map.
            assert!(batch.try_extend(resolver.access(ids[1], None, None)));
            let twice = snapshot(batch.settled());
            assert!(twice[0].contains(&(attachment, 99)), "edit kept after an append ({mode:?})");
            let mut reference = DepthBatch::with_mode(LeanMerge::Off);
            assert!(reference.try_extend(resolver.access(ids[0], None, None)));
            assert!(reference.try_extend(resolver.access(ids[1], None, None)));
            reference.settled().native.insert(attachment, 99);
            assert_eq!(twice, snapshot(reference.settled()), "{mode:?}");
        }
    }

    #[test]
    fn the_lean_merge_switch() {
        assert_eq!(lean_merge_for(None), LeanMerge::On);
        assert_eq!(lean_merge_for(Some("0")), LeanMerge::On);
        assert_eq!(lean_merge_for(Some(" 1 ")), LeanMerge::On);
        assert_eq!(lean_merge_for(Some("yes")), LeanMerge::On);
        assert_eq!(lean_merge_for(Some("on")), LeanMerge::On);
        assert_eq!(lean_merge_for(Some("compare")), LeanMerge::Compare);
    }

    #[test]
    fn the_cheap_join_switch() {
        // on by default; `0` (or `off`, or anything unknown) turns it off
        for on in [None, Some(""), Some(" "), Some("1"), Some("on")] {
            assert_eq!(cheap_join_for(on), CheapJoin::On, "{on:?}");
        }
        for off in ["0", "off", " 0 ", "yes", "compare"] {
            assert_eq!(cheap_join_for(Some(off)), CheapJoin::Off, "{off}");
        }
        assert_eq!(cheap_join_for(Some(" 1 ")), CheapJoin::On);
        assert_eq!(cheap_join_for(Some("shadow")), CheapJoin::Shadow);
    }

    /// The indexed overlap check and the run-aware settle give what the
    /// lean merge's full scan and sort give, on lists from a few keys to a
    /// whole heap's thousands.
    #[test]
    fn indexed_checks_and_run_settles_match_the_scan_and_sort() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut key = |textures: u64| DepthSubresource {
            texture: next(textures),
            level: next(12) as u16,
            slice: next(3) as u16,
            plane: next(2) as usize,
        };
        for round in 0..300 {
            let size = [0, 1, 3, 40, 5000][round % 5];
            let textures = [4, 40, 400][round % 3];
            let list = |key: &mut dyn FnMut(u64) -> DepthSubresource, n: usize| -> Vec<(DepthSubresource, u64)> {
                let map: BTreeMap<_, _> = (0..n).map(|_| { let k = key(textures); (k, k.texture) }).collect();
                map.into_iter().collect()
            };
            let reads = list(&mut key, size);
            for writes_n in [0usize, 1, 3, 60, 7000] {
                let mut writes: BTreeMap<_, _> = list(&mut key, writes_n).into_iter().collect();
                if writes_n == 3 && !reads.is_empty() {
                    // One shared key, at the end of the reads.
                    let last = reads[reads.len() - 1];
                    writes.insert(last.0, last.1);
                }
                let scan = reads.iter().any(|(key, _)| writes.contains_key(key));
                assert_eq!(sorted_overlaps(&reads, &writes), scan, "round {round} writes {writes_n}");
                let reads_map: BTreeMap<_, _> = reads.iter().copied().collect();
                assert_eq!(maps_overlap(&reads_map, &writes), scan, "maps, round {round} writes {writes_n}");
            }
            // Runs: the pending vectors of a batch (each a sorted part list).
            let runs: Vec<Vec<(DepthSubresource, u64)>> = (0..1 + round % 4).map(|n| list(&mut key, [size, 2, 70, 0][n])).collect();
            let pending: Vec<_> = runs.iter().flatten().copied().collect();
            let nonempty = runs.iter().filter(|run| !run.is_empty()).count();
            let base: BTreeMap<_, _> = list(&mut key, round % 7).into_iter().collect();
            let (mut lean_map, mut lean_pending) = (DepthMap::from(base.clone()), pending.clone());
            let (mut cheap_map, mut cheap_pending) = (DepthMap::from(base.clone()), pending.clone());
            // VICTORY_METAL_DEPTHPASS_VEC under the cheap join: the sorted map.
            let (mut vec_map, mut vec_pending) = (DepthMap::Sorted(base.clone().into_iter().collect()), pending.clone());
            let lean_n = settle_into(&mut lean_map, &mut lean_pending, false);
            let cheap_n = settle_runs(&mut cheap_map, &mut cheap_pending, nonempty);
            let vec_n = settle_runs(&mut vec_map, &mut vec_pending, nonempty);
            assert_eq!(lean_n, cheap_n, "round {round}");
            assert_eq!(lean_n, vec_n, "sorted, round {round}");
            assert_eq!(lean_map, cheap_map, "round {round}");
            assert!(same_map(&lean_map, &vec_map), "sorted, round {round}");
            assert!(cheap_pending.is_empty() && vec_pending.is_empty());
        }
    }

    /// Pseudo-random commands over two ring heaps, attachments and ambient
    /// reads: every split and map matches the reference.
    #[test]
    fn random_command_streams_match_the_reference() {
        let heaps = HashMap::from([(1, ring_heap(6)), (2, ring_heap(3))]);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _ in 0..200 {
            let mut commands = Vec::new();
            for _ in 0..64 {
                let heap = [None, Some(1), Some(2), Some(1)][next(4) as usize];
                let mut slots = |max: u64| -> Option<Vec<u32>> {
                    match next(4) {
                        0 => None,
                        1 => Some(Vec::new()),
                        _ => Some((0..1 + next(3)).map(|_| next(max) as u32).collect()),
                    }
                };
                let reads = slots(60);
                let writes = slots(60);
                let attachment = match next(3) {
                    0 => None,
                    _ => Some(AttachedDepth {
                        texture: [GBUFFER, CASCADES][next(2) as usize],
                        level: 0,
                        slice: next(4) as u16,
                    }),
                };
                let extra_native = (next(5) == 0).then(|| {
                    DepthTargetsOf::from([(
                        DepthSubresource {
                            texture: CASCADES,
                            level: 0,
                            slice: next(4) as u16,
                            plane: 0,
                        },
                        CASCADES,
                    )])
                });
                commands.push(Command {
                    heap,
                    reads,
                    writes,
                    attachment,
                    extra_native,
                });
            }
            assert_same_passes(&heaps, &commands);
        }
    }

    #[test]
    fn executed_shadow_matches_the_reference_union() {
        let heaps = HashMap::from([(1, ring_heap(4))]);
        let attached = Some(AttachedDepth {
            texture: CASCADES,
            level: 0,
            slice: 1,
        });
        let commands = [
            Command {
                attachment: attached,
                ..command(1, None, None)
            },
            Command {
                attachment: attached,
                ..command(1, None, None)
            },
            command(1, Some(&[7, 0]), Some(&[16])),
            Command {
                attachment: attached,
                ..command(1, Some(&[8]), Some(&[7]))
            },
        ];
        let mut expected = DepthPass::default();
        for cmd in &commands {
            let access = reference(
                Some(&heaps[&1]),
                cmd.reads.as_deref(),
                cmd.writes.as_deref(),
                cmd.attachment,
                None,
            );
            expected.shadow.extend(access.shadow);
            expected.writes.extend(access.writes);
            expected.resolved_writes.extend(access.resolved_writes);
        }
        let mut resolver = DepthResolver::default();
        let ids: Vec<_> = commands
            .iter()
            .map(|cmd| {
                resolver.resolve(
                    Some((1, &heaps[&1])),
                    cmd.reads.as_deref(),
                    cmd.writes.as_deref(),
                    DepthWriteKinds::ALL,
                )
            })
            .collect();
        let executed = executed_shadow(
            ids.iter()
                .zip(&commands)
                .map(|(&id, cmd)| resolver.access(id, cmd.attachment, None)),
        );
        assert!(executed.native.is_empty());
        assert_eq!(snapshot(&executed), snapshot(&expected));
    }

    #[test]
    fn shadow_writes_are_seen_without_the_attachment() {
        let mut heaps = HashMap::new();
        heaps.insert(
            1,
            Heap::from([
                (0, View { texture: 10, shadow: true, plane: 0, levels: (0, 1), slices: (0, 1) }),
                (1, View { texture: 11, shadow: false, plane: 0, levels: (0, 1), slices: (0, 1) }),
            ]),
        );
        let heap = heaps.get_key_value(&1).map(|(&h, v)| (h, v));
        let mut resolver = DepthResolver::default();
        let writes: &[u32] = &[0];
        let native: &[u32] = &[1];
        let written = resolver.resolve(heap, Some(writes), Some(writes), DepthWriteKinds::ALL);
        let read = resolver.resolve(heap, Some(native), Some(native), DepthWriteKinds::ALL);
        assert!(resolver.access(written, None, None).has_shadow_writes());
        assert!(!resolver.access(read, None, None).has_shadow_writes(), "native views write natively");
        let own = AttachedDepth { texture: 10, level: 0, slice: 0 };
        assert!(!resolver.access(written, Some(own), None).has_shadow_writes(), "the attachment's own");
    }

    #[test]
    fn depth_write_proof_is_invalidated_by_transitions_and_texture_replacement() {
        let mut state = DepthWriteScope::default();
        let first = Arc::new(0);
        let replacement = Arc::new(1);
        assert!(state.snapshot().is_none());
        state.transition(7, Some(Arc::downgrade(&first)));
        let before = state.snapshot().unwrap();
        assert!(depth_write_excluded(&before, 7, &first));
        assert!(!depth_write_excluded(&before, 7, &replacement));
        assert!(!depth_write_excluded(&before, 8, &first));

        state.transition(7, None);
        assert!(state.snapshot().is_none());
        assert!(depth_write_excluded(&before, 7, &first));
        state.transition(7, Some(Arc::downgrade(&replacement)));
        assert!(depth_write_excluded(&state.snapshot().unwrap(), 7, &replacement));
        state.forget();
        assert!(state.snapshot().is_none());
    }

    #[test]
    fn unknown_and_uav_states_do_not_prove_a_depth_write_exclusion() {
        for state in [0x10, 0x20 | 0xc0, 0x400, 0x800, 0x1000, 0x2000] {
            assert!(legacy_depth_excludes_uav(state), "{state:#x}");
        }
        for state in [0, 8, 8 | 0x10, 0x8000_0010, u32::MAX] {
            assert!(!legacy_depth_excludes_uav(state), "{state:#x}");
        }
    }

    #[test]
    fn only_whole_depth_transitions_prove_an_exclusion() {
        use DepthTransitionRange::*;
        assert!(Subresource(u32::MAX).covers([4, 8, 2]));
        assert!(Subresource(0).covers([1; 3]));
        assert!(!Subresource(0).covers([1, 1, 2]));
        assert!(!Subresource(1).covers([1; 3]));
        assert!(Region { first: [0; 3], count: [4, 8, 2] }.covers([4, 8, 2]));
        assert!(!Region { first: [0; 3], count: [4, 8, 1] }.covers([4, 8, 2]));
        assert!(!Region { first: [0, 1, 0], count: [4, 8, 2] }.covers([4, 8, 2]));
        assert!(!Region { first: [0; 3], count: [4, 9, 2] }.covers([4, 8, 2]));
    }

    #[test]
    fn fallback_writes_follow_the_draw_scope_and_keep_exact_slots() {
        let views = Heap::from([
            (7, View { texture: 10, shadow: true, plane: 0, levels: (0, 1), slices: (0, 1) }),
            (8, View { texture: 11, shadow: true, plane: 0, levels: (0, 1), slices: (0, 1) }),
            (9, View { texture: 10, shadow: false, plane: 0, levels: (0, 1), slices: (0, 1) }),
        ]);
        let mut resolver = DepthResolver::default();
        let first = 10;
        let next = 11;
        let exact = [7];
        let outside = [u32::MAX];
        let mut resolve = |scope, writes| {
            resolver.resolve_scoped(Some((1, &views)), None, writes, DepthWriteKinds::D2,
                scope, |excluded, view| *excluded != view.texture)
        };
        let unbounded = resolve(None, None);
        let bounded = resolve(Some(&first), None);
        let changed = resolve(Some(&next), None);
        let explicit = resolve(Some(&first), Some(&exact));
        let invalid = resolve(Some(&first), Some(&outside));

        let pass = |id| DepthBatch::new(resolver.access(id, None, None)).pass;
        let targets = |id| pass(id).writes.values().copied().collect::<Vec<_>>();
        assert_eq!(targets(unbounded), [10, 11]);
        assert_eq!(targets(bounded), [11]);
        assert_eq!(targets(changed), [10]);
        assert_eq!(targets(explicit), [10]);
        assert!(targets(invalid).is_empty());
        assert_eq!(pass(bounded).native, pass(unbounded).native);
        assert_eq!(pass(bounded).shadow, pass(unbounded).shadow);
    }

    /// A cache across submissions, keyed as `part_cache`: parts it hands to
    /// a later resolver give the same access as fresh builds, it is asked
    /// once per part a submission has not resolved, and writes bounded by a
    /// scope are flagged so it can leave them uncached.
    #[test]
    fn parts_kept_across_resolvers_give_the_same_access() {
        #[derive(Default)]
        struct Keep {
            reads: HashMap<Option<Vec<u32>>, DepthReads<u64>>,
            writes: HashMap<(Option<Vec<u32>>, DepthWriteKinds), DepthWrites<u64>>,
            asked: u32,
            scoped: u32,
        }
        impl PartVia<u64> for Keep {
            fn reads(&mut self, _: u64, slots: Option<&[u32]>, build: &mut dyn FnMut() -> DepthReads<u64>) -> DepthReads<u64> {
                self.asked += 1;
                self.reads.entry(slots.map(<[u32]>::to_vec)).or_insert_with(build).clone()
            }
            fn writes(&mut self, _: u64, slots: Option<&[u32]>, kinds: DepthWriteKinds, scoped: bool,
                build: &mut dyn FnMut() -> DepthWrites<u64>) -> DepthWrites<u64> {
                self.asked += 1;
                if scoped {
                    self.scoped += 1;
                    return build();
                }
                self.writes.entry((slots.map(<[u32]>::to_vec), kinds)).or_insert_with(build).clone()
            }
        }
        let views = Heap::from([
            (7, View { texture: 10, shadow: true, plane: 0, levels: (0, 1), slices: (0, 1) }),
            (8, View { texture: 11, shadow: true, plane: 0, levels: (0, 2), slices: (0, 1) }),
            (9, View { texture: 10, shadow: false, plane: 1, levels: (0, 1), slices: (0, 1) }),
        ]);
        let excluded = 11;
        let (exact, reads) = ([8u32], [7u32, 9]);
        type Case<'c> = (Option<&'c [u32]>, Option<&'c [u32]>, Option<&'c u64>);
        let cases: [Case; 4] = [(None, None, None), (Some(&reads), Some(&exact), None), (None, None, Some(&excluded)), (Some(&reads), None, None)];
        let run = |via: &mut dyn PartVia<u64>| {
            let mut resolver = DepthResolver::default();
            let ids: Vec<_> = cases.iter().chain(&cases).map(|&(reads, writes, scope)| {
                resolver.resolve_scoped_via(Some((1, &views)), reads, writes, DepthWriteKinds::D2, scope,
                    |excluded, view: &View| *excluded != view.texture, via)
            }).collect();
            ids.into_iter().map(|id| {
                let pass = DepthBatch::new(resolver.access(id, None, None)).pass;
                (pass.native, pass.shadow, pass.writes, pass.resolved_writes)
            }).collect::<Vec<_>>()
        };
        let fresh = run(&mut Build);
        let mut keep = Keep::default();
        let first = run(&mut keep);
        let asked = keep.asked;
        let second = run(&mut keep);
        assert_eq!(first, fresh);
        assert_eq!(second, fresh);
        assert_eq!(keep.asked, 2 * asked, "asked again only for parts the new submission has not resolved");
        assert_eq!(keep.scoped, 2, "one scoped write part per submission");
    }

    /// What `part_cache` (metal_render) rests on: while a `Weak` exists,
    /// `make_mut` never changes the views at its address, with or without
    /// another `Arc`; and the `Weak` keeps no value (texture) alive once the
    /// heap and the snapshots let go.
    #[test]
    fn a_weak_keeps_views_from_changing_in_place_and_pins_nothing() {
        use std::collections::BTreeMap;
        let texture = Arc::new(7u32);
        let mut heap: Arc<BTreeMap<u32, Arc<u32>>> = Arc::new(BTreeMap::from([(1, Arc::clone(&texture))]));
        let kept = Arc::downgrade(&heap);
        // Only the Weak: moved to a new allocation, the old one is dead.
        Arc::make_mut(&mut heap).insert(2, Arc::new(8));
        assert!(!std::ptr::eq(kept.as_ptr(), Arc::as_ptr(&heap)));
        assert_eq!(kept.strong_count(), 0);
        // A snapshot alive too: copied, the snapshot keeps its address and contents.
        let kept = Arc::downgrade(&heap);
        let snapshot = Arc::clone(&heap);
        Arc::make_mut(&mut heap).remove(&1);
        assert!(std::ptr::eq(kept.as_ptr(), Arc::as_ptr(&snapshot)));
        assert_eq!(snapshot.len(), 2);
        assert_eq!(heap.len(), 1);
        drop(snapshot);
        // The texture the heap no longer names is held by nothing but the test.
        assert_eq!(kept.strong_count(), 0);
        assert_eq!(Arc::strong_count(&texture), 1);
    }

    /// A2: the whole-heap parts patched through any sequence of view
    /// changes equal fresh builds, element for element.
    #[test]
    fn whole_parts_patched_equal_fresh_builds() {
        let view = |texture: u64, shadow: bool, plane: usize, levels: (u16, u16), slices: (u16, u16)| View { texture, shadow, plane, levels, slices };
        let sig = |v: &View| (v.texture, v.shadow, v.plane, v.levels, v.slices);
        let mut heap = Heap::new();
        let mut whole: WholeParts<u64, (u64, bool, usize, (u16, u16), (u16, u16))> = WholeParts::default();
        let check = |heap: &Heap, whole: &WholeParts<u64, _>| {
            let fresh = DepthReads::of(heap, None);
            assert!(whole.reads().same(&fresh, |a, b| a == b), "reads");
            for kinds in [DepthWriteKinds::D2, DepthWriteKinds::D2_ARRAY, DepthWriteKinds::ALL, DepthWriteKinds::OTHER] {
                let fresh = DepthWrites::of(heap, None, kinds, |_| true);
                assert!(whole.writes(kinds).same(&fresh, |a, b| a == b), "writes {kinds:?}");
            }
        };
        // A small deterministic generator: inserts, replacements and removals,
        // several slots naming the same subresources (shadow and native).
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for round in 0..400 {
            let changes = 1 + next(6);
            for _ in 0..changes {
                let slot = next(24) as u32;
                if next(4) == 0 {
                    heap.remove(&slot);
                } else {
                    let slices = if next(2) == 0 { (next(2) as u16, 1) } else { (0, 1 + next(3) as u16) };
                    heap.insert(slot, view(10 + next(4), next(3) != 0, next(2) as usize, (next(2) as u16, 1 + next(2) as u16), slices));
                }
            }
            let changed = whole.patch(&heap, sig, |t| t);
            assert!(changed <= changes as usize + 24, "round {round}");
            assert_eq!(whole.len(), heap.len());
            check(&heap, &whole);
            assert_eq!(whole.patch(&heap, sig, |t| t), 0, "nothing changed");
        }
        heap.clear();
        whole.patch(&heap, sig, |t| t);
        assert!(whole.native.is_empty() && whole.shadow.is_empty());
        check(&heap, &whole);
    }

    #[test]
    fn exact_write_slot_avoids_false_depth_conflicts_and_keeps_real_ones() {
        use super::super::metal_depth_sync::{DepthFreshness, DepthPlaneState};

        let view = |texture, shadow, plane| View {
            texture, shadow, plane, levels: (1, 1), slices: (2, 1),
        };
        let heap = Heap::from([
            (2, view(11, true, 0)),
            (3, view(11, true, 0)), // another view of the same shadow
            (4, view(11, true, 1)),
            (5, view(11, false, 0)),
            (6, view(11, false, 1)),
        ]);
        let run = |slots: Option<&[u32]>| {
            let mut resolver = DepthResolver::default();
            let heap = Some((1, &heap));
            let writer = resolver.resolve(heap, Some(&[]), slots, DepthWriteKinds::D2);
            let reader = resolver.resolve(heap, Some(&[5, 6]), Some(&[]), DepthWriteKinds::NONE);
            let mut batch = DepthBatch::new(resolver.access(writer, None, None));
            let marked = batch.pass.writes.keys().copied().collect::<Vec<_>>();
            let splits = usize::from(!batch.try_extend(resolver.access(reader, None, None)));
            let mut planes = [DepthPlaneState::default(), DepthPlaneState::default()];
            for key in &marked {
                planes[key.plane].set(key.level, key.slice, DepthFreshness::Shadow);
            }
            let copies = resolver.access(reader, None, None).reads.native.iter().filter(|(key, _)| {
                planes[key.plane].needs_copy(key.level, key.slice, DepthFreshness::Native, None)
            }).count();
            (marked, splits, copies)
        };
        let depth = DepthSubresource { texture: 11, level: 1, slice: 2, plane: 0 };
        let stencil = DepthSubresource { plane: 1, ..depth };
        assert_eq!(run(None), (vec![depth, stencil], 1, 2));
        assert_eq!(run(Some(&[1])), (vec![], 0, 0)); // color UAV
        assert_eq!(run(Some(&[2])), (vec![depth], 1, 1));
        assert_eq!(run(Some(&[3])), (vec![depth], 1, 1));
        assert_eq!(run(Some(&[4])), (vec![stencil], 1, 1));
    }

    #[test]
    fn a_silent_batch_leaves_the_lean_merge_counters_alone() {
        let view = |texture, shadow, plane| View { texture, shadow, plane, levels: (1, 1), slices: (2, 1) };
        let heap = Heap::from([(2, view(11, true, 0)), (5, view(11, false, 0))]);
        let mut resolver = DepthResolver::default();
        let heap = Some((1, &heap));
        let writer = resolver.resolve(heap, Some(&[]), None, DepthWriteKinds::D2);
        let reader = resolver.resolve(heap, Some(&[5]), Some(&[]), DepthWriteKinds::NONE);
        let tried = || MERGE_TRIED.with(std::cell::Cell::get);
        let (calls, refused, compared) =
            (MergeCount::Calls as usize, MergeCount::Refused as usize, MergeCount::Compared as usize);
        // Join the writer, refuse the native reader of its shadow write.
        let decide = |mut batch: DepthBatch<u64>| {
            [batch.try_extend(resolver.access(writer, None, None)), batch.try_extend(resolver.access(reader, None, None))]
        };
        for mode in [LeanMerge::On, LeanMerge::Compare] {
            let before = tried();
            assert_eq!(decide(DepthBatch::with_mode(mode)), [true, false], "{mode:?}");
            let after = tried();
            assert_eq!(after[calls] - before[calls], 2, "{mode:?} counts its calls");
            assert_eq!(after[refused] - before[refused], 1, "{mode:?}");
            assert_eq!(after[compared] - before[compared], 2 * u64::from(mode == LeanMerge::Compare), "{mode:?}");
        }
        let before = tried();
        assert_eq!(decide(DepthBatch::silent()), [true, false], "the same decisions");
        assert_eq!(tried(), before, "no MetalLeanMerge counter moved");
    }

    /// A read-only run merged across guest barriers
    /// (`VICTORY_METAL_TBDR_MERGE_INDIRECT=2`) joins one depth batch: draws
    /// that only read depth images join, a conservative shadow write (slots
    /// unknown, every kind) still splits a later native reader of the same
    /// subresource, and the attachment's own writes are no shadow writes
    /// (a guest transition naming the attachment ends such a run first).
    #[test]
    fn a_read_only_run_splits_only_on_shadow_writes() {
        const SHADOW_MAP: u64 = 21;
        const ATTACHMENT: u64 = 30;
        let view = |texture, shadow| View { texture, shadow, plane: 0, levels: (0, 1), slices: (0, 1) };
        let heap = Heap::from([
            (0, view(SHADOW_MAP, true)),
            (1, view(SHADOW_MAP, false)),
            (2, view(ATTACHMENT, false)),
            (3, view(ATTACHMENT, true)),
        ]);
        let heap = Some((1, &heap));
        let attached = Some(AttachedDepth { texture: ATTACHMENT, level: 0, slice: 0 });
        let mut resolver = DepthResolver::default();
        // Known slots that read (natively or through a shadow) and write none.
        let samples_map = resolver.resolve(heap, Some(&[1]), Some(&[]), DepthWriteKinds::NONE);
        let samples_shadow = resolver.resolve(heap, Some(&[0]), Some(&[]), DepthWriteKinds::NONE);
        let samples_attachment = resolver.resolve(heap, Some(&[2]), Some(&[]), DepthWriteKinds::NONE);
        // Reads unknown (every view), writes known empty.
        let reads_unknown = resolver.resolve(heap, None, Some(&[]), DepthWriteKinds::NONE);
        // Nothing known (`DepthImageSlots::default`): every shadow view written.
        let unknown = resolver.resolve(heap, None, None, DepthWriteKinds::ALL);

        let mut run = DepthBatch::new(resolver.access(samples_map, attached, None));
        for next in [samples_shadow, reads_unknown, samples_attachment, samples_map] {
            assert!(run.try_extend(resolver.access(next, attached, None)));
        }
        assert!(run.writes().is_empty());

        let mut run = DepthBatch::new(resolver.access(unknown, attached, None));
        let written = DepthSubresource { texture: SHADOW_MAP, level: 0, slice: 0, plane: 0 };
        // The attachment's shadow is the attachment's.
        assert_eq!(run.writes().keys().copied().collect::<Vec<_>>(), [written]);
        assert!(run.try_extend(resolver.access(samples_shadow, attached, None)));
        assert!(run.try_extend(resolver.access(samples_attachment, attached, None)));
        for reader in [samples_map, reads_unknown, unknown] {
            assert!(!run.try_extend(resolver.access(reader, attached, None)));
        }
    }

    /// Merge modes with settle targets: `Off` merges only into trees.
    const MODES: [(LeanMerge, PassVec); 7] = [
        (LeanMerge::Off, PassVec::Off),
        (LeanMerge::On, PassVec::Off),
        (LeanMerge::On, PassVec::On),
        (LeanMerge::On, PassVec::Shadow),
        (LeanMerge::Compare, PassVec::Off),
        (LeanMerge::Compare, PassVec::On),
        (LeanMerge::Compare, PassVec::Shadow),
    ];

    #[test]
    fn pass_vec_reads_its_variable() {
        // on by default; `0` (or `off`, or anything unknown) turns it off
        assert_eq!(pass_vec_for(None), PassVec::On);
        assert_eq!(pass_vec_for(Some("")), PassVec::On);
        assert_eq!(pass_vec_for(Some("0")), PassVec::Off);
        assert_eq!(pass_vec_for(Some("off")), PassVec::Off);
        assert_eq!(pass_vec_for(Some("yes")), PassVec::Off);
        assert_eq!(pass_vec_for(Some(" 1 ")), PassVec::On);
        assert_eq!(pass_vec_for(Some("ON")), PassVec::On);
        assert_eq!(pass_vec_for(Some("shadow")), PassVec::Shadow);
    }

    /// Random settles and inserts into a `Sorted` and a `Tree` map give the
    /// same entries in the same order, and the same answers.
    #[test]
    fn a_sorted_map_answers_as_the_tree() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let key = |next: &mut dyn FnMut(u64) -> u64| DepthSubresource {
            texture: next(40),
            level: next(4) as u16,
            slice: next(3) as u16,
            plane: next(2) as usize,
        };
        for round in 0..300 {
            let (mut tree, mut sorted) = (DepthMap::default(), DepthMap::Sorted(Vec::new()));
            for _ in 0..1 + next(4) {
                if next(3) == 0 {
                    let k = key(&mut next);
                    let target = next(1000);
                    tree.insert(k, target);
                    sorted.insert(k, target);
                } else {
                    let mut pending: Vec<_> = (0..next(600)).map(|_| (key(&mut next), next(1000))).collect();
                    // Equal keys name the same target (module doc).
                    for entry in &mut pending {
                        entry.1 = entry.0.texture;
                    }
                    let mut twin = pending.clone();
                    let shadow = round % 2 == 0;
                    settle_into(&mut tree, &mut pending, shadow);
                    settle_into(&mut sorted, &mut twin, false);
                    assert!(pending.is_empty() && twin.is_empty());
                }
                assert!(matches!(sorted, DepthMap::Sorted(_)));
                assert_eq!(tree, sorted, "round {round}");
                assert_eq!(tree.len(), sorted.len());
                assert!(same_map(&tree, &sorted));
                assert!(tree.keys().eq(sorted.keys()) && tree.values().eq(sorted.values()));
                for _ in 0..20 {
                    let k = key(&mut next);
                    assert_eq!(tree.contains_key(&k), sorted.contains_key(&k));
                }
            }
        }
    }

    #[test]
    fn a_merge_keeps_order_and_takes_the_newer_target() {
        let k = |texture| DepthSubresource { texture, level: 0, slice: 0, plane: 0 };
        let merged = merge_sorted(vec![(k(1), 10), (k(3), 30), (k(5), 50)], vec![(k(2), 21), (k(3), 31), (k(6), 61)]);
        assert_eq!(merged, [(k(1), 10), (k(2), 21), (k(3), 31), (k(5), 50), (k(6), 61)]);
        assert_eq!(merge_sorted(Vec::new(), vec![(k(1), 1)]), [(k(1), 1)]);
        assert_eq!(merge_sorted(vec![(k(1), 1)], Vec::new()), [(k(1), 1)]);
        let mut map = DepthMap::Sorted(vec![(k(1), 10), (k(3), 30)]);
        map.insert(k(3), 33);
        map.insert(k(2), 20);
        map.extend([(k(0), 0)]);
        assert_eq!(map.iter().map(|(&key, &v)| (key.texture, v)).collect::<Vec<_>>(), [(0, 0), (1, 10), (2, 20), (3, 33)]);
        assert_eq!(map.clone().into_iter().count(), 4);
    }

    /// A shadow settle compares every settle and finds no difference.
    #[test]
    fn a_shadow_settle_finds_no_mismatch() {
        let before = VEC_TOTALS[VecCount::Mismatch as usize].load(std::sync::atomic::Ordering::Relaxed);
        let compared = VEC_TOTALS[VecCount::Compared as usize].load(std::sync::atomic::Ordering::Relaxed);
        let k = |texture, level| DepthSubresource { texture, level, slice: 0, plane: 0 };
        let mut map = DepthMap::default();
        settle_into(&mut map, &mut vec![(k(2, 0), 2), (k(1, 1), 1), (k(2, 0), 2)], true);
        map.insert(k(0, 0), 0);
        settle_into(&mut map, &mut vec![(k(1, 0), 1), (k(3, 3), 3), (k(1, 1), 1)], true);
        assert_eq!(map.keys().map(|key| (key.texture, key.level)).collect::<Vec<_>>(), [(0, 0), (1, 0), (1, 1), (2, 0), (3, 3)]);
        assert!(VEC_TOTALS[VecCount::Compared as usize].load(std::sync::atomic::Ordering::Relaxed) >= compared + 2);
        assert_eq!(VEC_TOTALS[VecCount::Mismatch as usize].load(std::sync::atomic::Ordering::Relaxed), before);
    }

    /// A xorshift generator for the sparse tests.
    fn rng(mut state: u64) -> impl FnMut(u64) -> u64 {
        move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        }
    }

    /// Pseudo-random commands over heaps 1 and 2 ([`ring_heap`]), as
    /// `random_command_streams_match_the_reference` makes them.
    fn random_commands(next: &mut impl FnMut(u64) -> u64, n: usize) -> Vec<Command> {
        (0..n).map(|_| {
            let heap = [None, Some(1), Some(2), Some(1)][next(4) as usize];
            let mut slots = |max: u64| -> Option<Vec<u32>> {
                match next(4) {
                    0 => None,
                    1 => Some(Vec::new()),
                    _ => Some((0..1 + next(3)).map(|_| next(max) as u32).collect()),
                }
            };
            let reads = slots(60);
            let writes = slots(60);
            let attachment = (next(3) != 0).then(|| AttachedDepth {
                texture: [GBUFFER, CASCADES][next(2) as usize],
                level: 0,
                slice: next(4) as u16,
            });
            let extra_native = (next(5) == 0).then(|| {
                DepthTargetsOf::from([(DepthSubresource { texture: CASCADES, level: 0, slice: next(4) as u16, plane: 0 }, CASCADES)])
            });
            Command { heap, reads, writes, attachment, extra_native }
        }).collect()
    }

    /// The pass a sparse view stands for: its maps with every read part's
    /// reads merged in ([`snapshot`]'s order).
    fn expanded(view: &PassView<'_, u64>) -> [Vec<(DepthSubresource, u64)>; 4] {
        let mut native: BTreeMap<_, _> = view.pass.native.iter().map(|(&k, &v)| (k, v)).collect();
        let mut shadow: BTreeMap<_, _> = view.pass.shadow.iter().map(|(&k, &v)| (k, v)).collect();
        for part in view.parts {
            native.extend(part.native());
            shadow.extend(part.shadow());
        }
        let resolved = view.pass.resolved_writes.iter().map(|&key| (key, 0)).collect();
        let writes = view.pass.writes.iter().map(|(&k, &v)| (k, v)).collect();
        [native.into_iter().collect(), shadow.into_iter().collect(), writes, resolved]
    }

    fn mismatches() -> u64 {
        use sparse_counts::{Count, total};
        total(Count::PlanMismatch) + total(Count::ConflictMismatch) + total(Count::OrderMissing) + total(Count::TexturesMismatch)
    }

    /// Over 20,000 pseudo-random commands, a sparse batch (parts of at least
    /// 0, 4 or 12 subresources by reference) takes every decision of the
    /// expanded batch, ends the same passes, answers the same native-read
    /// and shadow-read questions and stands for the same pass maps. A
    /// `compare` batch counts no mismatch.
    #[test]
    fn sparse_batch_decides_like_the_expanded_batch() {
        let heaps = HashMap::from([(1, ring_heap(6)), (2, ring_heap(3))]);
        let mut next = rng(0x51ab_1e5e_ed00_7731);
        let before = mismatches();
        let (mut commands_seen, mut parts_kept) = (0, 0);
        while commands_seen < 20_000 {
            let commands = random_commands(&mut next, 64);
            commands_seen += commands.len();
            let mut resolver = DepthResolver::default();
            let ids: Vec<_> = commands.iter().map(|cmd| {
                let views = cmd.heap.and_then(|handle| heaps.get(&handle).map(|views| (handle, views)));
                resolver.resolve(views, cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL)
            }).collect();
            let access = |n: usize| resolver.access(ids[n], commands[n].attachment, commands[n].extra_native.as_ref());
            let probes: Vec<DepthSubresource> = (0..8).map(|_| DepthSubresource {
                texture: [GBUFFER, HIZ, CASCADES][next(3) as usize], level: next(6) as u16, slice: next(4) as u16, plane: next(2) as usize,
            }).collect();
            for (min, mode) in [(0, LeanMerge::On), (4, LeanMerge::Cheap), (12, LeanMerge::On)] {
                let fresh = || DepthBatch::with_modes(mode, PassVec::Off);
                let (mut full, mut sparse) = (fresh(), fresh().sparse(min));
                let mut compared = fresh().sparse_compared(fresh(), min);
                let mut finish = |full: &mut DepthBatch<u64>, sparse: &mut DepthBatch<u64>, compared: &mut DepthBatch<u64>| {
                    for key in &probes {
                        assert_eq!(full.reads_natively(key), sparse.reads_natively(key), "native read {key:?} (min {min})");
                        compared.reads_natively(key);
                    }
                    assert_eq!(full.has_shadow_reads(), sparse.has_shadow_reads(), "shadow reads (min {min})");
                    compared.has_shadow_reads();
                    let full_targets = target_ids(full.native_targets());
                    assert_eq!(full_targets, target_ids(sparse.native_targets()), "title textures (min {min})");
                    compared.native_targets().count();
                    let view = sparse.view();
                    parts_kept += view.parts.len();
                    assert_eq!(expanded(&view), snapshot(full.settled()), "pass maps (min {min})");
                    let view = compared.view();
                    let (pass, parts) = view.twin.expect("no decision differed");
                    assert_eq!(expanded(&PassView { pass, parts, twin: None }), snapshot(view.pass), "compare twin (min {min})");
                };
                for n in 0..commands.len() {
                    let joined = full.try_extend(access(n));
                    assert_eq!(sparse.try_extend(access(n)), joined, "decision of command {n} (min {min})");
                    assert_eq!(compared.try_extend(access(n)), joined);
                    if !joined {
                        finish(&mut full, &mut sparse, &mut compared);
                        (full, sparse, compared) = (fresh(), fresh().sparse(min), fresh().sparse_compared(fresh(), min));
                        for batch in [&mut full, &mut sparse, &mut compared] {
                            assert!(batch.try_extend(access(n)), "an empty batch takes any access");
                        }
                    }
                }
                finish(&mut full, &mut sparse, &mut compared);
            }
        }
        assert!(parts_kept > 1000, "parts kept by reference: {parts_kept}");
        assert_eq!(mismatches(), before, "compare mismatches");
    }

    /// A model of `DepthUavSync::plan_copies` by planes with the texture
    /// flag: each requested subresource of a flagged texture, on a dirty
    /// plane or outside its extent, that needs a copy, in request order.
    struct ModelTexture {
        planes: [Option<DepthPlaneState>; 2],
        flag: std::sync::atomic::AtomicBool,
        exit: Option<u64>,
    }

    fn model_plan(targets: &DepthMap<u64>, to: super::super::metal_depth_sync::DepthFreshness, textures: &BTreeMap<u64, ModelTexture>) -> Vec<(DepthSubresource, bool)> {
        let mut copies = Vec::new();
        for (key, target) in targets {
            assert_eq!(key.texture, *target, "a key names its texture");
            let texture = &textures[target];
            if !texture.flag.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            let Some(plane) = &texture.planes[key.plane] else { continue };
            if (plane.dirty() || !plane.covers(key.level, key.slice)) && plane.needs_copy(key.level, key.slice, to, texture.exit) {
                copies.push((*key, to == super::super::metal_depth_sync::DepthFreshness::Native));
            }
        }
        copies
    }

    use super::super::metal_depth_sync::{DepthPlaneState, DirtyTextures, any_dirty};

    /// Random plane states (in sync, fresh on either side, fallback writes
    /// waiting for an exit or due, new planes, unknown extents) and random
    /// parts: the plan over the sparse candidates of the flagged textures
    /// equals the plan over the expanded maps, copy for copy, in order.
    #[test]
    fn sparse_plan_copies_like_the_full_plan() {
        use super::super::metal_depth_sync::DepthFreshness;
        let mut next = rng(0x0dd5_eed5_1234_5678);
        let mut planned = 0;
        for round in 0..2000 {
            let mut index = DirtyTextures::default();
            let mut textures = BTreeMap::new();
            for handle in 0..12u64 {
                let mut texture = ModelTexture {
                    planes: [None, None],
                    flag: std::sync::atomic::AtomicBool::new(false),
                    exit: [None, Some(next(8))][next(2) as usize],
                };
                for plane in 0..2 {
                    if next(3) == 0 {
                        continue;
                    }
                    let (levels, slices) = if next(6) == 0 { (0, 0) } else { (1 + next(4) as u16, 1 + next(3) as u16) };
                    let mut state = DepthPlaneState::with_extent(levels, slices);
                    for _ in 0..next(12) {
                        let (level, slice) = (next(5) as u16, next(4) as u16);
                        match next(4) {
                            0 => state.set(level, slice, [DepthFreshness::Native, DepthFreshness::Shadow, DepthFreshness::Both][next(3) as usize]),
                            1 => { state.mark_fallback(level, slice, next(2) == 0, texture.exit, next(8)); }
                            _ => state.set(level, slice, DepthFreshness::Both),
                        }
                    }
                    texture.planes[plane] = Some(state);
                }
                let dirty = any_dirty(texture.planes.iter().flatten());
                index.track(&texture.flag, handle, dirty);
                textures.insert(handle, texture);
            }
            let key = |next: &mut dyn FnMut(u64) -> u64| {
                let texture = next(12);
                (DepthSubresource { texture, level: next(5) as u16, slice: next(4) as u16, plane: next(2) as usize }, texture)
            };
            let list = |next: &mut dyn FnMut(u64) -> u64, n: u64| -> Vec<(DepthSubresource, u64)> {
                let map: BTreeMap<_, _> = (0..n).map(|_| key(next)).collect();
                map.into_iter().collect()
            };
            let parts: Vec<ReadPart<u64>> = (0..next(4)).map(|_| {
                let (n_native, n_shadow) = (next(120), next(120));
                let reads = Arc::new(DepthReads::from_lists(list(&mut next, n_native), list(&mut next, n_shadow)));
                let attachment = (next(2) == 0).then(|| AttachedDepth { texture: next(12), level: next(5) as u16, slice: next(4) as u16 });
                ReadPart::new(&reads, attachment)
            }).collect();
            let (n_native, n_shadow) = (next(6), next(6));
            let explicit = [DepthMap::from(list(&mut next, n_native).into_iter().collect::<BTreeMap<_, _>>()),
                DepthMap::Sorted(list(&mut next, n_shadow))];
            let dirty: Vec<u64> = index.handles().collect();
            for (side, shadow) in [(DepthFreshness::Native, false), (DepthFreshness::Shadow, true)] {
                let explicit = &explicit[usize::from(shadow)];
                let mut full: BTreeMap<_, _> = explicit.iter().map(|(&k, &v)| (k, v)).collect();
                for part in &parts {
                    if shadow { full.extend(part.shadow()) } else { full.extend(part.native()) }
                }
                let full = DepthMap::from(full);
                let candidates = sparse_candidates(explicit, &parts, shadow, &dirty);
                assert!(candidates.keys().all(|key| full.contains_key(key)), "round {round}: candidates are requested");
                let (a, b) = (model_plan(&full, side, &textures), model_plan(&candidates, side, &textures));
                assert_eq!(a, b, "round {round} {side:?}");
                planned += a.len();
            }
        }
        assert!(planned > 1000, "copies planned: {planned}");
    }

    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG=1`: random plane states and parts as
    /// in [`sparse_plan_copies_like_the_full_plan`]. The native plan over the
    /// candidates of the textures in both indexes, passing the native runs
    /// of textures whose native flag is clear, equals the full plan copy for
    /// copy, in order; so does the full request with the flag's skip alone.
    #[test]
    fn native_flag_plan_copies_like_the_full_plan() {
        use super::super::metal_depth_sync::{DepthFreshness, any_native_dirty, intersect_sorted};
        let mut next = rng(0x7a71_7e00_f1a6_0001);
        let (mut planned, mut narrowed, mut skipped) = (0, 0, 0);
        for round in 0..2000 {
            let (mut index, mut native_index) = (DirtyTextures::default(), DirtyTextures::default());
            let mut textures = BTreeMap::new();
            let mut native_flags = BTreeMap::new();
            for handle in 0..12u64 {
                let mut texture = ModelTexture {
                    planes: [None, None],
                    flag: std::sync::atomic::AtomicBool::new(false),
                    exit: [None, Some(next(8))][next(2) as usize],
                };
                for plane in 0..2 {
                    if next(3) == 0 {
                        continue;
                    }
                    let (levels, slices) = if next(6) == 0 { (0, 0) } else { (1 + next(4) as u16, 1 + next(3) as u16) };
                    let mut state = DepthPlaneState::with_extent(levels, slices);
                    for _ in 0..next(12) {
                        let (level, slice) = (next(5) as u16, next(4) as u16);
                        match next(8) {
                            0 => state.set(level, slice, [DepthFreshness::Native, DepthFreshness::Shadow, DepthFreshness::Both][next(3) as usize]),
                            1 => { state.mark_fallback(level, slice, next(2) == 0, texture.exit, next(8)); }
                            _ => state.set(level, slice, DepthFreshness::Both),
                        }
                    }
                    texture.planes[plane] = Some(state);
                }
                index.track(&texture.flag, handle, any_dirty(texture.planes.iter().flatten()));
                let native = std::sync::atomic::AtomicBool::new(false);
                native_index.track(&native, handle, any_native_dirty(texture.planes.iter().flatten()));
                native_flags.insert(handle, native);
                textures.insert(handle, texture);
            }
            let key = |next: &mut dyn FnMut(u64) -> u64| {
                let texture = next(12);
                (DepthSubresource { texture, level: next(5) as u16, slice: next(4) as u16, plane: next(2) as usize }, texture)
            };
            let list = |next: &mut dyn FnMut(u64) -> u64, n: u64| -> Vec<(DepthSubresource, u64)> {
                let map: BTreeMap<_, _> = (0..n).map(|_| key(next)).collect();
                map.into_iter().collect()
            };
            let parts: Vec<ReadPart<u64>> = (0..1 + next(3)).map(|_| {
                let (n_native, n_shadow) = (next(120), next(40));
                let reads = Arc::new(DepthReads::from_lists(list(&mut next, n_native), list(&mut next, n_shadow)));
                let attachment = (next(2) == 0).then(|| AttachedDepth { texture: next(12), level: next(5) as u16, slice: next(4) as u16 });
                ReadPart::new(&reads, attachment)
            }).collect();
            let n_native = next(6);
            let explicit = DepthMap::from(list(&mut next, n_native).into_iter().collect::<BTreeMap<_, _>>());
            let mut full: BTreeMap<_, _> = explicit.iter().map(|(&k, &v)| (k, v)).collect();
            for part in &parts {
                full.extend(part.native());
            }
            let full = DepthMap::from(full);
            // The plan by planes with the native flag's skip (`plan_copies`).
            let flagged = |targets: &DepthMap<u64>, skipped: &mut usize| -> Vec<(DepthSubresource, bool)> {
                let kept: Vec<_> = targets.iter().filter(|(_, target)| {
                    let set = native_flags[*target].load(std::sync::atomic::Ordering::Acquire);
                    *skipped += usize::from(!set);
                    set
                }).map(|(&k, &v)| (k, v)).collect();
                model_plan(&DepthMap::Sorted(kept), DepthFreshness::Native, &textures)
            };
            let dirty: Vec<u64> = index.handles().collect();
            let natives: Vec<u64> = native_index.handles().collect();
            let mut both = Vec::new();
            intersect_sorted(&dirty, &natives, &mut both);
            narrowed += dirty.len() - both.len();
            let want = model_plan(&full, DepthFreshness::Native, &textures);
            assert_eq!(flagged(&full, &mut skipped), want, "round {round}: the skip alone");
            let candidates = sparse_candidates(&explicit, &parts, false, &both);
            assert!(candidates.keys().all(|key| full.contains_key(key)), "round {round}: candidates are requested");
            assert_eq!(flagged(&candidates, &mut skipped), want, "round {round}: narrowed candidates");
            assert_eq!(model_plan(&sparse_candidates(&explicit, &parts, false, &dirty), DepthFreshness::Native, &textures), want,
                "round {round}: the sparse plan");
            planned += want.len();
        }
        assert!(planned > 1000 && narrowed > 1000 && skipped > 1000, "planned {planned}, narrowed {narrowed}, skipped {skipped}");
    }

    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG=compare`: the plan over the narrowed
    /// native candidates is compared with the full one. With a texture that
    /// needs a native copy missing from the native index, the narrowed plan
    /// drops its copy: a mismatch. With the index right, none.
    #[test]
    fn native_flag_compare_catches_a_handle_missing_from_the_native_index() {
        use super::super::metal_depth_sync::{DepthFreshness, any_native_dirty, intersect_sorted, native_flag_counts::{self, Count}};
        let _guard = native_flag_counts::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut index, mut native_index) = (DirtyTextures::default(), DirtyTextures::default());
        let mut textures = BTreeMap::new();
        for handle in [1u64, 2, 3] {
            let mut state = DepthPlaneState::with_extent(1, 1);
            // 1 and 2: fresh on the shadow side, a native read copies; 3: in sync.
            state.set(0, 0, if handle == 3 { DepthFreshness::Both } else { DepthFreshness::Shadow });
            let texture = ModelTexture { planes: [Some(state), None], flag: std::sync::atomic::AtomicBool::new(false), exit: None };
            index.track(&texture.flag, handle, any_dirty(texture.planes.iter().flatten()));
            let native = any_native_dirty(texture.planes.iter().flatten());
            assert_eq!(native, handle != 3, "texture {handle}");
            textures.insert(handle, (texture, native));
        }
        let key = |texture| (DepthSubresource { texture, level: 0, slice: 0, plane: 0 }, texture);
        let reads = Arc::new(DepthReads::from_lists(vec![key(1), key(2), key(3)], Vec::new()));
        let parts = [ReadPart::new(&reads, None)];
        let explicit = DepthMap::from(BTreeMap::new());
        let dirty: Vec<u64> = index.handles().collect();
        let models: BTreeMap<u64, ModelTexture> = textures.into_iter().map(|(handle, (texture, native))| {
            let flag = std::sync::atomic::AtomicBool::new(false);
            // Texture 2 is missing from the native index.
            native_index.track(&flag, handle, native && handle != 2);
            (handle, texture)
        }).collect();
        let reference = model_plan(&sparse_candidates(&explicit, &parts, false, &dirty), DepthFreshness::Native, &models);
        assert_eq!(reference.iter().map(|(key, _)| key.texture).collect::<Vec<_>>(), [1, 2], "the full plan copies 1 and 2");
        let plan_narrowed = |natives: &[u64]| {
            let mut both = Vec::new();
            intersect_sorted(&dirty, natives, &mut both);
            model_plan(&sparse_candidates(&explicit, &parts, false, &both), DepthFreshness::Native, &models)
        };
        let before = native_flag_counts::get(Count::Mismatch);
        let missing: Vec<u64> = native_index.handles().collect();
        assert_eq!(missing, [1]);
        assert!(!native_flag_counts::compare_narrowed(&plan_narrowed(&missing), &reference, |a, b| a == b));
        assert_eq!(native_flag_counts::get(Count::Mismatch), before + 1, "the missing handle is a native_mismatch");
        assert!(native_flag_counts::compare_narrowed(&plan_narrowed(&[1, 2]), &reference, |a, b| a == b));
        assert_eq!(native_flag_counts::get(Count::Mismatch), before + 1, "a right index is no mismatch");
        // Out of order counts too.
        let swapped: Vec<_> = reference.iter().rev().copied().collect();
        assert!(!native_flag_counts::compare_narrowed(&swapped, &reference, |a, b| a == b));
        assert_eq!(native_flag_counts::get(Count::Mismatch), before + 2);
    }

    /// 20,000 passes of random explicit shadow reads, read parts (shared,
    /// with attachments) and writes, with barriers where the expanded
    /// ordering asks and at random (copies): the sparse ordering never
    /// misses a barrier, and asks for no extra one.
    #[test]
    fn sparse_shadow_order_never_misses_a_barrier() {
        use super::super::metal_depth_sync::{Lever, ShadowOrdering};
        let mut next = rng(0xba11_e7ba_771e_0001);
        let key = |next: &mut dyn FnMut(u64) -> u64| DepthSubresource {
            texture: next(6), level: next(3) as u16, slice: next(3) as u16, plane: next(2) as usize,
        };
        let list = |next: &mut dyn FnMut(u64) -> u64, n: u64| -> Vec<(DepthSubresource, u64)> {
            let map: BTreeMap<_, _> = (0..n).map(|_| { let k = key(next); (k, k.texture) }).collect();
            map.into_iter().collect()
        };
        let pool: Vec<Arc<DepthReads<u64>>> = (0..10).map(|_| {
            let n_shadow = next(30);
            Arc::new(DepthReads::from_lists(list(&mut next, 20), list(&mut next, n_shadow)))
        }).collect();
        let (mut reference, mut sparse) = (ShadowOrdering::with_lever(Lever::On), ShadowOrdering::with_lever(Lever::On));
        let (mut barriers, mut extra, mut missing) = (0, 0, 0);
        for pass in 0..20_000 {
            let parts: Vec<ReadPart<u64>> = (0..next(4)).map(|_| {
                let attachment = (next(3) == 0).then(|| AttachedDepth { texture: next(6), level: next(3) as u16, slice: next(3) as u16 });
                ReadPart::new(&pool[next(pool.len() as u64) as usize], attachment)
            }).collect();
            let (n_reads, n_writes) = (next(3), [0, 0, 1, 2][next(4) as usize]);
            let explicit: BTreeMap<_, _> = list(&mut next, n_reads).into_iter().collect();
            let writes: BTreeMap<_, _> = list(&mut next, n_writes).into_iter().collect();
            let mut reads = explicit.clone();
            for part in &parts {
                reads.extend(part.shadow());
            }
            let full = reference.needs_barrier(reads.keys(), writes.keys());
            let by_parts = sparse.needs_barrier_sparse(explicit.keys(), writes.keys(), &parts);
            extra += u64::from(by_parts && !full);
            missing += u64::from(full && !by_parts);
            if full || next(16) == 0 {
                barriers += 1;
                reference.ordered();
                sparse.ordered();
            }
            reference.accessed(reads.keys(), writes.keys());
            sparse.accessed_sparse(explicit.keys(), writes.keys(), &parts);
            assert_eq!(missing, 0, "pass {pass}: a missed barrier");
        }
        assert_eq!(extra, 0, "extra barriers");
        assert!(barriers > 1000, "barriers: {barriers}");
    }

    /// Every change of a plane's state the texture's flag follows (a new
    /// plane, a copy or write setting a side, a fallback write) keeps the
    /// dirty index: a handle is in it while some texture with that handle
    /// has the flag set; a copy into sync takes it out.
    #[test]
    fn dirty_index_tracks_every_state_change() {
        use super::super::metal_depth_sync::DepthFreshness;
        let mut next = rng(0xd1e7_d1e7_0000_0042);
        let mut index = DirtyTextures::default();
        // Textures 0 and 1 share a Metal handle (7); texture 2 has its own.
        let handles = [7u64, 7, 9];
        let mut textures: Vec<([Option<DepthPlaneState>; 2], std::sync::atomic::AtomicBool)> =
            (0..3).map(|_| ([None, None], std::sync::atomic::AtomicBool::new(false))).collect();
        let check = |index: &DirtyTextures, textures: &[([Option<DepthPlaneState>; 2], std::sync::atomic::AtomicBool)]| {
            for handle in [7, 9] {
                let any = textures.iter().zip(handles).any(|((planes, _), h)| h == handle && any_dirty(planes.iter().flatten()));
                assert_eq!(index.contains(handle), any, "handle {handle}");
            }
        };
        // A new plane is dirty.
        textures[0].0[0] = Some(DepthPlaneState::with_extent(1, 2));
        index.track(&textures[0].1, handles[0], true);
        check(&index, &textures);
        // Copies into sync clean it, and take the handle out.
        for slice in 0..2 {
            textures[0].0[0].as_mut().unwrap().set(0, slice, DepthFreshness::Both);
            let dirty = any_dirty(textures[0].0.iter().flatten());
            index.track(&textures[0].1, handles[0], dirty);
        }
        assert!(!index.contains(7));
        check(&index, &textures);
        for step in 0..5000 {
            let t = next(3) as usize;
            let plane = next(2) as usize;
            let (planes, flag) = &mut textures[t];
            let op = next(5);
            if let Some(state) = planes[plane].as_mut() {
                let (level, slice) = (next(3) as u16, next(3) as u16);
                match op {
                    0 => {
                        let (exact, exit, now) = (next(2) == 0, [None, Some(next(4))][next(2) as usize], next(8));
                        state.mark_fallback(level, slice, exact, exit, now);
                    }
                    1 => state.set(level, slice, [DepthFreshness::Native, DepthFreshness::Shadow][next(2) as usize]),
                    _ => state.set(level.min(1), slice.min(1), DepthFreshness::Both),
                }
            } else {
                planes[plane] = Some(DepthPlaneState::with_extent(1 + next(2) as u16, 1 + next(2) as u16));
            }
            let dirty = any_dirty(planes.iter().flatten());
            index.track(flag, handles[t], dirty);
            assert_eq!(flag.load(std::sync::atomic::Ordering::Acquire), dirty, "step {step}");
            check(&index, &textures);
        }
        // A texture dropped while flagged leaves the index (`Drop for MetalTexture`).
        for (t, (_, flag)) in textures.iter().enumerate() {
            index.note(handles[t], flag.swap(false, std::sync::atomic::Ordering::AcqRel), false);
        }
        assert_eq!(index.handles().count(), 0);
    }

    /// A part's collapsed native targets are the set of its native values,
    /// and a sparse batch's title textures are the expanded pass's.
    #[test]
    fn title_encoder_textures_match() {
        let mut next = rng(0x7e47_0123_4567_89ab);
        for _ in 0..500 {
            let native: BTreeMap<_, _> = (0..next(400)).map(|_| {
                let texture = next(30);
                (DepthSubresource { texture, level: next(6) as u16, slice: next(4) as u16, plane: next(2) as usize }, texture)
            }).collect();
            let values: Vec<u64> = native.values().copied().collect();
            let part = ReadPart::new(&Arc::new(DepthReads::from_lists(native.into_iter().collect(), Vec::new())), None);
            assert_eq!(target_ids(part.native_targets()), target_ids(values.iter()));
            assert!(part.native_targets().count() <= 30);
        }
        let heaps = HashMap::from([(1, ring_heap(6)), (2, ring_heap(3))]);
        let mut checked = 0;
        for _ in 0..100 {
            let commands = random_commands(&mut next, 64);
            let mut resolver = DepthResolver::default();
            let ids: Vec<_> = commands.iter().map(|cmd| {
                let views = cmd.heap.and_then(|handle| heaps.get(&handle).map(|views| (handle, views)));
                resolver.resolve(views, cmd.reads.as_deref(), cmd.writes.as_deref(), DepthWriteKinds::ALL)
            }).collect();
            let access = |n: usize| resolver.access(ids[n], commands[n].attachment, commands[n].extra_native.as_ref());
            let fresh = || DepthBatch::with_modes(LeanMerge::On, PassVec::On);
            let (mut full, mut sparse) = (fresh(), fresh().sparse(0));
            for n in 0..commands.len() {
                if !full.try_extend(access(n)) {
                    assert!(!sparse.try_extend(access(n)));
                    assert_eq!(target_ids(full.settled().native.values()), target_ids(sparse.native_targets()));
                    checked += 1;
                    (full, sparse) = (fresh(), fresh().sparse(0));
                    full.try_extend(access(n));
                    sparse.try_extend(access(n));
                } else {
                    assert!(sparse.try_extend(access(n)));
                }
            }
        }
        assert!(checked > 100, "passes checked: {checked}");
    }

    /// `MergeDraw::samples_attachment` as `plan_merge_order` asks it: every
    /// resolved native read, shadow read and shadow write of a draw, the
    /// attachment's own subresources kept (the pass maps drop them), against
    /// Z's texture or another wrapper over Z's guest resource.
    #[test]
    fn a_draw_samples_its_attachment_through_any_view_of_it() {
        use super::super::metal_submit_plan::AttachmentDepth;
        // Z: texture 5 of guest resource 50, attached at mip 0. Texture 9 is
        // another wrapper over resource 50; 6 and 7 are other depth textures.
        let resource = |texture: u64| if texture == 9 { 50 } else { texture as usize * 10 };
        let z = AttachmentDepth { texture: 5, resource: 50 };
        let attached = AttachedDepth { texture: 5, level: 0, slice: 0 };
        let view = |texture, shadow, level| View { texture, shadow, plane: 0, levels: (level, 1), slices: (0, 1) };
        let others = || Heap::from([(3, view(6, false, 0)), (4, view(7, true, 0))]);
        let mut with_z = others();
        with_z.insert(0, view(5, false, 0)); // Z, natively
        with_z.insert(1, view(5, true, 0)); // Z, through its shadow copy
        with_z.insert(2, view(9, false, 0)); // Z's resource, another wrapper
        with_z.insert(5, view(5, true, 1)); // Z's texture, another mip
        let heaps = HashMap::from([(1, with_z), (2, others())]);
        let mut resolver = DepthResolver::default();
        let mut samples = |heap: Option<u64>, reads: Option<&'static [u32]>, writes: Option<&'static [u32]>| {
            let id = resolver.resolve(heap.and_then(|h| heaps.get(&h).map(|v| (h, v))), reads, writes, DepthWriteKinds::ALL);
            resolver.access(id, Some(attached), None).names_any(|key, texture| z.named_by(key.texture, resource(texture)))
        };
        // Known slots: a native read, a shadow read (the attachment's own
        // subresource included), another wrapper, another mip of Z.
        let slots: [&'static [u32]; 4] = [&[0], &[1], &[2], &[5]];
        for slot in slots {
            assert!(samples(Some(1), Some(slot), Some(&[])), "slot {slot:?}");
        }
        // Known slots of other depth textures, or of no depth view: not Z.
        assert!(!samples(Some(1), Some(&[3, 4]), Some(&[])));
        assert!(!samples(Some(1), Some(&[8]), Some(&[])));
        assert!(!samples(Some(1), Some(&[]), Some(&[])));
        // A shadow write of Z counts too.
        assert!(samples(Some(1), Some(&[]), Some(&[1])));
        // Unknown slots: every depth view of the heap, so Z if the heap has one.
        assert!(samples(Some(1), None, None));
        assert!(!samples(Some(2), None, None));
        // No heap, or a heap without depth views: no texture to sample.
        assert!(!samples(None, None, None));
        assert!(!samples(Some(3), None, None));
    }

    /// `VICTORY_METAL_TBDR_MERGE_INDIRECT=3` as `samples_attachment` asks it:
    /// a bindless writer of Z (unknown slots) is excused only while every
    /// view of Z in its heap is a plane it writes of the subresource it
    /// binds. Any other view of Z (another mip, slice or plane, another
    /// wrapper over Z's resource), added between submissions, keeps it a
    /// sampler; one taken out of the heap excuses it again.
    #[test]
    fn a_writer_is_excused_only_views_of_its_written_bound_planes() {
        use super::super::metal_submit_plan::{AttachmentDepth, WrittenAttachment};
        // Z: texture 5 of guest resource 50, attached at mip 0 slice 0;
        // texture 9 another wrapper over resource 50; 6 another depth texture.
        let resource = |texture: u64| if texture == 9 { 50 } else { texture as usize * 10 };
        let z = AttachmentDepth { texture: 5, resource: 50 };
        let attached = AttachedDepth { texture: 5, level: 0, slice: 0 };
        let depth_writer = WrittenAttachment::of(5, 0, 0, true, false);
        let both_writer = WrittenAttachment::of(5, 0, 0, true, true);
        let view = |texture, shadow, plane, level, slice| View { texture, shadow, plane, levels: (level, 1), slices: (slice, 1) };
        // (sampled, excused) of a draw with unknown slots over `heap`.
        let ask = |heap: &Heap, written: Option<WrittenAttachment>| {
            let mut resolver = DepthResolver::default();
            let id = resolver.resolve(Some((1, heap)), None, Some(&[]), DepthWriteKinds::ALL);
            let mut named = false;
            let sampled = resolver.access(id, Some(attached), None).names_any(|key, texture| {
                z.named_by(key.texture, resource(texture)) && {
                    named = true;
                    !written.is_some_and(|w| w.excuses(key.texture, key.level, key.slice, key.plane))
                }
            });
            (sampled, !sampled && named)
        };
        // The bindless heap holds Z's own SRV (native) and its UAV (shadow
        // copy) of the attached subresource's depth plane, and another
        // depth texture.
        let mut heap = Heap::from([(0, view(5, false, 0, 0, 0)), (1, view(5, true, 0, 0, 0)), (3, view(6, false, 0, 0, 0))]);
        // `2` (no `written`): a sampler. `3`: the depth writer is excused.
        assert_eq!(ask(&heap, None), (true, false));
        assert_eq!(ask(&heap, depth_writer), (false, true));
        // A stencil view of the attached subresource: only a writer of the
        // stencil plane is excused it.
        heap.insert(2, view(5, false, 1, 0, 0));
        assert_eq!(ask(&heap, depth_writer), (true, false));
        assert_eq!(ask(&heap, both_writer), (false, true));
        heap.remove(&2);
        // Another mip or slice of Z, and Z's resource through another wrapper
        // (its mip 0 included), each keep the writer a sampler.
        for (slot, other) in [(4, view(5, false, 0, 1, 0)), (5, view(5, true, 0, 0, 1)), (6, view(9, false, 0, 0, 0))] {
            let mut grown = heap.clone();
            grown.insert(slot, other);
            assert_eq!(ask(&grown, depth_writer), (true, false), "slot {slot}");
            assert_eq!(ask(&grown, both_writer), (true, false), "slot {slot}");
        }
        // A view of Z created into a slot later, then the slot rewritten with
        // another texture's view (heap slots follow the live descriptors).
        heap.insert(7, view(5, false, 0, 2, 0));
        assert_eq!(ask(&heap, depth_writer), (true, false));
        heap.insert(7, view(6, false, 0, 2, 0));
        assert_eq!(ask(&heap, depth_writer), (false, true));
        // Z's views evicted from the heap: nothing of Z to sample or excuse.
        heap.retain(|_, v| v.texture != 5);
        assert_eq!(ask(&heap, depth_writer), (false, false));
        assert_eq!(ask(&heap, None), (false, false));
        // A writer of another subresource of the same texture (cross-frame
        // reuse of Z at another slice) is not excused slice 0's views.
        let heap = Heap::from([(0, view(5, false, 0, 0, 0))]);
        assert_eq!(ask(&heap, WrittenAttachment::of(5, 0, 1, true, true)), (true, false));
    }

    #[test]
    fn plan_pso_depth_fast_empty_slice_vs_none_and_mru_and_spill_parity() {
        let view = |texture, shadow| View { texture, shadow, plane: 0, levels: (0, 1), slices: (0, 1) };
        let heap = Heap::from([
            (0, view(10, false)),
            (1, view(10, true)),
            (2, view(11, false)),
            (3, view(11, true)),
            (4, view(12, false)),
            (5, view(13, false)),
            (6, view(14, false)),
            (7, view(15, false)),
            (8, view(16, false)),
            (9, view(17, false)),
            (10, view(18, false)),
            (11, view(19, false)),
        ]);

        let mut res_base = DepthResolver::with_fast_ids(true);
        let mut res_fast = DepthResolver::with_fast_ids(true);

        // 1. Some(&[]) short-circuits to part 0, while None MUST NOT short-circuit!
        let empty_fast = res_fast.resolve_scoped_via_opt(
            Some((1, &heap)),
            Some(&[]),
            Some(&[]),
            DepthWriteKinds::ALL,
            None::<&()>,
            |_, _| true,
            &mut Build,
            true,
        );
        assert_eq!(empty_fast, DepthAccessId::EMPTY);

        let unbounded_fast = res_fast.resolve_scoped_via_opt(
            Some((1, &heap)),
            None,
            None,
            DepthWriteKinds::ALL,
            None::<&()>,
            |_, _| true,
            &mut Build,
            true,
        );
        let unbounded_base = res_base.resolve_scoped_via_opt(
            Some((1, &heap)),
            None,
            None,
            DepthWriteKinds::ALL,
            None::<&()>,
            |_, _| true,
            &mut Build,
            false,
        );
        assert_ne!(unbounded_fast.reads, 0, "None reads is unbounded and must NOT return 0");
        assert_ne!(unbounded_fast.writes, 0, "None writes is unbounded and must NOT return 0");
        assert_eq!(
            res_fast.access(unbounded_fast, None, None).reads.native,
            res_base.access(unbounded_base, None, None).reads.native
        );
        assert_eq!(
            res_fast.access(unbounded_fast, None, None).writes.shadow,
            res_base.access(unbounded_base, None, None).writes.shadow
        );

        // 2. DepthBatch fast_path: EMPTY fast path, MRU repeat, write-then-read hazard
        //    (including self-conflicting draw that both reads and writes tex 10!),
        //    inline <= 8 spill to WordMap/WordSet, and reset() reuse across encoders!
        let mut fast_batch = DepthBatch::with_modes(LeanMerge::Cheap, PassVec::On).with_fast_path(true);
        let mut ref_batch = DepthBatch::with_modes(LeanMerge::Off, PassVec::Off).with_fast_path(false);

        let cases: &[(&[u32], &[u32])] = &[
            (&[], &[]),          // EMPTY fast path
            (&[], &[3]),         // P3-7: empty reads with non-empty writes
            (&[2], &[]),         // read tex 11 (conflicts with shadow write &[3] above -> refused!)
            (&[4], &[]),         // 1st unique read that joins
            (&[4], &[]),         // MRU hit!
            (&[5], &[]),         // 2nd unique read
            (&[6], &[]),         // 3rd
            (&[7], &[]),         // 4th
            (&[8], &[]),         // 5th
            (&[9], &[]),         // 6th
            (&[10], &[]),        // 7th
            (&[11], &[]),        // 8th (fills inline)
            (&[4], &[]),         // re-hit before spill
            (&[0], &[1]),        // 9th -> spills to WordMap; reads AND shadow-writes tex 10: MUST NOT set MRU
            (&[0], &[1]),        // 2nd time: MUST BE REFUSED (shadow write to tex 10 now in batch!)
        ];

        for round in 0..3 {
            if round > 0 {
                fast_batch.reset();
                ref_batch = DepthBatch::with_modes(LeanMerge::Off, PassVec::Off).with_fast_path(false);
            }
            for (step, &(r, w)) in cases.iter().enumerate() {
                let id_f = res_fast.resolve_scoped_via_opt(
                    Some((1, &heap)),
                    Some(r),
                    Some(w),
                    DepthWriteKinds::ALL,
                    None::<&()>,
                    |_, _| true,
                    &mut Build,
                    true,
                );
                let id_b = res_base.resolve_scoped_via_opt(
                    Some((1, &heap)),
                    Some(r),
                    Some(w),
                    DepthWriteKinds::ALL,
                    None::<&()>,
                    |_, _| true,
                    &mut Build,
                    false,
                );
                let ok_f = fast_batch.try_extend(res_fast.access(id_f, None, None));
                let ok_b = ref_batch.try_extend(res_base.access(id_b, None, None));
                assert_eq!(ok_f, ok_b, "round={round} step={step} decision mismatch");
                if step == cases.len() - 1 {
                    assert!(!ok_f, "self-conflicting repeat must be refused");
                }
            }
            assert!(same_pass(fast_batch.settled(), ref_batch.settled()), "round={round} settled pass mismatch");
        }

        // P3-7: round ending in an MRU repeat right before reset() must not leak
        // stale MRU into the next encoder after reset().
        let read4_f = res_fast.resolve_scoped_via_opt(
            Some((1, &heap)),
            Some(&[4]),
            Some(&[]),
            DepthWriteKinds::ALL,
            None::<&()>,
            |_, _| true,
            &mut Build,
            true,
        );
        let read4_b = res_base.resolve_scoped_via_opt(
            Some((1, &heap)),
            Some(&[4]),
            Some(&[]),
            DepthWriteKinds::ALL,
            None::<&()>,
            |_, _| true,
            &mut Build,
            false,
        );
        fast_batch.reset();
        assert!(fast_batch.try_extend(res_fast.access(read4_f, None, None)));
        assert!(fast_batch.try_extend(res_fast.access(read4_f, None, None))); // MRU repeat right before reset!
        fast_batch.reset();
        let mut fresh_ref = DepthBatch::with_modes(LeanMerge::Off, PassVec::Off).with_fast_path(false);
        assert!(fast_batch.try_extend(res_fast.access(read4_f, None, None)));
        assert!(fresh_ref.try_extend(res_base.access(read4_b, None, None)));
        assert!(
            same_pass(fast_batch.settled(), fresh_ref.settled()),
            "reset() after MRU repeat must record read4 in the new encoder's pass"
        );
    }
}
