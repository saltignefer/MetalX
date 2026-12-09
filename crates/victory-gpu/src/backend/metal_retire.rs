//! Letting go of a released title texture's Metal allocations
//! (`victory_metal::retire`). The residency set retains what is in it, and
//! a texture view retains its texture, so until now a released texture
//! stayed allocated for the rest of the run: after 8 minutes of a Series X
//! title, 25 GiB were allocated and macOS failed command buffers with
//! `Insufficient Memory` (run 140f: textures=47474 views=31774).
//!
//! When the last hold on a [`super::metal_texture::MetalTexture`] goes, its
//! allocations (the texture, its depth UAV planes) are retained here and
//! retired. At the start of a native submission, when no other is being
//! encoded, what was retired is sealed behind the newest serial committed;
//! once the GPU has completed that serial, the views made of those
//! allocations leave the view cache, cached descriptor entries naming
//! them are dropped, the lot leaves the residency set (committed before the
//! submission records anything) and is released
//! (`MetalBackend::reclaim_retired`).
//!
//! Live textures are not evicted here: heap slots and recorded command
//! lists hold their `gpuResourceID`s by value, with nothing to tell them
//! apart from the ones that may be dropped. The one exception is idle
//! title-filled textures under memory pressure (`metal_tex_evict`), whose
//! slots are made stale first and which then retire through this path.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::Hash;

const REUSE_ENTRIES: usize = 256;
const REUSE_BYTES: u64 = 512 << 20;
/// Reuse cache bounds under `VICTORY_METAL_TEX_SHAPE_REUSE` (on): a streaming
/// burst retires 450-680 textures, which no longer fit in 256 entries.
const SHAPE_REUSE_ENTRIES: usize = 1024;
const SHAPE_REUSE_BYTES: u64 = 768 << 20;

/// `VICTORY_METAL_TEX_SHAPE_REUSE` (on by default; `0` turns it off): a
/// retired read-only title texture's Metal allocation is handed to the next
/// texture of the same Metal shape, whatever its guest address and whether
/// it is placed. Off: only placed textures at the same address reuse.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn shape_reuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_shape_reuse(std::env::var_os("VICTORY_METAL_TEX_SHAPE_REUSE").as_deref()))
}

/// Unset, empty and `1` (trimmed) are on; `0`, `off` and any other value are
/// off (before the default flip only `1` was on).
fn parse_shape_reuse(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| matches!(v.to_str().map(str::trim), Some("" | "1")))
}

/// The reuse cache's bounds: entries and bytes.
pub(crate) fn reuse_limits(shape_reuse: bool) -> (usize, u64) {
    if shape_reuse { (SHAPE_REUSE_ENTRIES, SHAPE_REUSE_BYTES) } else { (REUSE_ENTRIES, REUSE_BYTES) }
}

/// `flags & (RENDER_TARGET | DEPTH | UNORDERED)`: written by the GPU.
const GPU_WRITTEN: u32 = 7;

/// The Metal texture descriptor a shape-keyed allocation was made with:
/// pixel format, type, extent, levels, layers, samples, usage (which
/// carries `PixelFormatView`, so lossless mode) and storage options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MetalShape {
    pub(crate) pixel: u32,
    pub(crate) type_: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_length: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    pub(crate) usage: u32,
    pub(crate) options: u64,
}

/// How a texture's allocation may be reused once it retires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReuseKeying {
    /// A placed texture, by guest address and description (the default).
    Address,
    /// By Metal shape only (`VICTORY_METAL_TEX_SHAPE_REUSE` on).
    Shape,
}

/// Which reuse a texture gets. Shape reuse is for read-only title textures
/// only (`flags & 7 == 0`) whose every level is uploaded from title memory
/// (`uploads_from_memory`: a fresh `Validity` marks them all to upload), so
/// the next owner never keeps pixels the GPU wrote. Everything else keeps
/// the address reuse it had.
pub(crate) fn reuse_keying(shape_reuse: bool, flags: u32, placed: bool, has_memory: bool, uploads_from_memory: bool) -> Option<ReuseKeying> {
    if shape_reuse && flags & GPU_WRITTEN == 0 && has_memory && uploads_from_memory {
        Some(ReuseKeying::Shape)
    } else if placed && has_memory {
        Some(ReuseKeying::Address)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct TextureReuseKey {
    pub(super) address: usize,
    pub(super) dimension: u32,
    pub(super) width: u64,
    pub(super) height: u32,
    pub(super) layers: u16,
    pub(super) mips: u16,
    pub(super) format: u32,
    pub(super) samples: u32,
    pub(super) flags: u32,
    /// Made with `PixelFormatView` (`metal_texture_format_view`).
    pub(super) format_views: bool,
    /// First guest mip allocated in this Metal texture (`metal_texture_trim`).
    pub(super) alloc_first_mip: u16,
    /// `Some`: an address-free shape key ([`ReuseKeying::Shape`], `address`
    /// 0). `None`: the address key.
    pub(super) shape: Option<MetalShape>,
}

/// The title memory `[memory, memory + watched)` a remap there makes
/// obsolete (`MetalTexture::remap_range`): only for a placed, title-filled
/// texture. Placement, not a reuse key: a committed read-only texture is
/// shape-keyed too.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn remap_range_of(placed: bool, memory: u64, watched: u64) -> Option<(u64, u64)> {
    (placed && memory != 0 && watched != 0).then(|| (memory, memory.saturating_add(watched)))
}

impl TextureReuseKey {
    /// Whether the allocation may wait in the reuse cache: a shape key
    /// never carries a GPU-written (RT/DS/UAV) texture.
    pub(super) fn poolable(&self) -> bool {
        self.shape.is_none() || self.flags & GPU_WRITTEN == 0
    }
}

/// What `due()` does with a retired texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReuseIntake {
    /// A poolable key and one allocation: a reuse candidate.
    Candidate,
    /// A poolable key, but depth UAV planes beside the texture (the only
    /// extra allocations `MetalTexture::drop` retires): released.
    DepthPlanes,
    /// No key, or one the pool never takes: released.
    Release,
}

impl ReuseIntake {
    /// Whether `due()` hands the texture to the reuse pool.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn candidate(self) -> bool {
        match self {
            Self::Candidate => true,
            Self::DepthPlanes => false,
            Self::Release => false,
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn reuse_intake(poolable: bool, allocations: usize) -> ReuseIntake {
    match (poolable, allocations) {
        (true, 1) => ReuseIntake::Candidate,
        (true, 2..) => ReuseIntake::DepthPlanes,
        _ => ReuseIntake::Release,
    }
}

/// `due()`'s split of what the GPU completed: the reuse candidates (`is_candidate`)
/// have every cached descriptor entry naming them invalidated (`invalidate`)
/// before any of them is returned to enter the reuse cache; the rest are released.
pub(super) fn reuse_candidates<T>(done: Vec<T>, is_candidate: impl Fn(&T) -> bool, invalidate: impl FnOnce(&[T])) -> (Vec<T>, Vec<T>) {
    let (candidates, release): (Vec<_>, Vec<_>) = done.into_iter().partition(is_candidate);
    if !candidates.is_empty() {
        invalidate(&candidates);
    }
    (candidates, release)
}

/// Reuse lookups under `VICTORY_METAL_TEX_SHAPE_REUSE` (on): hits, misses, and
/// the hits by shape key; and the last log time (ms since the first lookup).
pub(crate) struct ReuseCounters {
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    shape_hits: std::sync::atomic::AtomicU64,
    logged_ms: std::sync::atomic::AtomicU64,
}

impl ReuseCounters {
    pub(crate) const fn new() -> Self {
        use std::sync::atomic::AtomicU64;
        Self { hits: AtomicU64::new(0), misses: AtomicU64::new(0), shape_hits: AtomicU64::new(0), logged_ms: AtomicU64::new(0) }
    }

    pub(crate) fn note(&self, hit: bool, shape: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if !hit {
            self.misses.fetch_add(1, Relaxed);
            return;
        }
        self.hits.fetch_add(1, Relaxed);
        if shape { self.shape_hits.fetch_add(1, Relaxed); }
    }

    /// `[hits, misses, shape_hits]` when `period_ms` passed since the last
    /// log (one caller wins), else `None`.
    pub(crate) fn due(&self, now_ms: u64, period_ms: u64) -> Option<[u64; 3]> {
        use std::sync::atomic::Ordering::Relaxed;
        let last = self.logged_ms.load(Relaxed);
        if now_ms < last.saturating_add(period_ms) { return None; }
        self.logged_ms.compare_exchange(last, now_ms, Relaxed, Relaxed).ok()?;
        Some([self.hits.load(Relaxed), self.misses.load(Relaxed), self.shape_hits.load(Relaxed)])
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) static REUSE_COUNTERS: ReuseCounters = ReuseCounters::new();

/// Completed resources only. Oldest entries leave first when inserting a
/// new resource would exceed either bound. Evictions use normal retirement
/// cleanup, including view invalidation and heap reference release.
///
/// A slab of entries (`slots`; its free slots singly linked from
/// `free_head` through the slots themselves, so freeing one writes it and
/// no other storage) on two intrusive lists: every entry in insertion order (`head`..`tail`,
/// doubly linked, so `take` unlinks any one), and each key's entries in
/// insertion order (`by_key`: its first and last slot, singly linked by
/// `key_next`). A key's oldest entry is always its first, and the oldest
/// entry of all is the first of its key: `take`, `pop_oldest` and
/// `insert` each touch a fixed number of slots and one map entry, with no
/// compaction, search or serial. The slab is sized for `max_entries` at
/// the first insert under those limits, and a slot is pushed only when
/// none is free (so while every slot is live, fewer than `max_entries`):
/// it never grows past it. The key map holds at most `max_entries` keys
/// but its removals leave tombstones, so it is sized for twice that: when
/// tombstones use up its free room, an insert rehashes it in place (std's
/// map does so, without allocating, while it holds at most half its
/// capacity), never into a larger table. `take` and `pop_oldest` never
/// allocate or copy, and neither does `insert` but for that first sizing.
struct ReuseCache<K, V> {
    slots: Vec<ReuseSlot<K, V>>,
    free_head: Option<usize>,
    by_key: HashMap<K, (usize, usize), std::hash::BuildHasherDefault<std::hash::DefaultHasher>>,
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
    bytes: u64,
}

enum ReuseSlot<K, V> {
    Live(ReuseNode<K, V>),
    /// The next free slot.
    Free(Option<usize>),
}

struct ReuseNode<K, V> {
    key: K,
    value: V,
    bytes: u64,
    /// Neighbours in insertion order of all entries.
    prev: Option<usize>,
    next: Option<usize>,
    /// The next entry of the same key.
    key_next: Option<usize>,
}

impl<K: Hash + Eq + Clone, V> ReuseCache<K, V> {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            by_key: HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            head: None,
            tail: None,
            len: 0,
            bytes: 0,
        }
    }

    fn len(&self) -> usize { self.len }

    fn values(&self) -> impl Iterator<Item = &V> {
        self.slots.iter().filter_map(|slot| match slot {
            ReuseSlot::Live(node) => Some(&node.value),
            ReuseSlot::Free(_) => None,
        })
    }

    fn node(&mut self, slot: usize) -> &mut ReuseNode<K, V> {
        match &mut self.slots[slot] {
            ReuseSlot::Live(node) => node,
            ReuseSlot::Free(_) => unreachable!("linked reuse slot is live"),
        }
    }

    /// Removes the entry at `slot`, the first of its key's list.
    fn remove_first_of_key(&mut self, slot: usize) -> (V, u64) {
        let ReuseSlot::Live(node) = std::mem::replace(&mut self.slots[slot], ReuseSlot::Free(self.free_head)) else {
            unreachable!("linked reuse slot is live")
        };
        self.free_head = Some(slot);
        match node.prev {
            Some(prev) => self.node(prev).next = node.next,
            None => self.head = node.next,
        }
        match node.next {
            Some(next) => self.node(next).prev = node.prev,
            None => self.tail = node.prev,
        }
        match node.key_next {
            Some(key_next) => {
                let ends = self.by_key.get_mut(&node.key).expect("reuse key listed");
                debug_assert_eq!(ends.0, slot, "a key's entries leave first to last");
                ends.0 = key_next;
            }
            None => {
                self.by_key.remove(&node.key);
            }
        }
        self.len -= 1;
        self.bytes -= node.bytes;
        (node.value, node.bytes)
    }

    /// The oldest entry under `key`.
    fn take(&mut self, key: &K) -> Option<V> {
        let &(first, _) = self.by_key.get(key)?;
        Some(self.remove_first_of_key(first).0)
    }

    /// The oldest entry of any key.
    fn pop_oldest(&mut self) -> Option<(V, u64)> {
        let first = self.head?;
        Some(self.remove_first_of_key(first))
    }

    /// `replace_equal`: an entry under an equal key leaves first (address
    /// keys name one allocation). Shape keys are equal by construction, so
    /// they pass `false` and pool side by side up to the bounds.
    fn insert(&mut self, key: K, value: V, bytes: u64, (max_entries, max_bytes): (usize, u64), replace_equal: bool, evicted: &mut Vec<V>) {
        if bytes > max_bytes {
            evicted.push(value);
            return;
        }
        if replace_equal && let Some(old) = self.take(&key) {
            evicted.push(old);
        }
        while self.len >= max_entries || bytes > max_bytes.saturating_sub(self.bytes) {
            let (old, _) = self.pop_oldest().expect("reuse cache has entries");
            evicted.push(old);
        }
        if self.slots.capacity() < max_entries {
            self.slots.reserve_exact(max_entries - self.slots.len());
            self.by_key.reserve((2 * max_entries).saturating_sub(self.by_key.len()));
        }
        let node = ReuseSlot::Live(ReuseNode { key: key.clone(), value, bytes, prev: self.tail, next: None, key_next: None });
        let slot = match self.free_head {
            Some(slot) => {
                let ReuseSlot::Free(next) = std::mem::replace(&mut self.slots[slot], node) else {
                    unreachable!("listed free reuse slot is free")
                };
                self.free_head = next;
                slot
            }
            None => {
                self.slots.push(node);
                self.slots.len() - 1
            }
        };
        match self.tail {
            Some(tail) => self.node(tail).next = Some(slot),
            None => self.head = Some(slot),
        }
        self.tail = Some(slot);
        let last_of_key = match self.by_key.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut ends) => Some(std::mem::replace(&mut ends.get_mut().1, slot)),
            std::collections::hash_map::Entry::Vacant(ends) => {
                ends.insert((slot, slot));
                None
            }
        };
        if let Some(last) = last_of_key {
            self.node(last).key_next = Some(slot);
        }
        self.len += 1;
        self.bytes += bytes;
    }

    /// The free slots, walked through their links.
    #[cfg(test)]
    fn free_slots(&self) -> usize {
        std::iter::successors(self.free_head, |&slot| match self.slots[slot] {
            ReuseSlot::Free(next) => next,
            ReuseSlot::Live(_) => unreachable!("listed free reuse slot is free"),
        }).count()
    }

    /// Every entry, oldest first.
    fn evict_all(&mut self) -> Vec<V> {
        let mut all = Vec::with_capacity(self.len);
        while let Some((value, _)) = self.pop_oldest() {
            all.push(value);
        }
        all
    }
}

/// Pools `candidates` in `reuse` under its lock (`0` pooled under
/// pressure, when it evicts everything) and publishes its length to
/// `cached` before letting the lock go, so no `take` or drain that empties
/// the cache after it is overwritten by an older, higher count. With no
/// candidates and no pressure there is nothing to do: it neither locks nor
/// reserves. Every entry it lets go of (evicted by a bound, replaced by an
/// equal key, or not pooled) goes to `release`, which has room for all of
/// them before the lock is taken (each entry leaves once: at most the
/// candidates and the `cached` entries): no value is dropped, and with an
/// accurate `cached` nothing allocated, while the lock is held. Eviction
/// keeps the exact byte budget: an insert may evict any number of
/// entries, each once (amortized O(1)). Returns the bytes a pressure drain
/// took out of the cache (0 without one).
#[cfg_attr(not(windows), allow(dead_code))]
fn pool_completed<K: Hash + Eq + Clone, V>(
    reuse: &std::sync::Mutex<ReuseCache<K, V>>, pressure: impl Fn() -> bool, candidates: Vec<V>,
    cached: &std::sync::atomic::AtomicUsize, entry: impl Fn(&V) -> (K, u64, bool), limits: (usize, u64), release: &mut Vec<V>,
) -> u64 {
    use std::sync::atomic::Ordering;
    if candidates.is_empty() && !pressure() {
        return 0;
    }
    release.reserve(candidates.len() + cached.load(Ordering::Acquire));
    let mut reuse = reuse.lock().unwrap_or_else(|e| e.into_inner());
    let mut drained = 0;
    if pressure() {
        drained = reuse.bytes;
        while let Some((value, _)) = reuse.pop_oldest() {
            release.push(value);
        }
        release.extend(candidates);
    } else {
        for item in candidates {
            let (key, bytes, replace_equal) = entry(&item);
            reuse.insert(key, item, bytes, limits, replace_equal, release);
        }
    }
    cached.store(reuse.len(), Ordering::Release);
    drained
}

/// Texture views by the allocation they view (its handle), so the views
/// of one allocation can go with it.
pub(crate) struct ViewCache<K, V> {
    by_parent: HashMap<u64, HashMap<K, V>>,
    len: usize,
}

impl<K, V> Default for ViewCache<K, V> {
    fn default() -> Self {
        Self { by_parent: HashMap::new(), len: 0 }
    }
}

impl<K: Hash + Eq, V> ViewCache<K, V> {
    /// Views cached, of every allocation.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn get(&self, parent: u64, key: &K) -> Option<&V> {
        self.by_parent.get(&parent)?.get(key)
    }

    /// Caches `value` as the view `key` of allocation `parent` (replacing
    /// one cached under the same key).
    pub(crate) fn insert(&mut self, parent: u64, key: K, value: V) {
        if self.by_parent.entry(parent).or_default().insert(key, value).is_none() {
            self.len += 1;
        }
    }

    pub(crate) fn values(&self, parent: u64) -> impl Iterator<Item = &V> {
        self.by_parent.get(&parent).into_iter().flat_map(|views| views.values())
    }

    #[cfg(windows)]
    pub(super) fn entries(&self, parent: u64) -> impl Iterator<Item = (&K, &V)> {
        self.by_parent.get(&parent).into_iter().flatten()
    }

    /// Takes out every view of allocation `parent`.
    pub(crate) fn take(&mut self, parent: u64) -> Vec<V> {
        let views: Vec<V> = self.by_parent.remove(&parent).map(|views| views.into_values().collect()).unwrap_or_default();
        self.len -= views.len();
        views
    }
}

/// Typed buffer views Metal refused (`MetalBackend::typed_entry`), each
/// leaving its descriptor slot NULL: all of them, and those over a pool
/// section's buffer. Read per frame on the guest memory line (`metal_pool::log_present`).
pub(crate) struct TypedRefusals {
    counts: [std::sync::atomic::AtomicU64; 2],
    warned: std::sync::atomic::AtomicBool,
}

impl TypedRefusals {
    pub(crate) const fn new() -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU64};
        Self { counts: [AtomicU64::new(0), AtomicU64::new(0)], warned: AtomicBool::new(false) }
    }

    /// Counts a refusal (`pool`: over a pool section's buffer); `warn` runs
    /// for the first refusal only.
    pub(crate) fn note(&self, pool: bool, warn: impl FnOnce()) {
        use std::sync::atomic::Ordering;
        self.counts[0].fetch_add(1, Ordering::Relaxed);
        if pool { self.counts[1].fetch_add(1, Ordering::Relaxed); }
        if !self.warned.swap(true, Ordering::Relaxed) { warn(); }
    }

    /// Refusals so far: all, and over pool buffers.
    pub(crate) fn counts(&self) -> [u64; 2] {
        self.counts.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) static TYPED_REFUSALS: TypedRefusals = TypedRefusals::new();

/// Typed buffer views Metal made (`MetalBackend::typed_entry`), by the
/// format class shaders read in the host's view word: unsigned, signed,
/// float (float, unorm, snorm) and other (depth, stencil or
/// block-compressed). Read per frame on the guest memory line
/// (`metal_pool::log_present`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) static TYPED_MADE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The [`TYPED_MADE`] class of a typed buffer view whose format has the
/// view word's integer bits `kind` (`descriptor::host::integer_format_kind`)
/// and the Metal format properties `props`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn typed_class(kind: u32, props: super::metal_map::FormatProps) -> usize {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    const SIGNED: u32 = VIEW_INTEGER | VIEW_SIGNED;
    match kind {
        VIEW_INTEGER => 0,
        SIGNED => 1,
        _ if props.depth_stencil || props.compressed => 3,
        _ => 2,
    }
}

/// Evict cached typed views that refer to a retired backing GPU interval.
pub(crate) fn evict_typed<V>(typed: &mut HashMap<(u64, u64, u32), V>, ranges: &[(u64, u64)]) -> Vec<V> {
    if ranges.is_empty() { return Vec::new(); }
    let keys: Vec<_> = typed.keys().copied().filter(|&(gpu, bytes, _)| {
        ranges.iter().any(|&(start, len)| gpu < start.saturating_add(len) && start < gpu.saturating_add(bytes))
    }).collect();
    keys.into_iter().filter_map(|key| typed.remove(&key)).collect()
}

/// About how many bytes a texture of this shape takes, for the log: whole
/// blocks of `element` (bytes, block width; 4-byte texels if unknown), a
/// third more with mips.
pub(crate) fn approx_bytes(width: u64, height: u64, layers: u64, mips: u32, samples: u32, element: Option<(u64, u64)>) -> u64 {
    let (bytes, block) = element.unwrap_or((4, 1));
    let block = block.max(1);
    let base = width.div_ceil(block)
        .saturating_mul(height.div_ceil(block))
        .saturating_mul(layers.max(1))
        .saturating_mul(u64::from(samples.max(1)))
        .saturating_mul(bytes);
    if mips > 1 { base.saturating_add(base / 3) } else { base }
}

/// Recheck actual allocation after attempting reclamation when a texture
/// would exceed the hard limit. Saturating estimates must never wrap. The
/// non-wrapped `limit` in force is `system_limit - wrapped` at most
/// ([`victory_metal::retire::Ceiling`]).
#[cfg(any(windows, test))]
pub(crate) fn fits(bytes: u64, allocated: u64, wrapped: u64, limit: u64, system_limit: u64) -> bool {
    victory_metal::retire::Ceiling::new(system_limit, limit, u64::MAX).refusal(bytes, allocated, wrapped).is_none()
}

pub(crate) fn claim_reclaim(last: &std::sync::atomic::AtomicU64, serial: u64) -> bool {
    use std::sync::atomic::Ordering;
    // Zero means no serial has been claimed yet.
    let serial = serial.saturating_add(1);
    last.fetch_max(serial, Ordering::AcqRel) < serial
}

/// Admission always polls retirement, even when this serial already waited.
pub(crate) fn reclaim_pressure(last: &std::sync::atomic::AtomicU64, latest: u64, wait: impl FnOnce(u64), reclaim: impl FnOnce()) {
    if claim_reclaim(last, latest) {
        wait(latest);
    }
    reclaim();
}

/// Residency checked once a command buffer is encoded. Its draws and
/// bottom-of-pipe writes must still run, so an excess over the ceiling only
/// requests pressure for the next boundary. A real device loss stops
/// submissions through the command buffer error. `Some(count)`: warn now.
pub(crate) fn note_commit_residency(allocated: u64, limit: u64, seen: &std::sync::atomic::AtomicU64, request: impl FnOnce(u64)) -> Option<u64> {
    if allocated <= limit { return None; }
    request(allocated - limit);
    let count = seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    count.is_power_of_two().then_some(count)
}

/// The total-ceiling excess a texture allocation refused at admission may
/// ask wrapped eviction to relieve. None when the non-wrapped limit refuses
/// it anyway: evicting wrappers frees no non-wrapped budget.
pub(crate) fn texture_pressure_excess(bytes: u64, allocated: u64, wrapped: u64, nonwrapped_limit: u64, total_limit: u64) -> u64 {
    let nonwrapped_fits = allocated.saturating_sub(wrapped).checked_add(bytes).is_some_and(|total| total <= nonwrapped_limit);
    if nonwrapped_fits { allocated.saturating_add(bytes).saturating_sub(total_limit) } else { 0 }
}

/// Why an allocation was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Past a ceiling or the host's envelope: letting memory go may let it in.
    Ceiling,
    /// The slow residency commit breaker is latched: nothing is evicted,
    /// released or waited for on its account (each would change residency
    /// or wait on a GPU whose kernel is struggling). Transient: asked again
    /// once the cooldown passes.
    Breaker,
}

/// The total a texture allocation is admitted under: the static ceiling,
/// or the host's envelope on pinned memory where that is lower
/// (`victory_metal::retire::pin_budget`). [`Refusal::Breaker`] while the
/// slow residency commit breaker blocks growth: denied without reclaiming.
#[cfg(any(windows, test))]
pub(crate) fn texture_total_limit(system_limit: u64, pin: victory_metal::retire::PinBudget, growth_blocked: bool) -> Result<u64, Refusal> {
    if growth_blocked { Err(Refusal::Breaker) } else { Ok(system_limit.min(pin.bytes)) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoundaryReclaim {
    /// Nothing over the ceiling or the wrapped budget.
    Clear,
    /// Aged wrappers were evicted without waiting for the GPU.
    Reclaimed,
    /// Over the wrapped budget (or the total, by bytes already retired):
    /// what could not be evicted now waits for a later boundary.
    Deferred,
    /// Over the total ceiling, and no wrapper could be evicted even after a
    /// drain.
    NothingEvictable,
    /// Past the total ceiling: the GPU was drained before reclaiming (or
    /// another thread claimed this serial's drain).
    Drained,
}

/// Which eviction a boundary attempts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimPass {
    /// Wrappers unused for two frames of completed submissions, without
    /// waiting for the GPU.
    Aged,
    /// After draining the GPU: any completed wrapper the submission being
    /// encoded does not name.
    Drained,
}

/// Reclaim wrapped spans at a submission boundary for a recomputed `target`.
/// Eviction never waits for the GPU for the wrapped budget; only residency
/// still at the total ceiling after non-blocking eviction (`over_total`)
/// drains, and only when that lets something be evicted.
pub(crate) fn reclaim_at_boundary(
    target: u64,
    mut reclaim: impl FnMut(ReclaimPass) -> bool,
    over_total: impl FnOnce() -> bool,
    evictable_after_drain: impl FnOnce() -> bool,
    clear: impl FnOnce(),
    drain: impl FnOnce() -> bool,
) -> BoundaryReclaim {
    if target == 0 { return BoundaryReclaim::Clear; }
    let reclaimed = reclaim(ReclaimPass::Aged);
    if !over_total() {
        return if reclaimed { BoundaryReclaim::Reclaimed } else { BoundaryReclaim::Deferred };
    }
    if !evictable_after_drain() {
        clear();
        return BoundaryReclaim::NothingEvictable;
    }
    if drain() {
        reclaim(ReclaimPass::Drained);
    }
    BoundaryReclaim::Drained
}

/// Whether residency stays at the total ceiling once what is already
/// retired leaves it behind the GPU: only then would waiting help.
pub(crate) fn over_total_after_release(allocated: u64, retired_pending: u64, limit: u64) -> bool {
    allocated.saturating_sub(retired_pending) >= limit
}


/// `VICTORY_METAL_RETIRED_WAIT_MIB`: retired bytes at which a reclaim waits
/// for the GPU whatever the budget (1 GiB unset, `0` never). A value that is
/// not a number of MiB keeps the default.
pub(crate) fn retired_wait_limit(value: Option<&str>) -> Option<u64> {
    const DEFAULT_MIB: u64 = 1 << 10;
    let mib = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_MIB);
    (mib != 0).then(|| mib.saturating_mul(1 << 20))
}

/// Why a reclaim waits for the fence that frees every sealed retirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetiredWait {
    /// Device memory is past the budget.
    Budget,
    /// The retired backlog reached [`retired_wait_limit`].
    Backlog,
}

/// Whether `bytes` of retired allocations, behind a fence the GPU has not
/// reached, are worth stalling a submission for.
pub(crate) fn retired_wait(bytes: u64, backlog_limit: Option<u64>, over_budget: impl FnOnce() -> bool) -> Option<RetiredWait> {
    /// Less is not worth stalling the submission for.
    const WAIT_FOR_BYTES: u64 = 64 << 20;
    if bytes < WAIT_FOR_BYTES { return None; }
    if over_budget() { return Some(RetiredWait::Budget); }
    backlog_limit.is_some_and(|limit| bytes >= limit).then_some(RetiredWait::Backlog)
}

/// Present-time reclaims and backlog waits, for the allocation totals log.
#[cfg(windows)]
pub(crate) static PRESENT_RECLAIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
pub(crate) static BACKSTOP_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
pub(crate) static BACKSTOP_WAIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The heap slots a submission names: per heap buffer handle, its listed
/// slots, or `None` when an op may read any slot of that heap.
#[derive(Debug, Default)]
pub(crate) struct HeapUse {
    heaps: HashMap<u64, Option<HashSet<u32>>>,
}

impl HeapUse {
    pub(crate) fn add(&mut self, heap: u64, slots: Option<&[u32]>) {
        let entry = self.heaps.entry(heap).or_insert_with(|| Some(HashSet::new()));
        match (entry.as_mut(), slots) {
            (Some(known), Some(slots)) => known.extend(slots.iter().copied()),
            (_, None) => *entry = None,
            _ => {}
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.heaps.is_empty()
    }

    /// `None`: the heap is not used; `Some(None)`: any slot may be read.
    pub(crate) fn heap(&self, heap: u64) -> Option<Option<&HashSet<u32>>> {
        self.heaps.get(&heap).map(Option::as_ref)
    }

    /// Whether the submission may read any of `slots` of `heap`.
    pub(crate) fn names_any(&self, heap: u64, slots: &[u32]) -> bool {
        match self.heap(heap) {
            None => false,
            Some(None) => !slots.is_empty(),
            Some(Some(used)) => slots.iter().any(|slot| used.contains(slot)),
        }
    }
}

/// Whether an LRU candidate's heap references (`slots`, in a heap the
/// submission uses as `current` says) allow evicting it now. Live heap
/// entries can be nulled only with the GPU idle, and never ones the
/// submission being encoded names.
pub(crate) fn heap_slots_allow_eviction(idle: bool, current: Option<&HeapUse>, heap: u64, slots: &[u32]) -> bool {
    slots.is_empty() || (idle && current.is_some_and(|current| !current.names_any(heap, slots)))
}

/// Whether a wrapper over GPU addresses `[lo, hi)` may be evicted: no typed
/// view names it (those wait for an idle boundary) and the live slots of
/// every heap over it allow it ([`heap_slots_allow_eviction`]). `heaps`
/// gives each heap's handle and its slots overlapping the wrapper.
pub(crate) fn wrapper_evictable(
    idle: bool, current: Option<&HeapUse>, typed: &[(u64, u64)], (lo, hi): (u64, u64), mut heaps: impl Iterator<Item = (u64, Vec<u32>)>,
) -> bool {
    !typed.iter().any(|&(gpu, bytes)| gpu < hi && lo < gpu.saturating_add(bytes))
        && heaps.all(|(heap, slots)| heap_slots_allow_eviction(idle, current, heap, &slots))
}

/// An unwrapped reservation has no GPU backing to drain.
pub(crate) fn drain_if_wrapped(wrapped: bool, directory_overlap: bool, drain: impl FnOnce() -> bool) -> bool {
    if wrapped || directory_overlap {
        drain()
    } else {
        true
    }
}

pub(crate) fn ranges_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

/// Index intervals by the power-of-two class of their length. Each
/// class bounds how far before the query an overlapping interval can start.
#[derive(Clone, Default)]
pub(super) struct IntervalIndex {
    classes: BTreeMap<u32, BTreeSet<(u64, u64, u64)>>,
}

impl IntervalIndex {
    fn class(lo: u64, hi: u64) -> u32 {
        64 - (hi - lo - 1).leading_zeros()
    }

    pub(super) fn insert(&mut self, lo: u64, hi: u64, id: u64) {
        if lo < hi {
            self.classes.entry(Self::class(lo, hi)).or_default().insert((lo, hi, id));
        }
    }

    pub(super) fn remove(&mut self, lo: u64, hi: u64, id: u64) {
        if lo < hi {
            let class = Self::class(lo, hi);
            if let Some(entries) = self.classes.get_mut(&class) {
                entries.remove(&(lo, hi, id));
                if entries.is_empty() {
                    self.classes.remove(&class);
                }
            }
        }
    }

    pub(super) fn overlapping(&self, lo: u64, hi: u64, found: &mut HashSet<u64>) {
        if lo >= hi { return; }
        for (&class, entries) in &self.classes {
            let max_len = 1u64.checked_shl(class).unwrap_or(u64::MAX);
            let first = lo.saturating_sub(max_len - 1);
            for &(_, end, id) in entries.range((first, 0, 0)..(hi, 0, 0)) {
                if end > lo {
                    found.insert(id);
                }
            }
        }
    }
}

/// Guest mappings used by buffer slots. A guest wrapper may extend past
/// a descriptor's bounds, so index the entire wrapper when it is direct.
#[derive(Default)]
pub(super) struct GuestSlots {
    records: crate::fx::Map<u32, ((u64, u64), [u32; 2])>,
    intervals: IntervalIndex,
    /// The same records and answers under
    /// lean bookkeeping, which moves a slot in O(1).
    lean: Option<super::metal_lean_slots::SlotRanges>,
    /// `VICTORY_METAL_LOCKFREE_FACTS`: each slot whose record changes is
    /// marked in its heap's slot facts (empty with the switch off).
    facts: super::metal_lockfree_facts::FactsSink,
}

impl GuestSlots {
    pub(super) fn new() -> Self {
        Self { lean: Some(Default::default()), ..Self::default() }
    }

    /// With the heap's slot facts sink (`VICTORY_METAL_LOCKFREE_FACTS`).
    pub(super) fn with_facts(mut self, facts: super::metal_lockfree_facts::FactsSink) -> Self {
        self.facts = facts;
        self
    }

    pub(super) fn take_flat_dirty(&mut self) -> Vec<u32> {
        self.facts.take_flat_dirty()
    }

    pub(super) fn restore_flat_dirty(&mut self, buf: Vec<u32>) {
        self.facts.restore_flat_dirty(buf);
    }

    pub(super) fn update(&mut self, slot: u32, record: Option<((u64, u64), [u32; 2])>) {
        use std::collections::hash_map::Entry;
        self.facts.mark(slot);
        if let Some(lean) = &mut self.lean { return lean.update(slot, record); }
        let Some((range, key)) = record else {
            if let Some(((lo, hi), _)) = self.records.remove(&slot) {
                self.intervals.remove(lo, hi, u64::from(slot));
            }
            return;
        };
        match self.records.entry(slot) {
            Entry::Occupied(mut current) => {
                let current = current.get_mut();
                if *current == (range, key) { return; }
                let (old_range, _) = *current;
                if old_range != range {
                    self.intervals.remove(old_range.0, old_range.1, u64::from(slot));
                    self.intervals.insert(range.0, range.1, u64::from(slot));
                }
                *current = (range, key);
            }
            Entry::Vacant(current) => {
                current.insert((range, key));
                let (lo, hi) = range;
                self.intervals.insert(lo, hi, u64::from(slot));
            }
        }
    }

    pub(super) fn key(&self, slot: u32) -> Option<[u32; 2]> {
        if let Some(lean) = &self.lean { return lean.key(slot); }
        self.records.get(&slot).map(|&(_, key)| key)
    }

    /// The guest range `(at, len)` slot `slot` was last encoded from.
    pub(super) fn range(&self, slot: u32) -> Option<(u64, u64)> {
        if let Some(lean) = &self.lean { return lean.range(slot).map(|(lo, hi)| (lo, hi - lo)); }
        self.records.get(&slot).map(|&((lo, hi), _)| (lo, hi - lo))
    }

    /// The raw `(lo, hi)` bounds slot `slot` was last encoded from (matching
    /// the tuple passed to [`Self::update`]).
    pub(super) fn bounds(&self, slot: u32) -> Option<(u64, u64)> {
        if let Some(lean) = &self.lean { return lean.range(slot); }
        self.records.get(&slot).map(|&(range, _)| range)
    }

    /// Replaces `slot`'s record key in place in O(1) without touching the
    /// interval index if `slot` already holds `range`. Returns `true` if updated.
    pub(super) fn replace_key(&mut self, slot: u32, range: (u64, u64), key: [u32; 2]) -> bool {
        self.facts.mark(slot);
        if let Some(lean) = &mut self.lean {
            return lean.replace_key_if_same_range(slot, range, key);
        }
        if let Some((old_range, old_key)) = self.records.get_mut(&slot) && *old_range == range {
            *old_key = key;
            return true;
        }
        false
    }

    /// The slots whose ranges overlap `[lo, hi)`.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn overlapping(&self, lo: u64, hi: u64) -> Vec<u32> {
        if let Some(lean) = &self.lean {
            let mut found = Vec::new();
            lean.overlapping(lo, hi, |slot| found.push(slot));
            return found;
        }
        let mut found = HashSet::new();
        self.intervals.overlapping(lo, hi, &mut found);
        found.into_iter().map(|slot| slot as u32).collect()
    }

    pub(super) fn affected(&self, changes: &[(u64, u64)]) -> Vec<(u32, [u32; 2])> {
        if let Some(lean) = &self.lean {
            let mut found = HashSet::new();
            for &(at, len) in changes {
                lean.overlapping(at, at.saturating_add(len), |slot| { found.insert(slot); });
            }
            return found.into_iter().filter_map(|slot| lean.key(slot).map(|key| (slot, key))).collect();
        }
        let mut found = HashSet::new();
        for &(at, len) in changes {
            self.intervals.overlapping(at, at.saturating_add(len), &mut found);
        }
        found.into_iter().filter_map(|slot| {
            let slot = slot as u32;
            self.records.get(&slot).map(|&(_, key)| (slot, key))
        }).collect()
    }
}

/// Split evicted guest wrappers into those a deferred remap range may still
/// name (kept out of retirement: descriptors over that range were not
/// rewritten yet) and those to retire now. `span` is a wrapper's guest range.
pub(super) fn retain_deferred<B>(buffers: Vec<B>, deferred: &[(u64, u64)], span: impl Fn(&B) -> Option<(u64, u64)>) -> (Vec<B>, Vec<B>) {
    if deferred.is_empty() { return (Vec::new(), buffers); }
    buffers.into_iter().partition(|buffer| {
        // A wrapper of unknown extent could be named anywhere.
        span(buffer).is_none_or(|range| deferred.iter().any(|&d| ranges_overlap(range, d)))
    })
}

/// Add `more` remapped ranges to `pending`, kept coalesced: contended
/// slots and repeated reports of the same pages never grow it.
pub(super) fn merge_remaps(pending: &mut Vec<(u64, u64)>, more: impl IntoIterator<Item = (u64, u64)>) {
    let before = pending.len();
    pending.extend(more);
    if pending.len() != before {
        *pending = coalesce_remaps(std::mem::take(pending));
    }
}

/// Both removal and replacement can report the same pages. Merge changes
/// before querying the wrapper cache and the descriptor interval indexes.
pub(super) fn coalesce_remaps(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (at, len) in ranges {
        if len == 0 { continue; }
        if let Some((start, size)) = merged.last_mut()
            && at <= start.saturating_add(*size)
        {
            *size = (*size).max(at.saturating_add(len).saturating_sub(*start));
        } else {
            merged.push((at, len));
        }
    }
    merged
}

/// A guest range the runtime remapped or released: `(at, len, seq)`, where
/// `seq` orders it against the textures made from that memory
/// ([`TextureMap::evict_remapped_restorable`]).
pub(crate) type TextureRemap = (u64, u64, u64);

/// Queues a remapped range for the texture pass. xmem reports one view per
/// page, so a range that continues the last one extends it; the queue is
/// coalesced when due (`metal_remap_queue`: past 1024 entries, or
/// amortized with `VICTORY_REMAP_QUEUE`).
pub(crate) fn queue_texture_remap(queue: &mut super::metal_remap_queue::RemapQueue<TextureRemap>, at: u64, len: u64, seq: u64) {
    if len == 0 { return; }
    let add = move |queue: &mut Vec<TextureRemap>| match queue.last_mut() {
        Some((start, size, last)) if start.saturating_add(*size) == at => {
            *size += len;
            *last = (*last).max(seq);
        }
        _ => queue.push((at, len, seq)),
    };
    queue.push(crate::free_run::xmem::Queue::Texture, super::metal_remap_queue::mode(), add, coalesce_texture_remaps);
}

/// Overlapping and adjacent ranges merged; a merged range keeps the newest
/// sequence, so it evicts at least what each of its parts would.
pub(crate) fn coalesce_texture_remaps(mut ranges: Vec<TextureRemap>) -> Vec<TextureRemap> {
    ranges.sort_unstable();
    let mut merged: Vec<TextureRemap> = Vec::new();
    for (at, len, seq) in ranges {
        if len == 0 { continue; }
        if let Some((start, size, newest)) = merged.last_mut()
            && at <= start.saturating_add(*size)
        {
            *size = (*size).max(at.saturating_add(len).saturating_sub(*start));
            *newest = (*newest).max(seq);
        } else {
            merged.push((at, len, seq));
        }
    }
    merged
}

// Texture allocation identity and upload availability share a bucket.
const TEXTURE_BUCKETS: usize = 4096;
static TEXTURE_GENS: [std::sync::atomic::AtomicU64; TEXTURE_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(1) }; TEXTURE_BUCKETS];

pub(crate) fn texture_bucket(key: usize) -> usize {
    (key ^ (key >> 12) ^ (key >> 24)) >> 4 & (TEXTURE_BUCKETS - 1)
}

pub(crate) fn texture_epoch(bucket: usize) -> u64 {
    TEXTURE_GENS[bucket].load(std::sync::atomic::Ordering::Acquire)
}

pub(crate) fn texture_changed(key: usize) {
    TEXTURE_GENS[texture_bucket(key)].fetch_add(1, std::sync::atomic::Ordering::Release);
    if super::metal_pending_offlock_v2::is_enabled_or_shadow() {
        super::metal_pending_offlock_v2::bump_texture_gen(key);
    }
}

/// Title textures by resource object (`None`: could not be made). The ones
/// filled from title memory the title can remap are also indexed by that
/// memory `[lo, hi)`, with the remap sequence read before they were made:
/// a later remap there makes them obsolete.
///
/// A placed texture's resource is kept for the run (`resource::texture_at`),
/// so without this its Metal texture stayed for the run too: every texture
/// streamed into a place left the one before it allocated (run 140f:
/// 29,190 to 49,093 textures, none retired).
pub(crate) struct TextureMap<V> {
    textures: HashMap<usize, Option<V>>,
    ranges: HashMap<usize, (u64, u64, u64)>,
    aliases: HashMap<usize, usize>,
    index: IntervalIndex,
}

impl<V> Default for TextureMap<V> {
    fn default() -> Self {
        Self { textures: HashMap::new(), ranges: HashMap::new(), aliases: HashMap::new(), index: IntervalIndex::default() }
    }
}

impl<V> TextureMap<V> {
    pub(crate) fn len(&self) -> usize {
        self.textures.len()
    }

    /// Textures a remap can evict.
    pub(crate) fn indexed(&self) -> usize {
        self.ranges.len()
    }

    pub(crate) fn get(&self, key: &usize) -> Option<&Option<V>> {
        self.textures.get(key)
    }

    pub(crate) fn remap_seq(&self, key: &usize) -> Option<u64> {
        self.ranges.get(key).map(|&(_, _, seq)| seq)
    }

    /// Every cached texture (and failure), by resource object.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&usize, &Option<V>)> {
        self.textures.iter()
    }

    /// `range`: the title memory `[lo, hi)` the texture is filled from, if a
    /// remap there makes it obsolete; `seq`: the remap sequence read before
    /// it was made. A failure (`None`) is never indexed.
    #[cfg(test)]
    pub(crate) fn insert(&mut self, key: usize, value: Option<V>, range: Option<(u64, u64)>, seq: u64) -> Option<Option<V>> {
        self.insert_with_alias(key, value, range, seq, None)
    }

    pub(crate) fn insert_with_alias(&mut self, key: usize, value: Option<V>, range: Option<(u64, u64)>, seq: u64,
        alias: Option<usize>) -> Option<Option<V>> {
        self.unindex(key);
        if let Some(old) = self.aliases.remove(&key) { texture_changed(old); }
        if value.is_some() && let Some(alias) = alias {
            self.aliases.insert(key, alias);
            texture_changed(alias);
        }
        if value.is_some() && let Some((lo, hi)) = range.filter(|&(lo, hi)| lo < hi) {
            self.index.insert(lo, hi, key as u64);
            self.ranges.insert(key, (lo, hi, seq));
        }
        let old = self.textures.insert(key, value);
        texture_changed(key);
        old
    }

    /// Indexes `key` over `[lo, hi)` as well, keeping the remap sequence it
    /// was made with (`seq` if it was not indexed): a remap of either range
    /// takes it out. Returns that sequence.
    pub(crate) fn widen(&mut self, key: usize, lo: u64, hi: u64, seq: u64) -> u64 {
        let (lo, hi, made) = match self.ranges.get(&key) {
            Some(&(at, end, made)) => (at.min(lo), end.max(hi), made),
            None => (lo, hi, seq),
        };
        self.unindex(key);
        self.index.insert(lo, hi, key as u64);
        self.ranges.insert(key, (lo, hi, made));
        made
    }

    pub(crate) fn remove(&mut self, key: &usize) -> Option<Option<V>> {
        self.unindex(*key);
        let old = self.textures.remove(key);
        if old.is_some() { texture_changed(*key); }
        if let Some(alias) = self.aliases.remove(key) { texture_changed(alias); }
        old
    }

    fn unindex(&mut self, key: usize) {
        if let Some((lo, hi, _)) = self.ranges.remove(&key) {
            self.index.remove(lo, hi, key as u64);
        }
    }

    /// [`Self::evict_remapped_restorable`] as `(key, first address, texture)`.
    #[cfg(test)]
    pub(crate) fn evict_remapped(&mut self, remaps: &[TextureRemap]) -> Vec<(usize, u64, V)> {
        self.evict_remapped_restorable(remaps).into_iter().map(|(key, out)| (key, out.range.0, out.value)).collect()
    }

    /// Takes out each indexed texture made before a remap that overlaps it,
    /// by key, with what [`Self::restore`] needs to put it back as it was.
    /// The next use of the resource makes it again from what the memory
    /// shows now.
    pub(crate) fn evict_remapped_restorable(&mut self, remaps: &[TextureRemap]) -> Vec<(usize, Evicted<V>)> {
        let mut keys = HashSet::new();
        let mut found = HashSet::new();
        for &(at, len, seq) in remaps {
            found.clear();
            self.index.overlapping(at, at.saturating_add(len), &mut found);
            keys.extend(found.iter().map(|&key| key as usize).filter(|key| {
                self.ranges.get(key).is_some_and(|&(_, _, made)| made < seq)
            }));
        }
        let mut keys: Vec<_> = keys.into_iter().collect();
        keys.sort_unstable();
        keys.into_iter().filter_map(|key| {
            let range = *self.ranges.get(&key)?;
            let alias = self.aliases.get(&key).copied();
            let value = self.remove(&key).flatten()?;
            Some((key, Evicted { value, range, alias }))
        }).collect()
    }

    /// Puts back what [`Self::evict_remapped_restorable`] took out, indexed
    /// over the same memory with the remap sequence it was made with, so a
    /// later remap there takes it out again. Refused (the value comes back)
    /// if `key` has an entry again: something made it in the meantime.
    pub(crate) fn restore(&mut self, key: usize, evicted: Evicted<V>) -> Result<(), V> {
        if self.textures.contains_key(&key) {
            return Err(evicted.value);
        }
        let (lo, hi, seq) = evicted.range;
        self.insert_with_alias(key, Some(evicted.value), Some((lo, hi)), seq, evicted.alias);
        Ok(())
    }
}

/// One texture [`TextureMap::evict_remapped_restorable`] took out: its
/// indexed memory `(lo, hi, remap sequence made with)` and its alias.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Evicted<V> {
    pub(crate) value: V,
    pub(crate) range: (u64, u64, u64),
    pub(crate) alias: Option<usize>,
}

impl<V> std::ops::Index<&usize> for TextureMap<V> {
    type Output = Option<V>;

    fn index(&self, key: &usize) -> &Option<V> {
        &self.textures[key]
    }
}

/// Textures a remap took out of the cache, held until a submission encoded
/// after that boundary has been committed. Only then do they go to the
/// texture retirement (`retire_texture`), which seals them behind the newest
/// committed serial and releases them once the GPU has completed it: every
/// submission that could still name them is behind that fence.
pub(crate) struct RemapRetirement<T> {
    held: VecDeque<(u64, T)>,
}

impl<T> Default for RemapRetirement<T> {
    fn default() -> Self {
        Self { held: VecDeque::new() }
    }
}

impl<T> RemapRetirement<T> {
    /// `items` left the cache at a boundary where `latest` was the newest
    /// committed submission.
    pub(crate) fn hold(&mut self, latest: u64, items: impl IntoIterator<Item = T>) {
        self.held.extend(items.into_iter().map(|item| (latest, item)));
    }

    /// What was held at a boundary some submission has been committed after.
    pub(crate) fn release(&mut self, latest: u64) -> Vec<T> {
        let mut out = Vec::new();
        while self.held.front().is_some_and(|&(at, _)| at < latest) {
            out.push(self.held.pop_front().expect("a held texture").1);
        }
        out
    }

    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }
}

#[cfg(any(windows, test))]
pub(crate) fn admit(bytes: u64, limit: u64, system_limit: u64, mut allocated: impl FnMut() -> (u64, u64), reclaim: impl FnOnce()) -> bool {
    let (current, wrapped) = allocated();
    // Leave headroom for a normal allocation before retaining completed
    // textures. The safe reclamation boundary drains the cache first.
    #[cfg(windows)]
    let evict_reuse = {
        glue::set_reuse_pressure(!fits(bytes.saturating_add(reuse_limits(shape_reuse_enabled()).1), current, wrapped, limit, system_limit));
        glue::reuse_eviction_pending()
    };
    #[cfg(not(windows))]
    let evict_reuse = false;
    if fits(bytes, current, wrapped, limit, system_limit) && !evict_reuse {
        return true;
    }
    reclaim();
    let (current, wrapped) = allocated();
    fits(bytes, current, wrapped, limit, system_limit)
}

/// Retry an allocation refused by a ceiling once after releasing completed
/// reusable textures. One the breaker refused fails at once: no eviction.
pub(super) fn retry_after_reuse_eviction<T>(mut attempt: impl FnMut() -> Result<T, Refusal>, evict: impl FnOnce()) -> Result<T, Refusal> {
    match attempt() {
        Err(Refusal::Ceiling) => {
            evict();
            attempt()
        }
        done => done,
    }
}

/// Relieves VRAM pressure for an allocation that would pass the ceiling.
/// Completed retired textures are released only when no texture heap lock
/// is held, the submission ring is free and the
/// descriptor heaps are either lent by the caller (`held`) or free.
///
/// Lock order is `ring -> heaps -> texture_heaps`. A caller holding `heaps`
/// must not block on `ring`, and a caller holding `texture_heaps` must not
/// take either, so both are only tried. False: nothing retired was
/// released, and the next submission boundary has to.
pub(crate) fn relieve_pressure<H: ?Sized, R, G>(
    texture_heaps_locked: bool,
    held: Option<&mut H>,
    try_ring: impl FnOnce() -> Option<R>,
    try_heaps: impl FnOnce() -> Option<G>,
    reclaim: impl FnOnce(&mut H),
) -> bool
where
    G: std::ops::DerefMut,
    G::Target: AsMut<H>,
{
    if texture_heaps_locked {
        return false;
    }
    let Some(_ring) = try_ring() else { return false };
    match held {
        Some(heaps) => reclaim(heaps),
        None => {
            let Some(mut heaps) = try_heaps() else { return false };
            reclaim((*heaps).as_mut());
        }
    }
    true
}

/// A refused texture heap allocation: retry once after releasing the
/// completed reuse cache and relieving pressure. Both run between the
/// attempts, when the attempt no longer holds the texture heap lock.
pub(super) fn retry_after_pressure_relief<T>(
    attempt: impl FnMut() -> Result<T, Refusal>, evict_reuse: impl FnOnce(), relieve: impl FnOnce(),
) -> Result<T, Refusal> {
    retry_after_reuse_eviction(attempt, || {
        evict_reuse();
        relieve();
    })
}

#[cfg(windows)]
pub(crate) use glue::{Retired, due, pending, stats, waiting_fence};
#[cfg(windows)]
pub(super) use glue::{census_bytes, drain_reuse, retire_texture, reuse_heap_bytes, reuse_pressure, reuse_texture};

#[cfg(windows)]
mod glue {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use victory_metal::texture::Texture;
    use victory_metal::retire::{Retirement, Stats};
    use super::super::metal_texture_heap::HeapRef;
    use super::{ReuseCache, TextureReuseKey};

    /// What a released texture leaves to let go of.
    pub(crate) struct Retired {
        /// The texture and its depth UAV planes, retained here.
        pub(crate) allocations: Vec<Texture>,
        /// The texture's own `gpuResourceID` (0: never asked).
        pub(crate) id: u64,
        pub(in crate::backend) heap_ref: Option<HeapRef>,
        key: Option<TextureReuseKey>,
        bytes: u64,
        /// Let go of by the refresh queues' prune: an emptied heap is counted there.
        pub(in crate::backend) pruned: bool,
    }

    /// A leaf lock: nothing else is taken while it is held (a texture may
    /// be released with any other lock held).
    static RETIRED: Mutex<Retirement<Retired>> = Mutex::new(Retirement::new());
    /// Items in [`RETIRED`], read without its lock.
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static REUSE: Mutex<ReuseCache<TextureReuseKey, Retired>> = Mutex::new(ReuseCache::new());
    static PRESSURE: AtomicBool = AtomicBool::new(false);
    static CACHED: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn set_reuse_pressure(pressure: bool) {
        PRESSURE.store(pressure, Ordering::Release);
    }

    /// The pressure the reuse cache's own paths read (`pool_completed`,
    /// `take_reused`, `pending`): the GPU budget's, or a hold of
    /// `VICTORY_METAL_HOST_PRESSURE_RELIEF` (`metal_host_relief`).
    fn cache_pressure() -> bool {
        super::super::metal_host_relief::with_hold(PRESSURE.load(Ordering::Acquire))
    }

    pub(in crate::backend) fn reuse_pressure() -> bool {
        PRESSURE.load(Ordering::Acquire)
    }

    /// `VICTORY_MEM_CENSUS`: the reuse cache's bytes and the retired bytes
    /// not released yet, each `None` while its lock is held (never waits).
    pub(in crate::backend) fn census_bytes() -> [Option<u64>; 2] {
        use super::super::metal_mem_census::try_with;
        [try_with(&REUSE, |reuse| reuse.bytes), try_with(&RETIRED, |retired| retired.pending_bytes())]
    }

    /// The reuse cache: entries, and the bytes its textures hold in texture heaps.
    pub(in crate::backend) fn reuse_heap_bytes() -> (usize, u64) {
        let reuse = REUSE.lock().unwrap_or_else(|e| e.into_inner());
        (reuse.len(), reuse.values().filter_map(|r| r.heap_ref.as_ref().map(HeapRef::size)).sum())
    }

    pub(super) fn reuse_eviction_pending() -> bool {
        reuse_pressure() && CACHED.load(Ordering::Acquire) != 0
    }

    /// These allocations have already completed and had their descriptors
    /// invalidated by due(). No submission or descriptor heap lock is needed
    /// to take them out of the cache.
    pub(in crate::backend) fn drain_reuse() -> Vec<Retired> {
        let mut reuse = REUSE.lock().unwrap_or_else(|e| e.into_inner());
        set_reuse_pressure(true);
        let done = reuse.evict_all();
        CACHED.store(0, Ordering::Release);
        done
    }

    pub(in crate::backend) fn reuse_texture(key: &TextureReuseKey) -> Option<(Texture, Option<HeapRef>, u64)> {
        if !super::shape_reuse_enabled() {
            return take_reused(key);
        }
        let found = take_reused(key);
        super::REUSE_COUNTERS.note(found.is_some(), key.shape.is_some());
        log_shape_reuse();
        found
    }

    fn take_reused(key: &TextureReuseKey) -> Option<(Texture, Option<HeapRef>, u64)> {
        if cache_pressure() { return None; }
        let mut reuse = REUSE.lock().unwrap_or_else(|e| e.into_inner());
        if cache_pressure() { return None; }
        let mut retired = reuse.take(key)?;
        CACHED.store(reuse.len(), Ordering::Release);
        drop(reuse);
        let texture = retired.allocations.pop().expect("cached texture root");
        Some((texture, retired.heap_ref.take(), retired.id))
    }

    /// The `[vm-tex-shape-reuse]` line, every 5 s of lookups.
    fn log_shape_reuse() {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let now_ms = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
        let Some([hits, misses, shape_hits]) = super::REUSE_COUNTERS.due(now_ms, 5_000) else { return };
        let (pool_len, pool_bytes) = {
            let reuse = REUSE.lock().unwrap_or_else(|e| e.into_inner());
            (reuse.len(), reuse.bytes)
        };
        tracing::info!("[vm-tex-shape-reuse] hits={hits} misses={misses} shape_hits={shape_hits} pool_len={pool_len} pool_mib={} pressure={} hold={}",
            pool_bytes >> 20, u8::from(reuse_pressure()), u8::from(super::super::metal_host_relief::holds()));
    }

    /// The allocations (about `bytes`) of a texture whose last
    /// hold went: no recording from now on names them.
    /// `pruned`: let go of by the refresh queues' prune (`metal_refresh_prune`).
    pub(in crate::backend) fn retire_texture(allocations: Vec<Texture>, id: u64, bytes: u64, heap_ref: Option<HeapRef>, key: Option<TextureReuseKey>,
        pruned: bool)
    {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        retired.retire(Retired { allocations, id, heap_ref, key, bytes, pruned }, bytes);
        PENDING.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether anything retired was not released yet.
    pub(crate) fn pending() -> bool {
        PENDING.load(Ordering::Acquire) != 0 || (cache_pressure() && CACHED.load(Ordering::Acquire) != 0)
    }

    /// With no submission being encoded and `latest` the newest committed:
    /// seals what was retired behind it and takes what submission
    /// `completed` freed.
    pub(crate) fn due(latest: u64, completed: u64, invalidate_cached: impl FnOnce(&[Retired])) -> Vec<Retired> {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        retired.seal(latest);
        let done = retired.take(completed);
        PENDING.fetch_sub(done.len(), Ordering::AcqRel);
        drop(retired);
        // Invalidate cached descriptors before allowing any allocation to
        // be reused. Do this outside the leaf cache lock.
        let (candidates, mut release) = super::reuse_candidates(done, |item| {
            let intake = super::reuse_intake(item.key.as_ref().is_some_and(TextureReuseKey::poolable), item.allocations.len());
            if intake == super::ReuseIntake::DepthPlanes {
                super::super::metal_frame_profile::count(super::super::metal_frame_profile::Counter::DepthUavReuseBlocked, 1);
            }
            intake.candidate()
        }, invalidate_cached);
        let limits = super::reuse_limits(super::shape_reuse_enabled());
        let drained = super::pool_completed(&REUSE, cache_pressure, candidates, &CACHED, |item| {
            let key = item.key.expect("placed reuse candidate");
            (key, item.bytes, key.shape.is_none())
        }, limits, &mut release);
        if drained != 0 {
            super::super::metal_host_relief::note_freed(super::super::metal_host_relief::Source::Reuse, || drained);
        }
        release
    }

    /// The serial the GPU must complete for everything sealed to go, and
    /// the bytes waiting (sealed or not).
    pub(crate) fn waiting_fence() -> Option<(u64, u64)> {
        let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        retired.last_fence().map(|fence| (fence, retired.pending_bytes()))
    }

    /// Counters, and what is not released yet (items, bytes).
    pub(crate) fn stats() -> (Stats, usize, u64) {
        let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        (retired.stats, retired.pending(), retired.pending_bytes())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shape_reuse_is_on_unset_empty_or_one() {
        use std::ffi::OsStr;
        assert!(super::parse_shape_reuse(None));
        for on in ["", "1", " 1 "] {
            assert!(super::parse_shape_reuse(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "OFF", "false", "2", "on", "shadow"] {
            assert!(!super::parse_shape_reuse(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn typed_view_refusals_count_every_one_and_warn_once() {
        let refusals = super::TypedRefusals::new();
        let warnings = std::cell::Cell::new(0);
        assert_eq!(refusals.counts(), [0, 0]);
        refusals.note(false, || warnings.set(warnings.get() + 1));
        refusals.note(true, || warnings.set(warnings.get() + 1));
        refusals.note(true, || warnings.set(warnings.get() + 1));
        assert_eq!(refusals.counts(), [3, 2], "all, and over pool buffers");
        assert_eq!(warnings.get(), 1, "one warning for the run");
    }

    /// The pool takes a poolable texture alone; with depth UAV planes it
    /// is released and counted as refused (`depth_uav_reuse_blocked`).
    #[test]
    fn reuse_intake_refuses_poolable_textures_with_depth_planes() {
        assert_eq!(super::reuse_intake(true, 1), super::ReuseIntake::Candidate);
        assert_eq!(super::reuse_intake(true, 2), super::ReuseIntake::DepthPlanes);
        assert_eq!(super::reuse_intake(true, 3), super::ReuseIntake::DepthPlanes);
        assert_eq!(super::reuse_intake(false, 1), super::ReuseIntake::Release);
        assert_eq!(super::reuse_intake(false, 3), super::ReuseIntake::Release);
        assert_eq!(super::reuse_intake(true, 0), super::ReuseIntake::Release);
        // Only a candidate enters the pool (the base's `poolable && len == 1`).
        for poolable in [false, true] {
            for allocations in 0..4 {
                assert_eq!(super::reuse_intake(poolable, allocations).candidate(), poolable && allocations == 1, "{poolable} {allocations}");
            }
        }
    }

    #[test]
    fn typed_views_are_counted_by_the_class_shaders_read() {
        use super::super::metal_map::format_props;
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let props = |format| format_props(format).unwrap();
        assert_eq!(super::typed_class(VIEW_INTEGER, props(42)), 0, "R32_UINT");
        assert_eq!(super::typed_class(VIEW_INTEGER | VIEW_SIGNED, props(59)), 1, "R16_SINT");
        assert_eq!(super::typed_class(0, props(41)), 2, "R32_FLOAT");
        assert_eq!(super::typed_class(0, props(61)), 2, "R8_UNORM");
        assert_eq!(super::typed_class(0, props(40)), 3, "D32_FLOAT");
        assert_eq!(super::typed_class(0, props(71)), 3, "BC1_UNORM");
    }

    #[test]
    fn a_retired_backlog_waits_past_its_limit_even_under_budget() {
        use super::{RetiredWait, retired_wait};
        let mib = 1 << 20;
        let limit = Some(1024 * mib);
        assert_eq!(retired_wait(63 * mib, limit, || true), None, "too little to stall for");
        assert_eq!(retired_wait(512 * mib, limit, || false), None);
        assert_eq!(retired_wait(512 * mib, limit, || true), Some(RetiredWait::Budget));
        assert_eq!(retired_wait(1024 * mib, limit, || false), Some(RetiredWait::Backlog));
        assert_eq!(retired_wait(1024 * mib, limit, || true), Some(RetiredWait::Budget));
        assert_eq!(retired_wait(8192 * mib, None, || false), None, "no limit: only the budget waits");
    }

    #[test]
    fn the_wait_limit_defaults_to_a_gib() {
        use super::retired_wait_limit;
        assert_eq!(retired_wait_limit(None), Some(1 << 30));
        assert_eq!(retired_wait_limit(Some(" 256 ")), Some(256 << 20));
        assert_eq!(retired_wait_limit(Some("0")), None);
        assert_eq!(retired_wait_limit(Some("lots")), Some(1 << 30));
    }

    #[test]
    fn deferred_remaps_keep_the_wrappers_their_slots_may_name() {
        use super::retain_deferred;
        let mib = 1 << 20;
        let buffers = vec![(0, Some((0, 2 * mib))), (1, Some((4 * mib, 2 * mib))), (2, None), (3, Some((8 * mib, mib)))];
        let span = |b: &(u32, Option<(u64, u64)>)| b.1;
        let (keep, retire) = retain_deferred(buffers.clone(), &[], span);
        assert!(keep.is_empty() && retire.len() == 4);
        let (keep, retire) = retain_deferred(buffers, &[(5 * mib, 4 * mib)], span);
        assert_eq!(keep.iter().map(|b| b.0).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(retire.iter().map(|b| b.0).collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn a_kept_contended_slot_is_retried_with_the_wrapper_it_names() {
        use super::{GuestSlots, retain_deferred};
        let mib = 1 << 20;
        // Slot 7 was encoded through a guest wrapper over [4, 6) MiB.
        let mut slots = GuestSlots::default();
        slots.update(7, Some(((4 * mib, 6 * mib), [1, 2])));
        slots.update(8, Some(((10 * mib, 11 * mib), [1, 3])));
        let range = slots.range(7).unwrap();
        assert_eq!(range, (4 * mib, 2 * mib));
        assert_eq!(slots.range(9), None);
        // Deferring that range finds the slot again on the next pass...
        assert_eq!(slots.affected(&[range]), vec![(7, [1, 2])]);
        // ...and keeps its old wrapper alive while its entry still names it.
        let evicted = vec![("old", Some((4 * mib, 2 * mib))), ("other", Some((10 * mib, mib)))];
        let (keep, retire) = retain_deferred(evicted, &[range], |b| b.1);
        assert_eq!(keep.iter().map(|b| b.0).collect::<Vec<_>>(), ["old"]);
        assert_eq!(retire.iter().map(|b| b.0).collect::<Vec<_>>(), ["other"]);
    }

    use std::collections::HashSet;
    use victory_metal::retire::Retirement;

    use super::{ViewCache, approx_bytes, TextureReuseKey, ReuseCache, REUSE_BYTES, REUSE_ENTRIES};
    const BASE: (usize, u64) = (REUSE_ENTRIES, REUSE_BYTES);

    #[test]
    fn adjacent_duplicate_remaps_are_coalesced() {
        assert_eq!(super::coalesce_remaps(vec![(0x20000, 0x10000), (0x10000, 0x10000), (0x10000, 0x10000),
            (0x80000, 0x10000), (0x90000, 0)]), [(0x10000, 0x20000), (0x80000, 0x10000)]);
    }

    #[test]
    fn guest_remap_dirties_only_overlapping_wrapper_slots() {
        let mut slots = super::GuestSlots::default();
        slots.update(1, Some(((0x10000, 0x30000), [10, 1])));
        slots.update(2, Some(((0x10000, 0x30000), [20, 1])));
        slots.update(3, Some(((0x30000, 0x40000), [30, 1])));
        slots.update(4, None);
        let mut dirty = slots.affected(&[(0x20000, 0x10000), (0x20000, 1)]);
        dirty.sort_unstable();
        assert_eq!(dirty, [(1, [10, 1]), (2, [20, 1])]);
        slots.update(1, Some(((0x10000, 0x30000), [11, 2])));
        let mut dirty = slots.affected(&[(0x20000, 0x10000)]);
        dirty.sort_unstable();
        assert_eq!(dirty, [(1, [11, 2]), (2, [20, 1])]);
        slots.update(1, None);
        slots.update(2, Some(((0x50000, 0x60000), [20, 2])));
        assert!(slots.affected(&[(0x20000, 0x10000)]).is_empty());
        assert_eq!(slots.affected(&[(0x50000, 1)]), [(2, [20, 2])]);
    }

    #[test]
    fn placed_reuse_requires_exact_key_and_completed_serial() {
        let key = TextureReuseKey { address: 0x10000, dimension: 3, width: 512, height: 256,
            layers: 1, mips: 8, format: 28, samples: 1, flags: 0, format_views: false, alloc_first_mip: 0, shape: None };
        let mut retired = Retirement::new();
        let mut cache = ReuseCache::new();
        let mut evicted = Vec::new();
        retired.retire((key, 42), 4096);
        retired.seal(7);
        for (key, texture) in retired.take(6) { cache.insert(key, texture, 4096, BASE, true, &mut evicted); }
        assert_eq!(cache.take(&key), None);
        for (key, texture) in retired.take(7) { cache.insert(key, texture, 4096, BASE, true, &mut evicted); }
        for different in [TextureReuseKey { address: 0x20000, ..key }, TextureReuseKey { dimension: 4, ..key },
            TextureReuseKey { width: 256, ..key }, TextureReuseKey { height: 512, ..key },
            TextureReuseKey { layers: 2, ..key }, TextureReuseKey { mips: 1, ..key },
            TextureReuseKey { format: 29, ..key }, TextureReuseKey { samples: 2, ..key }, TextureReuseKey { flags: 4, ..key },
            TextureReuseKey { format_views: true, ..key }, TextureReuseKey { alloc_first_mip: 2, ..key }] {
            assert_eq!(cache.take(&different), None);
        }
        assert_eq!(cache.take(&key), Some(42));
        assert_eq!(cache.take(&key), None);
        assert!(evicted.is_empty());
    }

    #[test]
    fn placed_reuse_evicts_oldest_under_bounds_and_all_under_pressure() {
        let mut cache = ReuseCache::new();
        let mut evicted = Vec::new();
        cache.insert(1, 10, REUSE_BYTES / 2, BASE, true, &mut evicted);
        cache.insert(2, 20, REUSE_BYTES / 2, BASE, true, &mut evicted);
        cache.insert(3, 30, 1, BASE, true, &mut evicted);
        assert_eq!(evicted, [10]);
        assert_eq!(cache.take(&1), None);
        let allocated = std::cell::Cell::new(REUSE_BYTES);
        assert!(super::admit(REUSE_BYTES / 2, REUSE_BYTES, REUSE_BYTES,
            || (allocated.get(), 0), || {
                assert_eq!(cache.evict_all(), [20, 30]);
                allocated.set(0);
            }));
        assert_eq!(cache.bytes, 0);
        assert_eq!(cache.take(&2), None);
        evicted.clear();
        for i in 0..=REUSE_ENTRIES { cache.insert(i, i, 1, BASE, true, &mut evicted); }
        assert_eq!(evicted, [0]);
        assert_eq!(cache.len(), REUSE_ENTRIES);
    }

    #[test]
    fn refused_allocation_retries_after_draining_completed_cache_once() {
        use std::cell::{Cell, RefCell};
        let cache = RefCell::new(ReuseCache::new());
        cache.borrow_mut().insert(1, 10, 64, BASE, true, &mut Vec::new());
        let attempts = Cell::new(0);
        let attempt = || {
            attempts.set(attempts.get() + 1);
            if cache.borrow().bytes == 0 { Ok(42) } else { Err(super::Refusal::Ceiling) }
        };
        assert_eq!(super::retry_after_reuse_eviction(attempt, || {
            assert_eq!(cache.borrow_mut().evict_all(), [10]);
        }), Ok(42));
        assert_eq!(attempts.get(), 2);

        assert_eq!(super::retry_after_reuse_eviction(|| Ok(7), || panic!("unnecessary eviction")), Ok(7));
        attempts.set(0);
        assert_eq!(super::retry_after_reuse_eviction(|| {
            attempts.set(attempts.get() + 1);
            Err::<(), _>(super::Refusal::Ceiling)
        }, || {}), Err(super::Refusal::Ceiling));
        assert_eq!(attempts.get(), 2);
    }

    /// The breaker's refusal neither evicts the reuse cache nor relieves
    /// pressure (`relieve_allocation_pressure` waits for the GPU), and is
    /// not retried.
    #[test]
    fn a_breaker_refusal_skips_eviction_and_relief() {
        use std::cell::Cell;
        let attempts = Cell::new(0);
        let attempt = || {
            attempts.set(attempts.get() + 1);
            Err::<(), _>(super::Refusal::Breaker)
        };
        assert_eq!(super::retry_after_reuse_eviction(attempt, || panic!("evicted under the breaker")), Err(super::Refusal::Breaker));
        assert_eq!(attempts.get(), 1);
        assert_eq!(super::retry_after_pressure_relief(attempt, || panic!("evicted under the breaker"),
            || panic!("waited for the GPU under the breaker")), Err(super::Refusal::Breaker));
        assert_eq!(attempts.get(), 2);
        // A ceiling refusal still evicts and relieves, then tries again.
        let (evicted, relieved) = (Cell::new(false), Cell::new(false));
        attempts.set(0);
        assert_eq!(super::retry_after_pressure_relief(|| {
            attempts.set(attempts.get() + 1);
            if relieved.get() { Ok(9) } else { Err(super::Refusal::Ceiling) }
        }, || evicted.set(true), || relieved.set(true)), Ok(9));
        assert_eq!((attempts.get(), evicted.get(), relieved.get()), (2, true, true));
    }

    #[test]
    fn pressure_reclaims_only_when_the_lock_order_allows_it() {
        use std::cell::Cell;
        use std::sync::Mutex;
        let ring = Mutex::new(());
        let heaps = Mutex::new(Vec::<u32>::new());
        for (texture_heaps_locked, ring_busy) in [(false, false), (true, false), (false, true)] {
            let reclaims = Cell::new(0);
            let busy = ring_busy.then(|| ring.lock().unwrap());
            let released = super::relieve_pressure(texture_heaps_locked, None::<&mut Vec<u32>>,
                || ring.try_lock().ok(), || heaps.try_lock().ok(), |_| reclaims.set(reclaims.get() + 1));
            drop(busy);
            let deferred = texture_heaps_locked || ring_busy;
            assert_eq!(released, !deferred);
            assert_eq!(reclaims.get(), u32::from(!deferred));
        }
    }

    #[test]
    fn admission_with_heaps_already_locked_reclaims_instead_of_skipping() {
        use std::cell::Cell;
        use std::sync::Mutex;
        let ring = Mutex::new(());
        let heaps = Mutex::new(vec![1u32, 2, 3]);
        // `sync_heap` holds the descriptor heaps while it makes textures.
        let mut held = heaps.lock().unwrap();
        assert!(heaps.try_lock().is_err(), "a second lock cannot be taken: reclaim used to be skipped");
        let allocated = Cell::new(18_710u64 << 20);
        let limit = 14_336u64 << 20;
        let reclaims = Cell::new(0);
        let admitted = super::admit(64 << 20, limit, u64::MAX, || (allocated.get(), 0), || {
            assert!(super::relieve_pressure(false, Some(&mut *held), || ring.try_lock().ok(), || heaps.try_lock().ok(), |views: &mut Vec<u32>| {
                // Descriptor entries naming released textures are dropped
                // through the lent views; the textures are released.
                views.retain(|&id| id != 2);
                reclaims.set(reclaims.get() + 1);
                allocated.set(8 << 30);
            }));
        });
        assert!(admitted);
        assert_eq!(reclaims.get(), 1);
        assert_eq!(*held, [1, 3]);
        drop(held);

        // Without a lent lock, a free one is taken for reclaim.
        assert!(super::relieve_pressure(false, None, || ring.try_lock().ok(), || heaps.try_lock().ok(), |views: &mut Vec<u32>| views.clear()));
        assert!(heaps.lock().unwrap().is_empty());
        // Another thread's heaps lock is never waited for.
        let other = heaps.lock().unwrap();
        assert!(!super::relieve_pressure(false, None, || ring.try_lock().ok(), || heaps.try_lock().ok(), |_: &mut Vec<u32>| panic!("heaps are locked")));
        drop(other);
    }

    #[test]
    fn refused_heap_allocation_relieves_pressure_after_texture_heaps_unlock() {
        use std::cell::Cell;
        use std::sync::Mutex;
        let ring = Mutex::new(());
        let texture_heaps = Mutex::new(());
        let mut held_heaps = vec![5u32];
        let limit = 14_336u64 << 20;
        let allocated = Cell::new(18_311u64 << 20);
        let attempts = Cell::new(0);
        let reclaims = Cell::new(0);
        let allocation = super::retry_after_pressure_relief(|| {
            attempts.set(attempts.get() + 1);
            let _texture_heaps = texture_heaps.lock().unwrap();
            // A 256 MiB heap bucket admitted under the texture heap lock:
            // neither ring nor heaps is tried.
            let admitted = super::admit(256 << 20, limit, u64::MAX, || (allocated.get(), 0), || {
                assert!(!super::relieve_pressure(true, None::<&mut Vec<u32>>,
                    || -> Option<()> { panic!("ring under texture_heaps") },
                    || -> Option<std::sync::MutexGuard<'_, Vec<u32>>> { panic!("heaps under texture_heaps") },
                    |_| unreachable!()));
            });
            if admitted { Ok("bucket") } else { Err(super::Refusal::Ceiling) }
        }, || assert!(texture_heaps.try_lock().is_ok(), "reuse eviction runs unlocked"), || {
            assert!(texture_heaps.try_lock().is_ok(), "pressure relief runs unlocked");
            assert!(super::relieve_pressure(false, Some(&mut held_heaps),
                || ring.try_lock().ok(), || None::<std::sync::MutexGuard<'_, Vec<u32>>>, |views| {
                    views.clear();
                    reclaims.set(reclaims.get() + 1);
                    allocated.set(8 << 30);
                }));
        });
        assert_eq!(allocation, Ok("bucket"));
        assert_eq!(attempts.get(), 2);
        assert_eq!(reclaims.get(), 1);
        assert!(held_heaps.is_empty());
    }

    /// The linear `VecDeque` scan the per-key cache replaced: the reference
    /// for which entry a lookup, an insert or a full eviction picks.
    struct LinearReuse { entries: std::collections::VecDeque<(u8, u32, u64)>, bytes: u64 }

    impl LinearReuse {
        fn take(&mut self, key: u8) -> Option<u32> {
            let index = self.entries.iter().position(|(k, _, _)| *k == key)?;
            let (_, value, bytes) = self.entries.remove(index)?;
            self.bytes -= bytes;
            Some(value)
        }

        fn insert(&mut self, key: u8, value: u32, bytes: u64, (max_entries, max_bytes): (usize, u64), replace_equal: bool, evicted: &mut Vec<u32>) {
            if bytes > max_bytes { evicted.push(value); return; }
            if replace_equal && let Some(old) = self.take(key) { evicted.push(old); }
            while self.entries.len() >= max_entries || bytes > max_bytes.saturating_sub(self.bytes) {
                let (_, old, size) = self.entries.pop_front().expect("entries");
                self.bytes -= size;
                evicted.push(old);
            }
            self.entries.push_back((key, value, bytes));
            self.bytes += bytes;
        }
    }

    #[test]
    fn keyed_reuse_matches_the_linear_scan_and_keeps_its_bounds() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        for limits in [(8, 1 << 20), (64, 4096), (256, 1 << 16)] {
            let mut cache = ReuseCache::new();
            let mut linear = LinearReuse { entries: Default::default(), bytes: 0 };
            for value in 0..6_000u32 {
                let roll = next();
                let key = (roll % 23) as u8;
                match (roll >> 8) % 8 {
                    0..=3 => {
                        let (bytes, replace) = (1 + (roll >> 16) % 600, (roll >> 40) % 2 == 0);
                        let (mut got, mut want) = (Vec::new(), Vec::new());
                        cache.insert(key, value, bytes, limits, replace, &mut got);
                        linear.insert(key, value, bytes, limits, replace, &mut want);
                        assert_eq!(got, want, "insert {value} evicts the same entries");
                    }
                    4..=6 => assert_eq!(cache.take(&key), linear.take(key), "lookup {value} picks the same entry"),
                    _ if (roll >> 20) % 64 == 0 => {
                        assert_eq!(cache.evict_all(), linear.entries.drain(..).map(|e| e.1).collect::<Vec<_>>());
                        linear.bytes = 0;
                    }
                    _ => {}
                }
                assert_eq!((cache.len(), cache.bytes), (linear.entries.len(), linear.bytes));
                assert!(cache.len() <= limits.0 && cache.bytes <= limits.1);
                // No slot leaks: every slot is live or free, the slab no larger
                // than the most entries ever held at once.
                assert_eq!(cache.values().count(), cache.len());
                assert_eq!(cache.slots.len(), cache.len() + cache.free_slots());
                assert!(cache.slots.len() <= limits.0);
            }
        }
    }

    #[test]
    fn keyed_reuse_lookup_does_not_scan_other_keys() {
        // 1,023 shape entries under other keys, then the one sought: a lookup
        // touches only its key's queue.
        let mut cache = ReuseCache::new();
        let mut evicted = Vec::new();
        for i in 0..REUSE_ENTRIES - 1 { cache.insert(i + 1, i, 1, BASE, false, &mut evicted); }
        cache.insert(0, 4242, 1, BASE, false, &mut evicted);
        assert!(evicted.is_empty());
        assert_eq!(cache.by_key.get(&0).copied().map(|(first, last)| first == last), Some(true));
        assert_eq!(cache.take(&0), Some(4242));
        assert_eq!(cache.take(&0), None);
        cache.insert(REUSE_ENTRIES + 7, 7, 1, BASE, false, &mut evicted);
        cache.insert(REUSE_ENTRIES + 8, 8, 1, BASE, false, &mut evicted);
        assert_eq!(evicted, [0], "the cap evicts the oldest live entry, skipping the taken one");
        assert_eq!(cache.len(), REUSE_ENTRIES);
    }

    /// Same-shape churn (one shape key pooled side by side, `replace_equal`
    /// off): takes leave oldest first, the cap evicts the oldest live entry,
    /// and the slab reuses freed slots instead of growing, through many
    /// more inserts than the cap.
    /// Astra P2 (W12-135c): the slab and the key map are sized once, at
    /// the first insert, and through churn of takes, cap and byte evictions
    /// and inserts neither moves nor grows; the free list threads exactly
    /// the slots no entry holds.
    #[test]
    fn reuse_slab_reuses_free_slots_without_reallocating() {
        let limits = (32, 32 * 64);
        let mut cache = ReuseCache::new();
        let mut evicted = Vec::new();
        cache.insert(0u8, 0u32, 64, limits, false, &mut evicted);
        let (slab, slab_capacity, map_capacity) = (cache.slots.as_ptr(), cache.slots.capacity(), cache.by_key.capacity());
        assert!(slab_capacity >= limits.0 && map_capacity >= 2 * limits.0);
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for value in 1..50_000u32 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            let key = (state % 40) as u8;
            if state >> 32 & 1 == 0 {
                let _ = cache.take(&key);
            } else {
                // Up to the whole byte budget: some inserts evict many.
                cache.insert(key, value, 1 + (state >> 40) % (limits.1 / 2), limits, state >> 48 & 1 == 0, &mut evicted);
            }
            if value % 7 == 0 {
                let _ = cache.pop_oldest();
            }
            evicted.clear();
            assert_eq!((cache.slots.as_ptr(), cache.slots.capacity(), cache.by_key.capacity()), (slab, slab_capacity, map_capacity), "{value}");
            assert!(cache.slots.len() <= limits.0);
            assert_eq!(cache.slots.len(), cache.len() + cache.free_slots());
        }
    }

    /// Astra P2 (W12-135d): every key distinct, so each take, eviction and
    /// insert removes or adds a key-map entry and leaves a tombstone. The
    /// map, sized for twice the entry cap, rehashes in place when they
    /// fill it and never grows. std's `capacity()` is the entries plus the
    /// room left, which tombstones eat: it drops as they pile up, comes
    /// back to the first sizing at each in-place rehash, and would only
    /// pass it (to twice) if the table grew.
    #[test]
    fn key_map_tombstones_never_grow_the_map() {
        let limits = (REUSE_ENTRIES, u64::MAX);
        let mut cache = ReuseCache::new();
        let mut evicted = Vec::new();
        cache.insert(0u64, 0u32, 1, limits, false, &mut evicted);
        let map_capacity = cache.by_key.capacity();
        assert!(map_capacity >= 2 * limits.0);
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let (mut eaten, mut restored) = (false, 0);
        for value in 1..200_000u32 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            // A fresh key each insert: the oldest entries leave by the cap.
            cache.insert(u64::from(value), value, 1, limits, false, &mut evicted);
            if state & 3 == 0 {
                let _ = cache.pop_oldest();
            }
            evicted.clear();
            let capacity = cache.by_key.capacity();
            assert!(capacity <= map_capacity, "{value}: the key map grew to {capacity}");
            if capacity < map_capacity {
                eaten = true;
            } else if std::mem::take(&mut eaten) {
                restored += 1;
            }
            assert!(cache.by_key.len() <= limits.0);
        }
        assert!(restored > 0, "tombstones ate the map's room and it came back without growing");
    }

    /// `due`'s pooling (`pool_completed`) lets no value go while it holds
    /// the reuse lock: cap, byte and equal-key evictions, the refused, and
    /// a pressure drain all reach `release`, and are dropped past the lock.
    #[test]
    fn pooling_drops_evicted_values_outside_the_reuse_lock() {
        use std::sync::Mutex;
        static CACHE: Mutex<ReuseCache<u32, Probe>> = Mutex::new(ReuseCache::new());
        struct Probe(u32, u64);
        impl Drop for Probe {
            fn drop(&mut self) {
                assert!(CACHE.try_lock().is_ok(), "probe {} dropped under the reuse lock", self.0);
            }
        }
        static POOLED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let pooled = || POOLED.load(std::sync::atomic::Ordering::Acquire);
        let limits = (4, 1000);
        let entry = |p: &Probe| (p.0 % 3, p.1, p.0.is_multiple_of(2));
        for round in 0..20u32 {
            let candidates: Vec<_> = (0..5).map(|i| Probe(round * 5 + i, [100, 300, 1200, 50, 600][i as usize])).collect();
            let mut release = Vec::new();
            super::pool_completed(&CACHE, || false, candidates, &POOLED, entry, limits, &mut release);
            assert!(!release.is_empty(), "the cap, the budget and the 1200-byte probe each evict");
            assert_eq!(pooled(), CACHE.lock().unwrap().len());
            assert!(pooled() <= limits.0 && CACHE.lock().unwrap().bytes <= limits.1);
            drop(release);
        }
        let mut release = Vec::new();
        let before = pooled();
        let cached_bytes = CACHE.lock().unwrap().bytes;
        assert!(cached_bytes != 0);
        let drained = super::pool_completed(&CACHE, || true, vec![Probe(999, 1)], &POOLED, entry, limits, &mut release);
        assert_eq!(drained, cached_bytes, "a pressure drain gives the bytes the cache held (host relief counts them)");
        assert_eq!(pooled(), 0);
        assert_eq!(release.len(), before + 1);
        assert_eq!(CACHE.lock().unwrap().len(), 0);
        drop(release);
    }

    /// Astra P2 (W12-135d): a retirement poll with nothing completed and
    /// no pressure neither takes the reuse lock nor reserves room in
    /// `release` (it was reserving for every cached entry each poll).
    #[test]
    fn empty_poll_neither_locks_nor_reserves() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let cache = std::sync::Mutex::new(ReuseCache::<u8, u32>::new());
        let cached = AtomicUsize::new(1024);
        let held = cache.lock().unwrap();
        let mut release: Vec<u32> = Vec::new();
        // The lock is held: a poll that took it would deadlock here.
        super::pool_completed(&cache, || false, Vec::new(), &cached, |_| (0, 1, false), BASE, &mut release);
        assert_eq!(release.capacity(), 0);
        assert_eq!(cached.load(Ordering::Acquire), 1024, "nothing pooled, nothing published");
        drop(held);
    }

    /// Astra P2 (W12-135d): the pooled count is published under the reuse
    /// lock, so a take that empties the cache after the pooling lands last
    /// and the count reads 0, never the older, higher one.
    #[test]
    fn pooled_count_is_published_under_the_reuse_lock() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let cache = std::sync::Mutex::new(ReuseCache::<u8, u32>::new());
        let cached = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for round in 0..2_000u32 {
                let mut release = Vec::new();
                let taker = scope.spawn(|| {
                    // `take_reused`: take under the lock, publish under it.
                    let mut reuse = cache.lock().unwrap();
                    while reuse.take(&7).is_some() {}
                    cached.store(reuse.len(), Ordering::Release);
                });
                super::pool_completed(&cache, || false, vec![round, round + 1], &cached, |_| (7, 1, false), BASE, &mut release);
                taker.join().unwrap();
                assert_eq!(cached.load(Ordering::Acquire), cache.lock().unwrap().len(), "round {round}");
            }
        });
    }

    #[test]
    fn same_shape_churn_stays_fifo_on_a_fixed_slab() {
        let mut cache = ReuseCache::new();
        let mut evicted = Vec::new();
        let mut live = std::collections::VecDeque::new();
        let limits = (16, 1 << 20);
        for value in 0..200_000u32 {
            cache.insert(7u8, value, 64, limits, false, &mut evicted);
            live.push_back(value);
            if live.len() > limits.0 {
                assert_eq!(evicted.pop(), live.pop_front(), "the cap evicts the oldest");
            }
            if value % 3 == 0 {
                assert_eq!(cache.take(&7), live.pop_front(), "a take picks the oldest");
            }
            assert!(evicted.is_empty());
            assert_eq!(cache.len(), live.len());
            assert!(cache.slots.len() <= limits.0);
        }
        assert_eq!(cache.evict_all(), Vec::from(live));
        assert_eq!((cache.len(), cache.bytes, cache.head, cache.tail), (0, 0, None, None));
        assert!(cache.by_key.is_empty());
    }

    #[test]
    fn completed_reuse_eviction_does_not_claim_another_wait_at_same_serial() {
        let last = std::sync::atomic::AtomicU64::new(0);
        assert!(super::claim_reclaim(&last, 5));
        let mut cache = ReuseCache::new();
        cache.insert(1, 10, 64, BASE, true, &mut Vec::new());
        super::reclaim_pressure(&last, 5, |_| panic!("completed reuse must not wait again"), || {
            assert_eq!(cache.evict_all(), [10]);
        });
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn an_allocation_s_views_go_with_it_and_no_other_s() {
        let mut views = ViewCache::default();
        views.insert(0xA, ("rgba8", 0), 101);
        views.insert(0xA, ("r32", 0), 102);
        views.insert(0xB, ("rgba8", 0), 201);
        assert_eq!(views.len(), 3);
        assert_eq!(views.get(0xA, &("r32", 0)), Some(&102));
        // The same view arguments of another texture are another view.
        assert_eq!(views.get(0xB, &("rgba8", 0)), Some(&201));
        let mut gone = views.take(0xA);
        gone.sort_unstable();
        assert_eq!(gone, vec![101, 102]);
        assert_eq!(views.len(), 1);
        assert_eq!(views.get(0xA, &("rgba8", 0)), None);
        assert_eq!(views.get(0xB, &("rgba8", 0)), Some(&201));
        assert!(views.take(0xA).is_empty());
        assert_eq!(views.len(), 1);
    }

    #[test]
    fn a_view_cached_twice_under_one_key_counts_once() {
        let mut views = ViewCache::default();
        views.insert(1, 7u32, 'a');
        views.insert(1, 7u32, 'b');
        assert_eq!(views.len(), 1);
        assert_eq!(views.take(1), vec!['b']);
        assert_eq!(views.len(), 0);
    }

    /// The order `MetalBackend::reclaim_retired` keeps, with a texture's
    /// views (cached under it) and its residency, simulated: nothing a
    /// submission up to the seal may name leaves before that submission
    /// completes, and everything goes once it has.
    #[test]
    fn a_released_texture_leaves_residency_only_after_the_submissions_that_may_name_it() {
        let mut resident: std::collections::BTreeSet<u64> = [0xA, 0xB].into();
        let mut views = ViewCache::default();
        views.insert(0xA, 1u8, 0xA1u64);
        views.insert(0xA, 2u8, 0xA2u64);
        let mut retired = Retirement::new();
        let (mut latest, mut completed) = (10u64, 8u64);
        // Released while submissions 9 and 10 are in flight, and 11 records.
        retired.retire(0xAu64, 4 << 20);
        let mut reclaim = |retired: &mut Retirement<u64>, latest, completed| {
            retired.seal(latest);
            for texture in retired.take(completed) {
                let removed_views = views.take(texture);
                assert_eq!(removed_views.len(), 2);
                resident.remove(&texture);
            }
            (resident.clone(), views.len())
        };
        // Submission 11 starts: retired before it, so sealed behind 10.
        assert_eq!(reclaim(&mut retired, latest, completed), ([0xA, 0xB].into(), 2));
        latest += 1;
        completed += 1; // 9 done
        assert_eq!(reclaim(&mut retired, latest, completed), ([0xA, 0xB].into(), 2), "10 may still name it");
        completed += 1; // 10 done
        let left = reclaim(&mut retired, latest, completed);
        assert_eq!(left, ([0xB].into(), 0), "the root left residency and both derived views left the cache");
        assert_eq!(retired.pending(), 0);
    }

    #[test]
    fn admission_only_reclaims_under_pressure_and_rechecks_actual_bytes() {
        use std::cell::Cell;
        let allocated = Cell::new(60);
        let limit = 100;
        assert!(super::admit(40, limit, u64::MAX, || (allocated.get(), 0), || panic!("unnecessary reclaim")));
        assert!(super::admit(50, limit, u64::MAX, || (allocated.get(), 0), || allocated.set(50)));
        let reclaimed = Cell::new(false);
        assert!(!super::admit(60, limit, u64::MAX, || (allocated.get(), 0), || reclaimed.set(true)));
        assert!(reclaimed.get());
        assert!(!super::admit(u64::MAX, u64::MAX, u64::MAX, || (1, 0), || {}));
    }

    #[test]
    fn effective_budget_excludes_wrappers_but_system_limit_does_not() {
        assert!(super::fits(20, 100, 80, 40, 120));
        assert!(!super::fits(21, 100, 80, 40, 120));
        assert!(!super::fits(20, 100, 80, 40, 119));
        assert!(super::fits(10, 5, 100, 10, 15));
    }

    #[test]
    fn residency_ceiling_counts_all_wrapped_bytes() {
        let total = victory_metal::retire::Budget::total_limit_bytes(28_753 << 20);
        let allocated = total - (1 << 30);
        let wrapped = allocated - (16 << 30) + (1 << 30);
        assert!(super::fits(1 << 30, allocated, wrapped, 16 << 30, total));
        assert!(!super::fits((1 << 30) + 1, allocated, wrapped + (1 << 30), 16 << 30, total));
        assert!(!super::fits(1 << 30, allocated, wrapped - 1, 16 << 30, total));
    }

    #[test]
    fn wrappers_at_their_share_leave_textures_the_nonwrapped_limit() {
        use victory_metal::retire::{Budget, Ceiling};
        const MIB: u64 = 1 << 20;
        let recommended = 28_753 * MIB;
        let (total, hard) = (Budget::total_limit_bytes(recommended), Budget::parse(None).hard_limit_bytes(recommended));
        let ceiling = Ceiling::new(total, hard, 7 << 30);
        // Run 140f, count 4096: 7 077 MiB wrapped, 15 350 MiB non-wrapped.
        // With the old 7 GiB share the total refused a heap the non-wrapped
        // limit had room for.
        let (wrapped, nonwrapped) = (7_077 * MIB, 15_350 * MIB);
        assert!(!super::fits(256 * MIB, nonwrapped + wrapped, wrapped, hard, total));
        // Wrappers held to their share of the one ceiling: it fits.
        let share = ceiling.wrapped_limit(nonwrapped);
        assert!(share < wrapped);
        assert!(super::fits(256 * MIB, nonwrapped + share, share, hard, total));
        // Up to the non-wrapped limit, whatever wrappers hold of their share.
        for nonwrapped in (0..=hard - 256 * MIB).step_by((128 * MIB) as usize) {
            let share = ceiling.wrapped_limit(nonwrapped);
            assert!(super::fits(256 * MIB, nonwrapped + share, share, hard, total), "denied at nonwrapped {}", nonwrapped / MIB);
        }
        // Past it, the non-wrapped limit refuses, not wrappers.
        assert!(!super::fits(256 * MIB, hard, 0, hard, total));
        assert_eq!(super::texture_pressure_excess(256 * MIB, hard + ceiling.wrapped_floor(), ceiling.wrapped_floor(), hard, total), 0);
    }

    #[test]
    fn textures_are_admitted_under_the_host_envelope_and_denied_while_the_breaker_is_latched() {
        use victory_metal::retire::{Budget, PinBudget, PinLimit};
        const MIB: u64 = 1 << 20;
        let recommended = 28_753 * MIB;
        let (total, hard) = (Budget::total_limit_bytes(recommended), Budget::parse(None).hard_limit_bytes(recommended));
        let roomy = PinBudget { bytes: total, limit: PinLimit::Ceiling };
        assert_eq!(super::texture_total_limit(total, roomy, false), Ok(total));
        assert_eq!(super::texture_total_limit(total, PinBudget { bytes: u64::MAX, limit: PinLimit::Gpu }, false), Ok(total));
        // Run 2d0fabe1 near its wedge: the wired envelope at 15 150 MiB,
        // 13 015 MiB non-wrapped and 6 763 MiB wrapped. A 256 MiB heap the
        // static ceiling would have let in is refused, and the excess asks
        // wrappers to go.
        let wired = PinBudget { bytes: 15_150 * MIB, limit: PinLimit::Wired };
        let limit = super::texture_total_limit(total, wired, false).unwrap();
        let (nonwrapped, wrapped) = (13_015 * MIB, 6_763 * MIB);
        assert!(super::fits(256 * MIB, nonwrapped + wrapped, wrapped, hard, total));
        assert!(!super::fits(256 * MIB, nonwrapped + wrapped, wrapped, hard, limit));
        assert_eq!(super::texture_pressure_excess(256 * MIB, nonwrapped + wrapped, wrapped, hard, limit),
            nonwrapped + wrapped + 256 * MIB - 15_150 * MIB);
        // A slow commit latched the breaker: no limit to admit under at all.
        assert_eq!(super::texture_total_limit(total, roomy, true), Err(super::Refusal::Breaker));
    }

    #[test]
    fn admission_reclaims_repeatedly_at_same_serial() {
        use std::cell::Cell;
        let last = std::sync::atomic::AtomicU64::new(0);
        let waits = Cell::new(0);
        let mut retired = Retirement::new();
        let mut reclaimed = Vec::new();
        for (resource, serial) in [5, 5, 5, 6, 6].into_iter().enumerate() {
            retired.retire(resource, 1);
            super::reclaim_pressure(&last, serial, |_| waits.set(waits.get() + 1), || {
                retired.seal(serial);
                reclaimed.extend(retired.take(serial));
            });
            assert_eq!(retired.pending(), 0);
        }
        assert_eq!(waits.get(), 2);
        assert_eq!(reclaimed, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn encoded_submission_over_the_ceiling_requests_pressure_without_refusing() {
        use std::cell::Cell;
        let seen = std::sync::atomic::AtomicU64::new(0);
        let requested = Cell::new(0);
        assert_eq!(super::note_commit_residency(100, 100, &seen, |_| panic!("under the ceiling")), None);
        let warnings: Vec<_> = (0..5).map(|_| super::note_commit_residency(130, 100, &seen, |bytes| requested.set(bytes))).collect();
        assert_eq!(warnings, [Some(1), Some(2), None, Some(4), None]);
        assert_eq!(requested.get(), 30);
        // The caller has no refusal to act on: the encoded buffer always commits.
        let mut committed = Vec::new();
        for serial in 0..3 {
            super::note_commit_residency(u64::MAX, 0, &seen, |_| {});
            committed.push(serial);
        }
        assert_eq!(committed, [0, 1, 2]);
    }

    #[test]
    fn boundary_without_excess_or_evictable_wrappers_never_drains() {
        use super::{BoundaryReclaim, ReclaimPass};
        use std::cell::{Cell, RefCell};
        let cleared = Cell::new(false);
        assert_eq!(super::reclaim_at_boundary(0, |_| panic!("reclaimed"), || panic!("measured"), || panic!("queried"), || panic!("cleared"), || panic!("drained")),
            BoundaryReclaim::Clear);
        // Over the wrapped budget only: aged eviction, never a drain.
        assert_eq!(super::reclaim_at_boundary(64 << 20, |pass| { assert_eq!(pass, ReclaimPass::Aged); true }, || false,
            || panic!("queried"), || panic!("cleared"), || panic!("drained under the total ceiling")), BoundaryReclaim::Reclaimed);
        assert_eq!(super::reclaim_at_boundary(64 << 20, |_| false, || false,
            || panic!("queried"), || panic!("cleared"), || panic!("drained for the wrapped budget")), BoundaryReclaim::Deferred);
        // Still at the total ceiling, nothing a drain could free: no drain.
        assert_eq!(super::reclaim_at_boundary(64 << 20, |_| false, || true, || false, || cleared.set(true), || panic!("drained with nothing to evict")),
            BoundaryReclaim::NothingEvictable);
        assert!(cleared.get());
        // The emergency backstop: drain once, then evict what completed.
        let passes = RefCell::new(Vec::new());
        assert_eq!(super::reclaim_at_boundary(64 << 20, |pass| { passes.borrow_mut().push(pass); false }, || true, || true,
            || panic!("cleared"), || true), BoundaryReclaim::Drained);
        assert_eq!(*passes.borrow(), [ReclaimPass::Aged, ReclaimPass::Drained]);
        passes.borrow_mut().clear();
        // Another thread claimed this serial's drain: no second eviction.
        assert_eq!(super::reclaim_at_boundary(64 << 20, |pass| { passes.borrow_mut().push(pass); false }, || true, || true,
            || panic!("cleared"), || false), BoundaryReclaim::Drained);
        assert_eq!(*passes.borrow(), [ReclaimPass::Aged]);
    }

    #[test]
    fn retired_bytes_count_as_released_for_the_emergency_drain() {
        use super::over_total_after_release;
        const MIB: u64 = 1 << 20;
        let limit = 23_040 * MIB;
        assert!(!over_total_after_release(limit - 1, 0, limit));
        assert!(over_total_after_release(limit, 0, limit));
        assert!(!over_total_after_release(limit + 100 * MIB, 200 * MIB, limit), "already retired: freed behind the GPU");
        assert!(over_total_after_release(limit + 300 * MIB, 200 * MIB, limit));
    }

    #[test]
    fn texture_denials_by_the_nonwrapped_limit_never_evict_wrappers() {
        use super::texture_pressure_excess;
        const MIB: u64 = 1 << 20;
        let (nonwrapped, total) = (17_408 * MIB, 23_040 * MIB);
        // Under both ceilings: nothing to relieve.
        assert_eq!(texture_pressure_excess(64 * MIB, 16_000 * MIB, 4_000 * MIB, nonwrapped, total), 0);
        // Refused by the non-wrapped limit while under the total ceiling.
        assert_eq!(texture_pressure_excess(64 * MIB, 22_000 * MIB, 4_600 * MIB, nonwrapped, total), 0);
        // Refused by both: evicting wrappers cannot admit it either.
        assert_eq!(texture_pressure_excess(64 * MIB, 23_000 * MIB, 5_600 * MIB, nonwrapped, total), 0);
        // Refused by the total only: wrappers can make room.
        assert_eq!(texture_pressure_excess(64 * MIB, 23_000 * MIB, 7_000 * MIB, nonwrapped, total), 24 * MIB);
    }

    #[test]
    fn current_submission_heap_slots_are_never_evicted() {
        use super::{HeapUse, heap_slots_allow_eviction};
        let mut current = HeapUse::default();
        assert!(current.is_empty());
        current.add(7, Some(&[1, 2]));
        current.add(7, Some(&[5]));
        current.add(9, None);
        current.add(9, Some(&[3]));
        assert!(current.names_any(7, &[5, 40]));
        assert!(!current.names_any(7, &[3]));
        assert!(current.names_any(9, &[100]), "a heap read by any slot");
        assert!(!current.names_any(8, &[1]));
        // No heap references: evictable without waiting.
        assert!(heap_slots_allow_eviction(false, None, 7, &[]));
        // Referenced by a live heap slot: only with the GPU idle.
        assert!(!heap_slots_allow_eviction(false, Some(&current), 7, &[3]));
        assert!(heap_slots_allow_eviction(true, Some(&current), 7, &[3]));
        assert!(!heap_slots_allow_eviction(true, None, 7, &[3]), "recording-time eviction never nulls heap slots");
        // Named by the submission being encoded: never.
        assert!(!heap_slots_allow_eviction(true, Some(&current), 7, &[2]));
        assert!(!heap_slots_allow_eviction(true, Some(&current), 9, &[3]));
    }

    #[test]
    fn evictable_after_drain_skips_wrappers_the_current_submit_holds() {
        use super::{BoundaryReclaim, GuestSlots, HeapUse, ReclaimPass, reclaim_at_boundary, wrapper_evictable};
        const GRID: u64 = 2 << 20;
        // Wrappers by GPU range; `held` ones are also referenced by the
        // current submission's arguments (Buffer::has_other_references).
        struct Wrapper { range: (u64, u64), held: bool }
        let (heap, other_heap) = (7, 9);
        let mut slots = GuestSlots::default();
        slots.update(1, Some(((0, GRID), [1, 0])));
        slots.update(2, Some(((GRID, 2 * GRID), [2, 0])));
        let other = GuestSlots::default();
        let mut current = HeapUse::default();
        current.add(heap, Some(&[1, 2]));
        let wrappers = [Wrapper { range: (0, GRID), held: false }, Wrapper { range: (GRID, 2 * GRID), held: false },
            Wrapper { range: (2 * GRID, 3 * GRID), held: true }];
        // As Chunks::has_evictable with the Drained pass' predicate (idle).
        let has_evictable = |wrappers: &[Wrapper], current: &HeapUse| wrappers.iter().any(|w| !w.held
            && wrapper_evictable(true, Some(current), &[], w.range,
                [(heap, slots.overlapping(w.range.0, w.range.1)), (other_heap, other.overlapping(w.range.0, w.range.1))].into_iter()));
        // Every wrapper is named by the current submit's heap slots or held
        // by its arguments: nothing evictable, so the boundary never drains.
        assert!(!has_evictable(&wrappers, &current));
        let drained = std::cell::Cell::new(false);
        assert_eq!(reclaim_at_boundary(64 << 20, |pass| { assert_eq!(pass, ReclaimPass::Aged); false }, || true,
            || has_evictable(&wrappers, &current), || {}, || { drained.set(true); true }), BoundaryReclaim::NothingEvictable);
        assert!(!drained.get(), "a drain that evicts nothing must not stall the GPU");
        // A live slot the current submit does not name is nulled once idle.
        let mut fewer = HeapUse::default();
        fewer.add(heap, Some(&[1]));
        assert!(has_evictable(&wrappers, &fewer));
        // Recording time (not idle) never takes a wrapper a live slot names.
        assert!(!wrapper_evictable(false, Some(&fewer), &[], (GRID, 2 * GRID), [(heap, slots.overlapping(GRID, 2 * GRID))].into_iter()));
        // A heap read through any slot pins every wrapper it overlaps.
        let mut any = HeapUse::default();
        any.add(heap, None);
        assert!(!has_evictable(&wrappers, &any));
        // Typed views pin a wrapper until the GPU is idle.
        assert!(!wrapper_evictable(false, None, &[(GRID / 2, 64)], (0, GRID), std::iter::empty()));
        assert!(wrapper_evictable(false, None, &[(GRID, 64)], (0, GRID), std::iter::empty()));
    }

    #[test]
    fn pending_remaps_stay_coalesced() {
        use super::merge_remaps;
        let page = 0x10000;
        let mut pending = Vec::new();
        merge_remaps(&mut pending, []);
        assert!(pending.is_empty());
        // 17 000 contended slots over the same 400 ranges add nothing new.
        let ranges: Vec<_> = (0..400u64).map(|i| (i * 4 * page, page)).collect();
        merge_remaps(&mut pending, ranges.iter().copied());
        assert_eq!(pending.len(), 400);
        for _ in 0..17_000 / 400 {
            merge_remaps(&mut pending, ranges.iter().copied());
        }
        assert_eq!(pending.len(), 400);
        merge_remaps(&mut pending, [(page, page), (2 * page, 2 * page)]);
        assert_eq!(pending[0], (0, 5 * page));
        assert_eq!(pending.len(), 399);
    }

    #[test]
    fn unwrapped_reservation_does_not_drain_gpu() {
        assert!(super::drain_if_wrapped(false, false, || panic!("unwrapped release waited")));
        let waited = std::cell::Cell::new(false);
        assert!(super::drain_if_wrapped(true, false, || { waited.set(true); true }));
        assert!(waited.get());
        waited.set(false);
        assert!(super::drain_if_wrapped(false, true, || { waited.set(true); true }));
        assert!(waited.get());
        assert!(!super::drain_if_wrapped(true, false, || false), "a failed wait must refuse the free");
    }

    #[test]
    fn interval_index_finds_nested_and_disjoint_ranges() {
        use super::IntervalIndex;
        let mut index = IntervalIndex::default();
        for (lo, hi, id) in [(0, 100000, 1), (100, 200, 2), (200, 300, 3), (10000, 20000, 4)] {
            index.insert(lo, hi, id);
        }
        let mut found = HashSet::new();
        index.overlapping(199, 200, &mut found);
        assert_eq!(found, HashSet::from([1, 2]));
        index.remove(0, 100000, 1);
        found.clear();
        index.overlapping(200, 201, &mut found);
        assert_eq!(found, HashSet::from([3]));
    }

    #[test]
    fn forced_reclaim_is_claimed_once_per_serial() {
        let last = std::sync::atomic::AtomicU64::new(0);
        assert!(super::claim_reclaim(&last, 0));
        assert!(!super::claim_reclaim(&last, 0));
        assert!(super::claim_reclaim(&last, 1));
        assert!(!super::claim_reclaim(&last, 1));
        assert!(!super::claim_reclaim(&last, 0));
    }

    #[test]
    fn low_direct_backing_retires_its_typed_views_with_its_residency() {
        let mut typed = std::collections::HashMap::from([
            ((0x1000, 0x100, 1), "low allocation"),
            ((0x1080, 0x100, 2), "overlapping view"),
            ((0x4000, 0x100, 1), "other allocation"),
        ]);
        let mut resident = std::collections::BTreeSet::from([0x1000, 0x4000]);
        let mut retired = Retirement::new();
        let views = super::evict_typed(&mut typed, &[(0x1000, 0x1000)]);
        assert_eq!(views.len(), 2);
        assert_eq!(typed.len(), 1);
        retired.retire((0x1000, views), 0x1000);
        retired.seal(10);
        assert!(retired.take(9).is_empty());
        assert!(resident.contains(&0x1000));
        for (backing, views) in retired.take(10) {
            drop(views);
            resident.remove(&backing);
        }
        assert_eq!(resident, std::collections::BTreeSet::from([0x4000]));
    }

    #[test]
    fn alias_cleanup_waits_for_all_wrappers_to_leave() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        struct Alias(Arc<AtomicBool>);
        impl Drop for Alias {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        let unmapped = Arc::new(AtomicBool::new(false));
        let mut retired = Retirement::new();
        retired.retire(Alias(unmapped.clone()), 65536);
        retired.seal(8);
        assert!(retired.take(7).is_empty());
        assert!(!unmapped.load(Ordering::Acquire));
        drop(retired.take(8));
        assert!(unmapped.load(Ordering::Acquire));
    }

    #[test]
    fn texture_bytes_are_whole_blocks_and_a_third_more_with_mips() {
        // 1024x1024 RGBA8.
        assert_eq!(approx_bytes(1024, 1024, 1, 1, 1, Some((4, 1))), 4 << 20);
        assert_eq!(approx_bytes(1024, 1024, 1, 11, 1, Some((4, 1))), (4 << 20) + (4 << 20) / 3);
        // BC1 (8 bytes a 4x4 block), 6 cube faces, a partial block.
        assert_eq!(approx_bytes(10, 10, 6, 1, 1, Some((8, 4))), 3 * 3 * 6 * 8);
        // 4x MSAA, unknown format: 4 bytes a texel.
        assert_eq!(approx_bytes(256, 256, 1, 1, 4, None), 256 * 256 * 4 * 4);
        assert_eq!(approx_bytes(u64::MAX, u64::MAX, 2, 2, 8, None), u64::MAX);
    }
}

#[cfg(test)]
mod texture_remap_tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use victory_metal::retire::Retirement;

    use super::{RemapRetirement, TextureMap, coalesce_texture_remaps, queue_texture_remap};
    use super::super::metal_alias_slots::{AliasSlots, EncodedView, EncodedViews, invalidate_aliases, invalidate_ids};

    const PAGE: u64 = 0x1000;

    #[test]
    fn a_remap_evicts_the_textures_made_before_it_over_its_range() {
        let mut textures = TextureMap::default();
        // Two placed textures streamed into neighbouring places, a third elsewhere.
        textures.insert(1, Some("a"), Some((0x10000, 0x10000 + 4 * PAGE)), 0);
        textures.insert(2, Some("b"), Some((0x10000 + 4 * PAGE, 0x10000 + 8 * PAGE)), 0);
        textures.insert(3, Some("c"), Some((0x80000, 0x80000 + PAGE)), 0);
        assert_eq!((textures.len(), textures.indexed()), (3, 3));
        // One page in the middle of the first one is remapped.
        let evicted = textures.evict_remapped(&[(0x10000 + PAGE, PAGE, 1)]);
        assert_eq!(evicted, [(1, 0x10000, "a")]);
        assert!(textures.get(&1).is_none(), "the next use makes it again");
        assert_eq!(textures[&2], Some("b"));
        assert_eq!((textures.len(), textures.indexed()), (2, 2));
        // Gone from the index too: the same remap again finds nothing.
        assert!(textures.evict_remapped(&[(0x10000 + PAGE, PAGE, 2)]).is_empty());
        // A release covering both of the others' places takes both.
        let evicted = textures.evict_remapped(&[(0x10000, 8 * PAGE, 3), (0x80000, PAGE, 3)]);
        assert_eq!(evicted.iter().map(|e| e.0).collect::<Vec<_>>(), [2, 3]);
        assert_eq!((textures.len(), textures.indexed()), (0, 0));
    }

    #[test]
    fn a_kept_texture_goes_back_with_its_old_sequence_unless_made_again() {
        let mut textures = TextureMap::default();
        textures.insert_with_alias(1, Some("kept"), Some((0x10000, 0x10000 + 4 * PAGE)), 3, Some(0x10000));
        textures.insert(2, Some("remade"), Some((0x20000, 0x20000 + PAGE)), 3);
        let mut out = textures.evict_remapped_restorable(&[(0x10000, 0x20000, 5)]);
        assert_eq!(out.len(), 2);
        let (key, kept) = out.remove(0);
        assert_eq!((key, kept.range, kept.alias), (1, (0x10000, 0x10000 + 4 * PAGE, 3), Some(0x10000)));
        assert_eq!(textures.restore(1, kept), Ok(()));
        assert_eq!((textures[&1], textures.remap_seq(&1)), (Some("kept"), Some(3)));
        // A remap queued after the boundary still takes it out.
        assert_eq!(textures.evict_remapped(&[(0x10000 + PAGE, PAGE, 4)]), [(1, 0x10000, "kept")]);
        // Made again in the meantime: the new one stays, the kept one is refused.
        let (key, remade) = out.remove(0);
        textures.insert(2, Some("new"), Some((0x20000, 0x20000 + PAGE)), 6);
        assert_eq!(textures.restore(key, remade), Err("remade"));
        assert_eq!((textures[&2], textures.remap_seq(&2)), (Some("new"), Some(6)));
    }

    #[test]
    fn a_widened_texture_is_evicted_by_a_remap_of_the_wider_range_only_after_it_was_made() {
        let mut textures = TextureMap::default();
        // Trimmed: only its coarse levels are watched. A pending finer
        // replacement widens the range, keeping the sequence it was made with.
        textures.insert(1, Some("trimmed"), Some((0x10000, 0x10000 + PAGE)), 4);
        assert_eq!(textures.widen(1, 0x10000, 0x10000 + 4 * PAGE, 9), 4);
        assert_eq!(textures.indexed(), 1);
        // A remap made before it, over the new levels only, leaves it.
        assert!(textures.evict_remapped(&[(0x10000 + 2 * PAGE, PAGE, 3)]).is_empty());
        // A later one there takes it out.
        assert_eq!(textures.evict_remapped(&[(0x10000 + 2 * PAGE, PAGE, 5)]), [(1, 0x10000, "trimmed")]);
        // An unindexed key gets the given sequence.
        textures.insert(2, Some("unindexed"), None, 0);
        assert_eq!(textures.widen(2, 0x40000, 0x40000 + PAGE, 7), 7);
        assert!(textures.evict_remapped(&[(0x40000, PAGE, 7)]).is_empty());
        assert_eq!(textures.evict_remapped(&[(0x40000, PAGE, 8)]), [(2, 0x40000, "unindexed")]);
    }

    #[test]
    fn a_texture_made_after_the_remap_already_shows_the_new_memory() {
        let mut textures = TextureMap::default();
        // Made from the old pages, then the place is remapped (sequence 5),
        // and a texture of another resource there is made from the new ones.
        textures.insert(1, Some("old"), Some((0x10000, 0x20000)), 4);
        textures.insert(2, Some("new"), Some((0x10000, 0x20000)), 5);
        let evicted = textures.evict_remapped(&[(0x10000, 0x10000, 5)]);
        assert_eq!(evicted, [(1, 0x10000, "old")]);
        assert_eq!(textures[&2], Some("new"));
        // A later remap there makes the new one obsolete as well.
        assert_eq!(textures.evict_remapped(&[(0x18000, PAGE, 6)]), [(2, 0x10000, "new")]);
    }

    #[test]
    fn remaps_beside_failures_and_gpu_written_textures_take_nothing() {
        let mut textures = TextureMap::default();
        textures.insert(1, Some("placed"), Some((0x10000, 0x20000)), 0);
        // A GPU-written texture (no title range) and a failure that had a range.
        textures.insert(2, Some("render target"), None, 0);
        textures.insert(3, None, Some((0x10000, 0x20000)), 0);
        textures.insert(4, Some("empty range"), Some((0x30000, 0x30000)), 0);
        assert_eq!(textures.indexed(), 1);
        // Ranges are half-open: the pages either side do not touch it.
        assert!(textures.evict_remapped(&[(0x10000 - PAGE, PAGE, 1), (0x20000, PAGE, 1), (0x10000, 0, 1)]).is_empty());
        assert_eq!(textures.evict_remapped(&[(0, u64::MAX, 1)]), [(1, 0x10000, "placed")]);
        assert_eq!(textures[&2], Some("render target"));
        assert_eq!(textures[&3], None);
        assert_eq!(textures.len(), 3);
    }

    #[test]
    fn a_released_or_replaced_texture_leaves_the_index() {
        let mut textures = TextureMap::default();
        textures.insert(1, Some("a"), Some((0x10000, 0x20000)), 0);
        textures.insert(2, Some("b"), Some((0x40000, 0x50000)), 0);
        // The title released resource 1; resource 2 was made again elsewhere.
        assert_eq!(textures.remove(&1), Some(Some("a")));
        assert_eq!(textures.insert(2, Some("b2"), Some((0x60000, 0x70000)), 1), Some(Some("b")));
        assert_eq!(textures.indexed(), 1);
        assert!(textures.evict_remapped(&[(0x10000, 0x40000, 9)]).is_empty());
        assert_eq!(textures.evict_remapped(&[(0x60000, PAGE, 9)]), [(2, 0x60000, "b2")]);
        // A failure cached over a key drops its range as well.
        textures.insert(5, Some("c"), Some((0x10000, 0x20000)), 0);
        textures.insert(5, None, None, 0);
        assert_eq!(textures.indexed(), 0);
        assert!(textures.evict_remapped(&[(0x10000, PAGE, 9)]).is_empty());
    }

    #[test]
    fn the_remap_queue_stays_coalesced_and_keeps_the_newest_sequence() {
        let mut queue = super::super::metal_remap_queue::RemapQueue::default();
        // xmem reports one view per page.
        for (i, page) in (0..4).enumerate() {
            queue_texture_remap(&mut queue, 0x10000 + page * PAGE, PAGE, i as u64 + 1);
        }
        queue_texture_remap(&mut queue, 0x40000, 0, 9);
        assert_eq!(*queue, [(0x10000, 4 * PAGE, 4)]);
        queue_texture_remap(&mut queue, 0x80000, PAGE, 5);
        queue_texture_remap(&mut queue, 0x10000, PAGE, 6);
        assert_eq!(coalesce_texture_remaps(queue.to_vec()), [(0x10000, 4 * PAGE, 6), (0x80000, PAGE, 5)]);
        // Unrelated pages, a page apart: bounded by coalescing (per push at
        // 1024 under today's rule; amortized, the default, at twice what the
        // last merge left: 2048 distinct ranges here).
        let mut queue = super::super::metal_remap_queue::RemapQueue::default();
        for i in 0..4096u64 {
            queue_texture_remap(&mut queue, (i % 2048) * 2 * PAGE, PAGE, i + 1);
            assert!(queue.len() <= 2 * 2048);
        }
        let merged = coalesce_texture_remaps(queue.take(crate::free_run::xmem::Queue::Texture, coalesce_texture_remaps));
        assert_eq!(merged.len(), 2048);
        assert!(merged.iter().all(|&(_, len, seq)| len == PAGE && seq > 2048));
    }

    #[test]
    fn an_evicted_texture_is_released_only_behind_the_fence_of_the_boundary_after() {
        // The GPU side of the texture retirement (`metal_retire::glue`).
        let mut retirement = Retirement::new();
        let mut held = RemapRetirement::default();
        let texture = Arc::new("texture over remapped memory");
        let mut textures = TextureMap::default();
        textures.insert(1, Some(texture.clone()), Some((0x10000, 0x20000)), 0);
        // Boundary with submission 5 the newest committed: it leaves the cache.
        let latest = 5;
        let evicted = textures.evict_remapped(&[(0x10000, PAGE, 1)]);
        held.hold(latest, evicted.into_iter().map(|(_, _, t)| t));
        assert_eq!(Arc::strong_count(&texture), 2, "held, not dropped");
        // Another boundary before anything new was committed keeps it.
        assert!(held.release(5).is_empty());
        assert_eq!(held.len(), 1);
        // Submission 6, encoded after the eviction, was committed.
        for item in held.release(6) {
            // The last hold goes: `MetalTexture::drop` retires it.
            retirement.retire(item, 1 << 20);
        }
        assert_eq!(held.len(), 0);
        // `due`, at the next boundary: sealed behind the newest committed.
        retirement.seal(6);
        assert!(retirement.take(5).is_empty(), "submission 6 may still sample it");
        assert_eq!(Arc::strong_count(&texture), 2);
        let released = retirement.take(6);
        assert_eq!(released.len(), 1);
        drop(released);
        assert_eq!(Arc::strong_count(&texture), 1, "released once the GPU completed 6");
    }

    #[test]
    fn eviction_drops_cached_entries_and_re_encodes_the_slots_sampling_there() {
        // Entries: (texture id, buffer gpu va).
        let mut encoded: EncodedViews<(u64, u64)> = EncodedViews::default();
        let mut slots = AliasSlots::default();
        let mut textures = TextureMap::default();
        // Texture 10 at 0x10000 is sampled by slots 1 and 2 (two views); slot
        // 3 samples texture 20 at 0x20000. Record [9, 1] caches a view of
        // texture 10 with no sampled address (another path to the same ID),
        // and record [8, 1] a buffer whose address happens to equal it.
        textures.insert(100, Some(10u64), Some((0x10000, 0x11000)), 0);
        textures.insert(200, Some(20u64), Some((0x20000, 0x21000)), 0);
        for (slot, id, address) in [(1, 11, 0x10000), (2, 12, 0x10000), (3, 21, 0x20000)] {
            let key = [slot, 1];
            encoded.insert(key, EncodedView { entry: (id, 0), sampled_address: Some(address) });
            slots.record(slot, Some(key), Some(address));
        }
        encoded.insert([9, 1], EncodedView { entry: (11, 0), sampled_address: None });
        encoded.insert([8, 1], EncodedView { entry: (0, 12), sampled_address: None });

        let evicted = textures.evict_remapped(&[(0x10800, PAGE, 1)]);
        let addresses: HashSet<u64> = evicted.iter().map(|e| e.1).collect();
        // The texture's own ID and its views' (`evict_remapped_textures`).
        let ids: HashSet<u64> = HashSet::from([10, 11, 12]);
        invalidate_aliases(&mut encoded, &addresses);
        invalidate_ids(&mut encoded, &ids, |&(id, va)| (va == 0).then_some(id));
        let mut affected = slots.affected(&addresses);
        affected.sort_unstable();
        assert_eq!(affected, [(1, [1, 1]), (2, [2, 1])]);
        for key in [[1, 1], [2, 1], [9, 1]] {
            assert!(!encoded.contains_key(&key), "{key:?} still names the evicted texture");
        }
        assert_eq!(encoded[&[3, 1]].entry, (21, 0));
        assert_eq!(encoded[&[8, 1]].entry, (0, 12), "buffer entries are not texture IDs");
        // No eviction: nothing changes.
        let before = encoded.len();
        invalidate_ids(&mut encoded, &HashSet::new(), |&(id, _)| Some(id));
        assert_eq!(encoded.len(), before);
    }

    /// `VICTORY_METAL_TEX_SHAPE_REUSE=1` counterexamples, TLC suite
    /// `K/ergo-wave/d-veha12-wave12/formal/tex-shape-reuse` (`out/tsr_*.log`).
    mod shape_reuse {
        use super::super::{reuse_candidates, reuse_keying, reuse_limits, MetalShape, ReuseCache, ReuseCounters, ReuseKeying, TextureReuseKey};
        use victory_metal::retire::Retirement;

        const SHAPE: MetalShape = MetalShape { pixel: 80, type_: 2, width: 512, height: 256, depth: 1, array_length: 1, mips: 8,
            samples: 1, usage: 1, options: 0 };

        /// The key `make_texture` builds for a read-only title texture at `address`.
        fn key(address: usize, flags: u32) -> TextureReuseKey {
            let keying = reuse_keying(true, flags, false, address != 0, true);
            let shape = keying == Some(ReuseKeying::Shape);
            TextureReuseKey { address: if shape { 0 } else { address }, dimension: 3, width: 512, height: 256, layers: 1, mips: 8,
                format: 28, samples: 1, flags, format_views: false, alloc_first_mip: 0, shape: shape.then_some(SHAPE) }
        }

        #[test]
        fn off_keeps_the_address_reuse_exactly() {
            for placed in [false, true] {
                for has_memory in [false, true] {
                    for flags in 0..8 {
                        for uploads in [false, true] {
                            let want = (placed && has_memory).then_some(ReuseKeying::Address);
                            assert_eq!(reuse_keying(false, flags, placed, has_memory, uploads), want);
                        }
                    }
                }
            }
            assert_eq!(reuse_limits(false), (256, 512 << 20));
            assert_eq!(reuse_limits(true), (1024, 768 << 20));
        }

        /// Witness `tsr_w_ReachShapeReuseAcrossDifferentAddresses`: B at
        /// another address, not placed, takes A's allocation.
        #[test]
        fn shape_reuse_crosses_addresses_but_not_metal_shapes() {
            let (a, b) = (key(0x10000, 0), key(0x30000, 0));
            assert_eq!(a, b, "address-free");
            let mut cache = ReuseCache::new();
            let mut evicted = Vec::new();
            cache.insert(a, "H", 4096, reuse_limits(true), false, &mut evicted);
            for other in [MetalShape { usage: 0x11, ..SHAPE }, MetalShape { pixel: 81, ..SHAPE }, MetalShape { options: 0x10, ..SHAPE },
                MetalShape { mips: 7, ..SHAPE }, MetalShape { array_length: 2, ..SHAPE }] {
                assert_eq!(cache.take(&TextureReuseKey { shape: Some(other), ..b }), None);
            }
            assert_eq!(cache.take(&TextureReuseKey { address: 0x10000, shape: None, ..b }), None, "an address key never takes a shape entry");
            assert_eq!(cache.take(&b), Some("H"));
        }

        /// `tsr_m1_recycle_on_enqueue`: CreateW, CreateA, Drop(W), Upload(A),
        /// SubmitA (F1), Drop(A), Due(H) while F1 is in flight. The
        /// allocation reaches the cache only once its sealed serial completed.
        #[test]
        fn tlc_tsr_m1_recycle_waits_for_the_sealed_flight() {
            let a = key(0x10000, 0);
            let mut retired = Retirement::new();
            retired.retire((a, "H"), 4096);     // Drop(A) with F1 (serial 5) in flight
            retired.seal(5);                    // due(): latest committed = 5
            assert!(retired.take(4).is_empty(), "F1 still in flight: nothing reaches the pool");
            let done = retired.take(5);
            let (candidates, release) = reuse_candidates(done, |(k, _)| k.poolable(), |_| {});
            assert_eq!(candidates.len(), 1);
            assert!(release.is_empty());
        }

        /// `tsr_m2_keep_old_validity`: CreateA, Upload(A), Drop(A), Seal,
        /// Due, CreateB, SubmitB. B is made with a fresh `Validity` (and
        /// `published.first_mip = mips`, `hash = 0`): every level uploads
        /// from B's memory before a view shows it, whatever A had.
        #[test]
        fn tlc_tsr_m2_recycled_texture_uploads_every_level() {
            use super::super::super::metal_texture_content::Validity;
            use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
            let layout = Layout::new(&Desc { dimension: Dimension::Tex2d, width: 256, height: 256, depth: 1, mips: 5, element_bytes: 16,
                block: 4, samples: 1, swizzle: Swizzle::SW_4KB_S }).unwrap();
            let mut a = Validity::new(&layout, 1);
            for mip in 0..5 { a.uploaded(mip, 0, 1); }
            assert!(!a.any_upload(0, 5, 1, false), "A fully uploaded");
            // The recycled allocation carries no content state (`Retired`
            // holds allocations, id, heap and key only): B starts as made.
            let b = Validity::new(&layout, 1);
            assert!((0..5).all(|mip| b.needs_upload(mip, 0, false)), "B uploads every level");
            assert!(!b.complete());
        }

        /// `tsr_m3_reuse_writable`: CreateW, Drop(W), Seal, Due. RT/DS/UAV
        /// never get a shape key, and a shape key carrying one never enters the pool.
        #[test]
        fn tlc_tsr_m3_writable_textures_never_shape_reuse() {
            for flags in 1..8 {
                for placed in [false, true] {
                    assert_ne!(reuse_keying(true, flags, placed, true, true), Some(ReuseKeying::Shape));
                }
            }
            assert_eq!(reuse_keying(true, 0, false, true, false), None, "no upload from memory: nothing to make it fresh");
            let w = TextureReuseKey { flags: 1, ..key(0x20000, 0) };
            assert!(w.shape.is_some() && !w.poolable());
            let (candidates, release) = reuse_candidates(vec![(w, "HW")], |(k, _)| k.poolable(), |_| panic!("not a candidate"));
            assert!(candidates.is_empty());
            assert_eq!(release.len(), 1);
            assert!(TextureReuseKey { flags: 1, shape: None, ..w }.poolable(), "address keys unchanged");
        }

        /// `tsr_m4_skip_desc_invalidate`: CreateA, Upload(A), SubmitA,
        /// Drop(A), Complete, Seal, Due, CreateB, RecopyA, Upload(B). Every
        /// candidate's cached descriptor entries are invalidated before it
        /// can enter the pool.
        #[test]
        fn tlc_tsr_m4_descriptors_invalidated_before_the_pool() {
            let a = key(0x10000, 0);
            let w = TextureReuseKey { flags: 4, ..a };
            let seen = std::cell::RefCell::new(Vec::new());
            let (candidates, release) = reuse_candidates(vec![(a, "H"), (w, "HW"), (a, "H2")], |(k, _)| k.poolable(),
                |cached| seen.borrow_mut().extend(cached.iter().map(|(_, h)| *h)));
            assert_eq!(*seen.borrow(), ["H", "H2"], "invalidated: exactly the candidates");
            assert_eq!(candidates.iter().map(|(_, h)| *h).collect::<Vec<_>>(), ["H", "H2"]);
            assert_eq!(release.iter().map(|(_, h)| *h).collect::<Vec<_>>(), ["HW"]);
        }

        #[test]
        fn a_streaming_burst_fits_the_shape_pool() {
            let mut cache = ReuseCache::new();
            let mut evicted = Vec::new();
            for i in 0..680u32 {
                let k = TextureReuseKey { shape: Some(MetalShape { width: i, ..SHAPE }), ..key(1, 0) };
                cache.insert(k, i, 1 << 20, reuse_limits(true), false, &mut evicted);
            }
            assert!(evicted.is_empty());
            for i in 680..1100u32 {
                let k = TextureReuseKey { shape: Some(MetalShape { width: i, ..SHAPE }), ..key(1, 0) };
                cache.insert(k, i, 1 << 20, reuse_limits(true), false, &mut evicted);
            }
            assert_eq!(cache.len(), 768, "768 MiB of 1 MiB textures");
            assert_eq!(evicted.first(), Some(&0), "oldest first");

            // 512 identical 512x512 BC7 textures (~341 KiB with mips) all pool under one key.
            const BC7: MetalShape = MetalShape { pixel: 152, type_: 2, width: 512, height: 512, depth: 1, array_length: 1, mips: 10,
                samples: 1, usage: 1, options: 0 };
            let k = TextureReuseKey { shape: Some(BC7), ..key(1, 0) };
            let mut cache = ReuseCache::new();
            let mut evicted = Vec::new();
            for i in 0..512u32 { cache.insert(k, i, 341 << 10, reuse_limits(true), false, &mut evicted); }
            assert!(evicted.is_empty());
            assert_eq!(cache.len(), 512);
            let mut taken: Vec<u32> = std::iter::from_fn(|| cache.take(&k)).collect();
            taken.sort_unstable();
            assert_eq!(taken, (0..512).collect::<Vec<_>>(), "every allocation comes back once");
            // Past the entry bound, the oldest of the same shape leaves first.
            for i in 0..1100u32 { cache.insert(k, i, 1, reuse_limits(true), false, &mut evicted); }
            assert_eq!(cache.len(), 1024);
            assert_eq!(evicted, (0..76).collect::<Vec<_>>());
        }

        /// Fable W12-88 P1: equal shape keys pool side by side; an equal
        /// address key still replaces the allocation cached under it.
        #[test]
        fn equal_shape_keys_pool_all_and_equal_address_keys_replace() {
            let (a, b, c) = (key(0x10000, 0), key(0x30000, 0), key(0x50000, 0));
            assert!(a == b && b == c && a.shape.is_some());
            let mut cache = ReuseCache::new();
            let mut evicted = Vec::new();
            for (k, h) in [(a, "A"), (b, "B"), (c, "C")] {
                cache.insert(k, h, 4096, reuse_limits(true), k.shape.is_none(), &mut evicted);
            }
            assert!(evicted.is_empty());
            assert_eq!([cache.take(&a), cache.take(&b), cache.take(&c)], [Some("A"), Some("B"), Some("C")], "oldest first");
            assert_eq!(cache.take(&a), None);

            let addr = TextureReuseKey { address: 0x10000, shape: None, ..a };
            cache.insert(addr, "old", 4096, reuse_limits(true), addr.shape.is_none(), &mut evicted);
            cache.insert(addr, "new", 4096, reuse_limits(true), addr.shape.is_none(), &mut evicted);
            assert_eq!(evicted, ["old"]);
            assert_eq!(cache.take(&addr), Some("new"));
            assert_eq!(cache.take(&addr), None);
        }

        /// Fable W12-88 P2-1: a committed read-only texture is shape-keyed
        /// but never remap-evicted; a placed one still is.
        #[test]
        fn remap_range_follows_placement_not_reuse_keying() {
            use super::super::remap_range_of;
            for placed in [false, true] {
                assert_eq!(reuse_keying(true, 0, placed, true, true), Some(ReuseKeying::Shape));
            }
            assert_eq!(remap_range_of(false, 0x10000, 0x4000), None, "committed, shape-keyed");
            assert_eq!(remap_range_of(true, 0x10000, 0x4000), Some((0x10000, 0x14000)), "placed, shape-keyed");
            assert_eq!(remap_range_of(true, 0, 0x4000), None);
            assert_eq!(remap_range_of(true, 0x10000, 0), None);
        }

        #[test]
        fn telemetry_logs_once_per_period() {
            let counters = ReuseCounters::new();
            counters.note(true, true);
            counters.note(true, false);
            counters.note(false, true);
            assert_eq!(counters.due(1_000, 5_000), None);
            assert_eq!(counters.due(5_000, 5_000), Some([2, 1, 1]));
            assert_eq!(counters.due(6_000, 5_000), None);
            assert_eq!(counters.due(10_000, 5_000), Some([2, 1, 1]));
        }
    }
}
