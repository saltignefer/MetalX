//! Small and medium sampled textures share automatic Metal heaps. A slot
//! remains live until all its textures have been released after GPU retirement.

use std::collections::{BTreeMap, HashMap};

const SMALL_LIMIT: u64 = 256 << 10;
const MEDIUM_LIMIT: u64 = 32 << 20;
/// Heap capacity of each size class, by [`SizeClass::index`].
pub(super) const HEAP_CAPACITIES: [u64; 2] = [64 << 20, 256 << 20];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizeClass {
    Small,
    Medium,
}

impl SizeClass {
    fn for_size(size: u64) -> Option<Self> {
        match size {
            1..=SMALL_LIMIT => Some(Self::Small),
            0 => None,
            _ if size <= MEDIUM_LIMIT => Some(Self::Medium),
            _ => None,
        }
    }

    fn index(self) -> usize { self as usize }

    fn capacity(self) -> u64 { HEAP_CAPACITIES[self.index()] }
}

/// A denied texture can retry after reclamation or eight rendered frames.
pub(super) fn retry_denied_texture(denied: (u64, u64), frame: u64, generation: u64) -> bool {
    let (denied_frame, denied_generation) = denied;
    generation != denied_generation || frame.saturating_sub(denied_frame) >= 8
}

/// Why a title texture could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MakeFailure {
    /// Not a texture, no Metal pixel format, or a shape past Metal's limits:
    /// asking again gives the same answer.
    Permanent,
    /// The VRAM ceiling denied it or Metal refused the allocation: asked
    /// again after reclamation or a few frames, like a denial.
    Transient,
}

/// The title textures that could not be made and may be tried again, by
/// resource object, with the frame and allocation generation of the failure.
/// A permanent failure has no entry: its cached `None` stays.
#[derive(Default)]
pub(super) struct TextureFailures(std::collections::HashMap<usize, (u64, u64)>);

impl TextureFailures {
    pub(super) fn record(&mut self, key: usize, failure: MakeFailure, frame: u64, generation: u64) {
        match failure {
            MakeFailure::Transient => { self.0.insert(key, (frame, generation)); }
            MakeFailure::Permanent => { self.0.remove(&key); }
        }
    }

    /// Whether a cached failure of `key` is to be tried again now.
    pub(super) fn may_retry(&self, key: usize, frame: u64, generation: u64) -> bool {
        self.0.get(&key).is_some_and(|&failed| retry_denied_texture(failed, frame, generation))
    }

    /// Whether `key` failed transiently and waits for its retry.
    pub(super) fn pending(&self, key: usize) -> bool {
        self.0.contains_key(&key)
    }

    pub(super) fn forget(&mut self, key: usize) {
        self.0.remove(&key);
    }
}

/// When queued denied slots are encoded again: the recording frame, the
/// allocation generation, and whether the slow commit breaker is latched.
#[derive(Clone, Copy, Debug)]
pub(super) struct RetryClock {
    pub(super) frame: u64,
    pub(super) generation: u64,
    pub(super) breaker: bool,
}

/// A title heap's slots left null because their texture was refused
/// transiently (`MakeFailure::Transient`), with the record each named and
/// the clock when it was refused. A slot read by a computed index is
/// otherwise encoded again only when the title rewrites its descriptor.
#[derive(Default)]
pub(super) struct TextureRetries(std::collections::HashMap<u32, ([u32; 2], u64, u64)>);

/// Queued denied slots per heap.
pub(super) const TEXTURE_RETRY_CAP: usize = 4096;
/// Denied slots encoded again per heap and boundary.
pub(super) const TEXTURE_RETRIES_PER_BOUNDARY: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Queued {
    New,
    Again,
    Full,
}

impl TextureRetries {
    pub(super) fn queue(&mut self, slot: u32, key: [u32; 2], clock: RetryClock) -> Queued {
        let full = self.0.len() >= TEXTURE_RETRY_CAP;
        match self.0.entry(slot) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                e.insert((key, clock.frame, clock.generation));
                Queued::Again
            }
            std::collections::hash_map::Entry::Vacant(_) if full => Queued::Full,
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert((key, clock.frame, clock.generation));
                Queued::New
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(super) fn contains(&self, slot: u32) -> bool {
        self.0.contains_key(&slot)
    }

    /// The slot was encoded with no transient refusal: nothing to retry.
    pub(super) fn clear(&mut self, slot: u32) {
        if !self.0.is_empty() { self.0.remove(&slot); }
    }

    pub(super) fn get(&self, slot: u32) -> Option<[u32; 2]> {
        if self.0.is_empty() { return None; }
        self.0.get(&slot).map(|&(key, _, _)| key)
    }

    /// Takes out up to `limit` slots whose texture may be made again: as
    /// for the texture itself (`retry_denied_texture`), and not while the
    /// breaker refuses all growth.
    pub(super) fn take_due(&mut self, clock: RetryClock, limit: usize) -> Vec<(u32, [u32; 2])> {
        if self.0.is_empty() || clock.breaker { return Vec::new(); }
        let due: Vec<u32> = self.0.iter()
            .filter(|&(_, &(_, frame, generation))| retry_denied_texture((frame, generation), clock.frame, clock.generation))
            .map(|(&slot, _)| slot).take(limit).collect();
        due.into_iter().map(|slot| (slot, self.0.remove(&slot).expect("due slot").0)).collect()
    }

    #[cfg(test)]
    fn len(&self) -> usize { self.0.len() }
}

/// What became of the denied slots taken out at a boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RetryOutcome {
    pub(super) filled: u64,
    pub(super) dropped: u64,
}

/// Encodes each due slot again through `write`, which says whether the slot
/// now holds an entry (and queues it again itself when refused once more).
/// A slot whose descriptor the title rewrote (`current`) or whose view died
/// (`live`) is dropped untouched: the rewrite encodes it on its own.
pub(super) fn retry_due_slots(
    due: Vec<(u32, [u32; 2])>,
    current: impl Fn(u32) -> Option<[u32; 2]>,
    live: impl Fn([u32; 2]) -> bool,
    mut write: impl FnMut(u32, [u32; 2]) -> bool,
) -> RetryOutcome {
    let mut outcome = RetryOutcome::default();
    for (slot, key) in due {
        if current(slot) != Some(key) || !live(key) {
            outcome.dropped += 1;
        } else if write(slot, key) {
            outcome.filled += 1;
        }
    }
    outcome
}

/// The D3D12 flags for render targets, depth stencil and unordered access.
pub(super) fn eligible(flags: u32) -> bool {
    flags & 0x7 == 0
}

/// Every `WMTTextureInfo` field `heapTextureSizeAndAlign` reads: pixel
/// format, type, width, height, depth, array length, mips, samples and
/// usage. Not the resource options: `Device::heap_texture_size_and_align`
/// always asks with the heaps' own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct HeapTextureKey(pub [u32; 9]);

/// `heapTextureSizeAndAlign` by descriptor: a pure function of the
/// descriptor on one device, asked of Metal once per shape.
#[derive(Default)]
struct SizeAlignCache(HashMap<HeapTextureKey, (u64, u64)>);

impl SizeAlignCache {
    /// Shapes kept before the cache starts over.
    const CAPACITY: usize = 4096;

    fn get(&mut self, key: HeapTextureKey, query: impl FnOnce() -> (u64, u64)) -> (u64, u64) {
        if let Some(&known) = self.0.get(&key) {
            return known;
        }
        if self.0.len() >= Self::CAPACITY {
            self.0.clear();
        }
        *self.0.entry(key).or_insert_with(query)
    }
}

/// One live texture in a slot: the heap's id and the texture's size in it
/// (`heapTextureSizeAndAlign`). Only retirement consumes this token.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct HeapRef(u64, u64);

impl HeapRef {
    /// The bytes the texture takes in its heap.
    pub(super) fn size(&self) -> u64 { self.1 }
}

/// The capacity of the heaps a texture of `size` lives in.
#[cfg(windows)]
pub(super) fn heap_capacity(size: u64) -> Option<u64> {
    SizeClass::for_size(size).map(SizeClass::capacity)
}

struct Availability {
    bytes: u64,
    attempt: u64,
}

struct HeapSlot<H> {
    id: u64,
    class: SizeClass,
    heap: H,
    live: usize,
    /// The sizes of the textures holding a reference ([`HeapRef::size`]).
    live_bytes: u64,
    // Skip heaps last seen as full at the requested alignment. Retirement
    // invalidates all hints; recheck before growing in case Metal reclaimed later.
    known_available: BTreeMap<u64, Availability>,
}

/// `VICTORY_METAL_HEAP_FIT_PRUNE`: fewer synchronous `VM_HeapNewTextureFit`
/// probes in [`HeapPool::allocate`].
///
/// - `Off` (unset, `0`, any other value): the probes of the base, in its order.
/// - `On` (`1`): a heap whose referenced bytes leave less than `size`
///   (`capacity - live_bytes < size`) is not probed; the second pass over
///   heaps with an older full reading waits until the class retired at
///   least `size` bytes since that pass last ran ([`HeapPool::freed`],
///   [`HeapPool::refused_at`]). Denials (`exhausted_gen`, `denied_sizes`)
///   work as in the base.
/// - `Shadow` (`shadow`): probes as `Off`, counts what `On` would skip.
///
/// Invariant of `On` (`metal_texture_heap_prune_tests.rs`): it gives up an
/// existing heap that would take the texture only when Metal freed space
/// there after the pool last read the heap at the request's alignment (a
/// probe at that alignment, or a retirement of one of its textures, which
/// drops every reading) and no texture of it retired since: storage Metal
/// still held at `release_ref` and freed later. The base finds such space
/// in its second pass. `On` finds it at the heap's next retirement, or at
/// the first request after the class retired `size` bytes since the second
/// pass last ran (or since a request found the class exhausted). A cleared
/// denial (`allocation_generation`) does not recheck an older reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum FitPrune {
    #[default]
    Off,
    On,
    Shadow,
}

impl FitPrune {
    fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    /// The switch, read once.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<FitPrune> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(victory_flags::flag_var!("VICTORY_METAL_HEAP_FIT_PRUNE").as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "Metal: texture heap fit pruning (VICTORY_METAL_HEAP_FIT_PRUNE), counted in the `texture heap fit pruning` line");
            }
            mode
        })
    }
}

/// Counted only under [`FitPrune::On`] and [`FitPrune::Shadow`], running totals.
///
/// Read the skip counters under `Shadow`: there they count the probes `On`
/// would save. Under `On` a full heap without a reading is skipped again at
/// every request, where the base would have probed it once and then kept
/// its reading, so `On`'s own skip counts overstate the saving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FitStats {
    /// `fit` calls (`VM_HeapNewTextureFit`), on existing and new heaps.
    pub(super) probes: u64,
    /// Textures made in a heap.
    pub(super) made: u64,
    /// Probes skipped (`On`) or that `On` would skip (`Shadow`): the heap's
    /// referenced bytes leave less than the size.
    pub(super) skipped_full: u64,
    /// Second-pass probes of heaps with room by referenced bytes skipped,
    /// or that would be: the class retired less than the size since the
    /// second pass last ran.
    pub(super) recheck_skipped: u64,
}

impl FitStats {
    /// The `texture heap fit pruning` line, `None` with the lever off.
    pub(super) fn line(&self, mode: FitPrune) -> Option<String> {
        if mode == FitPrune::Off { return None; }
        let mode = if mode == FitPrune::On { "1" } else { "shadow" };
        Some(format!("heap_fit_prune={mode} heap_fit_probes={} heap_textures_made={} heap_fit_skipped_full={} heap_fit_recheck_skipped={}",
            self.probes, self.made, self.skipped_full, self.recheck_skipped))
    }

    /// Whether the line is due: every [`Self::EVERY_MADE`] textures made, or
    /// at the first texture made [`Self::EVERY_FRAMES`] recorded frames after
    /// the last line (the frame counter, not a clock read, on this path).
    pub(super) fn due(&self, last_made: u64, frames_since: u64) -> bool {
        self.made != last_made && (self.made >= last_made + Self::EVERY_MADE || frames_since >= Self::EVERY_FRAMES)
    }

    const EVERY_MADE: u64 = 4096;
    const EVERY_FRAMES: u64 = 600;
}

struct HeapPool<H> {
    slots: Vec<HeapSlot<H>>,
    next_id: u64,
    attempt: u64,
    generation: [u64; 2],
    exhausted_gen: [Option<u64>; 2],
    denied_sizes: [BTreeMap<u64, u64>; 2],
    prune: FitPrune,
    /// Bytes of textures retired per class, a running total (wraps).
    freed: [u64; 2],
    /// `freed` when the class's second pass last ran, or a request found
    /// the class exhausted (its first pass reads every heap).
    refused_at: [u64; 2],
    stats: FitStats,
}

impl<H> Default for HeapPool<H> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            next_id: 0,
            attempt: 0,
            generation: [0; 2],
            exhausted_gen: [None; 2],
            denied_sizes: Default::default(),
            prune: FitPrune::Off,
            freed: [0; 2],
            refused_at: [0; 2],
            stats: FitStats::default(),
        }
    }
}

impl<H> HeapPool<H> {
    /// `fit` probes one heap: the bytes available at `align` and, when they
    /// are at least `size`, the texture if Metal made it.
    fn allocate<T>(
        &mut self,
        (size, align): (u64, u64),
        mut fit: impl FnMut(&H) -> (u64, Option<T>),
        new_heap: impl FnOnce(u64) -> Option<H>,
        register: impl FnOnce(&H),
    ) -> Option<(T, HeapRef)> {
        let class = SizeClass::for_size(size)?;
        let index = class.index();
        let (prune, counting) = (self.prune == FitPrune::On, self.prune != FitPrune::Off);
        // Enough retired since the stale heaps were last read for this size
        // to fit in one of them anew.
        let fresh = self.freed[index].wrapping_sub(self.refused_at[index]) >= size;
        let exhausted = self.exhausted_gen[index] == Some(self.generation[index]);
        if exhausted && self.denied_sizes[index].get(&align).is_some_and(|minimum| size >= *minimum) {
            return None;
        }
        self.attempt = self.attempt.wrapping_add(1);
        let attempt = self.attempt;
        // Before growing, recheck heaps skipped on the strength of an older
        // reading. Metal may have reclaimed space since that reading.
        for recheck in [false, true] {
            if recheck && exhausted { break; }
            let gated = counting && recheck && !fresh;
            for slot in self.slots.iter_mut().filter(|slot| slot.class == class) {
                let probe = match slot.known_available.get(&align) {
                    Some(hint) if !exhausted && hint.bytes < size => {
                        recheck && hint.attempt != attempt
                    }
                    _ => !recheck,
                };
                if !probe {
                    continue;
                }
                if counting && class.capacity().saturating_sub(slot.live_bytes) < size {
                    self.stats.skipped_full += 1;
                    if prune { continue; }
                } else if gated {
                    self.stats.recheck_skipped += 1;
                    if prune { continue; }
                }
                if counting { self.stats.probes += 1; }
                let (bytes, texture) = fit(&slot.heap);
                slot.known_available.insert(align, Availability { bytes, attempt });
                if bytes < size {
                    continue;
                }
                if let Some(texture) = texture {
                    slot.live += 1;
                    slot.live_bytes += size;
                    if counting { self.stats.made += 1; }
                    return Some((texture, HeapRef(slot.id, size)));
                }
            }
        }
        // The stale heaps were read: by the second pass, or by the first
        // pass of an exhausted class. A gated refusal keeps the credit.
        if fresh || exhausted {
            self.refused_at[index] = self.freed[index];
        }

        let stats = &mut self.stats;
        let allocation = (!exhausted).then(|| new_heap(class.capacity())).flatten().and_then(|heap| {
            if counting { stats.probes += 1; }
            let (bytes, texture) = fit(&heap);
            if bytes < size { return None; }
            Some((heap, texture?))
        });
        let Some((heap, texture)) = allocation else {
            self.exhausted_gen[index] = Some(self.generation[index]);
            self.denied_sizes[index].entry(align).and_modify(|minimum| *minimum = (*minimum).min(size)).or_insert(size);
            return None;
        };
        if counting { self.stats.made += 1; }
        register(&heap);
        let id = self.next_id;
        self.next_id += 1;
        self.slots.push(HeapSlot { id, class, heap, live: 1, live_bytes: size, known_available: BTreeMap::new() });
        Some((texture, HeapRef(id, size)))
    }

    /// The capacity of every heap kept, empty ones included.
    fn held_bytes(&self) -> u64 {
        self.slots.iter().map(|slot| slot.class.capacity()).sum()
    }

    /// Called after the actual texture has been dropped. Keep one warm heap
    /// per class unless memory is already over budget.
    fn release_ref(&mut self, reference: HeapRef, pressure: bool) -> Option<H> {
        let index = self.slots.iter().position(|slot| slot.id == reference.0)
            .expect("retired texture heap missing");
        let slot = &mut self.slots[index];
        slot.live -= 1;
        slot.live_bytes = slot.live_bytes.saturating_sub(reference.1);
        slot.known_available.clear();
        self.generation[slot.class.index()] = self.generation[slot.class.index()].wrapping_add(1);
        self.exhausted_gen[slot.class.index()] = None;
        self.denied_sizes[slot.class.index()].clear();
        self.freed[slot.class.index()] = self.freed[slot.class.index()].wrapping_add(reference.1);
        if slot.live != 0 {
            return None;
        }
        let class = slot.class;
        let another_empty = self.slots.iter().enumerate().any(|(i, slot)| {
            i != index && slot.class == class && slot.live == 0
        });
        (pressure || another_empty).then(|| self.slots.swap_remove(index).heap)
    }
}

#[cfg(windows)]
pub(super) use metal::{PooledHeap, TextureHeaps};

#[cfg(windows)]
mod metal {

    use victory_metal::{CommandBuffer, Device, Heap, ResidencyAllocation};
    use victory_metal::events::SharedEvent;
    use victory_metal::texture::{Texture, TextureDescriptor};

    use super::{HeapPool, HeapRef, HeapTextureKey, SizeAlignCache, eligible};
    use super::super::metal_spare_heaps::SpareHeaps;

    /// A texture heap and whether it came from the spares, resident in
    /// their set rather than the submission's removable shard. A spare one
    /// goes back to the spare thread when dropped, to leave its set there.
    pub(crate) struct PooledHeap {
        heap: Heap,
        spare: bool,
    }

    impl PooledHeap {
        pub(crate) fn allocation(&self) -> ResidencyAllocation { self.heap.allocation() }

        pub(crate) fn spare(&self) -> bool { self.spare }
    }

    impl Drop for PooledHeap {
        fn drop(&mut self) {
            if self.spare
                && let Some(Some(backend)) = super::super::metal::BACKEND.get()
                && let Some(spares) = &backend.spare_heaps
            {
                spares.retire(vec![self.heap.clone()]);
            }
        }
    }

    fn key(desc: &TextureDescriptor) -> HeapTextureKey {
        HeapTextureKey([
            desc.pixel_format.0,
            desc.type_.0,
            desc.width,
            desc.height,
            desc.depth,
            desc.array_length,
            desc.mipmap_level_count,
            desc.sample_count,
            desc.usage.0,
        ])
    }

    #[derive(Default)]
    pub(crate) struct TextureHeaps {
        pool: HeapPool<PooledHeap>,
        sizes: SizeAlignCache,
        upload_event: Option<SharedEvent>,
        event_value: u64,
        observed_generation: u64,
        /// `FitStats::made` and the recording frame at the last
        /// `texture heap fit pruning` line (`None`: none yet).
        fit_logged: (u64, Option<u64>),
    }

    /// The alignment the census asks the largest free block at (a page).
    const FREE_ALIGN: u64 = 16 << 10;

    impl TextureHeaps {
        #[allow(clippy::too_many_arguments)]
        pub(in crate::backend) fn allocate<P>(
            &mut self,
            device: &Device,
            desc: &TextureDescriptor,
            flags: u32,
            allocation_generation: u64,
            spares: Option<&SpareHeaps>,
            admit: impl FnOnce(u64) -> Option<P>,
            register: impl FnOnce(ResidencyAllocation),
        ) -> Option<(Texture, HeapRef)> {
            // The native encoder fence chain also orders explicit copies
            // into sampled textures.
            if !eligible(flags) {
                return None;
            }
            self.pool.prune = super::FitPrune::get();
            if self.observed_generation != allocation_generation {
                self.observed_generation = allocation_generation;
                self.pool.exhausted_gen = [None; 2];
                for sizes in &mut self.pool.denied_sizes { sizes.clear(); }
            }
            let (size, align) = self.sizes.get(key(desc), || device.heap_texture_size_and_align(desc));
            if !align.is_power_of_two() {
                return None;
            }
            if self.upload_event.is_none() {
                self.upload_event = Some(SharedEvent::new(device).ok()?);
            }
            let made = std::cell::Cell::new(0);
            let texture = self.pool.allocate(
                (size, align),
                |pooled| pooled.heap.new_texture_fit(desc, size, align),
                |capacity| {
                    made.set(capacity);
                    // A spare is already resident and admitted when made.
                    if let Some(heap) = spares.and_then(|spares| spares.take(capacity)) {
                        super::super::metal_texture_classes::note_heap(capacity, true);
                        return Some(PooledHeap { heap, spare: true });
                    }
                    let _permit = admit(capacity)?;
                    let heap = device.new_automatic_private_untracked_heap(capacity).map(|heap| PooledHeap { heap, spare: false });
                    if heap.is_some() { super::super::metal_texture_classes::note_heap(capacity, false); }
                    heap
                },
                |pooled| if !pooled.spare {
                    let cause = if made.get() >= 256 << 20 { victory_metal::AddCause::TextureHeap256 } else { victory_metal::AddCause::TextureHeap64 };
                    let _cause = victory_metal::add_cause(cause);
                    register(pooled.allocation())
                },
            );
            if self.pool.prune != super::FitPrune::Off {
                self.log_fit();
            }
            texture
        }

        /// The `texture heap fit pruning` line under `VICTORY_METAL_HEAP_FIT_PRUNE=1`
        /// or `shadow`, whatever the texture class census.
        fn log_fit(&mut self) {
            let frame = super::super::metal_render::recording_frame();
            let (last_made, last_frame) = self.fit_logged;
            let since = last_frame.map_or(u64::MAX, |last| frame.saturating_sub(last));
            if !self.pool.stats.due(last_made, since) {
                return;
            }
            self.fit_logged = (self.pool.stats.made, Some(frame));
            if let Some(line) = self.pool.stats.line(self.pool.prune) {
                tracing::info!(line = %line, "Metal texture heap fit pruning (VICTORY_METAL_HEAP_FIT_PRUNE, running totals)");
            }
        }

        /// Match the native submission's queue barriers around uploads.
        /// Automatic heaps are untracked, so the blit must be ordered with
        /// preceding draws and subsequent sampling on the Metal queue.
        pub(in crate::backend) fn upload_barrier(&mut self, cb: &CommandBuffer) {
            let event = self.upload_event.as_ref().expect("heap upload event");
            self.event_value += 1;
            super::super::metal_frame_profile::note_event(cb);
            // VICTORY_METAL_BRIDGE_DIET: both go out with the next encoder.
            cb.queue_signal_and_wait(event, self.event_value);
        }

        /// `pressure`: an empty heap goes even if it is the last empty one of its class.
        pub(in crate::backend) fn release_ref(&mut self, reference: HeapRef, pressure: bool) -> Option<PooledHeap> {
            let class = super::SizeClass::for_size(reference.1).map(super::SizeClass::capacity);
            let heap = self.pool.release_ref(reference, pressure);
            if heap.is_some() && let Some(capacity) = class {
                super::super::metal_texture_classes::note_heap_released(capacity);
            }
            heap
        }

        /// Device memory the heaps hold, live or retired textures alike.
        pub(in crate::backend) fn held_bytes(&self) -> u64 {
            self.pool.held_bytes()
        }

        /// Per size class (64 MiB, 256 MiB): capacity held, `usedSize` and
        /// heap count, for the texture class census (`metal_texture_classes`).
        pub(in crate::backend) fn fill(&self) -> [super::super::metal_texture_classes::HeapFill; 2] {
            let mut fill = [super::super::metal_texture_classes::HeapFill::default(); 2];
            for slot in &self.pool.slots {
                let class = &mut fill[slot.class.index()];
                let used = slot.heap.heap.used_size();
                let largest_free = slot.heap.heap.max_available_size_with_alignment(FREE_ALIGN);
                class.add(slot.class.capacity(), used, slot.live_bytes, slot.live == 0, false, largest_free);
            }
            fill
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::HashSet;

    use super::*;

    /// A probe like `Heap::new_texture_fit`: the texture is asked for only
    /// when the heap has room for `size`.
    fn fit<H, T>(
        size: u64,
        mut available: impl FnMut(&H) -> u64,
        mut make: impl FnMut(&H) -> Option<T>,
    ) -> impl FnMut(&H) -> (u64, Option<T>) {
        move |heap| {
            let bytes = available(heap);
            (bytes, if bytes >= size { make(heap) } else { None })
        }
    }

    #[test]
    fn size_and_align_are_asked_once_per_shape() {
        let mut cache = SizeAlignCache::default();
        let mut asked = 0;
        let shape = HeapTextureKey([70, 2, 256, 256, 1, 1, 9, 1, 1]);
        for _ in 0..3 {
            assert_eq!(cache.get(shape, || { asked += 1; (0x5_5000, 0x4000) }), (0x5_5000, 0x4000));
        }
        let mut other = shape;
        other.0[6] = 1;
        assert_eq!(cache.get(other, || { asked += 1; (0x4_0000, 0x4000) }), (0x4_0000, 0x4000));
        assert_eq!(asked, 2);
    }

    #[test]
    fn size_cache_starts_over_when_full() {
        let mut cache = SizeAlignCache::default();
        for width in 0..SizeAlignCache::CAPACITY as u32 {
            cache.get(HeapTextureKey([70, 2, width, 1, 1, 1, 1, 1, 1]), || (u64::from(width), 1));
        }
        assert_eq!(cache.0.len(), SizeAlignCache::CAPACITY);
        let first = HeapTextureKey([70, 2, 0, 1, 1, 1, 1, 1, 1]);
        assert_eq!(cache.get(first, || panic!("kept shape asked again")), (0, 1));
        cache.get(HeapTextureKey([71, 2, 0, 1, 1, 1, 1, 1, 1]), || (7, 1));
        assert_eq!(cache.0.len(), 1);
        assert_eq!(cache.get(first, || (9, 1)), (9, 1));
    }

    #[test]
    fn a_full_heap_is_probed_once_per_request() {
        let mut pool = HeapPool::<u64>::default();
        pool.allocate((1024, 1), fit(1024, |_| 1024, |_| Some(())), |_| Some(0), |_| {}).unwrap();
        let mut probes = Vec::new();
        let full = |&heap: &u64| {
            probes.push(heap);
            (512, None::<()>)
        };
        assert!(pool.allocate((1024, 1), full, |_| Some(1), |_| panic!("registered a full heap")).is_none());
        assert_eq!(probes, [0, 1]);
    }

    #[test]
    fn mixed_alignment_churn_reuses_full_heap_hints() {
        let mut pool = HeapPool::<u64>::default();
        let mut resident = HashSet::new();
        let mut refs = Vec::new();
        // Eight occupied heaps and one with free space. Each registration is
        // for a newly created heap, never for a child texture.
        for heap in 0..=8 {
            let (_, reference) = pool.allocate(
                (1024, 1),
                |&id| if id == heap { (1024, Some(id)) } else { (0, None) },
                |_| Some(heap),
                |id| assert!(resident.insert(*id)),
            ).unwrap();
            refs.push(reference);
        }
        let mut probes = 0;
        for _ in 0..2 {
            for align in [1, 2] {
                let (id, reference) = pool.allocate(
                    (1024, align),
                    |&id| if id == 8 { (1024, Some(id)) } else { (0, None) },
                    |_| panic!("existing heap has room"),
                    |_| panic!("existing heap is resident"),
                ).unwrap();
                assert_eq!(id, 8);
                assert!(pool.release_ref(reference, false).is_none());
            }
        }
        for request in 0..200 {
            let (id, reference) = pool.allocate(
                (1024, 1 << (request % 2)),
                |&id| {
                    probes += 1;
                    if id == 8 { (1024, Some(id)) } else { (0, None) }
                },
                |_| panic!("existing heap has room"),
                |_| panic!("existing heap is resident"),
            ).unwrap();
            assert_eq!(id, 8);
            assert_eq!(reference, refs[8]);
            assert!(pool.release_ref(reference, false).is_none());
        }
        assert_eq!(resident.len(), 9);
        assert_eq!(pool.slots[8].live, 1);
        println!("mixed alignment churn: 200 allocate/retire pairs, {probes} fit calls, 9 resident heaps");
        assert_eq!(probes, 200);

        // Retirement invalidates every alignment's hints for the heap.
        let reference = refs.remove(0);
        assert!(pool.release_ref(reference, false).is_none());
        let (id, _) = pool.allocate((1024, 2), |&id| (1024, Some(id)),
            |_| panic!("retired heap has room"), |_| panic!("heap is resident")).unwrap();
        assert_eq!(id, 0);
    }

    #[test]
    fn rechecks_an_older_full_heap_when_metal_frees_space() {
        let mut pool = HeapPool::<u64>::default();
        let (_, live) = pool.allocate((1024, 1), |_| (1024, Some(100)), |_| Some(0), |_| {}).unwrap();
        let (_, retired) = pool.allocate((1024, 1), |_| (1024, Some(101)), |_| None, |_| {}).unwrap();
        // Retirement released its reference, but Metal still holds the storage.
        assert!(pool.release_ref(retired, false).is_none());
        pool.allocate(
            (1024, 1),
            |&heap| if heap == 0 { (0, None) } else { (1024, Some(200)) },
            |_| Some(1),
            |_| {},
        ).unwrap();

        // Once Metal releases the last reference, the earlier full reading
        // must not block a new texture in heap 0.
        let mut probes = Vec::new();
        let (texture, reference) = pool.allocate(
            (1024, 1),
            |&heap| {
                probes.push(heap);
                if heap == 0 { (1024, Some(102)) } else { (0, None) }
            },
            |_| panic!("space became available in the old heap"),
            |_| panic!("the old heap is already resident"),
        ).unwrap();
        assert_eq!(probes, [1, 0]);
        assert_eq!(texture, 102);
        assert_eq!(reference, live);
    }

    #[test]
    fn size_classes() {
        assert_eq!(SizeClass::for_size(0), None);
        for size in [1, SMALL_LIMIT] {
            assert_eq!(SizeClass::for_size(size), Some(SizeClass::Small));
        }
        for size in [SMALL_LIMIT + 1, MEDIUM_LIMIT] {
            assert_eq!(SizeClass::for_size(size), Some(SizeClass::Medium));
        }
        assert_eq!(SizeClass::for_size(MEDIUM_LIMIT + 1), None);
        assert_eq!(SizeClass::Small.capacity(), 64 << 20);
        assert_eq!(SizeClass::Medium.capacity(), 256 << 20);
    }

    #[test]
    fn only_read_only_flags_can_use_heaps() {
        for flags in 0..8 {
            assert_eq!(eligible(flags), flags == 0);
            assert_eq!(eligible(flags | 0x10), flags == 0);
        }
    }

    struct MockHeap {
        id: u64,
        available: Cell<usize>,
    }

    #[derive(Default)]
    struct MockDevice {
        next_id: Cell<u64>,
        resident: RefCell<HashSet<u64>>,
    }

    impl MockDevice {
        fn allocate(&self, pool: &mut HeapPool<MockHeap>, size: u64) -> (u64, HeapRef) {
            pool.allocate(
                (size, 1),
                fit(size, |heap: &MockHeap| heap.available.get() as u64 * size, |heap| {
                    let available = heap.available.get();
                    if available == 0 {
                        return None;
                    }
                    heap.available.set(available - 1);
                    Some(heap.id)
                }),
                |_| {
                    let id = self.next_id.get();
                    self.next_id.set(id + 1);
                    Some(MockHeap { id, available: Cell::new(2) })
                },
                |heap| assert!(self.resident.borrow_mut().insert(heap.id)),
            ).unwrap()
        }

        fn release(&self, pool: &mut HeapPool<MockHeap>, reference: HeapRef, pressure: bool) {
            let heap = &pool.slots.iter().find(|slot| slot.id == reference.0).unwrap().heap;
            // The Metal texture's last reference goes before retirement releases
            // the allocator token, so automatic placement can reuse its space.
            heap.available.set(heap.available.get() + 1);
            if let Some(heap) = pool.release_ref(reference, pressure) {
                assert!(self.resident.borrow_mut().remove(&heap.id));
            }
        }
    }

    #[test]
    fn references_carry_their_sizes_and_heaps_sum_them() {
        let device = MockDevice::default();
        let mut pool = HeapPool::default();
        let (_, a) = device.allocate(&mut pool, 100);
        let (_, b) = device.allocate(&mut pool, 60);
        assert_eq!((a.size(), b.size(), pool.slots[0].live_bytes), (100, 60, 160));
        device.release(&mut pool, a, false);
        assert_eq!((pool.slots[0].live, pool.slots[0].live_bytes), (1, 60));
        device.release(&mut pool, b, true);
        assert!(pool.slots.is_empty());
    }

    #[test]
    fn reuse_and_retire_heaps_by_class() {
        let mut pool = HeapPool::default();
        let gpu = MockDevice::default();
        let (first, a) = gpu.allocate(&mut pool, SMALL_LIMIT);
        let (second, b) = gpu.allocate(&mut pool, SMALL_LIMIT);
        assert_eq!(first, second);
        assert_eq!(pool.slots[0].live, 2);
        let (third, c) = gpu.allocate(&mut pool, SMALL_LIMIT);
        assert_ne!(first, third);
        assert_eq!(*gpu.resident.borrow(), HashSet::from([first, third]));

        gpu.release(&mut pool, a, false);
        assert_eq!(pool.slots[0].live, 1);
        let (fourth, d) = gpu.allocate(&mut pool, SMALL_LIMIT);
        assert_eq!(first, fourth);
        assert_eq!(pool.slots[0].live, 2);

        gpu.release(&mut pool, b, false);
        gpu.release(&mut pool, d, false);
        assert_eq!(pool.slots[0].live, 0);
        gpu.release(&mut pool, c, false);
        assert_eq!(*gpu.resident.borrow(), HashSet::from([first]));
        assert_eq!(pool.slots.len(), 1);

        let (medium, e) = gpu.allocate(&mut pool, MEDIUM_LIMIT);
        gpu.release(&mut pool, e, false);
        assert_eq!(*gpu.resident.borrow(), HashSet::from([first, medium]));
        let (reused, f) = gpu.allocate(&mut pool, SMALL_LIMIT);
        assert_eq!(reused, first);
        gpu.release(&mut pool, f, true);
        assert_eq!(*gpu.resident.borrow(), HashSet::from([medium]));
    }

    #[test]
    fn a_heap_holds_its_capacity_until_its_last_texture_goes() {
        let mut pool = HeapPool::default();
        let gpu = MockDevice::default();
        let small = SizeClass::Small.capacity();
        let (_, a) = gpu.allocate(&mut pool, SMALL_LIMIT);
        let (_, b) = gpu.allocate(&mut pool, SMALL_LIMIT);
        let (_, c) = gpu.allocate(&mut pool, SMALL_LIMIT);
        assert_eq!(pool.held_bytes(), 2 * small);
        gpu.release(&mut pool, a, true);
        assert_eq!(pool.held_bytes(), 2 * small, "one texture still lives in the first heap");
        gpu.release(&mut pool, b, true);
        assert_eq!(pool.held_bytes(), small);
        gpu.release(&mut pool, c, true);
        assert_eq!(pool.held_bytes(), 0);
    }

    #[test]
    fn budget_denial_blocks_growth_but_not_existing_heap_space() {
        let mut pool = HeapPool::<u64>::default();
        let gpu = MockDevice::default();
        let (_, first) = pool.allocate((1, 1), fit(1, |_| 1, |_| Some(())), Some,
            |heap| assert!(gpu.resident.borrow_mut().insert(*heap))).unwrap();

        let (_, second) = pool.allocate((1, 1), fit(1, |_| 1, |_| Some(())),
            |_| panic!("existing heap does not need admission"),
            |_| panic!("existing heap is already resident")).unwrap();
        assert_eq!(first, second);
        assert_eq!(pool.slots[0].live, 2);

        let requested = Cell::new(0);
        assert!(pool.allocate::<()>((1, 1), fit(1, |_| 0, |_| None),
            |capacity| {
                requested.set(capacity);
                None
            },
            |_| panic!("denied heap must not be registered")).is_none());
        assert_eq!(requested.get(), 64 << 20);
        assert_eq!(pool.slots.len(), 1);
        assert_eq!(pool.slots[0].live, 2);
    }

    #[test]
    fn denied_texture_retries_only_after_generation_or_frame_backoff() {
        assert!(!retry_denied_texture((100, 2), 100, 2));
        assert!(!retry_denied_texture((100, 2), 107, 2));
        assert!(retry_denied_texture((100, 2), 108, 2));
        assert!(retry_denied_texture((100, 2), 100, 3));
    }

    #[test]
    fn a_transient_failure_is_retried_like_a_denial_and_a_permanent_one_stays() {
        let mut failures = TextureFailures::default();
        // Metal refused the allocation of resource 1 at frame 100.
        failures.record(1, MakeFailure::Transient, 100, 2);
        assert!(!failures.may_retry(1, 100, 2));
        assert!(!failures.may_retry(1, 107, 2));
        assert!(failures.may_retry(1, 108, 2), "after a bounded frame interval");
        assert!(failures.may_retry(1, 101, 3), "after reclamation");
        // An unsupported format or shape: its cached `None` is final.
        failures.record(2, MakeFailure::Permanent, 100, 2);
        assert!(!failures.may_retry(2, 10_000, 99));
        // Retried and failed for good: no longer retried.
        failures.record(1, MakeFailure::Permanent, 108, 2);
        assert!(!failures.may_retry(1, 10_000, 99));
        // Retried and refused again: a new back-off from that frame.
        failures.record(3, MakeFailure::Transient, 100, 2);
        failures.record(3, MakeFailure::Transient, 108, 2);
        assert!(!failures.may_retry(3, 110, 2));
        assert!(failures.may_retry(3, 116, 2));
        // The title released the resource: nothing is kept for its address.
        failures.forget(3);
        assert!(!failures.may_retry(3, 10_000, 99));
        // Never tried: no retry token (a texture that was made).
        assert!(!failures.may_retry(4, 10_000, 99));
    }

    /// A bindless slot over a texture the breaker refused: its entry is
    /// null until the retry after the back-off, which fills it.
    struct DeniedHeap {
        entries: Vec<u64>,
        records: Vec<Option<[u32; 2]>>,
        retries: TextureRetries,
        refuse_until: u64,
    }

    impl DeniedHeap {
        fn write(&mut self, slot: u32, key: [u32; 2], clock: RetryClock) -> bool {
            if clock.breaker || clock.frame < self.refuse_until {
                self.entries[slot as usize] = 0;
                self.retries.queue(slot, key, clock);
                return false;
            }
            self.entries[slot as usize] = 0x1000 + u64::from(key[0]);
            self.retries.clear(slot);
            true
        }

        fn boundary(&mut self, clock: RetryClock) -> RetryOutcome {
            let due = self.retries.take_due(clock, TEXTURE_RETRIES_PER_BOUNDARY);
            let records = self.records.clone();
            retry_due_slots(due, |slot| records[slot as usize], |_| true, |slot, key| self.write(slot, key, clock))
        }
    }

    fn clock(frame: u64, breaker: bool) -> RetryClock {
        RetryClock { frame, generation: 2, breaker }
    }

    #[test]
    fn a_slot_refused_transiently_holds_an_entry_after_the_retry_delay() {
        let mut heap = DeniedHeap {
            entries: vec![0; 8], records: vec![None; 8], retries: TextureRetries::default(), refuse_until: 105,
        };
        heap.records[3] = Some([77, 1]);
        // The title writes the descriptor once, while the breaker is latched.
        assert!(!heap.write(3, [77, 1], clock(100, true)));
        assert_eq!(heap.entries[3], 0);
        // Latched, then inside the back-off: nothing is encoded again.
        assert_eq!(heap.boundary(clock(110, true)), RetryOutcome::default());
        assert_eq!(heap.boundary(clock(107, false)), RetryOutcome::default());
        assert_eq!(heap.entries[3], 0);
        // Released and past the back-off: the same record fills the slot.
        assert_eq!(heap.boundary(clock(108, false)), RetryOutcome { filled: 1, dropped: 0 });
        assert_ne!(heap.entries[3], 0);
        assert_eq!(heap.retries.len(), 0);
    }

    #[test]
    fn a_slot_refused_again_waits_a_new_back_off() {
        let mut heap = DeniedHeap {
            entries: vec![0; 4], records: vec![Some([5, 1]); 4], retries: TextureRetries::default(), refuse_until: 120,
        };
        heap.write(1, [5, 1], clock(100, false));
        assert_eq!(heap.boundary(clock(108, false)), RetryOutcome::default());
        assert_eq!(heap.retries.len(), 1, "refused again: queued again");
        // The refusal at 108 backs off to 116.
        assert_eq!(heap.boundary(clock(115, false)), RetryOutcome::default());
        assert_eq!(heap.boundary(clock(116, false)), RetryOutcome::default());
        assert_eq!(heap.retries.len(), 1);
        assert_eq!(heap.boundary(clock(123, false)), RetryOutcome::default());
        assert_eq!(heap.boundary(clock(124, false)).filled, 1);
        assert_ne!(heap.entries[1], 0);
    }

    #[test]
    fn a_rewritten_or_dead_descriptor_drops_its_retry() {
        let mut heap = DeniedHeap {
            entries: vec![0; 8], records: vec![None; 8], retries: TextureRetries::default(), refuse_until: 105,
        };
        heap.records[2] = Some([9, 1]);
        heap.write(2, [9, 1], clock(100, false));
        // The title copies another descriptor over the slot.
        heap.records[2] = Some([10, 1]);
        assert_eq!(heap.boundary(clock(108, false)), RetryOutcome { filled: 0, dropped: 1 });
        assert_eq!(heap.entries[2], 0, "the stale record is not encoded");
        assert_eq!(heap.retries.len(), 0);
        // A view that died is dropped too.
        let mut retries = TextureRetries::default();
        retries.queue(4, [11, 1], clock(100, false));
        let due = retries.take_due(clock(108, false), 8);
        let outcome = retry_due_slots(due, |_| Some([11, 1]), |_| false, |_, _| panic!("dead view encoded"));
        assert_eq!(outcome, RetryOutcome { filled: 0, dropped: 1 });
        // An encode that succeeds before the retry clears it.
        heap.write(5, [12, 1], clock(100, false));
        heap.refuse_until = 0;
        heap.write(5, [12, 1], clock(101, false));
        assert_eq!(heap.retries.len(), 0);
    }

    #[test]
    fn the_retry_set_is_bounded() {
        let mut retries = TextureRetries::default();
        for slot in 0..TEXTURE_RETRY_CAP as u32 {
            assert_eq!(retries.queue(slot, [slot, 1], clock(1, false)), Queued::New);
        }
        assert_eq!(retries.queue(u32::MAX, [0, 1], clock(1, false)), Queued::Full);
        assert_eq!(retries.queue(0, [0, 1], clock(2, false)), Queued::Again);
        assert_eq!(retries.take_due(clock(100, false), TEXTURE_RETRIES_PER_BOUNDARY).len(), TEXTURE_RETRIES_PER_BOUNDARY);
        assert_eq!(retries.len(), TEXTURE_RETRY_CAP - TEXTURE_RETRIES_PER_BOUNDARY);
    }

    #[test]
    fn exhausted_class_skips_rechecks_until_retirement() {
        let mut pool = HeapPool::<u64>::default();
        let (_, reference) = pool.allocate((1024, 1), fit(1024, |_| 1024, |_| Some(())), Some, |_| {}).unwrap();
        assert!(pool.allocate::<()>((1024, 1), fit(1024, |_| 0, |_| None), |_| None, |_| {}).is_none());
        assert!(pool.allocate::<()>((1024, 1), fit(1024, |_| panic!("rechecked full class"), |_| None),
            |_| panic!("retried denied heap"), |_| {}).is_none());
        assert!(pool.release_ref(reference, false).is_none());
        assert!(pool.allocate((1024, 1), fit(1024, |_| 1024, |_| Some(())), |_| None, |_| {}).is_some());
    }

    #[test]
    fn new_alignment_can_find_space_after_growth_was_denied() {
        let mut pool = HeapPool::<u64>::default();
        pool.allocate((1024, 1), |_| (1024, Some(0)), |_| Some(0), |_| {}).unwrap();
        // Learn that the first heap is full at both alignments, while a
        // second heap can still serve requests.
        pool.allocate((1024, 2), |&id| if id == 0 { (0, None) } else { (1024, Some(id)) }, |_| Some(1), |_| {}).unwrap();
        assert!(pool.allocate::<()>((1024, 1), |_| (0, None), |_| None, |_| {}).is_none());
        // Growth is denied, but no denial at alignment 2 was recorded. Metal
        // can complete a delayed release even while the generation is stable.
        let (id, _) = pool.allocate((1024, 2), |&id| if id == 0 { (1024, Some(id)) } else { (0, None) },
            |_| panic!("growth remains denied"), |_| panic!("existing heap is resident")).unwrap();
        assert_eq!(id, 0);
    }

    #[test]
    fn failed_texture_creation_does_not_register_a_heap() {
        let mut pool = HeapPool::<u64>::default();
        assert!(pool.allocate::<()>((1, 1), fit(1, |_| 1, |_| None), Some, |_| panic!("registered unused heap")).is_none());
        assert!(pool.slots.is_empty());
    }
}

#[cfg(test)]
#[path = "metal_texture_heap_prune_tests.rs"]
mod prune_tests;
