//! The title texture refresh queues let go of evicted textures without waiting for their turn.
//!
//! `TitleTextureRefresh` keeps strong holds on the textures it checks for CPU
//! updates and drops one marked evicted (the title released it, or its
//! memory was remapped) only when it reaches the head of its queue. With 16
//! checks a frame and 11,000-17,000 queued, a released texture outlived the
//! route: 1.7-2.3 GiB of texture heaps held by textures outside the cache.
//!
//! The holds live in [`Slots`]; the queues carry handles into it (slot and
//! generation), and a tracked texture knows its handle. Marking a texture
//! evicted puts its handle on the [`Pending`] list; each frame the prune
//! takes at most [`Settings::max`] handles off that list and the slots they
//! still name, and never looks at a live texture. A handle whose slot was
//! taken, or reused by another texture since, names nothing: the head of
//! the queue skips it as it skipped an evicted entry. The holds taken go to
//! the `metal-refresh-drop` thread: a texture whose last hold that was
//! retires there as any other does when its last hold goes
//! (`MetalTexture::drop`), behind the submissions committed by the next
//! boundary. A texture marked evicted is not tracked again.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    /// Handles taken at most per frame (`VICTORY_METAL_REFRESH_PRUNE_MAX`, 256).
    pub(crate) max: usize,
}

impl Settings {
    /// The settings `var` gives. The prune is always on (run
    /// refresh-prune-1201e-2, 2026-12-01: 3D compression 51-56 vs 268-396
    /// MiB/s, allocated -3.5..-4.7 GiB, submit CPI -3..-6 %, delivery within
    /// noise, culling the same).
    pub(crate) fn parse(var: impl Fn(&str) -> Option<String>) -> Self {
        let num = |k: &str| var(k).and_then(|v| v.trim().parse::<u64>().ok());
        Self { max: num("VICTORY_METAL_REFRESH_PRUNE_MAX").unwrap_or(256).clamp(16, 1 << 16) as usize }
    }

    pub(crate) fn from_env() -> Self {
        static S: OnceLock<Settings> = OnceLock::new();
        *S.get_or_init(|| {
            let s = Self::parse(|k| std::env::var(k).ok());
            tracing::info!(max = s.max, "Metal: title texture refresh queues let go of evicted textures");
            s
        })
    }
}

/// A slot and its generation; never 0 (generations start at 1).
pub(crate) type Handle = u64;

/// Holds by handle. A slot taken bumps its generation, so an older handle
/// to it names nothing, whoever holds the slot since.
#[derive(Debug)]
pub(crate) struct Slots<T> {
    slots: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
    live: usize,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self { slots: Vec::new(), free: Vec::new(), live: 0 }
    }
}

fn handle(index: u32, generation: u32) -> Handle {
    (u64::from(generation) << 32) | u64::from(index)
}

fn parts(h: Handle) -> (usize, u32) {
    ((h & u64::from(u32::MAX)) as usize, (h >> 32) as u32)
}

impl<T> Slots<T> {
    pub(crate) fn insert(&mut self, item: T) -> Handle {
        self.live += 1;
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.1 = Some(item);
            return handle(index, slot.0);
        }
        self.slots.push((1, Some(item)));
        handle((self.slots.len() - 1) as u32, 1)
    }

    pub(crate) fn get(&self, h: Handle) -> Option<&T> {
        let (index, generation) = parts(h);
        self.slots.get(index).filter(|slot| slot.0 == generation)?.1.as_ref()
    }

    /// What `h` still names, out of its slot (which a later insert may reuse).
    pub(crate) fn take(&mut self, h: Handle) -> Option<T> {
        let (index, generation) = parts(h);
        let slot = self.slots.get_mut(index).filter(|slot| slot.0 == generation)?;
        let item = slot.1.take()?;
        slot.0 = slot.0.wrapping_add(1).max(1);
        self.free.push(index as u32);
        self.live -= 1;
        Some(item)
    }

    pub(crate) fn live(&self) -> usize {
        self.live
    }
}

/// Handles of evicted textures, oldest first.
#[derive(Debug, Default)]
pub(crate) struct Pending(VecDeque<Handle>);

impl Pending {
    pub(crate) fn push(&mut self, h: Handle) {
        if h != 0 {
            self.0.push_back(h);
        }
    }

    /// At most `max` handles, oldest first.
    pub(crate) fn take(&mut self, max: usize) -> Vec<Handle> {
        let n = self.0.len().min(max);
        self.0.drain(..n).collect()
    }
}

static PENDING: Mutex<Pending> = Mutex::new(Pending(VecDeque::new()));

/// A texture was marked evicted (`forget_texture`, a remap), `h` its handle
/// in the refresh queues (0: not queued).
pub(crate) fn note_evicted(h: Handle) {
    if h != 0 {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(h);
    }
}

/// The handles to take this frame.
pub(crate) fn take_pending(max: usize) -> Vec<Handle> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).take(max)
}

/// Whether a texture may enter a refresh queue: never
/// once marked evicted (its replacement is tracked when it is made).
pub(crate) fn may_track(evicted: bool) -> bool {
    !evicted
}

/// Drops `holds` on the `metal-refresh-drop` thread (here before it started
/// or if it stopped), timing the drops.
pub(crate) fn release<T: Send + 'static>(holds: Vec<T>) {
    if holds.is_empty() {
        return;
    }
    let boxed: Box<dyn Send> = Box::new(holds);
    match sender() {
        Some(tx) => {
            if let Err(back) = tx.send(boxed) {
                drop_timed(back.0);
            }
        }
        None => drop_timed(boxed),
    }
}

fn drop_timed(holds: Box<dyn Send>) {
    let at = std::time::Instant::now();
    drop(holds);
    let us = at.elapsed().as_micros() as u64;
    STATS.drop_us.fetch_add(us, Ordering::Relaxed);
    STATS.drop_max_us.fetch_max(us, Ordering::Relaxed);
}

#[cfg(windows)]
fn sender() -> Option<&'static std::sync::mpsc::Sender<Box<dyn Send>>> {
    static TX: OnceLock<Option<std::sync::mpsc::Sender<Box<dyn Send>>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn Send>>();
        let spawned = std::thread::Builder::new().name("metal-refresh-drop".into()).spawn(move || {
            while let Ok(holds) = rx.recv() {
                drop_timed(holds);
            }
        });
        match spawned {
            Ok(_) => Some(tx),
            Err(error) => {
                tracing::warn!(%error, "Metal: refresh drop thread did not start; pruned textures are dropped in place");
                None
            }
        }
    }).as_ref()
}

#[cfg(not(windows))]
fn sender() -> Option<&'static std::sync::mpsc::Sender<Box<dyn Send>>> {
    None
}

/// Running totals for the census line.
struct Stats {
    passes: AtomicU64,
    looked: AtomicU64,
    us: AtomicU64,
    max_us: AtomicU64,
    pruned: AtomicU64,
    bytes: AtomicU64,
    heap_bytes: AtomicU64,
    /// Heap bytes the pruned textures gave back to their heaps when released.
    heap_freed: AtomicU64,
    /// The drops on the `metal-refresh-drop` thread.
    drop_us: AtomicU64,
    drop_max_us: AtomicU64,
    /// Handles in the queues (tracked + idle) and live slots after the last pass.
    queued: AtomicU64,
    live: AtomicU64,
    /// Texture heaps a pruned texture was the last to leave, by class (64, 256 MiB).
    heaps_released: [AtomicU64; 2],
}

static STATS: Stats = Stats {
    passes: AtomicU64::new(0),
    looked: AtomicU64::new(0),
    us: AtomicU64::new(0),
    max_us: AtomicU64::new(0),
    pruned: AtomicU64::new(0),
    bytes: AtomicU64::new(0),
    heap_bytes: AtomicU64::new(0),
    heap_freed: AtomicU64::new(0),
    drop_us: AtomicU64::new(0),
    drop_max_us: AtomicU64::new(0),
    queued: AtomicU64::new(0),
    live: AtomicU64::new(0),
    heaps_released: [const { AtomicU64::new(0) }; 2],
};

/// A pass took `looked` handles off the list in `us` on the submit thread
/// and `pruned` textures of about `bytes` (`heap_bytes` in heaps) out of
/// their slots; `queued` handles and `live` slots are left.
pub(crate) fn note_pass(us: u64, looked: usize, pruned: usize, bytes: u64, heap_bytes: u64, queued: usize, live: usize) {
    STATS.passes.fetch_add(1, Ordering::Relaxed);
    STATS.looked.fetch_add(looked as u64, Ordering::Relaxed);
    STATS.us.fetch_add(us, Ordering::Relaxed);
    STATS.max_us.fetch_max(us, Ordering::Relaxed);
    STATS.pruned.fetch_add(pruned as u64, Ordering::Relaxed);
    STATS.bytes.fetch_add(bytes, Ordering::Relaxed);
    STATS.heap_bytes.fetch_add(heap_bytes, Ordering::Relaxed);
    STATS.queued.store(queued as u64, Ordering::Relaxed);
    STATS.live.store(live as u64, Ordering::Relaxed);
}

/// A pruned texture's storage was released: `size` bytes back in its heap,
/// which it left empty and was released, of `capacity`, if `released`.
pub(crate) fn note_released(size: u64, capacity: u64, released: bool) {
    STATS.heap_freed.fetch_add(size, Ordering::Relaxed);
    if released {
        STATS.heaps_released[usize::from(capacity >= 256 << 20)].fetch_add(1, Ordering::Relaxed);
    }
}

/// ` refresh_prune passes=… looked=… us=… max_us=… drop_us=… drop_max_us=… pruned=n/MiB heap_mib=… heap_freed_mib=… queue=handles/live heaps_released=n/MiB`:
/// `us` is the submit thread's part, `drop_*` the drop thread's;
/// `heap_freed_mib` what the released textures gave back inside their
/// heaps (space new textures take before a heap is made), `heaps_released`
/// the heaps a pruned texture was the last to leave.
pub(crate) fn write(out: &mut String) {
    use std::fmt::Write as _;
    let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let [small, large] = [l(&STATS.heaps_released[0]), l(&STATS.heaps_released[1])];
    let _ = write!(out,
        " refresh_prune passes={} looked={} us={} max_us={} drop_us={} drop_max_us={} pruned={}/{} heap_mib={} heap_freed_mib={} queue={}/{} heaps_released={}/{}",
        l(&STATS.passes), l(&STATS.looked), l(&STATS.us), l(&STATS.max_us), l(&STATS.drop_us), l(&STATS.drop_max_us),
        l(&STATS.pruned), l(&STATS.bytes) >> 20, l(&STATS.heap_bytes) >> 20, l(&STATS.heap_freed) >> 20,
        l(&STATS.queued), l(&STATS.live), small + large, (small * (64 << 20) + large * (256 << 20)) >> 20);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use super::*;

    struct Item {
        id: u32,
        evicted: AtomicBool,
        handle: AtomicU64,
    }

    /// The refresh state as `TitleTextureRefresh` keeps it: one queue of
    /// handles, the slots, the pending list.
    #[derive(Default)]
    struct Refresh {
        queue: VecDeque<Handle>,
        slots: Slots<Arc<Item>>,
        pending: Pending,
    }

    impl Refresh {
        fn track(&mut self, t: &Arc<Item>) {
            if may_track(t.evicted.load(Ordering::Acquire)) && t.handle.load(Ordering::Acquire) == 0 {
                let h = self.slots.insert(t.clone());
                t.handle.store(h, Ordering::Release);
                self.queue.push_back(h);
            }
        }

        /// As `forget_texture`: mark, and put the handle on the list.
        fn evict(&mut self, t: &Item) {
            t.evicted.store(true, Ordering::Release);
            self.pending.push(t.handle.load(Ordering::Acquire));
        }

        /// As the head of the queue: takes `n` handles, skips the empty
        /// ones, lets go of evicted entries, puts the live ones back.
        fn head(&mut self, n: usize) -> Vec<u32> {
            let mut dropped = Vec::new();
            for _ in 0..n {
                let Some(h) = self.queue.pop_front() else { break };
                let Some(t) = self.slots.get(h).cloned() else { continue };
                if t.evicted.load(Ordering::Acquire) {
                    self.slots.take(h);
                    t.handle.store(0, Ordering::Release);
                    dropped.push(t.id);
                    continue;
                }
                self.queue.push_back(h);
            }
            dropped
        }

        /// As the prune: at most `max` handles off the list, no other look.
        fn prune(&mut self, max: usize) -> (usize, Vec<u32>) {
            let handles = self.pending.take(max);
            let taken: Vec<_> = handles.iter().filter_map(|&h| self.slots.take(h)).collect();
            for t in &taken {
                t.handle.store(0, Ordering::Release);
            }
            (handles.len(), taken.iter().map(|t| t.id).collect())
        }

        fn live(&self) -> Vec<u32> {
            self.queue.iter().filter_map(|&h| self.slots.get(h)).map(|t| t.id).collect()
        }
    }

    fn item(id: u32) -> Arc<Item> {
        Arc::new(Item { id, evicted: AtomicBool::new(false), handle: AtomicU64::new(0) })
    }

    #[test]
    fn a_handle_names_only_its_own_occupant() {
        let mut slots = Slots::default();
        let a = slots.insert("a");
        assert_ne!(a, 0);
        assert_eq!(slots.get(a), Some(&"a"));
        assert_eq!(slots.take(a), Some("a"));
        assert_eq!(slots.take(a), None);
        // The slot is reused: the old handle does not name the new occupant.
        let b = slots.insert("b");
        assert_eq!(parts(a).0, parts(b).0);
        assert_eq!(slots.get(a), None);
        assert_eq!(slots.take(a), None);
        assert_eq!(slots.get(b), Some(&"b"));
        assert_eq!(slots.live(), 1);
    }

    #[test]
    fn marked_entries_leave_once_while_the_queue_turns_live_ones_keep_their_order_and_stale_handles_take_nothing() {
        let items: Vec<_> = (0..200).map(item).collect();
        let mut r = Refresh::default();
        for t in &items {
            r.track(t);
        }
        let mut left = Vec::new();
        let mut added = Vec::new();
        for frame in 0..60u32 {
            // Each frame marks two, the first of them twice, and the head
            // takes 16 slots.
            let (a, b) = ((frame * 3 % 200) as usize, ((frame * 7 + 1) % 200) as usize);
            r.evict(&items[a]);
            r.evict(&items[b]);
            r.evict(&items[a]);
            let (looked, taken) = r.prune(4);
            assert!(looked <= 4);
            left.extend(taken);
            left.extend(r.head(16));
            // A slot the prune freed goes to a new texture: the handles of
            // its old occupant still on the list do not take it.
            if frame % 10 == 0 {
                let new = item(1000 + frame);
                r.track(&new);
                added.push(new);
            }
        }
        while !r.pending.0.is_empty() {
            left.extend(r.prune(4).1);
        }
        let marked: BTreeSet<_> = items.iter().filter(|t| t.evicted.load(Ordering::Acquire)).map(|t| t.id).collect();
        let once: BTreeSet<_> = left.iter().copied().collect();
        assert_eq!(once.len(), left.len(), "none let go of twice");
        assert_eq!(once, marked, "every marked one, and only those");
        // Every new texture is still queued; the live originals went round in their order.
        let live = r.live();
        assert!(added.iter().all(|t| live.contains(&t.id)));
        let originals: Vec<_> = live.iter().copied().filter(|&id| id < 1000).collect();
        let start = originals.iter().position(|id| id == originals.iter().min().unwrap()).unwrap();
        let turned: Vec<_> = originals[start..].iter().chain(&originals[..start]).copied().collect();
        assert!(turned.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(originals.len() + marked.len(), items.len());
        // Marked again after leaving: offered again, not tracked.
        r.evict(&items[0]);
        r.track(&items[0]);
        assert!(!r.live().contains(&0));
        assert!(r.prune(4).1.is_empty());
    }

    #[test]
    fn settings_and_the_list() {
        assert_eq!(Settings::parse(|_| None), Settings { max: 256 });
        let mut p = Pending::default();
        p.push(0);
        p.push(5);
        p.push(6);
        assert_eq!(p.take(1), [5]);
        assert_eq!(p.take(8), [6]);
    }
}
