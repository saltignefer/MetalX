//! Bounded residency membership, independent of the Metal bridge.
//!
//! `MTLResidencySet::commit` is synchronous and costs about the same for one
//! change as for hundreds, so with batching on, adds only mark their shard
//! dirty and [`flush_before_submit`] commits each dirty shard once before a
//! command buffer is committed. Removals still commit immediately: callers
//! free the backing memory as soon as `remove` returns.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub(crate) const SHARD_CAPACITY: usize = 4096;
pub(crate) const COMMIT_BATCH: usize = 512;
// Metal permits 32 residency sets per command queue. Leave room for others.
pub(crate) const MAX_SHARDS: usize = 24;

/// Adds made but not yet committed, across every residency set in the process.
/// It drops only after the commit publishing them has returned, so a reader
/// that sees zero knows that every add made before has been committed.
#[cfg(windows)]
pub(crate) static UNCOMMITTED: AtomicUsize = AtomicUsize::new(0);

/// Commits the residency sets that hold uncommitted adds. Call it before a
/// command buffer is committed, so every allocation it can reach is resident.
pub(crate) fn flush_before_submit<T>(
    uncommitted: &AtomicUsize,
    sets: &Mutex<Vec<Weak<T>>>,
    mut flush: impl FnMut(&T),
) {
    if uncommitted.load(Ordering::Acquire) == 0 {
        return;
    }
    let live: Vec<Arc<T>> = {
        let mut sets = sets.lock().unwrap_or_else(|e| e.into_inner());
        sets.retain(|set| set.strong_count() != 0);
        sets.iter().filter_map(Weak::upgrade).collect()
    };
    // Each flush takes its set's lock, so it also waits out a commit another
    // thread is making before that thread lowers the count.
    for set in live {
        flush(&set);
    }
}

/// `VICTORY_METAL_COMMIT_STATS=1` counts the commits of the batched sets
/// (the ones a command buffer commit flushes) for the allocation totals.
pub(crate) fn commit_stats_enabled(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

/// Counted commits of the batched sets: cumulative, plus the largest since
/// the last [`CommitCounters::take`] (one allocation totals line).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitTotals {
    /// `op="flush"`: the adds a command buffer commit waits for.
    pub flushes: u64,
    pub flush_changes: u64,
    pub flush_us: u64,
    /// Growth of the set's allocated bytes over the flush; 0 when unknown.
    pub flush_bytes: u64,
    /// Removals, adds without batching, clears.
    pub others: u64,
    pub other_us: u64,
    /// Over 50 ms, every op.
    pub slow: u64,
    pub window_commits: u64,
    pub window_max_us: u64,
    pub window_max_bytes: u64,
}

pub(crate) struct CommitCounters {
    flushes: AtomicU64,
    flush_changes: AtomicU64,
    flush_us: AtomicU64,
    flush_bytes: AtomicU64,
    others: AtomicU64,
    other_us: AtomicU64,
    slow: AtomicU64,
    window_commits: AtomicU64,
    window_max_us: AtomicU64,
    window_max_bytes: AtomicU64,
}

pub(crate) static COMMIT_COUNTERS: CommitCounters = CommitCounters::new();

impl CommitCounters {
    pub(crate) const fn new() -> Self {
        Self {
            flushes: AtomicU64::new(0),
            flush_changes: AtomicU64::new(0),
            flush_us: AtomicU64::new(0),
            flush_bytes: AtomicU64::new(0),
            others: AtomicU64::new(0),
            other_us: AtomicU64::new(0),
            slow: AtomicU64::new(0),
            window_commits: AtomicU64::new(0),
            window_max_us: AtomicU64::new(0),
            window_max_bytes: AtomicU64::new(0),
        }
    }

    pub(crate) fn note(&self, op: &str, changes: usize, us: u64, bytes: u64) {
        if op == "flush" {
            self.flushes.fetch_add(1, Ordering::Relaxed);
            self.flush_changes.fetch_add(changes as u64, Ordering::Relaxed);
            self.flush_us.fetch_add(us, Ordering::Relaxed);
            self.flush_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.window_max_bytes.fetch_max(bytes, Ordering::Relaxed);
        } else {
            self.others.fetch_add(1, Ordering::Relaxed);
            self.other_us.fetch_add(us, Ordering::Relaxed);
        }
        if us > 50_000 {
            self.slow.fetch_add(1, Ordering::Relaxed);
        }
        self.window_commits.fetch_add(1, Ordering::Relaxed);
        self.window_max_us.fetch_max(us, Ordering::Relaxed);
    }

    /// The totals, and a new window for the per-line fields.
    pub(crate) fn take(&self) -> CommitTotals {
        CommitTotals {
            flushes: self.flushes.load(Ordering::Relaxed),
            flush_changes: self.flush_changes.load(Ordering::Relaxed),
            flush_us: self.flush_us.load(Ordering::Relaxed),
            flush_bytes: self.flush_bytes.load(Ordering::Relaxed),
            others: self.others.load(Ordering::Relaxed),
            other_us: self.other_us.load(Ordering::Relaxed),
            slow: self.slow.load(Ordering::Relaxed),
            window_commits: self.window_commits.swap(0, Ordering::Relaxed),
            window_max_us: self.window_max_us.swap(0, Ordering::Relaxed),
            window_max_bytes: self.window_max_bytes.swap(0, Ordering::Relaxed),
        }
    }
}

/// Whether `VICTORY_METAL_COMMIT_STATS=1` is set (read once).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn commit_stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| commit_stats_enabled(std::env::var_os("VICTORY_METAL_COMMIT_STATS").as_deref()))
}

/// The batched sets' commit totals since start; the window fields restart.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn commit_totals() -> CommitTotals {
    COMMIT_COUNTERS.take()
}

/// What asked for residency adds, for the residency commit census
/// (victory-gpu `VICTORY_METAL_TEXTURE_CLASSES=1`). A caller sets it around
/// its add with [`add_cause`]; adds outside any count as `other`.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddCause {
    Other = 0,
    TextureHeap256 = 1,
    TextureHeap64 = 2,
    Texture = 3,
    Wrapper = 4,
    Pool = 5,
    Staging = 6,
    RayTracing = 7,
}

/// Names of [`AddCause`], by its value.
#[cfg_attr(not(windows), allow(dead_code))]
pub const ADD_CAUSES: [&str; 8] = ["other", "heap_256mib", "heap_64mib", "texture", "wrapper", "pool", "staging", "rt"];

thread_local! {
    static CAUSE: Cell<usize> = const { Cell::new(0) };
}

/// The cause of this thread's residency adds until the guard drops.
#[cfg_attr(not(windows), allow(dead_code))]
pub struct CauseGuard(usize);

impl Drop for CauseGuard {
    fn drop(&mut self) {
        CAUSE.with(|cause| cause.set(self.0));
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub fn add_cause(cause: AddCause) -> CauseGuard {
    CauseGuard(CAUSE.with(|c| c.replace(cause as usize)))
}

/// Adds made under this guard are not counted: they were credited when
/// they were queued ([`credit_adds`]), by a caller that publishes them later.
const CREDITED: usize = usize::MAX;

#[cfg_attr(not(windows), allow(dead_code))]
pub fn credited_adds() -> CauseGuard {
    CauseGuard(CAUSE.with(|c| c.replace(CREDITED)))
}

/// Counts `count` adds under this thread's cause now, for a caller that
/// queues them and makes the add later under [`credited_adds`].
#[cfg_attr(not(windows), allow(dead_code))]
pub fn credit_adds(count: usize) {
    note_adds(count);
}

/// Adds since the last [`take_pending_causes`], by cause; counted only with
/// an observer set.
#[cfg_attr(not(windows), allow(dead_code))]
static PENDING: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_adds(count: usize) {
    if OBSERVER.get().is_some() {
        let cause = CAUSE.with(Cell::get);
        if cause != CREDITED {
            PENDING[cause].fetch_add(count as u64, Ordering::Relaxed);
        }
    }
}

/// The adds by cause since the last call (the first commit of a flush takes
/// them all: the flush commits every add made since the one before).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn take_pending_causes() -> [u64; 8] {
    std::array::from_fn(|i| PENDING[i].swap(0, Ordering::Relaxed))
}

/// One commit of a residency set on the submission path, for the observer:
/// the op (`flush`, `add`, `remove`, `clear`), its shard, the changes it
/// carried, its wall time, and the set's allocated bytes before and after.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitRecord {
    pub op: &'static str,
    pub shard: usize,
    pub changes: usize,
    pub us: u64,
    pub before: Option<u64>,
    pub after: Option<u64>,
}

#[cfg_attr(not(windows), allow(dead_code))]
static OBSERVER: std::sync::OnceLock<fn(&CommitRecord)> = std::sync::OnceLock::new();

/// Sets the commit observer once; later calls are ignored.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn set_commit_observer(observer: fn(&CommitRecord)) {
    let _ = OBSERVER.set(observer);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn observer() -> Option<fn(&CommitRecord)> {
    OBSERVER.get().copied()
}

#[derive(Clone, Copy)]
pub(crate) struct Commit {
    pub(crate) shard: usize,
    pub(crate) op: &'static str,
    pub(crate) changes: usize,
    pub(crate) shards: usize,
    pub(crate) unique_allocations: usize,
    pub(crate) shard_allocations: usize,
    pub(crate) removable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextureStorage {
    Root,
    Shared,
}

impl TextureStorage {
    pub(crate) fn residency_allocation<T>(self, make: impl FnOnce() -> T) -> Option<T> {
        match self {
            Self::Root => Some(make()),
            Self::Shared => None,
        }
    }
}

/// Drop registrations for allocations retired before their pending adds were
/// published. The caller still removes any committed membership by handle.
pub(crate) fn discard_pending_retired<T>(pending: &mut Vec<T>, retired: &[T], handle: impl Fn(&T) -> u64) {
    if pending.is_empty() || retired.is_empty() {
        return;
    }
    let retired: HashSet<_> = retired.iter().map(&handle).collect();
    pending.retain(|allocation| !retired.contains(&handle(allocation)));
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    pub active_sets: usize,
    pub unique_allocations: usize,
    pub max_allocations_per_set: usize,
    pub duplicate_adds_prevented: u64,
}

pub(crate) trait Shard {
    fn add(&self, handles: &[u64]);
    fn remove(&self, handles: &[u64]);
    fn clear(&self);
    fn allocated_bytes(&self) -> Option<u64>;
    fn commit(&self, commit: Commit);
}

struct Slot<S> {
    set: S,
    count: usize,
    removable: bool,
    committed_bytes: Cell<Option<u64>>,
    /// Adds in this set that wait for the next commit.
    uncommitted: usize,
}

/// Fast reads of the last complete snapshot. A commit invalidates it under
/// the membership lock. A cold read takes that lock and refreshes dirty shards.
pub(crate) struct ResidencyBytes(AtomicU64);

impl ResidencyBytes {
    fn cold() -> Self { Self(AtomicU64::new(u64::MAX)) }

    pub(crate) fn get(&self) -> Option<u64> {
        let bytes = self.0.load(Ordering::Acquire);
        (bytes != u64::MAX).then_some(bytes)
    }

    fn publish(&self, bytes: Option<u64>) {
        // A saturated sum still returns MAX to the caller. It just misses
        // the lock-free path on the next read.
        self.0.store(bytes.unwrap_or(u64::MAX), Ordering::Release);
    }
}

pub(crate) struct Shards<S> {
    slots: Vec<Slot<S>>,
    membership: HashMap<u64, usize>,
    duplicates: u64,
    pub(crate) bytes: Arc<ResidencyBytes>,
    /// Set when adds wait for a flush; `None` commits each add batch at once.
    deferred: Option<&'static AtomicUsize>,
}

impl<S: Shard> Shards<S> {
    pub(crate) fn new(first: S, deferred: Option<&'static AtomicUsize>) -> Self {
        Self {
            slots: vec![Slot {
                set: first,
                count: 0,
                removable: false,
                committed_bytes: Cell::new(None),
                uncommitted: 0,
            }],
            membership: HashMap::new(),
            duplicates: 0,
            bytes: Arc::new(ResidencyBytes::cold()),
            deferred,
        }
    }

    pub(crate) fn sets(&self) -> impl Iterator<Item = &S> {
        self.slots.iter().map(|slot| &slot.set)
    }

    pub(crate) fn allocated_bytes(&self) -> Option<u64> {
        let total = self.slots.iter().try_fold(0u64, |sum, slot| {
            let bytes = slot.committed_bytes.get().or_else(|| {
                let bytes = slot.set.allocated_bytes();
                slot.committed_bytes.set(bytes);
                bytes
            })?;
            Some(sum.saturating_add(bytes))
        });
        self.bytes.publish(total);
        total
    }

    pub(crate) fn stats(&self) -> ResidencyStats {
        ResidencyStats {
            active_sets: self.slots.len(),
            unique_allocations: self.membership.len(),
            max_allocations_per_set: self.slots.iter().map(|slot| slot.count).max().unwrap_or(0),
            duplicate_adds_prevented: self.duplicates,
        }
    }

    /// Adds that have not been committed yet.
    #[cfg(test)]
    fn uncommitted(&self) -> usize {
        self.slots.iter().map(|slot| slot.uncommitted).sum()
    }

    /// Commits `index`, reporting `changes`, and settles the adds it deferred.
    fn commit(&mut self, index: usize, op: &'static str, changes: usize) {
        let shards = self.slots.len();
        let unique_allocations = self.membership.len();
        let slot = &mut self.slots[index];
        slot.set.commit(Commit {
            shard: index, op, changes, shards, unique_allocations,
            shard_allocations: slot.count, removable: slot.removable,
        });
        slot.committed_bytes.set(None);
        self.bytes.publish(None);
        let settled = std::mem::take(&mut slot.uncommitted);
        if settled != 0 && let Some(uncommitted) = self.deferred {
            uncommitted.fetch_sub(settled, Ordering::Release);
        }
    }

    pub(crate) fn add(&mut self, handles: &[u64], removable: bool, mut new_set: impl FnMut() -> S) -> bool {
        let mut seen = HashSet::new();
        let mut unique = Vec::new();
        for &handle in handles {
            if self.membership.contains_key(&handle) || !seen.insert(handle) {
                self.duplicates += 1;
            } else {
                unique.push(handle);
            }
        }
        let mut overflowed = false;
        let mut remaining = unique.as_slice();
        while !remaining.is_empty() {
            // Reserve one slot for the other kind until it exists.
            let limit = MAX_SHARDS - usize::from(!self.slots.iter().any(|slot| slot.removable != removable));
            let index = if self.slots.len() >= limit {
                self.slots.iter().enumerate()
                    .filter(|(_, slot)| slot.removable == removable)
                    .min_by_key(|(_, slot)| slot.count)
                    .expect("a shard of this kind exists")
                    .0
            } else {
                self.slots.iter().position(|slot| slot.removable == removable && slot.count < SHARD_CAPACITY)
                    .unwrap_or_else(|| {
                        self.slots.push(Slot { set: new_set(), count: 0, removable, committed_bytes: Cell::new(None), uncommitted: 0 });
                        self.bytes.publish(None);
                        self.slots.len() - 1
                    })
            };
            let slot = &mut self.slots[index];
            let space = SHARD_CAPACITY.saturating_sub(slot.count);
            overflowed |= space == 0;
            let count = remaining.len().min(COMMIT_BATCH).min(if space == 0 { COMMIT_BATCH } else { space });
            let (batch, rest) = remaining.split_at(count);
            slot.set.add(batch);
            slot.count += batch.len();
            for &handle in batch {
                self.membership.insert(handle, index);
            }
            match self.deferred {
                Some(uncommitted) => {
                    self.slots[index].uncommitted += batch.len();
                    uncommitted.fetch_add(batch.len(), Ordering::AcqRel);
                }
                None => self.commit(index, "add", batch.len()),
            }
            remaining = rest;
        }
        overflowed
    }

    /// Commits every shard holding deferred adds once; returns the commits made.
    pub(crate) fn flush(&mut self) -> usize {
        let mut commits = 0;
        for index in 0..self.slots.len() {
            let changes = self.slots[index].uncommitted;
            if changes != 0 {
                self.commit(index, "flush", changes);
                commits += 1;
            }
        }
        commits
    }

    pub(crate) fn remove(&mut self, handles: &[u64]) {
        let mut by_shard = BTreeMap::<usize, Vec<u64>>::new();
        let mut seen = HashSet::new();
        for handle in handles {
            if let Some(&index) = self.membership.get(handle) {
                if !self.slots[index].removable {
                    #[cfg(windows)]
                    tracing::warn!(handle, "attempt to remove permanent residency allocation");
                    continue;
                }
                if seen.insert(*handle) {
                    by_shard.entry(index).or_default().push(*handle);
                }
            }
        }
        for (index, handles) in by_shard {
            for batch in handles.chunks(COMMIT_BATCH) {
                let slot = &mut self.slots[index];
                slot.set.remove(batch);
                slot.count -= batch.len();
                for handle in batch {
                    self.membership.remove(handle);
                }
                // The caller frees the memory next, so the removal lands now.
                let changes = batch.len() + slot.uncommitted;
                self.commit(index, "remove", changes);
            }
        }
    }

    /// Empties and commits every shard, deferred adds included.
    pub(crate) fn clear_all(&mut self) {
        self.membership.clear();
        for index in 0..self.slots.len() {
            let count = std::mem::take(&mut self.slots[index].count);
            if count == 0 { continue; }
            self.slots[index].set.clear();
            self.commit(index, "clear", count);
        }
    }
}

impl<S> Drop for Shards<S> {
    /// A dropped set will never commit; stop it from holding submits on the flush path.
    fn drop(&mut self) {
        let settled: usize = self.slots.iter().map(|slot| slot.uncommitted).sum();
        if settled != 0 && let Some(uncommitted) = self.deferred {
            uncommitted.fetch_sub(settled, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct MockShard {
        live: RefCell<HashSet<u64>>,
        pending: RefCell<usize>,
        commits: RefCell<Vec<usize>>,
        bytes: Cell<u64>,
        unavailable: Cell<bool>,
        queries: Cell<usize>,
        ops: RefCell<Vec<&'static str>>,
    }

    impl Shard for MockShard {
        fn add(&self, handles: &[u64]) {
            let mut live = self.live.borrow_mut();
            for &handle in handles {
                assert!(live.insert(handle));
            }
            *self.pending.borrow_mut() += handles.len();
        }
        fn remove(&self, handles: &[u64]) {
            for handle in handles {
                assert!(self.live.borrow_mut().remove(handle));
            }
            *self.pending.borrow_mut() += handles.len();
        }
        fn clear(&self) {
            let mut live = self.live.borrow_mut();
            // Clearing cancels uncommitted adds; what the commit drops is what was live.
            *self.pending.borrow_mut() = live.len();
            live.clear();
        }
        fn allocated_bytes(&self) -> Option<u64> {
            self.queries.set(self.queries.get() + 1);
            (!self.unavailable.get()).then(|| self.bytes.get())
        }
        fn commit(&self, commit: Commit) {
            self.bytes.set(self.live.borrow().iter().copied().fold(0, u64::saturating_add));
            let count = self.pending.replace(0);
            assert_eq!(count, commit.changes);
            assert!(["add", "remove", "flush", "clear"].contains(&commit.op));
            assert!(commit.shard < commit.shards);
            assert!(commit.unique_allocations >= self.live.borrow().len());
            assert_eq!(commit.shard_allocations, self.live.borrow().len());
            if commit.op == "remove" { assert!(commit.removable); }
            if commit.op == "add" {
                assert!((1..=COMMIT_BATCH).contains(&count));
            }
            self.commits.borrow_mut().push(count);
            self.ops.borrow_mut().push(commit.op);
        }
    }

    #[test]
    fn an_add_cause_holds_until_its_guard_drops_and_nests() {
        let read = || CAUSE.with(Cell::get);
        assert_eq!(read(), AddCause::Other as usize);
        {
            let _heap = add_cause(AddCause::TextureHeap256);
            assert_eq!(read(), 1);
            {
                let _wrapper = add_cause(AddCause::Wrapper);
                assert_eq!(read(), 4);
            }
            assert_eq!(read(), 1);
        }
        assert_eq!(read(), 0);
        assert_eq!(ADD_CAUSES[AddCause::RayTracing as usize], "rt");
        // Without an observer nothing is counted.
        note_adds(5);
        assert_eq!(take_pending_causes(), [0; 8]);
    }

    #[test]
    fn commit_counters_split_flushes_and_restart_the_window() {
        assert!(commit_stats_enabled(Some(OsStr::new("1"))));
        assert!(!commit_stats_enabled(None));
        assert!(!commit_stats_enabled(Some(OsStr::new("0"))));
        let counters = CommitCounters::new();
        counters.note("flush", 2, 80_000, 256 << 20);
        counters.note("flush", 1, 300, 0);
        counters.note("remove", 4, 60_000, 0);
        let totals = counters.take();
        assert_eq!(totals, CommitTotals {
            flushes: 2, flush_changes: 3, flush_us: 80_300, flush_bytes: 256 << 20,
            others: 1, other_us: 60_000, slow: 2,
            window_commits: 3, window_max_us: 80_000, window_max_bytes: 256 << 20,
        });
        counters.note("flush", 1, 10, 1 << 20);
        let next = counters.take();
        assert_eq!((next.flushes, next.slow, next.flush_bytes), (3, 2, (256 << 20) + (1 << 20)));
        assert_eq!((next.window_commits, next.window_max_us, next.window_max_bytes), (1, 10, 1 << 20));
    }

    #[test]
    fn bytes_follow_commits_and_only_changed_shards_are_queried() {
        static DIRTY: AtomicUsize = AtomicUsize::new(0);
        let mut sets = Shards::new(MockShard::default(), Some(&DIRTY));
        let total = sets.bytes.clone();
        sets.add(&[10, 20], false, MockShard::default);
        sets.add(&[30, 30], true, MockShard::default);
        assert_eq!(sets.allocated_bytes(), Some(0));
        assert_eq!(total.get(), Some(0));
        sets.flush();
        assert_eq!(total.get(), None);
        assert_eq!(sets.allocated_bytes(), Some(60));
        sets.add(&[40], true, MockShard::default);
        assert_eq!(total.get(), Some(60));
        sets.remove(&[30]);
        assert_eq!(sets.allocated_bytes(), Some(70));
        assert_eq!(sets.allocated_bytes(), Some(70));
        assert_eq!(sets.slots[0].set.queries.get(), 2);
        assert_eq!(sets.slots[1].set.queries.get(), 3);
        sets.clear_all();
        assert_eq!(sets.allocated_bytes(), Some(0));
        assert_eq!(total.get(), Some(0));
    }

    #[test]
    fn failed_byte_queries_retry_and_an_overflowing_total_saturates() {
        let mut sets = Shards::new(MockShard::default(), None);
        sets.add(&[u64::MAX], false, MockShard::default);
        sets.add(&[1], true, MockShard::default);
        sets.slots[1].set.unavailable.set(true);
        assert_eq!(sets.allocated_bytes(), None);
        sets.slots[1].set.unavailable.set(false);
        assert_eq!(sets.allocated_bytes(), Some(u64::MAX));
        assert_eq!(sets.slots[0].set.queries.get(), 1);
        sets.remove(&[1]);
        assert_eq!(sets.allocated_bytes(), Some(u64::MAX));
    }

    #[test]
    fn derived_texture_views_do_not_register_allocations() {
        let mut sets = Shards::new(MockShard::default(), None);
        let handles: Vec<_> = [
            (TextureStorage::Root, 1),
            (TextureStorage::Shared, 2),
            (TextureStorage::Shared, 3),
        ]
        .into_iter()
        .filter_map(|(storage, handle)| storage.residency_allocation(|| handle))
        .collect();
        sets.add(&handles, false, MockShard::default);
        assert_eq!(sets.stats().unique_allocations, 1);
        assert_eq!(*sets.slots[0].set.live.borrow(), HashSet::from([1]));
    }

    #[test]
    fn pending_retirement_cancels_only_unpublished_registration() {
        let mut sets = Shards::new(MockShard::default(), None);
        sets.add(&[1], true, MockShard::default);
        let mut pending = vec![1, 2, 3, 4, 4];
        let retired = [1, 2, 4];
        discard_pending_retired(&mut pending, &retired, |handle| *handle);
        sets.remove(&retired);
        assert_eq!(pending, [3]);
        assert!(sets.slots[1].set.live.borrow().is_empty());
        assert_eq!(*sets.slots[1].set.commits.borrow(), [1, 1]);
        sets.add(&pending, true, MockShard::default);
        assert_eq!(*sets.slots[1].set.live.borrow(), HashSet::from([3]));
        assert_eq!(*sets.slots[1].set.commits.borrow(), [1, 1, 1]);

        // All three are retired before any residency add or submission.
        let mut pending = vec![5, 6, 7];
        let retired = pending.clone();
        discard_pending_retired(&mut pending, &retired, |handle| *handle);
        sets.remove(&retired);
        sets.add(&pending, true, MockShard::default);
        assert!(pending.is_empty());
        assert_eq!(*sets.slots[1].set.commits.borrow(), [1, 1, 1]);
        assert_eq!(*sets.slots[1].set.live.borrow(), HashSet::from([3]));
    }

    #[test]
    fn cancelling_pending_only_retirements_avoids_a_deferred_commit() {
        let uncommitted = counter();
        let mut baseline = Shards::new(MockShard::default(), Some(uncommitted));
        let mut candidate = Shards::new(MockShard::default(), Some(uncommitted));
        let retired: Vec<_> = (1..=128).collect();
        baseline.add(&retired, true, MockShard::default);
        baseline.remove(&retired);
        let mut pending = retired.clone();
        discard_pending_retired(&mut pending, &retired, |handle| *handle);
        candidate.remove(&retired);
        candidate.add(&pending, true, MockShard::default);
        assert_eq!(baseline.stats().unique_allocations, 0);
        assert_eq!(candidate.stats().unique_allocations, 0);
        assert_eq!(uncommitted.load(Ordering::Acquire), 0);
        assert_eq!(*baseline.slots[1].set.commits.borrow(), [256]);
        assert!(candidate.sets().all(|set| set.commits.borrow().is_empty()));
        assert!(baseline.sets().all(|set| set.live.borrow().is_empty()));
        assert!(candidate.sets().all(|set| set.live.borrow().is_empty()));
        println!("128 unpublished retirements: 128 adds and 128 removals -> zero; 1 commit -> zero");
    }

    #[test]
    fn duplicate_handles_are_registered_only_once_across_calls_and_shards() {
        let mut sets = Shards::new(MockShard::default(), None);
        sets.add(&[1, 1, 2], false, MockShard::default);
        sets.add(&[2, 3, 3], true, MockShard::default);
        assert_eq!(
            sets.stats(),
            ResidencyStats {
                active_sets: 2,
                unique_allocations: 3,
                max_allocations_per_set: 2,
                duplicate_adds_prevented: 3,
            }
        );
        assert_eq!(*sets.slots[0].set.live.borrow(), HashSet::from([1, 2]));
        assert_eq!(*sets.slots[1].set.live.borrow(), HashSet::from([3]));
        sets.add(&[1, 2, 3], false, || {
            panic!("duplicate-only add created a shard")
        });
        assert_eq!(*sets.slots[0].set.commits.borrow(), vec![2]);
        assert_eq!(*sets.slots[1].set.commits.borrow(), vec![1]);
        assert_eq!(sets.stats().duplicate_adds_prevented, 6);
    }

    #[test]
    fn full_permanent_shards_are_sealed_and_every_commit_is_bounded() {
        let mut sets = Shards::new(MockShard::default(), None);
        let handles: Vec<_> = (1..=8193).collect();
        sets.add(&handles[..4095], false, MockShard::default);
        sets.add(&handles[4095..], false, MockShard::default);
        assert_eq!(sets.stats().active_sets, 3);
        assert_eq!(sets.stats().unique_allocations, 8193);
        assert_eq!(sets.stats().max_allocations_per_set, 4096);
        let sealed_commits = sets.slots[0].set.commits.borrow().clone();
        let second_commits = sets.slots[1].set.commits.borrow().clone();
        assert_eq!(sealed_commits.iter().sum::<usize>(), 4096);
        assert_eq!(second_commits, vec![512; 8]);
        sets.add(&[1, 4097, 8194], false, MockShard::default);
        assert_eq!(*sets.slots[0].set.commits.borrow(), sealed_commits);
        assert_eq!(*sets.slots[1].set.commits.borrow(), second_commits);
        assert_eq!(sets.stats().unique_allocations, 8194);
        assert_eq!(sets.stats().duplicate_adds_prevented, 2);
        assert_eq!(sets.sets().count(), 3);
    }

    #[test]
    fn captured_workload_registers_only_root_allocations() {
        let mut sets = Shards::new(MockShard::default(), None);
        let roots = (1..=47_474).map(|handle| (TextureStorage::Root, handle));
        let views = (47_475..=79_248).map(|handle| (TextureStorage::Shared, handle));
        let allocations: Vec<_> = roots
            .chain(views)
            .filter_map(|(storage, handle)| storage.residency_allocation(|| handle))
            .collect();
        sets.add(&allocations, false, MockShard::default);
        assert_eq!(
            sets.stats(),
            ResidencyStats {
                active_sets: 12,
                unique_allocations: 47_474,
                max_allocations_per_set: SHARD_CAPACITY,
                duplicate_adds_prevented: 0,
            }
        );
        assert_eq!(
            sets.sets()
                .map(|set| set.live.borrow().len())
                .sum::<usize>(),
            47_474
        );
    }

    #[test]
    fn retired_texture_roots_leave_reusable_shards_only_after_completion() {
        let mut sets = Shards::new(MockShard::default(), None);
        let mut retirement = crate::retire::Retirement::new();
        let textures: Vec<_> = (2..=8194).map(|handle| (TextureStorage::Root, handle))
            .chain([(TextureStorage::Shared, 8195)]).collect();
        let roots: Vec<_> = textures.iter().filter_map(|&(storage, handle)| storage.residency_allocation(|| handle)).collect();
        sets.add(&[1], false, MockShard::default);
        retirement.retire(textures, 1 << 20);
        // The allocation may be released before pending residency is published.
        sets.add(&roots, true, MockShard::default);
        retirement.seal(10);
        assert!(retirement.take(9).is_empty());
        assert_eq!(sets.stats().unique_allocations, 8194);
        let retired_roots: Vec<_> = retirement.take(10).into_iter().flatten()
            .filter_map(|(storage, handle)| storage.residency_allocation(|| handle)).collect();
        sets.remove(&retired_roots);
        assert_eq!(sets.stats().unique_allocations, 1);
        assert_eq!(sets.stats().active_sets, 4);
        sets.add(&roots, true, MockShard::default);
        assert_eq!(sets.stats().active_sets, 4);
        assert_eq!(sets.stats().unique_allocations, 8194);
    }

    #[test]
    fn shard_cap_reserves_the_other_kind_and_balances_overflow() {
        for removable in [false, true] {
            let mut sets = Shards::new(MockShard::default(), None);
            let full_shards = MAX_SHARDS - 1;
            let count = full_shards * SHARD_CAPACITY;
            let handles: Vec<_> = (1..=count as u64).collect();
            assert!(!sets.add(&handles, removable, MockShard::default));
            let overflow: Vec<_> = (count as u64 + 1..=count as u64 + 2 * COMMIT_BATCH as u64).collect();
            assert!(sets.add(&overflow, removable, || panic!("cap exceeded")));
            let matching: Vec<_> = sets.slots.iter().filter(|slot| slot.removable == removable).collect();
            assert_eq!(matching.len(), full_shards);
            assert_eq!(matching[0].count, SHARD_CAPACITY + COMMIT_BATCH);
            assert_eq!(matching[1].count, SHARD_CAPACITY + COMMIT_BATCH);
            assert!(!sets.add(&[u64::MAX], !removable, MockShard::default));
            assert_eq!(sets.stats().active_sets, MAX_SHARDS);
            assert!(sets.add(&[u64::MAX - 1], removable, || panic!("cap exceeded")));
            assert_eq!(sets.stats().active_sets, MAX_SHARDS);
            assert_eq!(sets.slots.iter().filter(|slot| slot.removable == removable).nth(2).unwrap().count, SHARD_CAPACITY + 1);
            assert_eq!(sets.stats().unique_allocations, count + 2 * COMMIT_BATCH + 2);
            sets.clear_all();
            assert!(sets.sets().all(|set| set.live.borrow().is_empty()));
            assert_eq!(sets.sets().filter(|set| set.ops.borrow().last() == Some(&"clear")).count(), MAX_SHARDS);
            assert_eq!(sets.stats().unique_allocations, 0);
            assert_eq!(sets.stats().max_allocations_per_set, 0);
        }
    }

    #[test]
    fn at_cap_adds_use_the_least_full_matching_shard_even_below_capacity() {
        let mut sets = Shards::new(MockShard::default(), None);
        let handles: Vec<_> = (1..=((MAX_SHARDS - 1) * SHARD_CAPACITY) as u64).collect();
        sets.add(&handles, true, MockShard::default);
        sets.remove(&[1, SHARD_CAPACITY as u64 + 1, SHARD_CAPACITY as u64 + 2]);
        assert!(!sets.add(&[u64::MAX], true, || panic!("cap exceeded")));
        assert_eq!(sets.membership[&u64::MAX], 2);
        assert_eq!(sets.stats().active_sets, MAX_SHARDS);
    }

    #[test]
    fn permanent_removal_does_not_change_membership() {
        let mut sets = Shards::new(MockShard::default(), None);
        sets.add(&[1], false, MockShard::default);
        sets.remove(&[1]);
        assert_eq!(sets.stats().unique_allocations, 1);
        assert_eq!(*sets.slots[0].set.live.borrow(), HashSet::from([1]));
    }

    #[test]
    fn retired_buffers_are_removed_in_bounded_batches_and_shards_are_reused() {
        let mut sets = Shards::new(MockShard::default(), None);
        sets.add(&[1], false, MockShard::default);
        let handles: Vec<_> = (2..=8194).collect();
        sets.add(&handles, true, MockShard::default);
        sets.remove(&handles);
        sets.remove(&handles);
        assert_eq!(sets.stats().unique_allocations, 1);
        assert_eq!(sets.stats().active_sets, 4);
        sets.add(&handles, true, MockShard::default);
        assert_eq!(sets.stats().active_sets, 4);
        assert_eq!(sets.stats().unique_allocations, 8194);
        assert_eq!(*sets.slots[0].set.commits.borrow(), vec![1]);
    }

    fn counter() -> &'static AtomicUsize {
        Box::leak(Box::new(AtomicUsize::new(0)))
    }

    #[test]
    fn immediate_mode_commits_every_add() {
        let mut sets = Shards::new(MockShard::default(), None);
        for handle in 1..=3 {
            sets.add(&[handle], false, MockShard::default);
        }
        assert_eq!(*sets.slots[0].set.commits.borrow(), vec![1, 1, 1]);
        assert_eq!(sets.uncommitted(), 0);
        assert_eq!(sets.flush(), 0);
    }

    #[test]
    fn deferred_adds_wait_for_one_flush_commit_per_dirty_shard() {
        let uncommitted = counter();
        let mut sets = Shards::new(MockShard::default(), Some(uncommitted));
        for handle in 1..=100 {
            sets.add(&[handle], true, MockShard::default);
        }
        sets.add(&(101..=5196).collect::<Vec<_>>(), false, MockShard::default);
        assert!(sets.sets().all(|set| set.commits.borrow().is_empty()));
        assert_eq!(sets.uncommitted(), 5196);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 5196);
        // Membership is published to the sets at once; only the commit waits.
        assert_eq!(sets.sets().map(|set| set.live.borrow().len()).sum::<usize>(), 5196);
        assert_eq!(sets.flush(), 3);
        let commits: Vec<_> = sets.sets().map(|set| set.commits.borrow().clone()).collect();
        assert_eq!(commits, vec![vec![4096], vec![100], vec![1000]]);
        assert!(sets.sets().all(|set| *set.ops.borrow() == ["flush"]));
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
        assert_eq!(sets.flush(), 0);
        // Duplicate-only adds leave nothing to commit.
        sets.add(&[1, 2, 101], true, || panic!("duplicate-only add created a shard"));
        assert_eq!(sets.flush(), 0);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn removal_commits_at_once_with_the_deferred_adds_of_its_shard() {
        let uncommitted = counter();
        let mut sets = Shards::new(MockShard::default(), Some(uncommitted));
        sets.add(&[1], false, MockShard::default);
        sets.add(&[2, 3, 4], true, MockShard::default);
        sets.remove(&[3]);
        // The removable shard committed its three adds and the removal together.
        assert_eq!(*sets.slots[1].set.commits.borrow(), vec![4]);
        assert_eq!(*sets.slots[1].set.ops.borrow(), ["remove"]);
        assert_eq!(*sets.slots[1].set.live.borrow(), HashSet::from([2, 4]));
        // The permanent shard still waits for its flush.
        assert!(sets.slots[0].set.commits.borrow().is_empty());
        assert_eq!(uncommitted.load(Ordering::Relaxed), 1);
        assert_eq!(sets.flush(), 1);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn large_removals_stay_bounded_and_settle_deferred_adds_once() {
        let uncommitted = counter();
        let mut sets = Shards::new(MockShard::default(), Some(uncommitted));
        let handles: Vec<_> = (1..=1100).collect();
        sets.add(&handles, true, MockShard::default);
        sets.remove(&handles);
        assert_eq!(*sets.slots[1].set.commits.borrow(), vec![512 + 1100, 512, 76]);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
        assert_eq!(sets.stats().unique_allocations, 0);
    }

    #[test]
    fn clear_settles_deferred_adds() {
        let uncommitted = counter();
        let mut sets = Shards::new(MockShard::default(), Some(uncommitted));
        sets.add(&[1, 2], false, MockShard::default);
        sets.add(&[3], true, MockShard::default);
        sets.clear_all();
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
        assert_eq!(sets.uncommitted(), 0);
        assert_eq!(sets.flush(), 0);
        assert!(sets.sets().all(|set| *set.ops.borrow() == ["clear"]));
    }

    #[test]
    fn dropping_a_set_with_deferred_adds_settles_the_count() {
        let uncommitted = counter();
        let mut sets = Shards::new(MockShard::default(), Some(uncommitted));
        sets.add(&[1, 2, 3], true, MockShard::default);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 3);
        drop(sets);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn submit_flushes_only_when_adds_are_pending() {
        let uncommitted = counter();
        let first = Arc::new(Mutex::new(Shards::new(MockShard::default(), Some(uncommitted))));
        let dropped = Arc::new(Mutex::new(Shards::new(MockShard::default(), Some(uncommitted))));
        let registry = Mutex::new(vec![Arc::downgrade(&first), Arc::downgrade(&dropped)]);
        let mut flushes = 0;
        let mut submit = || flush_before_submit(uncommitted, &registry, |set: &Mutex<Shards<MockShard>>| {
            flushes += 1;
            set.lock().unwrap().flush();
        });
        drop(dropped);
        submit();
        first.lock().unwrap().add(&[1], false, MockShard::default);
        submit();
        submit();
        assert_eq!(flushes, 1);
        assert_eq!(registry.lock().unwrap().len(), 1);
        assert_eq!(*first.lock().unwrap().slots[0].set.commits.borrow(), vec![1]);
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
    }

    /// A thread-safe shard that publishes its committed allocations to a
    /// view shared by every shard, read without the residency lock.
    struct SyncShard {
        staged: Mutex<HashSet<u64>>,
        committed: Arc<Mutex<HashSet<u64>>>,
    }

    impl SyncShard {
        fn new(committed: &Arc<Mutex<HashSet<u64>>>) -> Self {
            Self { staged: Mutex::default(), committed: Arc::clone(committed) }
        }
    }

    impl Shard for SyncShard {
        fn allocated_bytes(&self) -> Option<u64> { None }
        fn add(&self, handles: &[u64]) {
            self.staged.lock().unwrap().extend(handles);
        }
        fn remove(&self, handles: &[u64]) {
            let mut staged = self.staged.lock().unwrap();
            for handle in handles {
                staged.remove(handle);
            }
        }
        fn clear(&self) {
            self.staged.lock().unwrap().clear();
        }
        fn commit(&self, _: Commit) {
            // Widen the window in which another thread could submit too early.
            std::thread::sleep(std::time::Duration::from_micros(200));
            self.committed.lock().unwrap().extend(self.staged.lock().unwrap().iter());
        }
    }

    #[test]
    fn concurrent_submits_never_see_an_uncommitted_add() {
        let uncommitted = counter();
        let committed = Arc::new(Mutex::new(HashSet::new()));
        let set = Arc::new(Mutex::new(Shards::new(SyncShard::new(&committed), Some(uncommitted))));
        let registry = Arc::new(Mutex::new(vec![Arc::downgrade(&set)]));
        let threads: Vec<_> = (0..8u64).map(|thread| {
            let (set, registry, committed) = (Arc::clone(&set), Arc::clone(&registry), Arc::clone(&committed));
            std::thread::spawn(move || {
                for i in 0..200 {
                    let handle = thread * 1_000 + i + 1;
                    set.lock().unwrap().add(&[handle], i % 2 == 0, || SyncShard::new(&committed));
                    flush_before_submit(uncommitted, &registry, |set: &Mutex<Shards<SyncShard>>| {
                        set.lock().unwrap().flush();
                    });
                    // Without the residency lock, as a command buffer commit runs.
                    assert!(committed.lock().unwrap().contains(&handle), "submitted before {handle} was committed");
                }
            })
        }).collect();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(uncommitted.load(Ordering::Relaxed), 0);
        assert_eq!(committed.lock().unwrap().len(), 1600);
        assert_eq!(set.lock().unwrap().stats().unique_allocations, 1600);
    }
}
