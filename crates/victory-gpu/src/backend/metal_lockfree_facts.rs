//! W12-236 `VICTORY_METAL_LOCKFREE_FACTS` (off by default; `shadow`, `1`):
//! the compute hazard planner's slot probes (`metal_ccs_hazards::bindings::
//! collect_in`) read a lock-free table of slot facts instead of the heap
//! entries under the global `heaps` mutex, and the facts of a view record
//! from a lock-free cache instead of the views lock.
//!
//! Stage 1 of driving the `heaps` lock to <= 1% of a frame: the W12-235
//! bench (`heap_lock_bench.exe` on M3 Max under Wine) measured
//! `collect_in` at 8.37 ms a frame under the lock and 0.59 ms over a
//! 32-byte seqlock cell per slot, with 0 torn reads in 7.09M.
//!
//! Two tables:
//! - [`SlotFactsTable`], one per Metal view heap (`MetalHeap::facts`), one
//!   [`SlotFactCell`] of 32 bytes per slot below the heap's title-memory run
//!   (`memory_base`: title slots, the clamp slot, the twins), in pages of
//!   [`PAGE`] cells made on first write (`OnceLock`): a page is never moved
//!   or freed while the heap lives, and heaps are never freed, so a reader's
//!   reference to a cell stays valid with no lock. A cell holds what
//!   `MetalBackend::slot_view_locked` reads under the lock: the entry's
//!   `gpu_va` and `metadata`, and the live record key
//!   (`metal_ccs_hazards::live_slot_key` with pool keys) with the pure
//!   index's `gpu_pool` it was resolved under.
//! - [`RecordFacts`], one process-wide cache by views-table record index:
//!   the [`ViewFacts`] of a live table record `[i, generation]`. A table
//!   record's view never changes while its generation is live (a new view
//!   takes a new generation, `forget` frees it first), so a cached answer is
//!   checked, never invalidated: its generation must be the key's and the
//!   record still live (`descriptor::record_is_live`, the lock-free
//!   `LIVE_GENERATIONS`). Constant and placed records are read as before
//!   (no lock under the default `VIEW_CONST_FAST` and `VIEWS_RWLOCK`).
//!   Facts with a UAV counter or a texture extent
//!   (`VICTORY_METAL_CCS_PRECISE_HAZARDS`) are not cached
//!   ([`RecordRead::Slow`]: read under the views lock as before).
//!
//! Writers: every CPU write of a slot's entry and every change of its key
//! maps (`guest_slots`, `gpu_slots`, `pool_ranges`, `texture_keys`) runs
//! under the heaps lock and marks the slot ([`SlotFactsTable::mark`]). A
//! cell that holds no answer (never filled, or emptied since) is left as it
//! is: one relaxed load, nothing listed. A filled one is emptied and listed
//! in the table's dirty bits; the hold refills every listed cell from the
//! heap before it lets the lock go (`heaps_lock::HeapsGuard` drop,
//! [`SlotFactsTable::close`]). The only other writer is W12-238's title
//! carry ([`SlotFactsTable::withdraw_unlocked`]), which empties a cell
//! inside a write-through window: the gate keeps every heaps hold out
//! then, and the slot's write-through cell keeps other title threads out.
//! So each cell has one writer at a time, and only the heaps lock fills.
//!
//! Readers take each cell alone: a seqlock read (odd `seq` while written;
//! atomic fields, `Release`/`Acquire` fences), read again up to
//! [`TORN_SPINS`] times while that one cell is being written. W12-236c:
//! there is no table-wide moment. A dispatch's slots are read one by one,
//! each as of some moment of its own (see [`SlotFactsTable::read`] for why
//! that is enough), so a hold that changes other slots (the refresh-ahead
//! helper, the title's recording) no longer sends the dispatch to the lock.
//!
//! - unset, `0`, `off`: as before; no table is made, no cell written.
//! - `shadow`: tables made and kept; each collect runs the probes under the
//!   heaps lock as before and again from the tables (under the same hold, so
//!   both see one heap state) and compares; a difference is a `mismatch`
//!   (WARN on the first, must stay 0). The locked answer is used.
//! - `1`: the probes read the tables, with no heaps or views lock. A miss
//!   (a cell not filled yet, a cell still torn after its spins, a slow
//!   record) takes the heaps lock for the dispatch, fills what it reads and
//!   answers as before.
//!
//! The line `[vm-lockfree-facts] mode=.. dispatches=.. probes=..
//! mismatches=.. retries=..` is logged every [`LOG_EVERY`] dispatches.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering, fence};
use std::sync::{Arc, OnceLock};

use super::metal_ccs_hazards::{TextureExtent, TitleRange, ViewClass, ViewFacts};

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

const MODE_UNREAD: u8 = 0;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNREAD);

/// Read once per process; then one relaxed byte load.
#[inline]
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::Shadow,
        3 => Mode::On,
        _ => mode_init(),
    }
}

#[cold]
#[inline(never)]
fn mode_init() -> Mode {
    let mode = parse(std::env::var("VICTORY_METAL_LOCKFREE_FACTS").ok().as_deref());
    let code = match mode { Mode::Off => 1, Mode::Shadow => 2, Mode::On => 3 };
    if MODE.compare_exchange(MODE_UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() && mode != Mode::Off {
        tracing::info!(?mode, "Metal: the compute hazard probes read lock-free slot facts (VICTORY_METAL_LOCKFREE_FACTS)");
    }
    mode
}

/// Cells per page: 128 KiB of [`SlotFactCell`]s.
pub(crate) const PAGE_BITS: u32 = 12;
pub(crate) const PAGE: usize = 1 << PAGE_BITS;

/// The cell holds an answer (else: never filled, or marked since).
const FILLED: u32 = 1;
/// `key` holds the slot's live record key (else: none).
const HAS_KEY: u32 = 1 << 1;
/// The pure index's `gpu_pool` when the key was resolved.
const GPU_POOL: u32 = 1 << 2;
/// `key` was resolved from `pool_ranges` (`pool_keys = true`); callers that
/// probe with `pool_keys = false` must see `None`.
const S_POOL_KEY: u32 = 1 << 3;
/// The slot's `DescriptorEntry` is `DescriptorEntry::NULL` (all three fields
/// zero, including `texture_view_id == 0`).
const S_NULL_ENTRY: u32 = 1 << 4;

/// How often a reader reads a cell again while it is being written before
/// it calls the slot a miss (and the dispatch takes the lock). A write is
/// five stores, so a writer is out of the way within a few spins.
pub(crate) const TORN_SPINS: u32 = 8;

/// One heap slot's facts, as a probe under the heaps lock reads them.
/// 32 bytes: `seq` (odd while written), `state` (the flags above), the
/// entry's `gpu_va` and `metadata`, and the key `(i << 32) | generation`.
#[repr(C, align(32))]
#[derive(Default)]
pub(crate) struct SlotFactCell {
    seq: AtomicU32,
    state: AtomicU32,
    gpu_va: AtomicU64,
    metadata: AtomicU64,
    key: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<SlotFactCell>() == 32);

/// What a cell answers for its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotFact {
    pub(crate) gpu_va: u64,
    pub(crate) metadata: u64,
    /// `live_slot_key` with pool keys, resolved under `gpu_pool`.
    pub(crate) key: Option<[u32; 2]>,
    pub(crate) gpu_pool: bool,
    /// Whether `key` came from `pool_ranges` (excluded when `pool_keys = false`).
    pub(crate) is_pool_key: bool,
    /// Whether the underlying `DescriptorEntry` equals `DescriptorEntry::NULL`.
    pub(crate) is_null_entry: bool,
}

/// A cell's read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CellRead {
    Hit(SlotFact),
    /// Never filled, or marked and not refilled yet.
    Miss,
    /// A write was in progress or landed during the read.
    Torn,
}

fn pack_key(key: Option<[u32; 2]>) -> u64 {
    key.map_or(0, |[i, generation]| (u64::from(i) << 32) | u64::from(generation))
}

fn unpack_key(word: u64) -> [u32; 2] {
    [(word >> 32) as u32, word as u32]
}

impl SlotFactCell {
    /// One seqlock write. The caller is the only writer of this cell: it
    /// holds the heaps lock, or (W12-238) it is a title carry inside the
    /// write-through gate, which no heaps hold shares.
    fn write(&self, state: u32, gpu_va: u64, metadata: u64, key: u64) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.state.store(state, Ordering::Relaxed);
        self.gpu_va.store(gpu_va, Ordering::Relaxed);
        self.metadata.store(metadata, Ordering::Relaxed);
        self.key.store(key, Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    fn fill(&self, fact: SlotFact) {
        let state = FILLED
            | if fact.key.is_some() { HAS_KEY } else { 0 }
            | if fact.gpu_pool { GPU_POOL } else { 0 }
            | if fact.is_pool_key { S_POOL_KEY } else { 0 }
            | if fact.is_null_entry { S_NULL_ENTRY } else { 0 };
        self.write(state, fact.gpu_va, fact.metadata, pack_key(fact.key));
    }

    /// The writer's own view of the state (it is the only writer).
    fn state_owned(&self) -> u32 {
        self.state.load(Ordering::Relaxed)
    }

    /// One seqlock read; no retry here.
    pub(crate) fn read(&self) -> CellRead {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & 1 != 0 {
            return CellRead::Torn;
        }
        let state = self.state.load(Ordering::Relaxed);
        let gpu_va = self.gpu_va.load(Ordering::Relaxed);
        let metadata = self.metadata.load(Ordering::Relaxed);
        let key = self.key.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq {
            return CellRead::Torn;
        }
        if state & FILLED == 0 {
            return CellRead::Miss;
        }
        CellRead::Hit(SlotFact {
            gpu_va,
            metadata,
            key: (state & HAS_KEY != 0).then(|| unpack_key(key)),
            gpu_pool: state & GPU_POOL != 0,
            is_pool_key: state & S_POOL_KEY != 0,
            is_null_entry: state & S_NULL_ENTRY != 0,
        })
    }

    /// [`Self::read`], read again while torn, up to [`TORN_SPINS`] times.
    /// Returns the read and the spins it took.
    #[inline]
    fn read_settled(&self) -> (CellRead, u32) {
        let mut spins = 0;
        loop {
            let read = self.read();
            if read != CellRead::Torn || spins == TORN_SPINS {
                return (read, spins);
            }
            spins += 1;
            std::hint::spin_loop();
        }
    }
}

/// One bit per slot and a summary bit per 64 slots: the slots a hold
/// marked (W12-236c; the W12-238 write-through cells' carried slots too).
/// Atomic, so no lock of its own: [`Self::set`] runs under the heaps lock
/// or inside a write-through window, [`Self::take`] under the heaps lock
/// with no window inside.
pub(crate) struct DirtyBits {
    words: Box<[AtomicU64]>,
    summary: Box<[AtomicU64]>,
}

impl DirtyBits {
    pub(crate) fn new(slots: u32) -> Self {
        let words = (slots as usize).div_ceil(64);
        Self {
            words: (0..words).map(|_| AtomicU64::new(0)).collect(),
            summary: (0..words.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    pub(crate) fn set(&self, slot: u32) {
        let word = slot as usize / 64;
        self.words[word].fetch_or(1 << (slot % 64), Ordering::Relaxed);
        self.summary[word / 64].fetch_or(1 << (word % 64), Ordering::Relaxed);
    }

    /// Takes every set bit, in order. A clear summary word costs one load.
    pub(crate) fn take(&self, mut each: impl FnMut(u32)) -> u64 {
        let mut taken = 0;
        for (s, summary) in self.summary.iter().enumerate() {
            if summary.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let mut words = summary.swap(0, Ordering::Acquire);
            while words != 0 {
                let w = s * 64 + words.trailing_zeros() as usize;
                words &= words - 1;
                let mut bits = self.words[w].swap(0, Ordering::Acquire);
                while bits != 0 {
                    each(w as u32 * 64 + bits.trailing_zeros());
                    bits &= bits - 1;
                    taken += 1;
                }
            }
        }
        taken
    }

    #[cfg(test)]
    pub(crate) fn word_bytes(&self) -> usize {
        std::mem::size_of_val(&*self.words)
    }
}

/// Some table was marked since the last hold closed them: the drop of a
/// heaps hold looks at the heaps only then (set and taken under the heaps
/// lock). With two heaps mutexes (tests) one holder may take the other's
/// flag; that holder's cells then stay empty (misses) until the next mark.
static ANY_OPEN: AtomicBool = AtomicBool::new(false);

/// Whether some table may have marked cells to refill (taken: cleared).
/// Heaps lock held.
#[inline]
pub(crate) fn take_any_open() -> bool {
    ANY_OPEN.load(Ordering::Relaxed) && ANY_OPEN.swap(false, Ordering::Relaxed)
}

/// W12-276 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): heap-owned non-atomic dirty
/// slot log requiring an exclusive `&mut` borrow (held under `HeapsGuard`).
/// Zero `UnsafeCell`, zero `LOCK` RMWs. Detached via `std::mem::take` before
/// any `close` callback runs so re-entrant aliasing is impossible.
#[derive(Default)]
pub(crate) struct FlatDirtyLog {
    slots: Vec<u32>,
}

impl Clone for FlatDirtyLog {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl FlatDirtyLog {
    #[inline]
    pub(crate) fn push(&mut self, slot: u32) {
        self.slots.push(slot);
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, slots: &[u32]) {
        self.slots.extend_from_slice(slots);
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.slots
    }

    #[inline]
    pub(crate) fn take(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.slots)
    }

    #[inline]
    pub(crate) fn restore(&mut self, mut buf: Vec<u32>) {
        buf.clear();
        if self.slots.is_empty() {
            self.slots = buf;
        }
    }

    #[cfg(test)]
    pub(crate) fn slots(&self) -> &[u32] {
        &self.slots
    }
}

/// Construction-time storage dispatch for [`SlotFactsTable`]: when
/// `VICTORY_METAL_ORDINARY_FLAT_V5` is off (default), `Legacy` runs the exact
/// original `DirtyBits` path with zero `probed` checks and zero `wt_open`
/// stores.
enum SlotFactsStorage {
    Legacy(DirtyBits),
    FlatV5 {
        wt_dirty: DirtyBits,
        wt_open: AtomicBool,
        /// W12-290: 2-generation probed bitsets (`[0]` and `[1]`).
        /// `cur = probed_gen & 1`, `prev = cur ^ 1`. A slot is considered
        /// recently probed iff set in `cur` OR `prev`.
        probed_banks: [Box<[AtomicU64]>; 2],
        probed_gen: AtomicUsize,
    },
}

#[inline]
fn probed_contains(banks: &[Box<[AtomicU64]>; 2], index: u32) -> bool {
    let word = index as usize / 64;
    let bit = 1u64 << (index % 64);
    banks[0].get(word).is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
        || banks[1].get(word).is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
}

#[inline]
fn note_probed_in(banks: &[Box<[AtomicU64]>; 2], probed_gen: &AtomicUsize, index: u32) {
    let cur = probed_gen.load(Ordering::Acquire) & 1;
    let word = index as usize / 64;
    let bit = 1u64 << (index % 64);
    if let Some(w) = banks[cur].get(word)
        && (w.load(Ordering::Relaxed) & bit) == 0
    {
        w.fetch_or(bit, Ordering::Release);
    }
}

/// The slot facts of one Metal view heap. See the module docs.
pub(crate) struct SlotFactsTable {
    /// The title heap (`MetalHeaps::heaps` key).
    pub(crate) title: usize,
    /// The Metal heap buffer's handle.
    pub(crate) buffer: u64,
    /// Title slots: an exact probe past them finds nothing.
    pub(crate) count: u32,
    /// Cells: every slot below the title-memory run (`memory_base`).
    pub(crate) slots: u32,
    /// A sampler heap (the title heap's kind, fixed when it is made): a
    /// deferred probe reads its view from the command's own record.
    pub(crate) samplers: bool,
    pages: Box<[OnceLock<Box<[SlotFactCell]>>]>,
    /// This hold emptied cells (heaps lock held).
    open: AtomicBool,
    storage: SlotFactsStorage,
}

impl std::fmt::Debug for SlotFactsTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotFactsTable").field("title", &self.title).field("slots", &self.slots).finish_non_exhaustive()
    }
}

impl SlotFactsTable {
    pub(crate) fn new(title: usize, buffer: u64, count: u32, slots: u32, samplers: bool) -> Self {
        Self::new_with_flat_v5(title, buffer, count, slots, samplers, super::metal_ordinary_flat_v5::on())
    }

    pub(crate) fn new_with_flat_v5(
        title: usize,
        buffer: u64,
        count: u32,
        slots: u32,
        samplers: bool,
        flat_v5: bool,
    ) -> Self {
        let slots = slots.max(count);
        let storage = if flat_v5 {
            let words = (slots as usize).div_ceil(64);
            let make_bank = || (0..words).map(|_| AtomicU64::new(0)).collect();
            SlotFactsStorage::FlatV5 {
                wt_dirty: DirtyBits::new(slots),
                wt_open: AtomicBool::new(false),
                probed_banks: [make_bank(), make_bank()],
                probed_gen: AtomicUsize::new(0),
            }
        } else {
            SlotFactsStorage::Legacy(DirtyBits::new(slots))
        };
        Self {
            title,
            buffer,
            samplers,
            count,
            slots,
            pages: (0..(slots as usize).div_ceil(PAGE)).map(|_| OnceLock::new()).collect(),
            open: AtomicBool::new(false),
            storage,
        }
    }

    #[inline]
    pub(crate) fn is_flat_v5(&self) -> bool {
        matches!(self.storage, SlotFactsStorage::FlatV5 { .. })
    }

    #[inline]
    pub(crate) fn is_probed(&self, index: u32) -> bool {
        match &self.storage {
            SlotFactsStorage::Legacy(_) => false,
            SlotFactsStorage::FlatV5 { probed_banks, .. } => probed_contains(probed_banks, index),
        }
    }

    /// W12-290 (`FlatV5`): advances the 2-generation `probed` epoch once per
    /// frame under `HeapsGuard`. Clears `prev` (`cur ^ 1`) FIRST, then flips
    /// `probed_gen` with `Release` so concurrent `read_counted` probes never
    /// lose a newly set bit. Even if a cold slot decays out of `probed`,
    /// `mark` / `mark_with_dirty` ALWAYS empty the cell BEFORE checking
    /// `probed`, so a stale `SlotFact` can NEVER be served.
    pub(crate) fn rotate_probed_epoch(&self) -> u64 {
        let SlotFactsStorage::FlatV5 { probed_banks, probed_gen, .. } = &self.storage else {
            return 0;
        };
        let cur = probed_gen.load(Ordering::Relaxed) & 1;
        let prev = cur ^ 1;
        let mut cleared_words = 0u64;
        for w in probed_banks[prev].iter() {
            if w.load(Ordering::Relaxed) != 0 {
                w.store(0, Ordering::Relaxed);
                cleared_words += 1;
            }
        }
        probed_gen.store(prev, Ordering::Release);
        cleared_words
    }

    #[cfg(test)]
    pub(crate) fn legacy_dirty(&self) -> Option<&DirtyBits> {
        match &self.storage {
            SlotFactsStorage::Legacy(dirty) => Some(dirty),
            SlotFactsStorage::FlatV5 { .. } => None,
        }
    }

    fn cell(&self, index: u32) -> Option<&SlotFactCell> {
        let page = self.pages.get((index >> PAGE_BITS) as usize)?.get()?;
        page.get(index as usize & (PAGE - 1))
    }

    fn cell_made(&self, index: u32) -> Option<&SlotFactCell> {
        let page = self.pages.get((index >> PAGE_BITS) as usize)?
            .get_or_init(|| (0..PAGE).map(|_| SlotFactCell::default()).collect());
        page.get(index as usize & (PAGE - 1))
    }

    /// Whether this hold emptied cells it has not refilled yet.
    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Relaxed)
    }

    /// Slot `index`'s entry or keys change in this hold (heaps lock held).
    /// A cell with no answer (never filled, emptied by an earlier mark or a
    /// title carry, or on a page never made) has nothing to take back: one
    /// relaxed load, nothing written or listed. That is safe because only a
    /// heaps hold fills a cell, from the heap as it is then, and a hold that
    /// marks fills no cell before its writes (the probes' fills run in
    /// holds that write nothing, `SlotProbe`; a hold's drain runs before
    /// them). A filled cell is emptied now, before the heap changes, and
    /// listed for [`Self::close`].
    #[inline]
    pub(crate) fn mark(&self, index: u32) {
        if index >= self.slots {
            return;
        }
        let Some(cell) = self.cell(index) else { return };
        if cell.state_owned() & FILLED == 0 {
            return;
        }
        cell.write(0, 0, 0, 0);
        match &self.storage {
            SlotFactsStorage::Legacy(dirty) => {
                dirty.set(index);
                self.open.store(true, Ordering::Relaxed);
                ANY_OPEN.store(true, Ordering::Relaxed);
            }
            SlotFactsStorage::FlatV5 { wt_dirty, wt_open, probed_banks, .. } => {
                if !probed_contains(probed_banks, index) {
                    super::metal_ordinary_flat_v5::count_fast(
                        super::metal_ordinary_flat_v5::Count::LazyFactsSkipped,
                        1,
                    );
                    return;
                }
                wt_dirty.set(index);
                wt_open.store(true, Ordering::Release);
                self.open.store(true, Ordering::Relaxed);
                ANY_OPEN.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Single-writer mark under `HeapsGuard`: on `FlatV5`, records probed slots
    /// into the caller-owned `&mut FlatDirtyLog` with 0 `LOCK` RMWs and 0
    /// `UnsafeCell`s; on `Legacy`, runs the exact original `DirtyBits` path.
    #[inline]
    pub(crate) fn mark_with_dirty(&self, index: u32, flat_dirty: &mut FlatDirtyLog) {
        if index >= self.slots {
            return;
        }
        let Some(cell) = self.cell(index) else { return };
        if cell.state_owned() & FILLED == 0 {
            return;
        }
        cell.write(0, 0, 0, 0);
        match &self.storage {
            SlotFactsStorage::Legacy(dirty) => {
                dirty.set(index);
                self.open.store(true, Ordering::Relaxed);
                ANY_OPEN.store(true, Ordering::Relaxed);
            }
            SlotFactsStorage::FlatV5 { probed_banks, .. } => {
                if !probed_contains(probed_banks, index) {
                    super::metal_ordinary_flat_v5::count_fast(
                        super::metal_ordinary_flat_v5::Count::LazyFactsSkipped,
                        1,
                    );
                    return;
                }
                flat_dirty.push(index);
                super::metal_ordinary_flat_v5::count_fast(
                    super::metal_ordinary_flat_v5::Count::LockRmwsSaved,
                    2,
                );
                self.open.store(true, Ordering::Relaxed);
                ANY_OPEN.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Lock-free parallel mark for strictly disjoint `index` under `HeapsGuard`
    /// (`VICTORY_METAL_PARALLEL_SYNC_HEAP`). Zero heap allocations; returns
    /// `true` iff `FlatV5` needs `index` appended to `FlatDirtyLog` post-join.
    #[inline]
    pub(crate) fn mark_returning_dirty(&self, index: u32) -> bool {
        if index >= self.slots {
            return false;
        }
        let Some(cell) = self.cell(index) else { return false };
        if cell.state_owned() & FILLED == 0 {
            return false;
        }
        cell.write(0, 0, 0, 0);
        match &self.storage {
            SlotFactsStorage::Legacy(dirty) => {
                dirty.set(index);
                if !self.open.load(Ordering::Relaxed) {
                    self.open.store(true, Ordering::Relaxed);
                }
                if !ANY_OPEN.load(Ordering::Relaxed) {
                    ANY_OPEN.store(true, Ordering::Relaxed);
                }
                false
            }
            SlotFactsStorage::FlatV5 { probed_banks, .. } => {
                if !probed_contains(probed_banks, index) {
                    super::metal_ordinary_flat_v5::count_fast(
                        super::metal_ordinary_flat_v5::Count::LazyFactsSkipped,
                        1,
                    );
                    return false;
                }
                super::metal_ordinary_flat_v5::count_fast(
                    super::metal_ordinary_flat_v5::Count::LockRmwsSaved,
                    2,
                );
                if !self.open.load(Ordering::Relaxed) {
                    self.open.store(true, Ordering::Relaxed);
                }
                if !ANY_OPEN.load(Ordering::Relaxed) {
                    ANY_OPEN.store(true, Ordering::Relaxed);
                }
                true
            }
        }
    }

    /// Fills slot `index`'s cell with what the heap holds now (heaps lock
    /// held): a probe's miss, or [`Self::close`]'s refill.
    pub(crate) fn fill(&self, index: u32, fact: SlotFact) {
        if index >= self.slots {
            return;
        }
        if let Some(cell) = self.cell_made(index) {
            cell.fill(fact);
        }
    }

    /// End of a hold (heaps lock still held): every slot marked in it is
    /// refilled from the heap (`fact`).
    pub(crate) fn close(&self, mut fact: impl FnMut(u32) -> SlotFact) {
        if !self.open.swap(false, Ordering::Relaxed) {
            return;
        }
        match &self.storage {
            SlotFactsStorage::Legacy(dirty) => {
                dirty.take(|index| {
                    if let Some(cell) = self.cell(index) {
                        cell.fill(fact(index));
                    }
                });
            }
            SlotFactsStorage::FlatV5 { wt_dirty, wt_open, .. } => {
                if wt_open.load(Ordering::Relaxed) && wt_open.swap(false, Ordering::Acquire) {
                    let refilled = wt_dirty.take(|index| {
                        if let Some(cell) = self.cell(index) {
                            cell.fill(fact(index));
                        }
                    });
                    if refilled != 0 {
                        super::metal_ordinary_flat_v5::count_fast(
                            super::metal_ordinary_flat_v5::Count::FactsRefilled,
                            refilled,
                        );
                    }
                }
            }
        }
    }

    /// W12-276 (`FlatV5`): refills every slot in caller-detached dirty slices
    /// plus any slots withdrawn by WT (`wt_open` / `wt_dirty`). Callers MUST
    /// detach their `FlatDirtyLog` buffers BEFORE invoking this method so no
    /// mutable borrow of any dirty vector is live across `fact`.
    pub(crate) fn close_flat(&self, detached_lists: &[&[u32]], mut fact: impl FnMut(u32) -> SlotFact) {
        if !self.open.swap(false, Ordering::Relaxed) {
            return;
        }
        let mut refilled = 0u64;
        for list in detached_lists {
            for &index in *list {
                if let Some(cell) = self.cell(index) {
                    cell.fill(fact(index));
                    refilled += 1;
                }
            }
        }
        match &self.storage {
            SlotFactsStorage::Legacy(dirty) => {
                dirty.take(|index| {
                    if let Some(cell) = self.cell(index) {
                        cell.fill(fact(index));
                    }
                });
            }
            SlotFactsStorage::FlatV5 { wt_dirty, wt_open, .. } => {
                if wt_open.load(Ordering::Relaxed) && wt_open.swap(false, Ordering::Acquire) {
                    refilled += wt_dirty.take(|index| {
                        if let Some(cell) = self.cell(index) {
                            cell.fill(fact(index));
                        }
                    });
                }
                if refilled != 0 {
                    super::metal_ordinary_flat_v5::count_fast(
                        super::metal_ordinary_flat_v5::Count::FactsRefilled,
                        refilled,
                    );
                }
            }
        }
    }

    /// Detaches `dirty` via `std::mem::take`, runs [`Self::close_flat`], and
    /// restores the cleared buffer to preserve capacity.
    pub(crate) fn close_with_dirty(&self, dirty: &mut FlatDirtyLog, fact: impl FnMut(u32) -> SlotFact) {
        let buf = dirty.take();
        self.close_flat(&[&buf], fact);
        dirty.restore(buf);
    }

    /// W12-238: slot `index`'s cell answers nothing (its key moved), from a
    /// title thread's lock-free carry.
    pub(crate) fn withdraw_unlocked(&self, index: u32) {
        if index < self.slots
            && let Some(cell) = self.cell(index)
            && cell.state_owned() & FILLED != 0
        {
            cell.write(0, 0, 0, 0);
            match &self.storage {
                SlotFactsStorage::Legacy(dirty) => {
                    dirty.set(index);
                    self.open.store(true, Ordering::Relaxed);
                    ANY_OPEN.store(true, Ordering::Relaxed);
                }
                SlotFactsStorage::FlatV5 { wt_dirty, wt_open, probed_banks, .. } => {
                    if !probed_contains(probed_banks, index) {
                        super::metal_ordinary_flat_v5::count_fast(
                            super::metal_ordinary_flat_v5::Count::LazyFactsSkipped,
                            1,
                        );
                        return;
                    }
                    wt_dirty.set(index);
                    wt_open.store(true, Ordering::Release);
                    self.open.store(true, Ordering::Relaxed);
                    ANY_OPEN.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn read(&self, index: u32) -> Option<CellRead> {
        self.read_counted(index).map(|(read, _)| read)
    }

    /// [`Self::read`] with the spins it took.
    #[inline]
    pub(crate) fn read_counted(&self, index: u32) -> Option<(CellRead, u32)> {
        if index >= self.slots {
            return None;
        }
        if let SlotFactsStorage::FlatV5 { probed_banks, probed_gen, .. } = &self.storage {
            note_probed_in(probed_banks, probed_gen, index);
        }
        Some(self.cell(index).map_or((CellRead::Miss, 0), SlotFactCell::read_settled))
    }
}

/// A heap's sink for slot changes: the key maps and the entry writers call
/// [`Self::mark`] under the heaps lock. Empty (no table, nothing written)
/// unless the switch is on. W12-238 (`VICTORY_METAL_LOCKFREE_HEAP_WT`): it
/// marks the heap's write-through cells too.
#[derive(Clone, Default)]
pub(crate) struct FactsSink {
    table: Option<Arc<SlotFactsTable>>,
    wt: Option<Arc<super::metal_lockfree_heap_wt::WtTable>>,
    flat_dirty: FlatDirtyLog,
}

impl std::fmt::Debug for FactsSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut tuple = f.debug_tuple("FactsSink");
        tuple.field(&self.table.is_some());
        if self.wt.is_some() {
            tuple.field(&"wt");
        }
        tuple.finish()
    }
}

impl FactsSink {
    pub(crate) fn new(table: Option<Arc<SlotFactsTable>>) -> Self {
        Self { table, wt: None, flat_dirty: FlatDirtyLog::default() }
    }

    /// W12-238: also marks `wt`'s cells.
    pub(crate) fn with_wt(self, wt: Option<Arc<super::metal_lockfree_heap_wt::WtTable>>) -> Self {
        Self { table: self.table, wt, flat_dirty: FlatDirtyLog::default() }
    }

    /// W12-238: marks `wt`'s cells alone (the pool bits and view tables,
    /// which the facts do not read).
    pub(crate) fn wt_only(&self) -> Self {
        Self { table: None, wt: self.wt.clone(), flat_dirty: FlatDirtyLog::default() }
    }

    #[inline]
    pub(crate) fn mark(&mut self, slot: u32) {
        if let Some(table) = &self.table {
            table.mark_with_dirty(slot, &mut self.flat_dirty);
        }
        if let Some(wt) = &self.wt {
            wt.mark(slot);
        }
    }

    /// Lock-free parallel mark for strictly disjoint `slot` indices
    /// (`VICTORY_METAL_PARALLEL_SYNC_HEAP`). Empties `SlotFactCell` and marks
    /// `wt` atomically with zero heap allocations, returning `true` iff `slot`
    /// was probed and must be appended to `FlatDirtyLog` post-join.
    #[inline]
    pub(crate) fn mark_parallel(&self, slot: u32) -> bool {
        let dirty = self.table.as_ref().is_some_and(|table| table.mark_returning_dirty(slot));
        if let Some(wt) = &self.wt {
            wt.mark(slot);
        }
        dirty
    }

    /// Merges worker-collected dirty slot indices in deterministic worker order.
    #[inline]
    pub(crate) fn extend_flat_dirty(&mut self, slots: &[u32]) {
        self.flat_dirty.extend_from_slice(slots);
    }

    #[inline]
    pub(crate) fn flat_dirty_slice(&self) -> &[u32] {
        self.flat_dirty.as_slice()
    }

    #[inline]
    pub(crate) fn take_flat_dirty(&mut self) -> Vec<u32> {
        self.flat_dirty.take()
    }

    #[inline]
    pub(crate) fn restore_flat_dirty(&mut self, buf: Vec<u32>) {
        self.flat_dirty.restore(buf);
    }

    pub(crate) fn table(&self) -> Option<&Arc<SlotFactsTable>> {
        self.table.as_ref()
    }

    pub(crate) fn wt(&self) -> Option<&Arc<super::metal_lockfree_heap_wt::WtTable>> {
        self.wt.as_ref()
    }
}

/// The tables of every Metal view heap made, for readers that know a heap
/// by its buffer or title heap alone. Heaps are never freed, so neither is
/// an entry; [`register`] runs under the heaps lock (one writer).
const REGISTRY_CAP: usize = 256;

struct Registry {
    len: AtomicUsize,
    tables: [OnceLock<Arc<SlotFactsTable>>; REGISTRY_CAP],
}

static REGISTRY: Registry = Registry { len: AtomicUsize::new(0), tables: [const { OnceLock::new() }; REGISTRY_CAP] };

/// Registers `table` (heaps lock held). Past [`REGISTRY_CAP`] heaps a heap
/// has no table to find: its probes take the lock.
pub(crate) fn register(table: Arc<SlotFactsTable>) {
    let at = REGISTRY.len.load(Ordering::Relaxed);
    if at < REGISTRY_CAP && REGISTRY.tables[at].set(table).is_ok() {
        REGISTRY.len.store(at + 1, Ordering::Release);
    }
}

fn registered() -> impl Iterator<Item = &'static Arc<SlotFactsTable>> {
    let len = REGISTRY.len.load(Ordering::Acquire);
    REGISTRY.tables[..len].iter().filter_map(OnceLock::get)
}

/// The table of the heap whose Metal buffer is `buffer`.
pub(crate) fn by_buffer(buffer: u64) -> Option<&'static SlotFactsTable> {
    registered().find(|table| table.buffer == buffer).map(Arc::as_ref)
}

/// The table of title heap `title`.
pub(crate) fn by_title(title: usize) -> Option<&'static SlotFactsTable> {
    registered().find(|table| table.title == title).map(Arc::as_ref)
}

/// The cacheable part of [`ViewFacts`]: `None` for facts with a counter or
/// a texture extent (read under the views lock each time).
pub(super) fn compact(facts: &ViewFacts) -> Option<(ViewClass, TitleRange, bool)> {
    (facts.counter.is_none() && facts.texture.is_none()).then_some((facts.class, facts.title, facts.is_uav))
}

pub(super) fn expand((class, title, is_uav): (ViewClass, TitleRange, bool)) -> ViewFacts {
    ViewFacts { class, title, counter: None, texture: None, is_uav }
}

const R_VALID: u32 = 1;
const R_SLOW: u32 = 1 << 1;
const R_UAV: u32 = 1 << 8;

fn class_code(class: ViewClass) -> u32 {
    match class {
        ViewClass::Sampler => 0,
        ViewClass::Texture => 1,
        ViewClass::NoResource => 2,
        ViewClass::Buffer => 3,
    }
}

fn class_of(code: u32) -> ViewClass {
    match code & 3 {
        0 => ViewClass::Sampler,
        1 => ViewClass::Texture,
        2 => ViewClass::NoResource,
        _ => ViewClass::Buffer,
    }
}

/// One table record's facts: 32 bytes. `seq` (odd while written, taken by
/// compare-exchange: any thread may fill), `generation` (the record's),
/// `state` (valid, slow, class in bits 4..6, title kind in bits 6..8),
/// the title range's `bytes` and `va`.
#[repr(C, align(32))]
#[derive(Default)]
struct RecordCell {
    seq: AtomicU32,
    generation: AtomicU32,
    state: AtomicU32,
    bytes: AtomicU32,
    va: AtomicU64,
    _pad: u64,
}

const _: () = assert!(std::mem::size_of::<RecordCell>() == 32);

/// A record cache read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordRead {
    Hit((ViewClass, TitleRange, bool)),
    /// Facts not cacheable: read them under the views lock.
    Slow,
    Miss,
}

impl RecordCell {
    fn read(&self, generation: u32) -> RecordRead {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & 1 != 0 {
            return RecordRead::Miss;
        }
        let held = self.generation.load(Ordering::Relaxed);
        let state = self.state.load(Ordering::Relaxed);
        let bytes = self.bytes.load(Ordering::Relaxed);
        let va = self.va.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq || state & R_VALID == 0 || held != generation {
            return RecordRead::Miss;
        }
        if state & R_SLOW != 0 {
            return RecordRead::Slow;
        }
        let title = match (state >> 6) & 3 {
            0 => TitleRange::Null,
            1 => TitleRange::Range(va, u64::from(bytes)),
            _ => TitleRange::Unknown,
        };
        RecordRead::Hit((class_of(state >> 4), title, state & R_UAV != 0))
    }

    /// Writes the facts of `generation` unless another thread is writing.
    fn write(&self, generation: u32, facts: Option<(ViewClass, TitleRange, bool)>) {
        let seq = self.seq.load(Ordering::Relaxed);
        if seq & 1 != 0 || self.seq.compare_exchange(seq, seq.wrapping_add(1), Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        fence(Ordering::Release);
        let (state, va, bytes) = match facts {
            None => (R_VALID | R_SLOW, 0, 0),
            Some((class, title, is_uav)) => {
                let (kind, va, bytes) = match title {
                    TitleRange::Null => (0, 0, 0),
                    // `title_range` caps the bytes at u32::MAX.
                    TitleRange::Range(va, bytes) => match u32::try_from(bytes) {
                        Ok(bytes) => (1, va, bytes),
                        Err(_) => return self.seq.store(seq.wrapping_add(2), Ordering::Release),
                    },
                    TitleRange::Unknown => (2, 0, 0),
                };
                let uav_bit = if is_uav { R_UAV } else { 0 };
                (R_VALID | (class_code(class) << 4) | (kind << 6) | uav_bit, va, bytes)
            }
        };
        self.generation.store(generation, Ordering::Relaxed);
        self.state.store(state, Ordering::Relaxed);
        self.bytes.store(bytes, Ordering::Relaxed);
        self.va.store(va, Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }
}

/// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): 64-byte seqlock cell caching full
/// [`ViewFacts`] for `RecordRead::Slow` table records (texture subresource
/// extents under `VICTORY_METAL_CCS_PRECISE_HAZARDS=1` and UAV counters),
/// eliminating the ~51% fallback rate on texture-bearing compute dispatches.
///
/// A live table record `[i, generation]` is immutable while its generation is
/// live (`descriptor::record_is_live`), matching [`RecordCell`].
#[repr(C, align(64))]
#[derive(Default)]
struct SlowRecordCell {
    seq: AtomicU32,
    generation: AtomicU32,
    state: AtomicU32,
    title_bytes: AtomicU32,
    title_va: AtomicU64,
    /// `counter_va` when `counter == Some(Some(_))`, or `TextureExtent::backing`
    /// when `texture == Some(Some(_))`.
    aux0: AtomicU64,
    /// `TextureExtent::resource` when `texture == Some(Some(_))`.
    aux1: AtomicU64,
    mips_lo: AtomicU32,
    mips_hi: AtomicU32,
    slices_lo: AtomicU32,
    slices_hi: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<SlowRecordCell>() == 64);

const SR_COUNTER_SHIFT: u32 = 9;
const SR_TEXTURE_SHIFT: u32 = 11;

impl SlowRecordCell {
    fn read(&self, generation: u32) -> Option<ViewFacts> {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        let held = self.generation.load(Ordering::Relaxed);
        let state = self.state.load(Ordering::Relaxed);
        let title_bytes = self.title_bytes.load(Ordering::Relaxed);
        let title_va = self.title_va.load(Ordering::Relaxed);
        let aux0 = self.aux0.load(Ordering::Relaxed);
        let aux1 = self.aux1.load(Ordering::Relaxed);
        let mips_lo = self.mips_lo.load(Ordering::Relaxed);
        let mips_hi = self.mips_hi.load(Ordering::Relaxed);
        let slices_lo = self.slices_lo.load(Ordering::Relaxed);
        let slices_hi = self.slices_hi.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq || state & R_VALID == 0 || held != generation {
            return None;
        }
        let title = match (state >> 6) & 3 {
            0 => TitleRange::Null,
            1 => TitleRange::Range(title_va, u64::from(title_bytes)),
            _ => TitleRange::Unknown,
        };
        let counter = match (state >> SR_COUNTER_SHIFT) & 3 {
            0 => None,
            1 => Some(None),
            _ => Some(Some(aux0)),
        };
        let texture = match (state >> SR_TEXTURE_SHIFT) & 3 {
            0 => None,
            1 => Some(None),
            _ => Some(Some(TextureExtent {
                backing: aux0,
                resource: aux1,
                mips: (mips_lo, mips_hi),
                slices: (slices_lo, slices_hi),
            })),
        };
        Some(ViewFacts {
            class: class_of(state >> 4),
            title,
            counter,
            texture,
            is_uav: state & R_UAV != 0,
        })
    }

    fn write(&self, generation: u32, facts: &ViewFacts) -> bool {
        // `counter == Some(Some(_))` and `texture == Some(Some(_))` share `aux0`;
        // D3D12 views never carry both (counter is Buffer UAV, texture is Texture/NoResource).
        if matches!(facts.counter, Some(Some(_))) && matches!(facts.texture, Some(Some(_))) {
            return false;
        }
        let (title_kind, title_va, title_bytes) = match facts.title {
            TitleRange::Null => (0u32, 0u64, 0u32),
            TitleRange::Range(va, bytes) => match u32::try_from(bytes) {
                Ok(b) => (1u32, va, b),
                Err(_) => return false,
            },
            TitleRange::Unknown => (2u32, 0u64, 0u32),
        };
        let (counter_kind, counter_va) = match facts.counter {
            None => (0u32, 0u64),
            Some(None) => (1u32, 0u64),
            Some(Some(va)) => (2u32, va),
        };
        let (texture_kind, backing, resource, mips, slices) = match facts.texture {
            None => (0u32, 0u64, 0u64, (0u32, 0u32), (0u32, 0u32)),
            Some(None) => (1u32, 0u64, 0u64, (0u32, 0u32), (0u32, 0u32)),
            Some(Some(ext)) => (2u32, ext.backing, ext.resource, ext.mips, ext.slices),
        };
        let aux0 = if texture_kind == 2 { backing } else { counter_va };
        let uav_bit = if facts.is_uav { R_UAV } else { 0 };
        let state = R_VALID
            | (class_code(facts.class) << 4)
            | (title_kind << 6)
            | uav_bit
            | (counter_kind << SR_COUNTER_SHIFT)
            | (texture_kind << SR_TEXTURE_SHIFT);

        let seq = self.seq.load(Ordering::Relaxed);
        if seq & 1 != 0
            || self
                .seq
                .compare_exchange(seq, seq.wrapping_add(1), Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return false;
        }
        fence(Ordering::Release);
        self.generation.store(generation, Ordering::Relaxed);
        self.state.store(state, Ordering::Relaxed);
        self.title_bytes.store(title_bytes, Ordering::Relaxed);
        self.title_va.store(title_va, Ordering::Relaxed);
        self.aux0.store(aux0, Ordering::Relaxed);
        self.aux1.store(resource, Ordering::Relaxed);
        self.mips_lo.store(mips.0, Ordering::Relaxed);
        self.mips_hi.store(mips.1, Ordering::Relaxed);
        self.slices_lo.store(slices.0, Ordering::Relaxed);
        self.slices_hi.store(slices.1, Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
        true
    }
}

/// The process-wide cache of table records' facts, by record index:
/// 2^16 pages of [`PAGE`] cells, made on first fill (2^28 records).
/// `slow_pages` (both its outer directory and per-page arrays) is allocated
/// lazily only inside [`Self::slow_cell_made`] when `VICTORY_METAL_E5_COMPUTE_V2`
/// caches full [`ViewFacts`] for texture/counter records (0 extra bytes when off).
pub(super) struct RecordFacts {
    pages: Box<[OnceLock<Box<[RecordCell]>>]>,
    slow_pages: OnceLock<Box<[OnceLock<Box<[SlowRecordCell]>>]>>,
}

const RECORD_PAGES: usize = 1 << 16;

impl RecordFacts {
    pub(super) fn new() -> Self {
        Self {
            pages: (0..RECORD_PAGES).map(|_| OnceLock::new()).collect(),
            slow_pages: OnceLock::new(),
        }
    }

    fn cell(&self, i: u32) -> Option<&RecordCell> {
        let page = self.pages.get((i >> PAGE_BITS) as usize)?.get()?;
        page.get(i as usize & (PAGE - 1))
    }

    fn cell_made(&self, i: u32) -> Option<&RecordCell> {
        let page = self.pages.get((i >> PAGE_BITS) as usize)?
            .get_or_init(|| (0..PAGE).map(|_| RecordCell::default()).collect());
        page.get(i as usize & (PAGE - 1))
    }

    fn slow_cell(&self, i: u32) -> Option<&SlowRecordCell> {
        let page = self.slow_pages.get()?.get((i >> PAGE_BITS) as usize)?.get()?;
        page.get(i as usize & (PAGE - 1))
    }

    fn slow_cell_made(&self, i: u32) -> Option<&SlowRecordCell> {
        let dir = self.slow_pages.get_or_init(|| (0..RECORD_PAGES).map(|_| OnceLock::new()).collect());
        let page = dir.get((i >> PAGE_BITS) as usize)?
            .get_or_init(|| (0..PAGE).map(|_| SlowRecordCell::default()).collect());
        page.get(i as usize & (PAGE - 1))
    }

    pub(super) fn read(&self, [i, generation]: [u32; 2]) -> RecordRead {
        self.cell(i).map_or(RecordRead::Miss, |cell| cell.read(generation))
    }

    /// Lock-free read of a cached slow record (`TextureExtent` / UAV counter).
    pub(super) fn read_slow(&self, [i, generation]: [u32; 2]) -> Option<ViewFacts> {
        self.slow_cell(i).and_then(|cell| cell.read(generation))
    }

    /// Keeps the facts of live table record `[i, generation]` (read under
    /// the views lock while it was live; `None`: not cacheable).
    pub(super) fn fill(&self, [i, generation]: [u32; 2], facts: Option<(ViewClass, TitleRange, bool)>) {
        if let Some(cell) = self.cell_made(i) {
            cell.write(generation, facts);
        }
    }

    /// Keeps full [`ViewFacts`] for a live table record `[i, generation]`,
    /// populating the lock-free [`SlowRecordCell`] before marking [`RecordCell`]
    /// as `R_SLOW` when `compact(facts)` is `None`.
    pub(super) fn fill_full(&self, key: [u32; 2], facts: &ViewFacts) {
        if let Some(c) = compact(facts) {
            self.fill(key, Some(c));
        } else {
            if let Some(slow) = self.slow_cell_made(key[0]) {
                let _ = slow.write(key[1], facts);
            }
            self.fill(key, None);
        }
    }
}

/// The process-wide [`RecordFacts`], made on first use (only with the switch on).
pub(super) fn records() -> &'static RecordFacts {
    static RECORDS: OnceLock<RecordFacts> = OnceLock::new();
    RECORDS.get_or_init(RecordFacts::new)
}

/// Pure lock-free [`record_facts`] for E5 parallel pre-encode workers: NEVER
/// acquires `VIEWS` lock.
///
/// - Inline view (`!table` and `inline_view()`, i.e. `read_inline_view_lockfree`
///   for inline constant and placed views, returns `Some`): `Ok(Some(facts))`
/// - Table record hit in `RecordFacts` cache: `Ok(Some(facts))` if `live()`, else `Ok(None)`
/// - Any cache miss, slow record, or unresolvable inline record (`inline_view()`
///   returns `None`): `Err(())` telling the worker to mark
///   `PreEncodeSlot::NeedsSerialFallback`.
pub(super) fn record_facts_lockfree(
    cache: &RecordFacts,
    key: [u32; 2],
    table: bool,
    live: impl Fn() -> bool,
    inline_view: impl FnOnce() -> Option<ViewFacts>,
) -> Result<Option<ViewFacts>, ()> {
    if !table {
        return inline_view().map(Some).ok_or(());
    }
    match cache.read(key) {
        RecordRead::Hit(facts) => {
            if live() {
                Ok(Some(expand(facts)))
            } else {
                Ok(None)
            }
        }
        RecordRead::Slow | RecordRead::Miss => Err(()),
    }
}

/// Pure lock-free [`record_facts`] for E5 V2 parallel compute pre-encode workers
/// (`VICTORY_METAL_E5_COMPUTE_V2`): resolves BOTH compact records AND cached
/// slow records (`TextureExtent` under `PRECISE_HAZARDS=1` and UAV counters)
/// with ZERO locks.
pub(super) fn record_facts_lockfree_v2(
    cache: &RecordFacts,
    key: [u32; 2],
    table: bool,
    live: impl Fn() -> bool,
    inline_view: impl FnOnce() -> Option<ViewFacts>,
) -> Result<Option<ViewFacts>, ()> {
    if !table {
        return inline_view().map(Some).ok_or(());
    }
    match cache.read(key) {
        RecordRead::Hit(facts) => {
            if live() {
                Ok(Some(expand(facts)))
            } else {
                Ok(None)
            }
        }
        RecordRead::Slow => {
            if let Some(facts) = cache.read_slow(key) {
                if live() {
                    Ok(Some(facts))
                } else {
                    Ok(None)
                }
            } else {
                Err(())
            }
        }
        RecordRead::Miss => Err(()),
    }
}

/// The facts of the view record `key` names as `crate::descriptor::
/// read_view_at` reads them, the views lock taken only on a miss of a table
/// record (or a slow one). `table`: whether `key` names a table record;
/// `live`: whether it is live now (`descriptor::record_is_live`), asked
/// after the cache is read; `locked`: the read as before (`read_view_at`
/// with `view_facts`). Returns the facts and whether a lock was taken.
pub(super) fn record_facts(
    cache: &RecordFacts, key: [u32; 2], table: bool, live: impl Fn() -> bool, locked: impl FnOnce() -> Option<ViewFacts>,
) -> (Option<ViewFacts>, bool) {
    record_facts_in(cache, key, table, super::metal_e5_parallel_compute::v2_mode(), live, locked)
}

fn record_facts_in(
    cache: &RecordFacts,
    key: [u32; 2],
    table: bool,
    v2_mode: super::metal_e5_parallel_compute::Mode,
    live: impl Fn() -> bool,
    locked: impl FnOnce() -> Option<ViewFacts>,
) -> (Option<ViewFacts>, bool) {
    use super::metal_e5_parallel_compute as e5;
    if !table {
        return (locked(), false);
    }
    match cache.read(key) {
        RecordRead::Hit(facts) => {
            // The generation was live when cached; still live now, its view
            // is the one cached (a live generation's view never changes).
            if live() { (Some(expand(facts)), false) } else { (None, false) }
        }
        RecordRead::Slow => match v2_mode {
            e5::Mode::On(_) => {
                if let Some(facts) = cache.read_slow(key) {
                    return if live() { (Some(facts), false) } else { (None, false) };
                }
                let facts = locked();
                if let Some(facts) = &facts {
                    cache.fill_full(key, facts);
                }
                (facts, true)
            }
            e5::Mode::Shadow => {
                // Shadow mode: serial reference ALWAYS reads `locked()` and
                // verifies any cached `SlowRecordCell` entry against it.
                let facts = locked();
                if let Some(cached) = cache.read_slow(key) {
                    let same = match facts {
                        Some(ref expected) => cached == *expected,
                        None => !live(),
                    };
                    e5::v2_mismatch(same, "slow_record_cell");
                } else if let Some(facts) = &facts {
                    cache.fill_full(key, facts);
                }
                (facts, true)
            }
            e5::Mode::Off => (locked(), true),
        },
        RecordRead::Miss => {
            let facts = locked();
            if let Some(facts) = &facts {
                if v2_mode != e5::Mode::Off {
                    cache.fill_full(key, facts);
                } else {
                    cache.fill(key, compact(facts));
                }
            }
            (facts, true)
        }
    }
}

/// Up to `N` copies of `T` on the stack, more on the heap (W12-236c: the
/// per-dispatch scratch of the lock-free probes allocates nothing for a
/// dispatch of ordinary size).
pub(crate) enum Inline<T, const N: usize> {
    Stack([T; N], usize),
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> Inline<T, N> {
    pub(crate) fn new() -> Self {
        Self::Stack([T::default(); N], 0)
    }

    #[inline]
    pub(crate) fn push(&mut self, item: T) {
        match self {
            Self::Stack(stack, len) => {
                if *len < N {
                    stack[*len] = item;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(N * 2);
                    heap.extend_from_slice(&stack[..*len]);
                    heap.push(item);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(items) => items.push(item),
        }
    }

    pub(crate) fn from_slice(items: &[T]) -> Self {
        if items.len() > N {
            return Self::Heap(items.to_vec());
        }
        let mut stack = [T::default(); N];
        stack[..items.len()].copy_from_slice(items);
        Self::Stack(stack, items.len())
    }

    pub(crate) fn from_iter(items: impl ExactSizeIterator<Item = T>) -> Self {
        if items.len() > N {
            return Self::Heap(items.collect());
        }
        let mut stack = [T::default(); N];
        let mut len = 0;
        for (place, item) in stack.iter_mut().zip(items) {
            *place = item;
            len += 1;
        }
        Self::Stack(stack, len)
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Stack(stack, len) => &stack[..*len],
            Self::Heap(items) => items,
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Stack(stack, len) => &mut stack[..*len],
            Self::Heap(items) => items,
        }
    }
}

/// [`collect_in`]'s `reached` (how many times `index` is in `slots`) in
/// O(log n) per slot instead of a scan: the slots sorted once, on the stack
/// for a dispatch of up to [`REACHED_INLINE`] slots (W12-236c: no heap
/// allocation per dispatch).
pub(crate) struct Reached(Inline<u32, REACHED_INLINE>);

pub(crate) const REACHED_INLINE: usize = 128;

impl Reached {
    pub(crate) fn new(slots: &[u32]) -> Self {
        let mut sorted = Inline::from_slice(slots);
        if !sorted.as_slice().is_sorted() {
            sorted.as_mut_slice().sort_unstable();
        }
        Self(sorted)
    }

    #[cfg(test)]
    pub(crate) fn spilled(&self) -> bool {
        matches!(self.0, Inline::Heap(_))
    }

    #[inline]
    pub(crate) fn count(&self, index: u32) -> usize {
        let sorted = self.0.as_slice();
        let lo = sorted.partition_point(|&slot| slot < index);
        let hi = sorted.partition_point(|&slot| slot <= index);
        hi - lo
    }
}

/// Counts for the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stat {
    Dispatches,
    /// Slots read from a table.
    Probes,
    /// Shadow: collects whose two answers differed.
    Mismatches,
    /// Extra reads of a cell that was being written ([`TORN_SPINS`]).
    Retries,
    /// Dispatches that took the heaps lock for a miss.
    Locked,
    /// Slots not answered by a table (miss, torn, slow).
    Fallbacks,
    RecordHits,
    /// Record reads that took the views lock.
    RecordLocked,
}

const STATS: usize = 8;
static COUNTS: [AtomicU64; STATS] = [const { AtomicU64::new(0) }; STATS];

/// Log every this many dispatches.
pub(crate) const LOG_EVERY: u64 = 1 << 16;

#[inline]
pub(crate) fn count(stat: Stat, n: u64) {
    if n != 0 {
        COUNTS[stat as usize].fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn counts() -> [u64; STATS] {
    std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed))
}

pub(crate) fn line(mode: Mode, c: [u64; STATS]) -> String {
    let mode = match mode { Mode::Off => "off", Mode::Shadow => "shadow", Mode::On => "1" };
    format!(
        "mode={mode} dispatches={} probes={} mismatches={} retries={} locked={} fallbacks={} record_hits={} record_locked={}",
        c[Stat::Dispatches as usize], c[Stat::Probes as usize], c[Stat::Mismatches as usize], c[Stat::Retries as usize],
        c[Stat::Locked as usize], c[Stat::Fallbacks as usize], c[Stat::RecordHits as usize], c[Stat::RecordLocked as usize],
    )
}

/// One dispatch done: counts it and logs the line every [`LOG_EVERY`].
pub(crate) fn dispatch_done() {
    let n = COUNTS[Stat::Dispatches as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(LOG_EVERY) {
        tracing::info!("[vm-lockfree-facts] {}", line(mode(), counts()));
    }
}

/// A shadow difference: counted, the first one logged.
pub(crate) fn mismatch(detail: impl FnOnce() -> String) {
    count(Stat::Mismatches, 1);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("[vm-lockfree-facts] mismatch: {}", detail()));
}

#[cfg(test)]
#[path = "metal_lockfree_facts_tests.rs"]
mod tests;
