//! #5918 lever B `VICTORY_METAL_STALE_SLOTS` (`0` by default; `1`, `shadow`):
//! the boundary's deferred refresh visits only the ordinary slots that may
//! have changed since their last verified publication, not every slot the
//! submission's ops name.
//!
//! Why: `submit_deferred_refresh` walks every deduplicated ordinary slot of
//! the plan (`metal/boundary.rs`). A slot whose freshness stamp still holds
//! is a hit and is left as it is, but it still goes through the pure pass
//! and `refresh_slots_locked`: the cost is O(named), not O(changed) (Resy,
//! `cpu-sync-heap-and-rt-design.md` §2, lever B).
//!
//! Each heap's `MetalSlotCache` gets a [`StaleSlots`] table (made only with
//! the lever on). The boundary leaves a named ordinary slot out of the
//! refresh when it is *clean* for the record key it is named with:
//!
//! - its stale bit is clear. A cell starts stale. Every write through the
//!   cache sets the bit and moves the cell's sequence in one atomic step
//!   ([`StaleSlots::mark`]), after the stamp write it stands for:
//!   (a) a title descriptor write (`note_title_write`, from
//!   `descriptor::mirror_slots`, next to where the slot is queued as
//!   pending); (b) every invalidation, which is how a remap, eviction, alias
//!   refresh, format upgrade, pin or retirement reaches the slots naming a
//!   resource through the existing resource-to-slot indices
//!   (`MetalSlotCache::invalidate`, `invalidate_if_published`; the two stamp
//!   writers that go past the cache mark by hand); and every publication;
//! - it was cleared for this record key, and the record is still live;
//! - (c) the heap-wide inputs of a global-scope hold have not moved since
//!   it was cleared: the heap epoch (texture recreations, pool epoch
//!   shifts), and for a buffer slot the title memory generation and the
//!   wrappers ([`Token`]). A move bumps the table's era at the next
//!   boundary ([`StaleSlots::sync`]), which makes every cell cleared before
//!   stale at once;
//! - the slot's stamp revision is the one the clear verified. A mismatch
//!   with the bit clear means a stamp writer that does not mark: the slot
//!   is refreshed and counted (`stale_slots_rev_caught`, must stay 0).
//!
//! The bit is cleared only after the boundary's writes, under `HeapsGuard`,
//! when the slot's global-scope stamp holds for the key it was named with,
//! by a compare-exchange against the cell word read before that check
//! ([`settle`]): a mark that came meanwhile wins. So a clean slot's stamp
//! holds, and the base refresh would have taken its hit branch, which
//! writes nothing. Narrower scopes (texture bucket, range, pool, static)
//! are never cleared: their holds read per-range generations no token
//! covers (`stale_slots_unscoped`).
//!
//! The decision is taken once, before the refresh starts. If a write of
//! the refresh moves a token input (a texture made or regrown bumps the
//! heap epoch), the slots left out are refreshed after it as well
//! (`stale_slots_catch_up`), as the base would have found them missing.
//!
//! TLA+: `/work/metalvi-team/loopy/formal/stale_slots.tla` (`SkippedIsFresh`,
//! `StaleClears`). Its bug configurations `clear_at_pick`, `blind_clear`
//! and `skip_remap` each have a red test in `metal_stale_slots_tests.rs`
//! and a mutant in `scripts/formal/stale_slots/check.py`.
//!
//! - unset, `0`, anything else: off. No table is made, nothing is marked or
//!   counted, the boundary is the base one.
//! - `1`: clean slots are left out of the refresh.
//! - `shadow`: clean slots are found and counted, then refreshed as with the
//!   lever off; a clean slot whose entry the refresh changed while no token
//!   input moved is a mismatch (`stale_slots_shadow_mismatch`, WARN).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::descriptor::SlotStampRef;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Shadow,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(victory_flags::flag_var!("VICTORY_METAL_STALE_SLOTS").as_deref()))
}

pub(crate) fn active() -> bool {
    mode() != Mode::Off
}

/// What a global-scope stamp hold reads besides the stamp and the record:
/// the heap epoch, and for a buffer slot the memory generations
/// (`SlotStamp::holds`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Token {
    pub(crate) epoch: u64,
    pub(crate) memory: [u64; 2],
}

/// The eras a table is at: `global` moves with the epoch, `memory` with the
/// memory generations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Eras {
    pub(crate) global: u32,
    pub(crate) memory: u32,
}

impl Eras {
    fn packed(self) -> u64 {
        u64::from(self.global) | (u64::from(self.memory) << 32)
    }

    fn unpack(word: u64) -> Self {
        Self { global: word as u32, memory: (word >> 32) as u32 }
    }
}

/// `state`: bit 0 stale, bit 1 the clear was of a buffer slot, the rest the
/// sequence. `key`, `rev`, `eras` are written by a clear before its
/// compare-exchange and read only by the boundary (both under `HeapsGuard`).
struct Cell {
    state: AtomicU64,
    key: AtomicU64,
    rev: AtomicU64,
    eras: AtomicU64,
}

impl Default for Cell {
    fn default() -> Self {
        Self { state: AtomicU64::new(STALE), key: AtomicU64::new(0), rev: AtomicU64::new(0), eras: AtomicU64::new(0) }
    }
}

const STALE: u64 = 1;
const BUFFER: u64 = 2;
const SEQ: u64 = 4;
const PAGE: usize = 1024;

fn packed(key: [u32; 2]) -> u64 {
    u64::from(key[0]) | (u64::from(key[1]) << 32)
}

/// One heap's stale bits. Pages are made on first use; a slot without a
/// page is stale.
pub(crate) struct StaleSlots {
    pages: Box<[OnceLock<Box<[Cell]>>]>,
    count: u32,
    /// Changed only by the boundary under `HeapsGuard` ([`Self::sync`]).
    global: AtomicU32,
    memory: AtomicU32,
    token: [AtomicU64; 3],
    synced: std::sync::atomic::AtomicBool,
}

/// What [`StaleSlots::verdict`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Clean,
    Stale,
    /// The bit is clear but the stamp moved without a mark.
    RevCaught,
}

impl StaleSlots {
    pub(crate) fn new(count: u32) -> Self {
        Self {
            pages: (0..(count as usize).div_ceil(PAGE)).map(|_| OnceLock::new()).collect(),
            count,
            global: AtomicU32::new(0),
            memory: AtomicU32::new(0),
            token: Default::default(),
            synced: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn cell(&self, index: u32) -> Option<&Cell> {
        if index >= self.count { return None; }
        let index = index as usize;
        self.pages[index / PAGE].get()?.get(index % PAGE)
    }

    fn cell_made(&self, index: u32) -> Option<&Cell> {
        if index >= self.count { return None; }
        let index = index as usize;
        self.pages[index / PAGE].get_or_init(|| (0..PAGE).map(|_| Cell::default()).collect()).get(index % PAGE)
    }

    /// Sources (a) and (b): the bit set and the sequence moved in one step,
    /// after the write it stands for. The page is made here too: a mark
    /// that met a page still being made by a clear must land after it.
    pub(crate) fn mark(&self, index: u32) {
        if let Some(cell) = self.cell_made(index) {
            let _ = cell.state.try_update(Ordering::AcqRel, Ordering::Relaxed, |s| {
                Some((s & !(SEQ - 1)).wrapping_add(SEQ) | STALE)
            });
        }
    }

    /// Source (c), at the start of each boundary's refresh: moves an era
    /// whose part of the token moved since the last boundary (every cell
    /// cleared before then reads stale). Returns the eras and how many moved.
    pub(crate) fn sync(&self, token: Token) -> (Eras, u32) {
        let parts = [token.epoch, token.memory[0], token.memory[1]];
        let old: [u64; 3] = std::array::from_fn(|i| self.token[i].load(Ordering::Relaxed));
        let first = !self.synced.swap(true, Ordering::Relaxed);
        let mut moved = 0;
        if first || old[0] != parts[0] {
            self.global.fetch_add(1, Ordering::Relaxed);
            moved += 1;
        }
        if first || old[1..] != parts[1..] {
            self.memory.fetch_add(1, Ordering::Relaxed);
            moved += 1;
        }
        for (slot, part) in self.token.iter().zip(parts) {
            slot.store(part, Ordering::Relaxed);
        }
        (self.eras(), moved)
    }

    /// Whether the token moved since the last [`Self::sync`].
    pub(crate) fn token_moved(&self, token: Token) -> bool {
        let parts = [token.epoch, token.memory[0], token.memory[1]];
        self.token.iter().zip(parts).any(|(slot, part)| slot.load(Ordering::Relaxed) != part)
    }

    pub(crate) fn eras(&self) -> Eras {
        Eras { global: self.global.load(Ordering::Relaxed), memory: self.memory.load(Ordering::Relaxed) }
    }

    /// Whether `index` is clean for `key`, with the stamp at `rev` now.
    pub(crate) fn verdict(&self, index: u32, key: [u32; 2], rev: Option<u64>, eras: Eras) -> Verdict {
        let Some(cell) = self.cell(index) else { return Verdict::Stale };
        let state = cell.state.load(Ordering::Acquire);
        if state & STALE != 0 { return Verdict::Stale; }
        let at = Eras::unpack(cell.eras.load(Ordering::Relaxed));
        if cell.key.load(Ordering::Relaxed) != packed(key)
            || at.global != eras.global
            || (state & BUFFER != 0 && at.memory != eras.memory)
        {
            return Verdict::Stale;
        }
        if rev != Some(cell.rev.load(Ordering::Relaxed)) { return Verdict::RevCaught; }
        Verdict::Clean
    }

    /// The cell word, read before a clear checks the stamp.
    pub(crate) fn snapshot(&self, index: u32) -> Option<u64> {
        Some(self.cell_made(index)?.state.load(Ordering::Acquire))
    }

    /// Clears the bit for `key` if no mark came since `snapshot` was read.
    pub(crate) fn try_clear(&self, index: u32, snapshot: u64, key: [u32; 2], rev: u64, buffer: bool, eras: Eras) -> bool {
        let Some(cell) = self.cell(index) else { return false };
        cell.key.store(packed(key), Ordering::Relaxed);
        cell.rev.store(rev, Ordering::Relaxed);
        cell.eras.store(eras.packed(), Ordering::Relaxed);
        let clean = (snapshot & !(SEQ - 1)) | if buffer { BUFFER } else { 0 };
        cell.state.compare_exchange(snapshot, clean, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }
}

/// What the boundary asks of a slot's stamp (`metal::CacheStamps` over the
/// real `MetalSlotCache`).
pub(crate) trait StampRev {
    /// The stamp's change revision (`SlotStampRef::change_rev`): moves on
    /// every publication and invalidation. `None`: no stamp, mid-write, or
    /// saturated.
    fn rev(&self, index: u32) -> Option<u64>;
    /// `Some(buffer)` if the stamp is global-scope and holds for `key` now.
    fn global_hold(&self, index: u32, key: [u32; 2]) -> Option<bool>;
    /// Whether the stamp holds for `key` now, under any scope.
    fn holds(&self, index: u32, key: [u32; 2]) -> bool;
}

/// The stamps of one heap with the backend's heap epoch, as the boundary
/// asks them (`MetalSlotCache::stamp`; a stamp array in the tests).
pub(crate) struct Stamps<'a, F> {
    pub(crate) stamp: F,
    pub(crate) epoch: &'a AtomicU64,
}

impl<'a, F: Fn(u32) -> Option<SlotStampRef<'a>>> StampRev for Stamps<'a, F> {
    fn rev(&self, index: u32) -> Option<u64> {
        (self.stamp)(index)?.change_rev()
    }

    fn global_hold(&self, index: u32, key: [u32; 2]) -> Option<bool> {
        let stamp = (self.stamp)(index)?;
        (stamp.scope_kind() == 0 && stamp.holds_scoped(key, || self.epoch.load(Ordering::Acquire)))
            .then(|| stamp.is_buffer_publication())
    }

    fn holds(&self, index: u32, key: [u32; 2]) -> bool {
        (self.stamp)(index).is_some_and(|stamp| stamp.holds_scoped(key, || self.epoch.load(Ordering::Acquire)))
    }
}

/// A stamp write of `MetalSlotCache` (`publish`) or past it, after it.
#[inline]
pub(crate) fn marked(table: Option<&StaleSlots>, index: u32) {
    if let Some(table) = table {
        table.mark(index);
    }
}

/// `MetalSlotCache::invalidate`: the stamp and its shadow, then the mark.
pub(crate) fn invalidate(stamps: [Option<SlotStampRef<'_>>; 2], table: Option<&StaleSlots>, index: u32) {
    for stamp in stamps.into_iter().flatten() {
        stamp.invalidate_locked();
    }
    marked(table, index);
}

/// `MetalSlotCache::invalidate_if_published`: only a published stamp is
/// withdrawn (no Release RMW on one `note_title_write` already withdrew),
/// then the mark.
pub(crate) fn invalidate_if_published(stamps: [Option<SlotStampRef<'_>>; 2], table: Option<&StaleSlots>, index: u32) {
    for stamp in stamps.into_iter().flatten() {
        if stamp.is_published() {
            stamp.invalidate_locked();
        }
    }
    marked(table, index);
}

/// `MetalSlotCache::note_title_write` (source a): the title wrote the slot.
pub(crate) fn note_title_write(stamps: [Option<SlotStampRef<'_>>; 2], key: Option<[u32; 2]>, table: Option<&StaleSlots>, index: u32) {
    for stamp in stamps.into_iter().flatten() {
        stamp.note_title_write(key);
    }
    marked(table, index);
}

/// The boundary's question for one named ordinary slot.
pub(crate) fn verdict(table: &StaleSlots, stamps: &(impl StampRev + ?Sized), index: u32, key: Option<[u32; 2]>, eras: Eras) -> Verdict {
    match key {
        Some(key) if crate::descriptor::record_is_live(key) => table.verdict(index, key, stamps.rev(index), eras),
        _ => Verdict::Stale,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Settled {
    /// The bit is clear for the key.
    Cleared,
    /// The stamp holds, but under a narrower scope than global.
    Unscoped,
    /// The stamp does not hold, or a mark came during the check.
    Stale,
}

/// After the boundary's writes, under `HeapsGuard`: clears `index` for
/// `key` if its global-scope stamp holds now. The cell word and the
/// revision are read before the check, the revision again after it.
pub(crate) fn settle(table: &StaleSlots, stamps: &(impl StampRev + ?Sized), index: u32, key: Option<[u32; 2]>, eras: Eras) -> Settled {
    let Some(key) = key else { return Settled::Stale };
    let Some(snapshot) = table.snapshot(index) else { return Settled::Stale };
    let Some(rev) = stamps.rev(index) else { return Settled::Stale };
    let Some(buffer) = stamps.global_hold(index, key) else {
        return if stamps.holds(index, key) { Settled::Unscoped } else { Settled::Stale };
    };
    if stamps.rev(index) != Some(rev) { return Settled::Stale; }
    if table.try_clear(index, snapshot, key, rev, buffer, eras) { Settled::Cleared } else { Settled::Stale }
}

/// The plan's ordinary requests without the ones `skip` (by position among
/// them) leaves out. `None`: all of them, as they come.
pub(crate) struct SkipClean<'s, I> {
    pub(crate) inner: I,
    pub(crate) skip: Option<&'s [bool]>,
    pub(crate) at: usize,
}

impl<I: Iterator> Iterator for SkipClean<'_, I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        let Some(skip) = self.skip else { return self.inner.next() };
        loop {
            let item = self.inner.next()?;
            let at = self.at;
            self.at += 1;
            if !skip.get(at).copied().unwrap_or(false) {
                return Some(item);
            }
        }
    }

    /// The inner hint with nothing to leave out (the base's allocations).
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self.skip {
            None => self.inner.size_hint(),
            Some(_) => (0, self.inner.size_hint().1),
        }
    }
}

/// Per-boundary census (`stale_slots_*` on the frame profile line, only
/// with the lever on).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    /// Ordinary slots the plan names (after deduplication).
    pub(crate) named: u64,
    /// Of those, not clean: refreshed.
    pub(crate) stale: u64,
    /// Clean: left out (`1`), or would be (`shadow`).
    pub(crate) skipped: u64,
    /// `shadow`: clean slots whose entry the refresh changed.
    pub(crate) shadow_mismatch: u64,
    /// Bits cleared after the writes.
    pub(crate) cleared: u64,
    /// Held after the writes but under a scope no token covers.
    pub(crate) unscoped: u64,
    /// Era moves (source c), summed over heaps.
    pub(crate) era_moves: u64,
    /// Clear bits whose stamp moved without a mark.
    pub(crate) rev_caught: u64,
    /// Slots left out, then refreshed after a token input moved.
    pub(crate) catch_up: u64,
    /// Boundaries where no slot could be left out (parallel ordinary pass,
    /// V4 commit).
    pub(crate) bypass: u64,
}

/// The heaps one boundary judges and clears, as [`Run`] asks them
/// (`metal/stale_boundary.rs` over `MetalHeaps`; a model heap in the tests).
pub(crate) trait Heaps {
    /// Every heap with a table, by its key.
    fn tables(&self, each: &mut dyn FnMut(usize, &StaleSlots));
    /// `f` with the table and stamps of `heap`, if `index` is one of its
    /// title slots and it has a table.
    fn with_slot<R>(&self, heap: usize, index: u32, f: impl FnOnce(&StaleSlots, &dyn StampRev) -> R) -> Option<R>;
}

/// One boundary's lever state, under `HeapsGuard`: the verdicts before the
/// refresh, the catch-up condition after it, the clears after every
/// publication. The boundary's glue (`metal/stale_boundary.rs`) only feeds
/// it the plan's ordinary slots, in order.
pub(crate) struct Run {
    pub(crate) mode: Mode,
    /// By heap: the eras the slots are judged and cleared under.
    eras: std::collections::HashMap<usize, Eras>,
    /// By position among the plan's ordinary slots: clean.
    skip: Vec<bool>,
    /// The pass visited every slot (parallel ordinary pass, V4 commit):
    /// nothing was left out, so there is nothing to catch up.
    bypassed: bool,
    pub(crate) census: Census,
}

impl Run {
    /// Syncs each heap's token (source c), then judges every named slot
    /// `(heap, index, key)` in plan order. `clean` hears each clean one.
    pub(crate) fn begin(mode: Mode, heaps: &impl Heaps, token: Token,
        named: impl IntoIterator<Item = (usize, u32, Option<[u32; 2]>)>,
        mut clean: impl FnMut(usize, u32, Option<[u32; 2]>)) -> Self {
        let mut census = Census::default();
        let mut eras = std::collections::HashMap::new();
        heaps.tables(&mut |heap, table| {
            let (at, moved) = table.sync(token);
            census.era_moves += u64::from(moved);
            eras.insert(heap, at);
        });
        let mut skip = Vec::new();
        for (heap, index, key) in named {
            census.named += 1;
            let at = eras.get(&heap).copied();
            let judged = at.and_then(|at| heaps.with_slot(heap, index, |table, stamps| verdict(table, stamps, index, key, at)));
            let judged = judged.unwrap_or(Verdict::Stale);
            census.rev_caught += u64::from(judged == Verdict::RevCaught);
            let is_clean = judged == Verdict::Clean;
            if is_clean {
                census.skipped += 1;
                clean(heap, index, key);
            } else {
                census.stale += 1;
            }
            skip.push(is_clean);
        }
        Self { mode, eras, skip, bypassed: false, census }
    }

    /// The skip list for [`SkipClean`]: only with `1`, only while the
    /// requests are the plan's ordinary slots in order (`positional`), and
    /// not once the pass was bypassed.
    pub(crate) fn skips(&self, positional: bool) -> Option<&[bool]> {
        (self.mode == Mode::On && positional && !self.bypassed).then_some(self.skip.as_slice())
    }

    /// The pass visits every slot (parallel ordinary pass, V4 commit).
    pub(crate) fn note_bypass(&mut self) {
        if self.mode == Mode::On && !self.bypassed {
            self.census.bypass += u64::from(self.census.skipped != 0);
            self.bypassed = true;
        }
    }

    /// After the refresh (`1`): the named slots, by position, the pass left
    /// out, if a token input moved since `begin` (a write of the refresh
    /// made or regrew a texture). Empty when nothing was left out.
    pub(crate) fn catch_up<T>(&mut self, heaps: &impl Heaps, now: Token, named: impl IntoIterator<Item = T>) -> Vec<T> {
        if self.mode != Mode::On || self.bypassed || self.census.skipped == 0 {
            return Vec::new();
        }
        let mut moved = false;
        heaps.tables(&mut |_, table| moved |= table.token_moved(now));
        if !moved { return Vec::new(); }
        let left: Vec<T> = named.into_iter().zip(&self.skip).filter(|&(_, &skip)| skip).map(|(slot, _)| slot).collect();
        self.census.catch_up += left.len() as u64;
        left
    }

    /// Whether the slot at `position` was left out of this boundary's
    /// refresh (`1`, not bypassed).
    fn left_out(&self, position: usize) -> bool {
        self.mode == Mode::On && !self.bypassed && self.skip.get(position).copied().unwrap_or(false)
    }

    /// After every write and publication: settles every named slot the
    /// boundary refreshed (with `shadow`, all of them).
    pub(crate) fn settle_all(&mut self, heaps: &impl Heaps, named: impl IntoIterator<Item = (usize, u32, Option<[u32; 2]>)>) {
        for (position, (heap, index, key)) in named.into_iter().enumerate() {
            if self.left_out(position) { continue; }
            let Some(&at) = self.eras.get(&heap) else { continue };
            match heaps.with_slot(heap, index, |table, stamps| settle(table, stamps, index, key, at)) {
                Some(Settled::Cleared) => self.census.cleared += 1,
                Some(Settled::Unscoped) => self.census.unscoped += 1,
                Some(Settled::Stale) | None => {}
            }
        }
    }
}

static SHADOW_WARNED: AtomicU64 = AtomicU64::new(0);

/// `shadow`: a clean slot the refresh changed. Logged for the first 16,
/// then at powers of two.
pub(crate) fn shadow_mismatch(heap: usize, index: u32, key: [u32; 2], before: impl std::fmt::Debug, after: impl std::fmt::Debug) {
    let n = SHADOW_WARNED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::warn!(
            "[vm-stale-slots] shadow mismatch #{n}: heap {heap:#x} slot {index} key {key:?}: clean slot held {before:?}, the refresh wrote {after:?}"
        );
    }
}
