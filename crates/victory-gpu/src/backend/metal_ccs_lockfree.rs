//! W12-236 `VICTORY_METAL_LOCKFREE_FACTS`: the slot probes of
//! [`super::bindings`]' `collect_in`, over a [`Source`]: the heap entries
//! under the heaps lock as before ([`Locked`]), or the lock-free slot facts
//! and record facts of [`crate::backend::metal_lockfree_facts`]
//! ([`Facts`]). One loop for both, so the switch changes where a slot is
//! read, never what is made of it.

use std::cell::Cell;

use super::const_window::{self, Rescue};
use super::{
    BindingAccess, DeferredSlot, DispatchAccess, Entries, Scope, SlotAccess, StageWindows, Unknown, ViewFacts, slot_use,
    unresolved_deferred, window_entry, windows_at,
};
use crate::backend::metal::{MetalBackend, MetalCmd, MetalHeap, SlotProbe};
use crate::backend::metal_ccs_slot_access_fast as fast;
use crate::backend::metal_lockfree_facts::{self as lf, CellRead, Mode, SlotFact, SlotFactsTable, Stat};

/// A slot as a probe reads it: the entry's `gpu_va` and `metadata`, and
/// the facts of the view installed there (`None`: no live record).
type Slot = (u64, u64, Option<ViewFacts>);

/// Why a lock-free read gave no answer: not in the tables (never filled,
/// emptied by a write, a cell still being written after its spins, no
/// table, a slow record). The dispatch takes the lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) enum Miss {
    Lock,
}

/// Where the probes read slots.
pub(in crate::backend) trait Source {
    /// Slot `index` of the command's view heap; `None`: no view heap, or
    /// `index` past its title slots.
    fn view_slot(&self, index: u32) -> Result<Option<Slot>, Miss>;
    /// Deferred slot `slot`'s physical slot; `None`: no Metal heap, or past
    /// its title slots and twins.
    fn deferred(&self, slot: DeferredSlot) -> Result<Option<Slot>, Miss>;
    /// The facts of the view record `key` names (`read_view_at`).
    fn record(&self, key: [u32; 2]) -> Option<ViewFacts>;
    /// Whether a pure lock-free source missed on a record read and requires
    /// serial locked fallback.
    fn missed_lockfree(&self) -> bool {
        false
    }
    /// How many times `index` is in `slots`.
    fn reached(&self, slots: &[u32], index: u32) -> usize {
        slots.iter().filter(|&&slot| slot == index).count()
    }
}

/// The probes as before: one heaps lock for the dispatch (`slot_probe`).
pub(in crate::backend) struct Locked<'a, 'p> {
    probe: &'a SlotProbe<'p>,
    heap: Option<&'a MetalHeap>,
    /// `VICTORY_METAL_CCS_SLOT_ACCESS_FAST` (`1`, `shadow`): the exact list
    /// [`Source::reached`] counts in, sorted once ([`fast::reached`]).
    reached: fast::ReachedCache,
}

impl<'a, 'p> Locked<'a, 'p> {
    pub(in crate::backend) fn new(probe: &'a SlotProbe<'p>, cmd: &MetalCmd) -> Self {
        Self { probe, heap: probe.view_heap(cmd.heap.as_deref()), reached: fast::ReachedCache::default() }
    }
}

impl Source for Locked<'_, '_> {
    fn view_slot(&self, index: u32) -> Result<Option<Slot>, Miss> {
        Ok(self.heap.and_then(|heap| self.probe.view_slot(heap, index, super::bindings::view_facts))
            .map(|(entry, facts)| (entry.gpu_va, entry.metadata, facts)))
    }

    fn deferred(&self, slot: DeferredSlot) -> Result<Option<Slot>, Miss> {
        Ok(self.probe.deferred(slot, super::bindings::view_facts).map(|(entry, facts)| (entry.gpu_va, entry.metadata, facts)))
    }

    fn record(&self, [i, generation]: [u32; 2]) -> Option<ViewFacts> {
        crate::descriptor::read_view_at(i, generation, super::bindings::view_facts)
    }

    fn reached(&self, slots: &[u32], index: u32) -> usize {
        fast::reached(&self.reached, fast::Mode::get(), slots, index)
    }
}

/// The probes from the lock-free tables. `held`: under a heaps lock this
/// thread holds (shadow, or a dispatch that missed), each miss is filled
/// from the heap and, with `compare`, each hit checked against it.
pub(super) struct Facts<'a, 'p> {
    held: Option<&'a SlotProbe<'p>>,
    compare: bool,
    /// The view heap's table (`None` with no view heap: every slot `None`).
    view: Option<&'a SlotFactsTable>,
    /// A view heap named but its table not found.
    view_lost: bool,
    gpu_pool: bool,
    reached: Option<lf::Reached>,
    probes: Cell<u64>,
    /// Extra reads of cells being written.
    spins: Cell<u64>,
    fallbacks: Cell<u64>,
    record_hits: Cell<u64>,
    record_locked: Cell<u64>,
}

impl<'a, 'p> Facts<'a, 'p> {
    /// With no lock (`held` `None`) or under `held`.
    pub(super) fn new(cmd: &MetalCmd, held: Option<&'a SlotProbe<'p>>, compare: bool, slots: Option<&[u32]>) -> Self
    where
        'p: 'a,
    {
        let (view, view_lost) = match (held, cmd.heap.as_deref()) {
            (_, None) => (None, false),
            (Some(probe), Some(buffer)) => match probe.view_heap(Some(buffer)) {
                Some(heap) => (heap.facts_table(), heap.facts_table().is_none()),
                None => (None, false),
            },
            (None, Some(buffer)) => {
                let table = if crate::backend::metal_compute_encode_v3::is_on() {
                    crate::backend::metal_compute_encode_v3::cached_by_buffer(buffer.handle())
                } else {
                    lf::by_buffer(buffer.handle())
                };
                match table {
                    Some(table) => (Some(table), false),
                    None => (None, true),
                }
            }
        };
        Self {
            held,
            compare,
            view,
            view_lost,
            gpu_pool: crate::backend::metal_pure_slots::index().gpu_pool(),
            reached: slots.map(lf::Reached::new),
            probes: Cell::new(0),
            spins: Cell::new(0),
            fallbacks: Cell::new(0),
            record_hits: Cell::new(0),
            record_locked: Cell::new(0),
        }
    }

    /// Slot `index` of `table`, whose heap (`heap`, under the lock) gives
    /// the answer on a miss.
    ///
    /// W12-236c: one cell, read alone ([`SlotFactsTable::read`] says why a
    /// dispatch needs no table-wide moment); a cell another thread is
    /// writing is read again a few times, then taken as a miss.
    fn fact(&self, table: &'a SlotFactsTable, index: u32, heap: impl FnOnce() -> Option<SlotFact>) -> Result<Option<SlotFact>, Miss> {
        let Some((read, spins)) = table.read_counted(index) else { return Ok(None) };
        self.spins.set(self.spins.get() + u64::from(spins));
        let read = match read {
            CellRead::Hit(fact) if fact.gpu_pool == self.gpu_pool => Some(fact),
            _ => None,
        };
        self.probes.set(self.probes.get() + 1);
        if self.held.is_none() {
            return read.map(Some).ok_or(Miss::Lock);
        }
        match read {
            Some(fact) if !self.compare => Ok(Some(fact)),
            read => {
                // Under the lock: the heap's answer, kept for the next read.
                let Some(live) = heap() else { return Ok(read) };
                match read {
                    None => {
                        self.fallbacks.set(self.fallbacks.get() + 1);
                        table.fill(index, live);
                    }
                    Some(fact) if fact != live => lf::mismatch(|| format!("slot {index} of heap {:#x}: cell {fact:?}, heap {live:?}", table.title)),
                    Some(_) => {}
                }
                Ok(Some(live))
            }
        }
    }

    fn facts_of(&self, fact: SlotFact) -> Slot {
        (fact.gpu_va, fact.metadata, fact.key.and_then(|key| self.record(key)))
    }

    /// Counts what this read did.
    pub(super) fn count(&self) {
        lf::count(Stat::Probes, self.probes.get());
        lf::count(Stat::Retries, self.spins.get());
        lf::count(Stat::Fallbacks, self.fallbacks.get());
        lf::count(Stat::RecordHits, self.record_hits.get());
        lf::count(Stat::RecordLocked, self.record_locked.get());
    }
}

impl Source for Facts<'_, '_> {
    fn view_slot(&self, index: u32) -> Result<Option<Slot>, Miss> {
        if self.view_lost {
            return Err(Miss::Lock);
        }
        let Some(table) = self.view else { return Ok(None) };
        if index >= table.count {
            return Ok(None);
        }
        let heap = || self.held.and_then(|probe| probe.title_heap(table.title)).and_then(|heap| heap.slot_fact(index));
        Ok(self.fact(table, index, heap)?.map(|fact| self.facts_of(fact)))
    }

    fn deferred(&self, slot: DeferredSlot) -> Result<Option<Slot>, Miss> {
        let table = match self.held {
            Some(probe) => match probe.title_heap(slot.heap) {
                Some(heap) => heap.facts_table().ok_or(Miss::Lock)?,
                None => return Ok(None),
            },
            None => lf::by_title(slot.heap).ok_or(Miss::Lock)?,
        };
        let index = slot.twin.unwrap_or(slot.index);
        let heap = || self.held.and_then(|probe| probe.title_heap(slot.heap)).and_then(|heap| heap.slot_fact(index));
        let Some(fact) = self.fact(table, index, heap)? else { return Ok(None) };
        if table.samplers {
            // A sampler heap holds samplers alone: the view of the
            // command's own record (`MetalBackend::deferred_locked`).
            let view = super::deferred_sampler_view(fact.gpu_va, || {
                crate::descriptor::record_key(slot.handle).and_then(|key| self.record(key))
            });
            return Ok(Some((fact.gpu_va, fact.metadata, view)));
        }
        Ok(Some(self.facts_of(fact)))
    }

    fn record(&self, key: [u32; 2]) -> Option<ViewFacts> {
        let [i, generation] = key;
        let (facts, locked) = lf::record_facts(
            lf::records(),
            key,
            crate::descriptor::record_is_table(key),
            || crate::descriptor::record_is_live(key),
            || crate::descriptor::read_view_at(i, generation, super::bindings::view_facts),
        );
        let counter = if locked { &self.record_locked } else { &self.record_hits };
        counter.set(counter.get() + 1);
        facts
    }

    fn reached(&self, slots: &[u32], index: u32) -> usize {
        match &self.reached {
            Some(reached) => reached.count(index),
            None => slots.iter().filter(|&&slot| slot == index).count(),
        }
    }
}

/// Strict read-only, zero-lock `Source` for E5 parallel pre-encode workers
/// (`VICTORY_METAL_E5_PARALLEL_COMPUTE`). NEVER acquires `HeapsGuard`, `VIEWS`,
/// `FLIGHTS`, or `NATIVE` locks; any cold/torn/slow/unregistered slot returns
/// `Err(Miss::Lock)` so the caller marks `PreEncodeSlot::NeedsSerialFallback`.
pub(super) struct LockFreeOnly {
    view: Option<&'static SlotFactsTable>,
    view_lost: bool,
    gpu_pool: bool,
    reached: Option<lf::Reached>,
    missed: Cell<bool>,
    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): when `true`, resolves cached
    /// `SlowRecordCell` entries (`TextureExtent` / UAV counters) lock-free and
    /// caches deferred title heap lookups per worker.
    v2_slow_records: bool,
    title_cache: Cell<Option<(usize, &'static SlotFactsTable)>>,
}

impl LockFreeOnly {
    pub(super) fn new(
        cmd: &MetalCmd,
        table_cache: &mut Option<(u64, &'static SlotFactsTable)>,
        slots: Option<&[u32]>,
    ) -> Self {
        Self::new_with_v2(cmd, table_cache, None, slots, false)
    }

    pub(super) fn new_with_v2(
        cmd: &MetalCmd,
        table_cache: &mut Option<(u64, &'static SlotFactsTable)>,
        title_cache: Option<(usize, &'static SlotFactsTable)>,
        slots: Option<&[u32]>,
        v2_slow_records: bool,
    ) -> Self {
        let (view, view_lost) = match cmd.heap.as_deref() {
            None => (None, false),
            Some(buffer) => {
                let handle = buffer.handle();
                let table = match *table_cache {
                    Some((cached, tbl)) if cached == handle => Some(tbl),
                    _ => {
                        let found = lf::by_buffer(handle);
                        if let Some(tbl) = found {
                            *table_cache = Some((handle, tbl));
                        }
                        found
                    }
                };
                match table {
                    Some(tbl) => (Some(tbl), false),
                    None => (None, true),
                }
            }
        };
        Self {
            view,
            view_lost,
            gpu_pool: crate::backend::metal_pure_slots::index().gpu_pool(),
            reached: slots.map(lf::Reached::new),
            missed: Cell::new(false),
            v2_slow_records,
            title_cache: Cell::new(title_cache),
        }
    }

    #[inline]
    pub(super) fn take_title_cache(&self) -> Option<(usize, &'static SlotFactsTable)> {
        self.title_cache.get()
    }

    #[inline]
    fn resolve_title_table(&self, heap: usize) -> Option<&'static SlotFactsTable> {
        if let Some((cached, tbl)) = self.title_cache.get()
            && cached == heap
        {
            return Some(tbl);
        }
        let found = lf::by_title(heap)?;
        self.title_cache.set(Some((heap, found)));
        Some(found)
    }

    #[inline]
    fn read_fact(&self, table: &SlotFactsTable, index: u32) -> Result<Option<SlotFact>, Miss> {
        let Some((read, _spins)) = table.read_counted(index) else {
            return Ok(None);
        };
        match read {
            CellRead::Hit(fact) if fact.gpu_pool == self.gpu_pool => Ok(Some(fact)),
            _ => Err(Miss::Lock),
        }
    }

    #[inline]
    fn facts_of(&self, fact: SlotFact) -> Result<Slot, Miss> {
        let vf = match fact.key {
            Some(key) => {
                let v = self.record(key);
                if self.missed.get() {
                    return Err(Miss::Lock);
                }
                v
            }
            None => None,
        };
        Ok((fact.gpu_va, fact.metadata, vf))
    }
}

impl Source for LockFreeOnly {
    fn view_slot(&self, index: u32) -> Result<Option<Slot>, Miss> {
        if self.view_lost {
            return Err(Miss::Lock);
        }
        let Some(table) = self.view else {
            return Ok(None);
        };
        if index >= table.count {
            return Ok(None);
        }
        match self.read_fact(table, index)? {
            Some(fact) => Ok(Some(self.facts_of(fact)?)),
            None => Ok(None),
        }
    }

    fn deferred(&self, slot: DeferredSlot) -> Result<Option<Slot>, Miss> {
        let table = if self.v2_slow_records {
            self.resolve_title_table(slot.heap).ok_or(Miss::Lock)?
        } else {
            lf::by_title(slot.heap).ok_or(Miss::Lock)?
        };
        let index = slot.twin.unwrap_or(slot.index);
        let Some(fact) = self.read_fact(table, index)? else {
            return Ok(None);
        };
        if table.samplers {
            let view = super::deferred_sampler_view(fact.gpu_va, || {
                crate::descriptor::record_key(slot.handle).and_then(|key| self.record(key))
            });
            if self.missed.get() {
                return Err(Miss::Lock);
            }
            return Ok(Some((fact.gpu_va, fact.metadata, view)));
        }
        Ok(Some(self.facts_of(fact)?))
    }

    fn record(&self, key: [u32; 2]) -> Option<ViewFacts> {
        let [i, generation] = key;
        let res = if self.v2_slow_records {
            lf::record_facts_lockfree_v2(
                lf::records(),
                key,
                crate::descriptor::record_is_table(key),
                || crate::descriptor::record_is_live(key),
                || crate::descriptor::read_inline_view_lockfree(i, generation, super::bindings::view_facts),
            )
        } else {
            lf::record_facts_lockfree(
                lf::records(),
                key,
                crate::descriptor::record_is_table(key),
                || crate::descriptor::record_is_live(key),
                || crate::descriptor::read_inline_view_lockfree(i, generation, super::bindings::view_facts),
            )
        };
        match res {
            Ok(facts) => facts,
            Err(()) => {
                self.missed.set(true);
                None
            }
        }
    }

    fn missed_lockfree(&self) -> bool {
        self.missed.get()
    }

    fn reached(&self, slots: &[u32], index: u32) -> usize {
        match &self.reached {
            Some(reached) => reached.count(index),
            None => slots.iter().filter(|&&slot| slot == index).count(),
        }
    }
}

/// What `collect_in` hands its slot probes.
pub(super) struct Probes<'a> {
    pub(super) cmd: &'a MetalCmd,
    pub(super) windows: &'a Entries,
    pub(super) scope: Scope,
    pub(super) split: bool,
    pub(super) cw: bool,
    pub(super) bindings: bool,
    pub(super) view_heap: Option<usize>,
    pub(super) slot_access: Option<&'a SlotAccess>,
    pub(super) extended: bool,
    pub(super) window_shadow: bool,
    /// The ray-resolve list's store-only slots (`resolve_slots`), if listed through it.
    pub(super) store_only: Option<&'a [u32]>,
    pub(super) window_probes: &'a [u32],
    /// The exact or binding slots; `None`: no list.
    pub(super) slots: Option<&'a [u32]>,
}

impl Probes<'_> {
    /// Pure lock-free probe collection for E5 parallel pre-encode workers.
    /// Never acquires any lock; returns `Err(Miss::Lock)` on any cold/torn/slow
    /// slot or record so the caller marks `PreEncodeSlot::NeedsSerialFallback`.
    pub(super) fn try_collect_lockfree(
        &self,
        table_cache: &mut Option<(u64, &'static SlotFactsTable)>,
        access: &mut DispatchAccess,
        rescue: &mut Rescue,
    ) -> Result<bool, Miss> {
        if lf::mode() != Mode::On {
            return Err(Miss::Lock);
        }
        let source = LockFreeOnly::new(self.cmd, table_cache, self.slots);
        let go = self.run(&source, access, rescue)?;
        if source.missed_lockfree() {
            return Err(Miss::Lock);
        }
        Ok(go)
    }

    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): pure lock-free probe collection
    /// supporting cached `SlowRecordCell` (`TextureExtent` / UAV counters) and
    /// per-worker deferred title-heap cache with ZERO locks.
    pub(super) fn try_collect_lockfree_v2(
        &self,
        table_cache: &mut Option<(u64, &'static SlotFactsTable)>,
        title_cache: &mut Option<(usize, &'static SlotFactsTable)>,
        access: &mut DispatchAccess,
        rescue: &mut Rescue,
    ) -> Result<bool, Miss> {
        if lf::mode() != Mode::On {
            return Err(Miss::Lock);
        }
        let source = LockFreeOnly::new_with_v2(self.cmd, table_cache, *title_cache, self.slots, true);
        let go = self.run(&source, access, rescue);
        *title_cache = source.take_title_cache();
        let go = go?;
        if source.missed_lockfree() {
            return Err(Miss::Lock);
        }
        Ok(go)
    }

    /// Probes for a batched E5 serial fallback dispatch using a lazily-acquired
    /// shared [`SlotProbe`] (`heaps.lock()`).
    ///
    /// - When `probe` is `None`, first attempts lock-free slot reads via
    ///   [`Facts`] (which can still resolve cold `RecordFacts` under `VIEWS`
    ///   without touching `heaps.lock()`). Only on a slot-fact miss does it
    ///   lazily acquire `heaps.lock()` once (counting `Stat::Locked`), store
    ///   it in `*probe`, and replay under the lock.
    /// - When `probe` is already `Some`, reuses the held `SlotProbe` directly.
    /// - Never calls `lf::dispatch_done()` while holding `probe`; the caller
    ///   drops `probe` before calling `lf::dispatch_done()`.
    ///
    /// Returns `(go, needed_probe)` where `needed_probe` is `true` iff this
    /// dispatch hit a slot-fact miss (or unindexed heap) requiring
    /// `heaps.lock()`.
    pub(super) fn collect_with_probe<'p>(
        &self,
        backend: &'p MetalBackend,
        probe: &mut Option<SlotProbe<'p>>,
        access: &mut DispatchAccess,
        rescue: &mut Rescue,
    ) -> (bool, bool) {
        if probe.is_none() {
            let (mark, rescue_before) = (access.checkpoint(), *rescue);
            let facts = Facts::new(self.cmd, None, false, self.slots);
            let read = self.run(&facts, access, rescue);
            facts.count();
            if let Ok(go) = read {
                return (go, false);
            }
            access.rewind(mark);
            *rescue = rescue_before;
        }
        let (mark, rescue_before) = (access.checkpoint(), *rescue);
        let acquired_here = probe.is_none();
        let held = probe.get_or_insert_with(|| {
            lf::count(Stat::Locked, 1);
            backend.slot_probe()
        });
        let facts = Facts::new(self.cmd, Some(held), false, self.slots);
        let read = self.run(&facts, access, rescue);
        let slot_missed = acquired_here || read.is_err() || facts.fallbacks.get() > 0;
        facts.count();
        let go = match read {
            Ok(go) => go,
            Err(Miss::Lock) => {
                // A heap without a `SlotFactsTable` still resolves cleanly under
                // the already-held `probe`.
                access.rewind(mark);
                *rescue = rescue_before;
                self.run(&Locked::new(held, self.cmd), access, rescue).unwrap_or(true)
            }
        };
        (go, slot_missed)
    }

    /// Every slot probe of the dispatch into `access` (and `rescue`), read
    /// as the switch says. `false`: the dispatch turned unknown, and
    /// `collect_in` returns at once.
    pub(super) fn collect(&self, backend: &MetalBackend, access: &mut DispatchAccess, rescue: &mut Rescue) -> bool {
        match lf::mode() {
            Mode::Off => {
                let probe = backend.slot_probe();
                self.run(&Locked::new(&probe, self.cmd), access, rescue).unwrap_or(true)
            }
            Mode::Shadow => self.shadow(backend, access, rescue),
            Mode::On => self.lock_free(backend, access, rescue),
        }
    }

    /// `shadow`: the probes as before and from the tables under the same
    /// hold, compared. The answer as before is the one kept.
    fn shadow(&self, backend: &MetalBackend, access: &mut DispatchAccess, rescue: &mut Rescue) -> bool {
        let (before, before_rescue) = (access.clone(), *rescue);
        let probe = backend.slot_probe();
        let go = self.run(&Locked::new(&probe, self.cmd), access, rescue).unwrap_or(true);
        let (mut mine, mut mine_rescue) = (before.clone(), before_rescue);
        let facts = Facts::new(self.cmd, Some(&probe), true, self.slots);
        let mine_go = self.run(&facts, &mut mine, &mut mine_rescue);
        facts.count();
        lf::dispatch_done();
        let same = |go: bool, access: &DispatchAccess, rescue: &Rescue| {
            mine_go == Ok(go) && mine_rescue == *rescue && format!("{mine:?}") == format!("{access:?}")
        };
        if !same(go, access, rescue) {
            // A view record released between the two reads (the views lock
            // is not the heaps lock) moves both; read the locked probes once
            // more and count only a difference from both.
            let (mut again, mut again_rescue) = (before, before_rescue);
            let again_go = self.run(&Locked::new(&probe, self.cmd), &mut again, &mut again_rescue).unwrap_or(true);
            if same(again_go, &again, &again_rescue) {
                lf::count(Stat::Retries, 1);
            } else {
                lf::mismatch(|| format!("collect: lock-free {mine_go:?} {mine:?} {mine_rescue:?}, locked {go} {access:?} {rescue:?}"));
            }
        }
        go
    }

    /// `1`: the probes from the tables, no lock; a dispatch the tables do
    /// not answer takes the heaps lock once (and fills what it read).
    ///
    /// W12-236c: read once, straight into `access` (no copy of the list per
    /// dispatch, no table-wide moment to retry on); a miss rewinds
    /// `access` and `rescue` to where the probes began and reads them all
    /// again under the lock, so the answer is the locked one.
    fn lock_free(&self, backend: &MetalBackend, access: &mut DispatchAccess, rescue: &mut Rescue) -> bool {
        lf::dispatch_done();
        let (mark, rescue_before) = (access.checkpoint(), *rescue);
        let facts = Facts::new(self.cmd, None, false, self.slots);
        let read = self.run(&facts, access, rescue);
        facts.count();
        if let Ok(go) = read {
            return go;
        }
        access.rewind(mark);
        *rescue = rescue_before;
        lf::count(Stat::Locked, 1);
        let probe = backend.slot_probe();
        let facts = Facts::new(self.cmd, Some(&probe), false, self.slots);
        // Held, `run` cannot miss; were it to, `access` is partial: unknown.
        let go = self.run(&facts, access, rescue).unwrap_or(false);
        facts.count();
        go
    }

    /// The probes of `collect_in`, read from `source`. `Ok(false)`: the
    /// dispatch turned unknown (`collect_in` returns at once). `Err`: the
    /// source could not answer; `access` and `rescue` are then partial.
    fn run(&self, source: &impl Source, access: &mut DispatchAccess, rescue: &mut Rescue) -> Result<bool, Miss> {
        let cmd = self.cmd;
        let (view_heap, extended, split) = (self.view_heap, self.extended, self.split);
        let windows: &StageWindows = &cmd.const_windows;
        // This command's own view at a deferred slot: a reason only.
        let own = |slot: &DeferredSlot| crate::descriptor::record_key(slot.handle).and_then(|key| source.record(key));
        let own_at = |index: u32| cmd.deferred_slots.iter().rev()
            .find(|slot| Some(slot.heap) == view_heap && slot.twin.unwrap_or(slot.index) == index)
            .and_then(own);
        let track_resolved = !cmd.deferred_slots.is_empty() || !crate::backend::metal_compute_encode_v3::is_on();
        let mut resolved = lf::Inline::<u32, 128>::new();
        if let Some(slots) = self.slots {
            for &index in slots {
                if access.unknown {
                    return Ok(false);
                }
                match source.view_slot(index)? {
                    Some((gpu_va, metadata, facts)) => {
                        if track_resolved {
                            resolved.push(index);
                        }
                        let reached = source.reached(slots, index);
                        // The binding slots name no constant window's slot.
                        let windows_here = if self.bindings { 0 } else { windows_at(windows, view_heap, index) };
                        let used = slot_use(self.slot_access, index, reached, windows_here, extended);
                        let live = (gpu_va, metadata);
                        let checked = crate::backend::metal::ab_bounds_checked(&cmd.pso);
                        if self.scope == Scope::All
                            && let Some(why) = window_entry(windows, view_heap, index, live, self.windows, checked, self.window_shadow)
                        {
                            // The split: the window's CBV reads bytes the probe does not list.
                            if split { access.read_any() } else { access.mark(why) }
                        }
                        // W12-104b P1-1: a raw entry only store-only bindings
                        // reach takes plain stores ([`Access::store_only`]).
                        // W12-104c: an exact list names it once too, so no
                        // root-indexed view the summary keys apart lands on it.
                        access.store_probe = metadata & super::TYPED_BUFFER == 0
                            && reached == 1
                            && self.store_only.is_some_and(|store_only| store_only.binary_search(&index).is_ok());
                        access.probed(gpu_va, metadata, facts.as_ref(), || own_at(index), &used);
                        access.store_probe = false;
                        if source.missed_lockfree() {
                            return Err(Miss::Lock);
                        }
                    }
                    None => access.mark(Unknown::ProbeMiss),
                }
            }
            // The split: each constant window's slot, read by its CBV (or
            // its heap path). Not taken as resolved: a deferred use of the
            // slot keeps its own access below.
            if self.bindings {
                for &index in self.window_probes {
                    if access.unknown {
                        return Ok(false);
                    }
                    match source.view_slot(index)? {
                        Some((gpu_va, metadata, facts)) => {
                            access.split_windows += u32::from(split);
                            let live = (gpu_va, metadata);
                            let checked = crate::backend::metal::ab_bounds_checked(&cmd.pso);
                            let why = window_entry(windows, view_heap, index, live, self.windows, checked, self.window_shadow);
                            match const_window::window_probe_step(why, split) {
                                const_window::WindowProbe::ReadAny => access.read_any(),
                                const_window::WindowProbe::Mark(why) => access.mark(why),
                                const_window::WindowProbe::Agreed => rescue.windows_agreed += u32::from(self.cw && !split),
                            }
                            access.probed(gpu_va, metadata, facts.as_ref(), || own_at(index), &BindingAccess::Read);
                            if source.missed_lockfree() {
                                return Err(Miss::Lock);
                            }
                        }
                        None => access.mark(Unknown::ProbeMiss),
                    }
                }
            }
        }
        // Deferred uses the exact list did not resolve (a view not
        // represented by a heap key, another heap): one access per physical
        // slot, so a slot already taken as an atomic is not taken again.
        // The entry and the view are the ones installed at the physical slot
        // now, read together: the boundary keeps the submission's last
        // writer there, which may be another command's view than this one's.
        for slot in unresolved_deferred(&cmd.deferred_slots, view_heap, resolved.as_slice()) {
            if access.unknown {
                return Ok(false);
            }
            match source.deferred(*slot)? {
                Some((gpu_va, metadata, facts)) => {
                    // What the shader does through a slot; with no summary, a write.
                    let used = if Some(slot.heap) == view_heap {
                        self.slot_access.map_or(BindingAccess::Write, |s| s.of_in(slot.index, None, extended))
                    } else {
                        BindingAccess::Write
                    };
                    access.probed(gpu_va, metadata, facts.as_ref(), || own(slot), &used);
                    if source.missed_lockfree() {
                        return Err(Miss::Lock);
                    }
                }
                None => access.mark(Unknown::DeferredMiss),
            }
        }
        Ok(true)
    }
}
