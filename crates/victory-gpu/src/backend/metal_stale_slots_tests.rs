//! #5918 `VICTORY_METAL_STALE_SLOTS`: the stale bits against real slot
//! stamps (`SlotStamp`, `FlatV5SlotStamp`) through the functions the cache
//! and the boundary call (`metal_stale_slots`). The boundary's glue
//! (`metal/stale_boundary.rs`) is Windows-only; [`World::submit`] repeats
//! its order of calls: sync, verdicts, `SkipClean`, catch-up, settle.
//!
//! TLA+ bug configurations (`loopy/formal/stale_slots_bug_*.cfg`):
//! `clear_at_pick` -> [`clear_at_pick_never_clears_an_unpublished_slot`],
//! `blind_clear` -> [`blind_clear_a_mark_during_the_clear_wins`],
//! `skip_remap` -> [`skip_remap_an_invalidation_marks_the_slot`].

use std::sync::atomic::{AtomicU64, Ordering};

use proptest::prelude::*;

use super::metal_stale_slots::{
    self as stale, Census, Eras, Mode, Run, Settled, SkipClean, StaleSlots, StampRev, Stamps, Token, Verdict,
};
use crate::descriptor::{FlatV5SlotStamp, SlotMemory, SlotScope, SlotStamp, SlotStampRef};

fn key(k: u32) -> [u32; 2] {
    crate::descriptor::test_constant_record(0x1_0000 + u64::from(k) * 0x1000, 256)
}

/// Both stamp kinds, as `StampPage` makes them.
enum Bank {
    Legacy(Vec<SlotStamp>),
    Flat(Vec<FlatV5SlotStamp>),
}

impl Bank {
    fn new(flat: bool, n: usize) -> Self {
        if flat {
            Self::Flat((0..n).map(|_| FlatV5SlotStamp::default()).collect())
        } else {
            Self::Legacy((0..n).map(|_| SlotStamp::default()).collect())
        }
    }

    fn get(&self, index: u32) -> Option<SlotStampRef<'_>> {
        match self {
            Self::Legacy(s) => s.get(index as usize).map(SlotStampRef::from),
            Self::Flat(s) => s.get(index as usize).map(SlotStampRef::from),
        }
    }
}

fn stamps<'a>(bank: &'a Bank, epoch: &'a AtomicU64) -> Stamps<'a, impl Fn(u32) -> Option<SlotStampRef<'a>>> {
    Stamps { stamp: move |index| bank.get(index), epoch }
}

fn token(epoch: &AtomicU64) -> Token {
    let memory = SlotMemory::now();
    Token { epoch: epoch.load(Ordering::Acquire), memory: [memory.title, memory.wrappers] }
}

/// `MetalSlotCache::publish` of a global-scope stamp: the stamp, then the mark.
fn publish(bank: &Bank, table: Option<&StaleSlots>, index: u32, key: [u32; 2], epoch: u64, memory: Option<SlotMemory>) {
    bank.get(index).unwrap().publish_scoped(key, epoch, memory, SlotScope::Global);
    stale::marked(table, index);
}

const SLOTS: usize = 8;
const RESOURCES: u32 = 3;

/// One heap and what its slots translate from. A slot names record
/// `desc[s]`; the record names resource `k % RESOURCES`. A full translation
/// of a slot is `(desc, rgen of its resource, ready)`; an unready
/// resource's translation is written but not published (as a write with a
/// `missing` texture), so its stamp never holds.
struct World {
    desc: Vec<u32>,
    rgen: Vec<u64>,
    ready: Vec<bool>,
    made: Vec<bool>,
    epoch: AtomicU64,
    entries: Vec<Option<(u32, u64, bool)>>,
    bank: Bank,
    table: Option<StaleSlots>,
    census: Census,
    /// A title write the next settle meets between its second revision
    /// read and its compare-exchange.
    during_settle: Option<(u32, u32)>,
    /// The next pass regrows this resource after its first plan position
    /// (whether that slot was refreshed or left out): its translation
    /// changes and the heap epoch moves, no slot is told (as a write of the
    /// refresh that regrows a texture, `upgrade_texture_format_views`).
    regrow: Option<u32>,
    /// A regrow fired in the last submission's pass.
    regrew: bool,
}

#[derive(Clone, Debug)]
enum Op {
    /// (a) The title writes record `k` to slot `s`.
    Write(u32, u32),
    /// (b) Resource `r` is remapped: the slots naming it (the reverse
    /// index) are invalidated.
    Remap(u32),
    /// (c) Resource `r` is recreated: the heap epoch moves, no slot is told.
    Recreate(u32),
    /// Resource `r`'s texture arrives (no slot is told: a slot naming it
    /// while it was missing was never published).
    Ready(u32),
    /// The refresh-ahead helper publishes slot `s` as it holds now.
    AheadPublish(u32),
    /// A stamp writer past the cache (`metal/parallel_sync_heap.rs`,
    /// `pool_parts`): withdraws slot `s`'s stamp, then marks it.
    PastCache(u32),
    /// A title write of record `k` to slot `s` lands while the next settle
    /// clears it.
    WriteDuringSettle(u32, u32),
    /// A submission naming these slots.
    Submit(Vec<u32>),
    /// A submission whose pass visits every slot it names (the parallel
    /// ordinary pass, the V4 commit: `note_bypass`).
    SubmitBypass(Vec<u32>),
    /// The next pass regrows resource `r` after its first plan position.
    RegrowNext(u32),
}

impl World {
    fn new(flat: bool, lever: bool) -> Self {
        Self {
            desc: (0..SLOTS as u32).collect(),
            rgen: vec![0; RESOURCES as usize],
            ready: (0..RESOURCES).map(|r| r != 0).collect(),
            made: vec![false; RESOURCES as usize],
            epoch: AtomicU64::new(1),
            entries: vec![None; SLOTS],
            bank: Bank::new(flat, SLOTS),
            table: lever.then(|| StaleSlots::new(SLOTS as u32)),
            census: Census::default(),
            during_settle: None,
            regrow: None,
            regrew: false,
        }
    }

    fn res(&self, s: u32) -> usize {
        (self.desc[s as usize] % RESOURCES) as usize
    }

    fn truth(&self, s: u32) -> (u32, u64, bool) {
        let r = self.res(s);
        (self.desc[s as usize], self.rgen[r], self.ready[r])
    }

    fn write(&mut self, s: u32, k: u32) {
        self.desc[s as usize] = k;
        let stamps = [self.bank.get(s), None];
        stale::note_title_write(stamps, Some(key(k)), self.table.as_ref(), s);
    }

    fn apply(&mut self, op: &Op) {
        match *op {
            Op::Write(s, k) => self.write(s, k),
            Op::Remap(r) => {
                self.rgen[r as usize] += 1;
                for s in 0..SLOTS as u32 {
                    if self.res(s) == r as usize {
                        stale::invalidate([self.bank.get(s), None], self.table.as_ref(), s);
                    }
                }
            }
            Op::Recreate(r) => {
                self.rgen[r as usize] += 1;
                self.epoch.fetch_add(1, Ordering::Release);
            }
            Op::Ready(r) => self.ready[r as usize] = true,
            Op::AheadPublish(s) => {
                let k = key(self.desc[s as usize]);
                let epoch = self.epoch.load(Ordering::Acquire);
                let holds = self.bank.get(s).unwrap().holds_scoped(k, || epoch);
                if holds {
                    publish(&self.bank, self.table.as_ref(), s, k, epoch, None);
                }
            }
            Op::PastCache(s) => {
                let stamp = self.bank.get(s).unwrap();
                if stamp.is_published() {
                    stamp.invalidate_locked();
                }
                stale::marked(self.table.as_ref(), s);
            }
            Op::WriteDuringSettle(s, k) => self.during_settle = Some((s, k)),
            Op::Submit(ref named) => self.submit(named, false),
            Op::SubmitBypass(ref named) => self.submit(named, true),
            Op::RegrowNext(r) => self.regrow = Some(r),
        }
    }

    /// The base refresh of one slot (`refresh_slots_locked`): a hit is left,
    /// a miss is translated and, if it can be, published at `epoch`. A first
    /// use of a resource makes it, which moves the heap epoch.
    fn refresh(&mut self, s: u32, epoch: u64) {
        let k = key(self.desc[s as usize]);
        if self.bank.get(s).unwrap().holds_scoped(k, || self.epoch.load(Ordering::Acquire)) {
            return;
        }
        let r = self.res(s);
        if !self.made[r] {
            self.made[r] = true;
            self.epoch.fetch_add(1, Ordering::Release);
        }
        self.entries[s as usize] = Some(self.truth(s));
        if self.ready[r] {
            publish(&self.bank, self.table.as_ref(), s, k, epoch, None);
        }
    }

    /// `boundary_slots`' deferred refresh: `stale_boundary`'s calls into
    /// the production `Run` (verdicts, `SkipClean`, catch-up, settle).
    fn submit(&mut self, named: &[u32], bypass: bool) {
        self.regrew = false;
        let mut plan: Vec<u32> = Vec::new();
        for &s in named {
            if !plan.contains(&s) { plan.push(s); }
        }
        let landed = std::cell::Cell::new(false);
        let named_keys = |world: &World| -> Vec<(usize, u32, Option<[u32; 2]>)> {
            plan.iter().map(|&s| (0, s, Some(key(world.desc[s as usize])))).collect()
        };
        let mut run = self.table.as_ref().map(|_| {
            Run::begin(Mode::On, &self.heaps(&landed), token(&self.epoch), named_keys(self), |_, _, _| {})
        });
        if bypass && let Some(run) = run.as_mut() {
            run.note_bypass();
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let skip = run.as_ref().and_then(|run| run.skips(true)).map(<[bool]>::to_vec);
        // The pass, in plan order, with the plan position of each request
        // (`SkipClean` leaves the clean ones out).
        let requests: Vec<(usize, u32)> =
            SkipClean { inner: plan.iter().copied().enumerate(), skip: skip.as_deref(), at: 0 }.collect();
        let mut next = requests.iter().peekable();
        for position in 0..plan.len() {
            if position == 1 {
                self.fire_regrow();
            }
            if let Some(&&(at, s)) = next.peek() && at == position {
                next.next();
                self.refresh(s, epoch);
            }
        }
        self.fire_regrow();
        if let Some(run) = run.as_mut() {
            let left = run.catch_up(&self.heaps(&landed), token(&self.epoch), plan.iter().copied());
            let epoch = self.epoch.load(Ordering::Acquire);
            for s in left {
                self.refresh(s, epoch);
            }
        }
        if let Some(mut run) = run {
            run.settle_all(&self.heaps(&landed), named_keys(self));
            add(&mut self.census, &run.census);
        }
        if landed.get() && let Some((at, k)) = self.during_settle.take() {
            self.desc[at as usize] = k;
        }
        // A racing write no clear met lands after the boundary (the base
        // world's always does).
        if let Some((at, k)) = self.during_settle.take() {
            self.write(at, k);
        }
    }

    fn fire_regrow(&mut self) {
        if let Some(r) = self.regrow.take() {
            self.regrew = true;
            self.rgen[r as usize] += 1;
            self.epoch.fetch_add(1, Ordering::Release);
        }
    }

    fn heaps<'a>(&'a self, landed: &'a std::cell::Cell<bool>) -> ModelHeaps<'a> {
        ModelHeaps { world: self, landed }
    }
}

fn add(sum: &mut Census, one: &Census) {
    sum.named += one.named;
    sum.stale += one.stale;
    sum.skipped += one.skipped;
    sum.shadow_mismatch += one.shadow_mismatch;
    sum.cleared += one.cleared;
    sum.unscoped += one.unscoped;
    sum.era_moves += one.era_moves;
    sum.rev_caught += one.rev_caught;
    sum.catch_up += one.catch_up;
    sum.bypass += one.bypass;
}

/// The model heap (key 0) as `Run` asks it; a pending racing write lands
/// during the clear of its slot.
struct ModelHeaps<'a> {
    world: &'a World,
    landed: &'a std::cell::Cell<bool>,
}

impl stale::Heaps for ModelHeaps<'_> {
    fn tables(&self, each: &mut dyn FnMut(usize, &StaleSlots)) {
        if let Some(table) = &self.world.table {
            each(0, table);
        }
    }

    fn with_slot<R>(&self, heap: usize, index: u32, f: impl FnOnce(&StaleSlots, &dyn StampRev) -> R) -> Option<R> {
        let world = self.world;
        let table = world.table.as_ref().filter(|_| heap == 0 && (index as usize) < SLOTS)?;
        let inner = stamps(&world.bank, &world.epoch);
        let racing = world.during_settle.filter(|&(at, _)| at == index && !self.landed.get());
        let landed = self.landed;
        let write = racing.map(|(at, k)| move || {
            stale::note_title_write([world.bank.get(at), None], Some(key(k)), Some(table), at);
            landed.set(true);
        });
        Some(f(table, &Racing { inner: &inner, reads: std::cell::Cell::new(0), write }))
    }
}

/// A `StampRev` whose second revision read is followed by a title write,
/// as a title thread racing the boundary's clear would land.
struct Racing<'a, S, W: Fn()> {
    inner: &'a S,
    reads: std::cell::Cell<u32>,
    write: Option<W>,
}

impl<S: StampRev, W: Fn()> StampRev for Racing<'_, S, W> {
    fn rev(&self, index: u32) -> Option<u64> {
        let rev = self.inner.rev(index);
        self.reads.set(self.reads.get() + 1);
        if self.reads.get() == 2 && let Some(write) = &self.write {
            write();
        }
        rev
    }

    fn global_hold(&self, index: u32, key: [u32; 2]) -> Option<bool> {
        self.inner.global_hold(index, key)
    }

    fn holds(&self, index: u32, key: [u32; 2]) -> bool {
        self.inner.holds(index, key)
    }
}

/// The base world and the lever's, given the same operations: after every
/// submission the named slots' entries are equal and equal a full
/// translation, and no clear bit hides an unmarked stamp write. A regrow in
/// the middle of a pass leaves the base's slots visited before it with the
/// old translation until the next boundary; there the lever (whose catch-up
/// refreshes every slot it left out) may hold the new one instead.
fn run_both(flat: bool, ops: &[Op]) -> (World, World) {
    let mut base = World::new(flat, false);
    let mut lever = World::new(flat, true);
    for op in ops {
        // A racing title write lands after the refresh: its slot is checked
        // against the other world only.
        let racing = base.during_settle.map(|(at, _)| at);
        base.apply(op);
        lever.apply(op);
        if let Op::Submit(named) | Op::SubmitBypass(named) = op {
            let regrew = base.regrew || lever.regrew;
            for &s in named {
                if racing != Some(s) && !regrew {
                    assert_eq!(base.entries[s as usize], Some(base.truth(s)), "base slot {s} after {op:?}");
                }
                let entry = lever.entries[s as usize];
                // A fresh translation of the record it holds (a racing write
                // may have changed the slot's record after the pass).
                let fresh = entry.is_some_and(|(d, rgen, ready)| {
                    let r = (d % RESOURCES) as usize;
                    rgen == lever.rgen[r] && ready == lever.ready[r]
                });
                let catch_up = regrew && fresh;
                assert!(entry == base.entries[s as usize] || catch_up,
                    "slot {s} after {op:?} in {ops:?}: lever {entry:?}, base {:?}", base.entries[s as usize]);
            }
            assert_eq!(lever.census.rev_caught, 0, "a clear bit hid a stamp write in {ops:?}");
        }
    }
    (base, lever)
}

fn op() -> impl Strategy<Value = Op> {
    let slot = 0..SLOTS as u32;
    let record = 0..12u32;
    prop_oneof![
        3 => (slot.clone(), record.clone()).prop_map(|(s, k)| Op::Write(s, k)),
        2 => (0..RESOURCES).prop_map(Op::Remap),
        1 => (0..RESOURCES).prop_map(Op::Recreate),
        1 => (0..RESOURCES).prop_map(Op::Ready),
        1 => slot.clone().prop_map(Op::AheadPublish),
        1 => slot.clone().prop_map(Op::PastCache),
        1 => (slot.clone(), record).prop_map(|(s, k)| Op::WriteDuringSettle(s, k)),
        1 => (0..RESOURCES).prop_map(Op::RegrowNext),
        1 => proptest::collection::vec(slot.clone(), 1..SLOTS * 2).prop_map(Op::SubmitBypass),
        5 => proptest::collection::vec(slot, 1..SLOTS * 2).prop_map(Op::Submit),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn lever_publishes_what_a_full_translation_does_legacy(ops in proptest::collection::vec(op(), 1..48)) {
        run_both(false, &ops);
    }

    #[test]
    fn lever_publishes_what_a_full_translation_does_flat_v5(ops in proptest::collection::vec(op(), 1..48)) {
        run_both(true, &ops);
    }
}

/// The lever leaves slots out at all: a steady frame skips every slot.
#[test]
fn a_steady_frame_refreshes_nothing() {
    let all: Vec<u32> = (0..SLOTS as u32).collect();
    let ops = vec![Op::Ready(0), Op::Submit(all.clone()), Op::Submit(all.clone()), Op::Submit(all.clone())];
    let (_, lever) = run_both(false, &ops);
    // First: all stale, and the first use of each resource moves the epoch
    // past the one the slots were published at; the second refreshes and
    // clears them under a new era; the third skips all.
    assert_eq!(lever.census.cleared as usize, SLOTS);
    assert_eq!(lever.census.skipped as usize, SLOTS);
    let table = lever.table.as_ref().unwrap();
    let eras = table.eras();
    for s in 0..SLOTS as u32 {
        assert_eq!(stale::verdict(table, &stamps(&lever.bank, &lever.epoch), s, Some(key(s)), eras), Verdict::Clean);
    }
}

fn settled_slot(bank: &Bank, epoch: &AtomicU64, table: &StaleSlots, s: u32, k: [u32; 2]) -> Eras {
    let (eras, _) = table.sync(token(epoch));
    publish(bank, Some(table), s, k, epoch.load(Ordering::Acquire), None);
    assert_eq!(stale::settle(table, &stamps(bank, epoch), s, Some(k), eras), Settled::Cleared);
    assert_eq!(stale::verdict(table, &stamps(bank, epoch), s, Some(k), eras), Verdict::Clean);
    eras
}

/// `clear_at_pick`: a slot the refresh wrote but could not publish (its
/// texture was missing) keeps its bit, so the next boundary retries it.
#[test]
fn clear_at_pick_never_clears_an_unpublished_slot() {
    for flat in [false, true] {
        let bank = Bank::new(flat, 4);
        let epoch = AtomicU64::new(1);
        let table = StaleSlots::new(4);
        let (eras, _) = table.sync(token(&epoch));
        assert_eq!(stale::settle(&table, &stamps(&bank, &epoch), 1, Some(key(1)), eras), Settled::Stale);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(key(1)), eras), Verdict::Stale);
        // A slot whose stamp held once and was then withdrawn.
        let eras = settled_slot(&bank, &epoch, &table, 2, key(2));
        stale::invalidate([bank.get(2), None], Some(&table), 2);
        assert_eq!(stale::settle(&table, &stamps(&bank, &epoch), 2, Some(key(2)), eras), Settled::Stale);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 2, Some(key(2)), eras), Verdict::Stale);
    }
}

/// `blind_clear`: a title write that lands between the clear's checks and
/// its compare-exchange leaves the slot stale.
#[test]
fn blind_clear_a_mark_during_the_clear_wins() {
    for flat in [false, true] {
        let bank = Bank::new(flat, 4);
        let epoch = AtomicU64::new(1);
        let table = StaleSlots::new(4);
        let (eras, _) = table.sync(token(&epoch));
        publish(&bank, Some(&table), 3, key(3), 1, None);
        let inner = stamps(&bank, &epoch);
        let racing = Racing { inner: &inner, reads: std::cell::Cell::new(0), write: Some(|| {
            stale::note_title_write([bank.get(3), None], Some(key(9)), Some(&table), 3);
        }) };
        assert_eq!(stale::settle(&table, &racing, 3, Some(key(3)), eras), Settled::Stale);
        // Stale by its bit, not only by the stamp's revision.
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 3, Some(key(9)), eras), Verdict::Stale);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 3, Some(key(3)), eras), Verdict::Stale);
    }
}

/// `skip_remap` (source b): every invalidation path marks the slot, so a
/// slot whose resource changed is stale by its bit.
#[test]
fn skip_remap_an_invalidation_marks_the_slot() {
    for flat in [false, true] {
        let bank = Bank::new(flat, 4);
        let epoch = AtomicU64::new(1);
        let table = StaleSlots::new(4);
        let eras = settled_slot(&bank, &epoch, &table, 0, key(0));
        stale::invalidate([bank.get(0), None], Some(&table), 0);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Verdict::Stale);
        let eras = settled_slot(&bank, &epoch, &table, 1, key(1));
        stale::invalidate_if_published([bank.get(1), None], Some(&table), 1);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(key(1)), eras), Verdict::Stale);
        // Already withdrawn by a title write: the mark still comes.
        let eras = settled_slot(&bank, &epoch, &table, 2, key(2));
        bank.get(2).unwrap().note_title_write(Some(key(7)));
        stale::invalidate_if_published([bank.get(2), None], Some(&table), 2);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 2, Some(key(2)), eras), Verdict::Stale);
    }
}

/// Source (a): a title write marks the slot, whatever record it writes.
#[test]
fn a_title_write_marks_the_slot() {
    for flat in [false, true] {
        let bank = Bank::new(flat, 4);
        let epoch = AtomicU64::new(1);
        let table = StaleSlots::new(4);
        let eras = settled_slot(&bank, &epoch, &table, 1, key(1));
        stale::note_title_write([bank.get(1), None], Some(key(5)), Some(&table), 1);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(key(5)), eras), Verdict::Stale);
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(key(1)), eras), Verdict::Stale);
    }
}

/// Source (c): the heap epoch moves (no slot told): every clean slot is
/// stale at the next boundary's sync.
#[test]
fn an_epoch_move_makes_the_whole_heap_stale() {
    let bank = Bank::new(false, 4);
    let epoch = AtomicU64::new(1);
    let table = StaleSlots::new(4);
    settled_slot(&bank, &epoch, &table, 0, key(0));
    let (eras, moved) = table.sync(token(&epoch));
    assert_eq!(moved, 0);
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Verdict::Clean);
    epoch.fetch_add(1, Ordering::Release);
    assert!(table.token_moved(token(&epoch)));
    let (eras, moved) = table.sync(token(&epoch));
    assert_eq!(moved, 1);
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Verdict::Stale);
}

/// Source (c) for buffer slots: a memory move makes buffer slots stale and
/// leaves the others clean.
#[test]
fn a_memory_move_makes_only_buffer_slots_stale() {
    let bank = Bank::new(false, 4);
    let epoch = AtomicU64::new(1);
    let table = StaleSlots::new(4);
    let (eras, _) = table.sync(token(&epoch));
    let memory = SlotMemory::now();
    publish(&bank, Some(&table), 0, key(0), 1, Some(memory));
    publish(&bank, Some(&table), 1, key(1), 1, None);
    assert_eq!(stale::settle(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Settled::Cleared);
    assert_eq!(stale::settle(&table, &stamps(&bank, &epoch), 1, Some(key(1)), eras), Settled::Cleared);
    let moved = Token { memory: [memory.title, memory.wrappers + 1], ..token(&epoch) };
    let (eras, n) = table.sync(moved);
    assert_eq!(n, 1);
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Verdict::Stale);
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(key(1)), eras), Verdict::Clean);
}

/// A stamp writer that does not mark is caught by the revision, and
/// counted apart from a stale bit.
#[test]
fn an_unmarked_stamp_write_is_caught_by_the_revision() {
    for flat in [false, true] {
        let bank = Bank::new(flat, 4);
        let epoch = AtomicU64::new(1);
        let table = StaleSlots::new(4);
        let eras = settled_slot(&bank, &epoch, &table, 2, key(2));
        bank.get(2).unwrap().invalidate_locked();
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 2, Some(key(2)), eras), Verdict::RevCaught);
    }
}

/// A slot cleared for one record is not clean for another.
#[test]
fn a_clear_is_for_one_record() {
    let bank = Bank::new(false, 4);
    let epoch = AtomicU64::new(1);
    let table = StaleSlots::new(4);
    let eras = settled_slot(&bank, &epoch, &table, 1, key(1));
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(key(4)), eras), Verdict::Stale);
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, None, eras), Verdict::Stale);
}

/// Narrower scopes are never cleared.
#[test]
fn a_scoped_stamp_is_never_cleared() {
    let bank = Bank::new(false, 4);
    let epoch = AtomicU64::new(1);
    let table = StaleSlots::new(4);
    let (eras, _) = table.sync(token(&epoch));
    bank.get(0).unwrap().publish_scoped(key(0), 1, None, SlotScope::Static);
    stale::marked(Some(&table), 0);
    assert_eq!(stale::settle(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Settled::Unscoped);
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Verdict::Stale);
}

#[test]
fn skip_clean_drops_by_position() {
    let skip = [false, true, true, false, true];
    let kept: Vec<u32> = SkipClean { inner: 10..15u32, skip: Some(&skip), at: 0 }.collect();
    assert_eq!(kept, vec![10, 13]);
    let all: Vec<u32> = SkipClean { inner: 10..15u32, skip: None, at: 0 }.collect();
    assert_eq!(all, (10..15).collect::<Vec<_>>());
}

#[test]
fn lever_values() {
    use stale::Mode;
    assert_eq!(stale::parse(None), Mode::Off);
    assert_eq!(stale::parse(Some("0")), Mode::Off);
    assert_eq!(stale::parse(Some("1")), Mode::On);
    assert_eq!(stale::parse(Some(" shadow ")), Mode::Shadow);
    assert_eq!(stale::parse(Some("on")), Mode::Off);
}

/// Marks from many threads against clears: a clear that read the cell
/// before a mark never wins (the bit ends set whenever a mark came after
/// the snapshot).
#[test]
fn concurrent_marks_beat_clears() {
    let table = StaleSlots::new(2);
    let eras = Eras::default();
    for _ in 0..2_000 {
        let snapshot = table.snapshot(0).unwrap();
        let marked = std::thread::scope(|scope| {
            let marker = scope.spawn(|| table.mark(0));
            let cleared = table.try_clear(0, snapshot, key(0), 7, false, eras);
            marker.join().unwrap();
            cleared
        });
        let _ = marked;
        // The mark came after the snapshot in every round: stale.
        assert_ne!(table.verdict(0, key(0), Some(7), eras), Verdict::Clean);
    }
}

/// Lever off (no table): the cache's helpers make the stamp writes the base
/// made, in the same order (`MetalSlotCache` before #5918).
#[test]
fn off_helpers_write_the_stamps_as_the_base() {
    for flat in [false, true] {
        let (ours, base) = (Bank::new(flat, 2), Bank::new(flat, 2));
        let (ours_shadow, base_shadow) = (Bank::new(flat, 2), Bank::new(flat, 2));
        let state = |bank: &Bank, shadow: &Bank| {
            let (a, b) = (bank.get(0).unwrap(), shadow.get(0).unwrap());
            (a.change_rev(), a.is_published(), b.change_rev(), b.is_published(), a.holds_scoped(key(1), || 1))
        };
        for step in 0..6 {
            match step % 3 {
                0 => {
                    ours.get(0).unwrap().publish_scoped(key(1), 1, None, SlotScope::Global);
                    ours_shadow.get(0).unwrap().publish_scoped(key(1), 1, None, SlotScope::Global);
                    base.get(0).unwrap().publish_scoped(key(1), 1, None, SlotScope::Global);
                    base_shadow.get(0).unwrap().publish_scoped(key(1), 1, None, SlotScope::Global);
                    stale::marked(None, 0);
                }
                1 => {
                    stale::note_title_write([ours.get(0), ours_shadow.get(0)], Some(key(step)), None, 0);
                    base.get(0).unwrap().note_title_write(Some(key(step)));
                    base_shadow.get(0).unwrap().note_title_write(Some(key(step)));
                }
                _ => {
                    if step == 2 {
                        stale::invalidate([ours.get(0), ours_shadow.get(0)], None, 0);
                        base.get(0).unwrap().invalidate_locked();
                        base_shadow.get(0).unwrap().invalidate_locked();
                    } else {
                        stale::invalidate_if_published([ours.get(0), ours_shadow.get(0)], None, 0);
                        for stamp in [base.get(0).unwrap(), base_shadow.get(0).unwrap()] {
                            if stamp.is_published() { stamp.invalidate_locked(); }
                        }
                    }
                }
            }
            assert_eq!(state(&ours, &ours_shadow), state(&base, &base_shadow), "step {step}");
        }
    }
}

/// The title releases the resource behind a slot's view
/// (`descriptor::forget`): no slot is told, no stamp is written, no token
/// moves. The base's hold fails on `record_is_live`; so must the verdict.
/// (From the #5918 review's probe.)
#[test]
fn a_released_resource_makes_its_slots_stale() {
    for (flat, resource) in [(false, 0x7e57_0000usize), (true, 0x7e58_0000usize)] {
        let k = crate::descriptor::test_table_record(resource);
        assert!(crate::descriptor::record_is_live(k));
        let bank = Bank::new(flat, 4);
        let epoch = AtomicU64::new(1);
        let table = StaleSlots::new(4);
        let eras = settled_slot(&bank, &epoch, &table, 1, k);
        crate::descriptor::forget(resource);
        assert!(!crate::descriptor::record_is_live(k));
        assert!(!bank.get(1).unwrap().holds_scoped(k, || 1), "the base refresh takes its miss branch");
        assert!(!table.token_moved(token(&epoch)), "no token input moved");
        assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 1, Some(k), eras), Verdict::Stale);
    }
}

fn steady(world: &mut World) {
    let all: Vec<u32> = (0..SLOTS as u32).collect();
    world.apply(&Op::Ready(0));
    for _ in 0..3 { world.apply(&Op::Submit(all.clone())); }
}

/// A write of the refresh regrows a resource (the heap epoch moves, the
/// translation of every slot naming it changes). The base finds the later
/// slot's stamp missing and translates it again; the lever left it out as
/// clean and catches it up. (From the #5918 review's probe.)
#[test]
fn a_regrow_by_the_refresh_reaches_the_slots_left_out() {
    for flat in [false, true] {
        let mut base = World::new(flat, false);
        let mut lever = World::new(flat, true);
        for world in [&mut base, &mut lever] {
            steady(world);
            world.apply(&Op::Write(0, 6));
            world.apply(&Op::RegrowNext(0));
            world.apply(&Op::Submit(vec![0, 3]));
        }
        assert_eq!(base.entries[3], Some(base.truth(3)), "the base translated slot 3 again");
        assert_eq!(lever.entries[3], base.entries[3], "the lever left slot 3 with its old translation");
        assert_eq!(lever.census.catch_up, 1);
    }
}

/// P2-1: a bypassed pass (parallel ordinary, V4 commit) visited every slot,
/// so a token move during it catches nothing up: no slot is refreshed twice.
#[test]
fn a_bypassed_pass_catches_nothing_up() {
    for flat in [false, true] {
        let mut base = World::new(flat, false);
        let mut lever = World::new(flat, true);
        for world in [&mut base, &mut lever] {
            steady(world);
            world.apply(&Op::Write(0, 6));
            world.apply(&Op::RegrowNext(0));
            world.apply(&Op::SubmitBypass(vec![0, 3]));
        }
        assert_eq!(lever.entries[3], base.entries[3]);
        assert_eq!(lever.census.catch_up, 0, "a bypassed pass refreshed a slot twice");
        assert_eq!(lever.census.bypass, 1);
        // And the slots it wrote are settled as any refreshed ones.
        let table = lever.table.as_ref().unwrap();
        assert_ne!(stale::verdict(table, &stamps(&lever.bank, &lever.epoch), 0, Some(key(6)), table.eras()), Verdict::RevCaught);
    }
}

/// P3: a `FlatV5SlotStamp` revision read mid-write or once saturated is no
/// revision, and a title-side invalidation (`title_rev`) moves it.
#[test]
fn a_flat_v5_revision_moves_with_both_counters_and_refuses_odd_or_saturated() {
    use crate::descriptor::FLAT_V5_REV_SATURATED;
    let stamp = FlatV5SlotStamp::default();
    stamp.set_revisions_for_test(2, 5);
    let at = stamp.change_rev().unwrap();
    stamp.bump_title_rev_for_test();
    assert_ne!(stamp.change_rev(), Some(at), "title_rev moved, so must the revision");
    stamp.set_revisions_for_test(3, 5);
    assert_eq!(stamp.change_rev(), None, "odd submit_rev: a write is under way");
    stamp.set_revisions_for_test(FLAT_V5_REV_SATURATED, 5);
    assert_eq!(stamp.change_rev(), None, "saturated submit_rev");
    stamp.set_revisions_for_test(4, FLAT_V5_REV_SATURATED);
    assert_eq!(stamp.change_rev(), None, "saturated title_rev");
    // Through the verdict: a cleared slot whose title_rev moved unmarked.
    let bank = Bank::new(true, 2);
    let epoch = AtomicU64::new(1);
    let table = StaleSlots::new(2);
    let eras = settled_slot(&bank, &epoch, &table, 0, key(0));
    let Some(SlotStampRef::FlatV5(raw)) = bank.get(0) else { unreachable!() };
    raw.bump_title_rev_for_test();
    assert_eq!(stale::verdict(&table, &stamps(&bank, &epoch), 0, Some(key(0)), eras), Verdict::RevCaught);
}

/// The skip list goes to `SkipClean` only with `1`, only while the requests
/// are the plan's ordinary slots in order, and not after a bypass; with
/// `shadow` the clean slots are found and counted but never left out.
#[test]
fn the_skip_list_only_with_1_positional_and_not_bypassed() {
    let mut world = World::new(false, true);
    steady(&mut world);
    let landed = std::cell::Cell::new(false);
    let named: Vec<(usize, u32, Option<[u32; 2]>)> = (0..SLOTS as u32).map(|s| (0, s, Some(key(s)))).collect();
    for mode in [Mode::On, Mode::Shadow] {
        let mut run = Run::begin(mode, &world.heaps(&landed), token(&world.epoch), named.clone(), |_, _, _| {});
        assert_eq!(run.census.skipped as usize, SLOTS, "{mode:?} finds the clean slots");
        assert_eq!(run.skips(false), None, "{mode:?}: not positional");
        if mode == Mode::On {
            assert_eq!(run.skips(true).map(<[bool]>::len), Some(SLOTS));
            run.note_bypass();
            assert_eq!(run.skips(true), None, "bypassed");
        } else {
            assert_eq!(run.skips(true), None, "shadow leaves nothing out");
        }
    }
}
