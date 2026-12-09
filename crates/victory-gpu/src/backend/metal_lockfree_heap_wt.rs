//! W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT` (off by default; `shadow`, `1`):
//! the title's threads carry an ordinary pool slot write through to its
//! stamp with no `heaps` lock (Stage 2 of driving that lock to <= 1%).
//!
//! The W12-58 stamp carry (`VICTORY_METAL_CBV_WRITE_THROUGH` with
//! `VICTORY_METAL_STAMP_CARRY=1`, `metal::pure_slots::cbv_wt_carry`) takes the
//! heaps lock on the title's thread (`try_lock`) for each batch of slots the
//! title wrote whose resolved answer is the one the slot already holds: its
//! entry, pool range, pool bit and view table words. Such a write changes no
//! memory the GPU reads. It moves the slot's pool record key
//! (`PoolRanges::replace_key`) and publishes the slot's Pool stamp for the
//! new record. With the lever on, that happens without the lock:
//!
//! - [`WtTable`], one per Metal view heap: a [`WtCell`] of 64 bytes per slot
//!   below the title-memory run (pages of [`PAGE`] cells, made on a slot's
//!   first mark, never moved or freed) mirroring what the carry reads under
//!   the lock (entry words, pool range and its key, pool bit, view table
//!   words), and a two-level dirty bitmap (one bit per slot, one summary bit
//!   per 64 slots: 128 KiB + 2 KiB for 2^20 slots).
//! - Holds mark the cells they change ([`WtTable::mark`], through the
//!   heap's `FactsSink` beside the W12-236 marks, and from the pool bits and
//!   view tables) and refill them before the lock goes ([`WtTable::close`]).
//!   A bulk change no mark covers (a heap's view tables made) moves the
//!   table's era: every cell filled before is no answer.
//! - [`GATE`]: a hold closes it as it begins (`heaps_lock::HeapsGuard`) and
//!   waits for every title window inside to leave; it opens it as the hold
//!   ends, after the refill. A title thread enters it once per batch (one
//!   read-modify-write) and leaves as soon as it sees it closing. While a
//!   window is inside, no hold changes the heap, so a cell read in the window
//!   is the heap as it stands until the window leaves.
//! - A carry inside the window ([`carry`]): the cell taken (its `seq` odd by
//!   compare-exchange, so title threads writing one slot take turns), checked
//!   against the answer as `cbv_wt::carry` checks the heap, the W12-236
//!   facts cell of the slot made a miss (its key moves), the stamp withdrawn
//!   and published for the new record, the cell's key changed, the slot's
//!   bit set.
//! - Each hold begins by draining the bitmap ([`WtTable::drain`], `1` only):
//!   each set slot is checked under the lock against the heap and its pool
//!   record key replaced as the locked carry replaces it, before anything in
//!   the hold reads the pool ranges. A slot whose heap no longer matches its
//!   cell (none should) has its stamp withdrawn and is counted a mismatch.
//!
//! Anything else (texture, alias, a new range, heap growth, a busy cell, a
//! closing gate) is left to the locked carry and the boundary, as before.
//!
//! - unset, `0`, `off`: as before; no table, no gate, no bit.
//! - `shadow`: tables kept; each locked carry compares the cell with the heap
//!   it reads under the lock and the two verdicts (`checked`, `mismatches`;
//!   `bypassed` counts the carries the lock-free path would have taken). The
//!   comparison runs where the locked carry runs: with `VICTORY_METAL_STAMP_CARRY=1`.
//! - `1`: the carry runs lock-free (the stamp carry is on with it); what it
//!   leaves goes to the locked carry with `VICTORY_METAL_STAMP_CARRY=1`.
//!
//! The line `[vm-lockfree-heap-wt] mode=.. writes=.. offered=.. bypassed=..
//! fallbacks=.. checked=.. mismatches=.. drained=.. rejected=..` is logged every
//! [`LOG_EVERY`] carry batches.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering, fence};
use std::sync::{Mutex, OnceLock};

use super::metal_lockfree_facts::DirtyBits;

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

static MODE: AtomicU8 = AtomicU8::new(0);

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
    let mode = parse(std::env::var("VICTORY_METAL_LOCKFREE_HEAP_WT").ok().as_deref());
    let code = match mode { Mode::Off => 1, Mode::Shadow => 2, Mode::On => 3 };
    if MODE.compare_exchange(0, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() && mode != Mode::Off {
        tracing::info!(?mode, "Metal: title threads carry pool slot writes without the heaps lock (VICTORY_METAL_LOCKFREE_HEAP_WT)");
    }
    mode
}

/// The gate between title windows and heaps holds: bit 63 closed (a hold
/// is under way), the bits below the windows inside.
pub(crate) struct Gate(AtomicU64);

const CLOSED: u64 = 1 << 63;

/// Spins before a closing hold yields while a window is still inside.
const SPINS: u32 = 256;

impl Gate {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// A title window enters; `false`: a hold is under way (nothing entered).
    #[inline]
    pub(crate) fn enter(&self) -> bool {
        if self.0.fetch_add(1, Ordering::AcqRel) & CLOSED == 0 {
            return true;
        }
        self.0.fetch_sub(1, Ordering::AcqRel);
        false
    }

    /// Whether a hold is waiting: the window should leave.
    #[inline]
    pub(crate) fn closing(&self) -> bool {
        self.0.load(Ordering::Relaxed) & CLOSED != 0
    }

    #[inline]
    pub(crate) fn exit(&self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }

    /// A hold begins (the heaps mutex held, so one closer at a time): no
    /// window enters from now, and this returns once every window inside
    /// left. Returns the spins it waited (0: none inside).
    pub(crate) fn close(&self) -> u64 {
        let mut state = self.0.fetch_or(CLOSED, Ordering::AcqRel) | CLOSED;
        let mut waited = 0u64;
        while state & !CLOSED != 0 {
            waited += 1;
            if waited.is_multiple_of(u64::from(SPINS)) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
            state = self.0.load(Ordering::Acquire);
        }
        waited
    }

    /// The hold ends (still holding the mutex): windows may enter again.
    pub(crate) fn open(&self) {
        self.0.fetch_and(!CLOSED, Ordering::AcqRel);
    }

    #[cfg(test)]
    pub(crate) fn inside(&self) -> u64 {
        self.0.load(Ordering::Acquire) & !CLOSED
    }
}

/// The process-wide gate: one heaps mutex, one gate.
pub(crate) static GATE: Gate = Gate::new();

/// Cells per page: 64 KiB.
pub(crate) const PAGE_BITS: u32 = 10;
pub(crate) const PAGE: usize = 1 << PAGE_BITS;

/// The cell holds the heap's state (else: never filled, or marked since).
const FILLED: u32 = 1;
/// Marked in this hold; refilled before the lock goes.
const MARKED: u32 = 1 << 1;
const HAS_RANGE: u32 = 1 << 2;
const HAS_KEY: u32 = 1 << 3;
const POOL_MARKED: u32 = 1 << 4;
const HAS_TABLES: u32 = 1 << 5;
/// The table's era it was filled in, in the high half of `state`.
const ERA_SHIFT: u32 = 16;

/// What the locked carry reads of a slot under the heaps lock: the entry
/// words, the pool range `[va, end)` and the record key it was written from
/// (`PoolRanges::get`, `key`), the pool bit (`pool_marked`) and the view
/// table words (`None`: the heap has no tables).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) entry: [u64; 3],
    pub(crate) range: Option<(u64, u64)>,
    pub(crate) key: Option<[u32; 2]>,
    pub(crate) pool_marked: bool,
    pub(crate) table: Option<(u64, u32)>,
}

/// One slot's [`Held`], 64 bytes: `seq` (odd while written or taken),
/// `state` (flags, era), the entry, the range's start and length (a range
/// past 4 GiB is not kept: no carry), the table words and the pool key.
#[repr(C, align(64))]
#[derive(Default)]
pub(crate) struct WtCell {
    seq: AtomicU32,
    state: AtomicU32,
    entry: [AtomicU64; 3],
    lo: AtomicU64,
    len: AtomicU32,
    stride: AtomicU32,
    address: AtomicU64,
    key: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<WtCell>() == 64);

fn pack_key([i, generation]: [u32; 2]) -> u64 {
    (u64::from(i) << 32) | u64::from(generation)
}

fn unpack_key(word: u64) -> [u32; 2] {
    [(word >> 32) as u32, word as u32]
}

impl WtCell {
    /// The stores of a write; the caller made `seq` odd.
    fn store(&self, state: u32, held: &Held) {
        self.state.store(state, Ordering::Relaxed);
        for (word, value) in self.entry.iter().zip(held.entry) {
            word.store(value, Ordering::Relaxed);
        }
        let (lo, len) = held.range.map_or((0, 0), |(lo, end)| (lo, end.wrapping_sub(lo) as u32));
        self.lo.store(lo, Ordering::Relaxed);
        self.len.store(len, Ordering::Relaxed);
        let (address, stride) = held.table.unwrap_or_default();
        self.address.store(address, Ordering::Relaxed);
        self.stride.store(stride, Ordering::Relaxed);
        self.key.store(held.key.map_or(0, pack_key), Ordering::Relaxed);
    }

    /// A holder's write (the gate closed: no title holds a cell).
    fn write(&self, state: u32, held: &Held) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.store(state, held);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    fn fill(&self, era: u32, held: &Held) {
        let held = kept(*held);
        let mut state = FILLED | ((era & 0xffff) << ERA_SHIFT);
        if held.range.is_some() { state |= HAS_RANGE; }
        if held.key.is_some() { state |= HAS_KEY; }
        if held.pool_marked { state |= POOL_MARKED; }
        if held.table.is_some() { state |= HAS_TABLES; }
        self.write(state, &held);
    }

    /// The words, as [`Held`], with the state; no seqlock check (the
    /// caller holds the cell, or the gate is closed).
    fn load(&self) -> (u32, Held) {
        let state = self.state.load(Ordering::Relaxed);
        let entry = std::array::from_fn(|i| self.entry[i].load(Ordering::Relaxed));
        let lo = self.lo.load(Ordering::Relaxed);
        let len = u64::from(self.len.load(Ordering::Relaxed));
        let held = Held {
            entry,
            range: (state & HAS_RANGE != 0).then(|| (lo, lo.wrapping_add(len))),
            key: (state & HAS_KEY != 0).then(|| unpack_key(self.key.load(Ordering::Relaxed))),
            pool_marked: state & POOL_MARKED != 0,
            table: (state & HAS_TABLES != 0).then(|| (self.address.load(Ordering::Relaxed), self.stride.load(Ordering::Relaxed))),
        };
        (state, held)
    }

    /// One seqlock read (shadow and tests); `None`: torn, or not filled.
    pub(crate) fn read(&self, era: u32) -> Option<Held> {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & 1 != 0 { return None; }
        let (state, held) = self.load();
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq { return None; }
        usable(state, era).then_some(held)
    }

    /// A title thread takes the cell (`seq` even to odd): `None` while
    /// another title thread holds it.
    fn take(&self) -> Option<u32> {
        let seq = self.seq.load(Ordering::Relaxed);
        if seq & 1 != 0 { return None; }
        self.seq.compare_exchange(seq, seq.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed).ok()
    }

    /// Lets the cell go (`seq` even again, moved when `changed`).
    fn give(&self, seq: u32, changed: bool) {
        self.seq.store(if changed { seq.wrapping_add(2) } else { seq }, Ordering::Release);
    }
}

/// `held` as a cell keeps it: a range past 4 GiB is none.
pub(crate) fn kept(held: Held) -> Held {
    Held { range: held.range.filter(|&(lo, end)| end > lo && end - lo <= u64::from(u32::MAX)), ..held }
}

fn usable(state: u32, era: u32) -> bool {
    state & FILLED != 0 && state & MARKED == 0 && state >> ERA_SHIFT == era & 0xffff
}

/// Any table has a bit set: the drain's first test.
static ANY_DIRTY: AtomicBool = AtomicBool::new(false);

/// W12-236c: some table marked cells since the last hold closed them (set
/// and taken under the heaps lock): a heaps hold's drop looks at the heaps
/// only then. See `metal_lockfree_facts::take_any_open` for two mutexes.
static ANY_MARKED: AtomicBool = AtomicBool::new(false);

/// Whether some table may have marked cells to refill (taken: cleared).
/// Heaps lock held.
#[inline]
pub(crate) fn take_any_marked() -> bool {
    ANY_MARKED.load(Ordering::Relaxed) && ANY_MARKED.swap(false, Ordering::Relaxed)
}

/// The cells and dirty bits of one Metal view heap. See the module docs.
pub(crate) struct WtTable {
    /// Cells: every slot below the title-memory run.
    pub(crate) slots: u32,
    pages: Box<[OnceLock<Box<[WtCell]>>]>,
    era: AtomicU32,
    bits: DirtyBits,
    dirty: AtomicBool,
    /// This hold marked cells (the heaps lock held).
    open: AtomicBool,
    /// Slots marked in this hold (the heaps lock held).
    marked: Mutex<Vec<u32>>,
}

impl std::fmt::Debug for WtTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WtTable").field("slots", &self.slots).finish_non_exhaustive()
    }
}

impl WtTable {
    pub(crate) fn new(slots: u32) -> Self {
        Self {
            slots,
            pages: (0..(slots as usize).div_ceil(PAGE)).map(|_| OnceLock::new()).collect(),
            era: AtomicU32::new(0),
            bits: DirtyBits::new(slots),
            dirty: AtomicBool::new(false),
            open: AtomicBool::new(false),
            marked: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn cell(&self, index: u32) -> Option<&WtCell> {
        let page = self.pages.get((index >> PAGE_BITS) as usize)?.get()?;
        page.get(index as usize & (PAGE - 1))
    }

    fn cell_made(&self, index: u32) -> Option<&WtCell> {
        let page = self.pages.get((index >> PAGE_BITS) as usize)?
            .get_or_init(|| (0..PAGE).map(|_| WtCell::default()).collect());
        page.get(index as usize & (PAGE - 1))
    }

    pub(crate) fn era(&self) -> u32 {
        self.era.load(Ordering::Acquire)
    }

    /// A bulk change of the heap no mark covers (heaps lock held): every
    /// cell filled before is no answer.
    pub(crate) fn new_era(&self) {
        self.era.fetch_add(1, Ordering::AcqRel);
    }

    /// Slot `index` changes in this hold (heaps lock held): its cell is
    /// made and answers nothing until [`Self::close`] refills it.
    pub(crate) fn mark(&self, index: u32) {
        if index >= self.slots { return; }
        let Some(cell) = self.cell_made(index) else { return };
        let (state, held) = cell.load();
        if state & MARKED != 0 { return; }
        cell.write(MARKED, &held);
        self.marked.lock().unwrap_or_else(|e| e.into_inner()).push(index);
        self.open.store(true, Ordering::Relaxed);
        ANY_MARKED.store(true, Ordering::Relaxed);
    }

    /// Whether this hold marked cells.
    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Relaxed)
    }

    /// End of a hold (heaps lock held, gate still closed): every slot
    /// marked in it refilled from the heap (`held`).
    pub(crate) fn close(&self, mut held: impl FnMut(u32) -> Held) -> u64 {
        if !self.open.swap(false, Ordering::Relaxed) { return 0; }
        let marked = std::mem::take(&mut *self.marked.lock().unwrap_or_else(|e| e.into_inner()));
        let era = self.era();
        for &index in &marked {
            if let Some(cell) = self.cell(index) {
                cell.fill(era, &held(index));
            }
        }
        marked.len() as u64
    }

    /// Drains the dirty bits (heaps lock held, gate closed): `each` gets
    /// every carried slot and its cell's [`Held`] (the key: the carried
    /// record's). Returns the slots drained.
    pub(crate) fn drain(&self, mut each: impl FnMut(u32, Held)) -> u64 {
        if !self.dirty.swap(false, Ordering::Acquire) { return 0; }
        self.bits.take(|index| {
            if let Some(cell) = self.cell(index) {
                each(index, cell.load().1);
            }
        })
    }

    /// A carry's dirty bit (inside a window).
    fn note_carried(&self, index: u32) {
        self.bits.set(index);
        self.dirty.store(true, Ordering::Release);
        ANY_DIRTY.store(true, Ordering::Release);
    }

    /// Slot `index`'s cell as it stands (shadow: under the heaps lock).
    pub(crate) fn read(&self, index: u32) -> Option<Held> {
        self.cell(index)?.read(self.era())
    }
}

/// Whether any table may have a dirty bit (taken: clears it). Under the
/// heaps lock with the gate closed.
pub(crate) fn take_any_dirty() -> bool {
    ANY_DIRTY.load(Ordering::Acquire) && ANY_DIRTY.swap(false, Ordering::AcqRel)
}

/// The answer a title thread resolved for a slot (`metal_record_prep2::
/// Prepared`'s words the carry compares).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Answer {
    pub(crate) key: [u32; 2],
    pub(crate) entry: [u64; 3],
    pub(crate) va: u64,
    pub(crate) bytes: u64,
    pub(crate) table: (u64, u32),
    pub(crate) sampled: bool,
}

/// Why a slot was or was not carried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Carried,
    /// The answer differs from what the slot holds: the boundary writes it.
    Differs,
    /// Not a pool slot the fast path keeps (no range, no pool bit, a
    /// sampled alias).
    NotPool,
    /// No usable cell (never filled, marked, another era).
    NoCell,
    /// Another title thread holds the cell.
    Busy,
    /// The slot holds another record now, or the answer went stale.
    Moved,
}

/// `cbv_wt::carry`'s test of `held` (with the cell's key) against `answer`,
/// the retire and memory checks aside.
pub(crate) fn verdict(held: &Held, answer: &Answer) -> Verdict {
    if answer.bytes == 0 || answer.sampled || !held.pool_marked { return Verdict::NotPool; }
    let Some(end) = answer.va.checked_add(answer.bytes) else { return Verdict::NotPool };
    let Some(range) = held.range else { return Verdict::NotPool };
    if range != (answer.va, end) || held.entry != answer.entry || held.table.is_some_and(|table| table != answer.table) {
        return Verdict::Differs;
    }
    Verdict::Carried
}

/// One lock-free carry of slot `index`, inside a window the caller entered
/// ([`Gate::enter`]): `still` asks whether the answer still stands (the
/// slot's record, its liveness, no pool retire since it resolved; atomics
/// only), `facts` makes its W12-236 facts cell a miss, then `publish`
/// withdraws and publishes the slot's stamp. Takes no lock.
pub(crate) fn carry(table: &WtTable, index: u32, answer: &Answer, still: impl FnOnce() -> bool,
    publish: impl FnOnce(), facts: impl FnOnce()) -> Verdict {
    let Some(cell) = table.cell(index) else { return Verdict::NoCell };
    let Some(seq) = cell.take() else { return Verdict::Busy };
    let (state, held) = cell.load();
    if !usable(state, table.era()) {
        cell.give(seq, false);
        return Verdict::NoCell;
    }
    let found = verdict(&held, answer);
    if found != Verdict::Carried {
        cell.give(seq, false);
        return found;
    }
    if !still() {
        cell.give(seq, false);
        return Verdict::Moved;
    }
    // W12-236c: the facts cell is a miss before the stamp is published, so
    // a reader that sees the new stamp never takes the slot's old key.
    facts();
    publish();
    cell.key.store(pack_key(answer.key), Ordering::Relaxed);
    cell.state.store(state | HAS_KEY, Ordering::Relaxed);
    table.note_carried(index);
    cell.give(seq, true);
    Verdict::Carried
}

/// Counts for the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stat {
    /// Carry batches (one per title write call).
    Batches,
    /// Title slot writes that reached the write-through (`cbv_write_through`).
    Writes,
    /// Answers offered to the carry.
    Offered,
    /// Carried with no heaps lock (shadow: would have been).
    Bypassed,
    /// Offered, not carried lock-free.
    Fallbacks,
    /// Shadow comparisons and drained slots checked under the lock.
    Checked,
    Mismatches,
    /// Slots drained at a hold's start.
    Drained,
    /// Gate closes that waited for a window.
    GateWaits,
    /// Cells refilled.
    Refilled,
    /// W12-236c: offered, turned down for good by the lock-free carry
    /// (differs, not a pool slot, moved): not offered to the locked carry.
    Rejected,
}

const STATS: usize = 11;
static COUNTS: [AtomicU64; STATS] = [const { AtomicU64::new(0) }; STATS];

/// Log every this many batches.
pub(crate) const LOG_EVERY: u64 = 1 << 14;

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
    let at = |stat: Stat| c[stat as usize];
    let pct = |n: u64, of: u64| if of == 0 { 0.0 } else { 100.0 * n as f64 / of as f64 };
    format!(
        "mode={mode} batches={} writes={} offered={} bypassed={} fallbacks={} checked={} mismatches={} drained={} \
         gate_waits={} refilled={} rejected={} bypass_of_writes={:.2}%",
        at(Stat::Batches), at(Stat::Writes), at(Stat::Offered), at(Stat::Bypassed), at(Stat::Fallbacks),
        at(Stat::Checked), at(Stat::Mismatches), at(Stat::Drained), at(Stat::GateWaits), at(Stat::Refilled),
        at(Stat::Rejected),
        pct(at(Stat::Bypassed), at(Stat::Writes)),
    )
}

/// One batch done: counted, the line logged every [`LOG_EVERY`].
pub(crate) fn batch_done() {
    let n = COUNTS[Stat::Batches as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(LOG_EVERY) {
        tracing::info!("[vm-lockfree-heap-wt] {}", line(mode(), counts()));
    }
}

/// A difference between a cell and the heap: counted, the first logged.
pub(crate) fn mismatch(detail: impl FnOnce() -> String) {
    count(Stat::Mismatches, 1);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("[vm-lockfree-heap-wt] mismatch: {}", detail()));
}

#[cfg(test)]
#[path = "metal_lockfree_heap_wt_tests.rs"]
mod tests;
