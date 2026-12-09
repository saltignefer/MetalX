//! W12-137 `VICTORY_METAL_DEFERRED_ORDINARY_FAST` (default off): the
//! boundary's pure pass (`metal/pure_slots.rs`, `pure_pass`) keeps, per
//! submit thread, the pool answer it resolved for each record key, and a
//! later destination slot naming the same record takes that answer instead
//! of resolving the record again (`SlotRecord::resolve`, the views lock for
//! a table record, and the pool lookup of `lean_resolve`).
//!
//! Titles copy one view into many shader-visible slots (descriptor rings
//! filled by `CopyDescriptors` every draw): the pass meets the same record
//! key at many destinations of one boundary, and again at every boundary
//! of the frame. The general path already keeps texture entries by key
//! (`HeapViews::records`); this is the same for pool alias buffer answers.
//!
//! An answer is the one `record_prep_close` prepares (`prep2::Prepared`),
//! and is taken under the rule the pass already applies to prepared and
//! parallel answers (W12-70 rules 5 and 6, `cbv_wt::judge`):
//!
//! 1. Same record. Looked up by the record key read from the slot's
//!    descriptor now, which the pass has checked live
//!    (`descriptor::record_is_live`): a table record's generation moves
//!    when its entry is reused, an inline record carries its view whole.
//! 2. Same heap epoch. Each answer is kept with the `heap_epoch` read
//!    before it resolved, and taken only while that is the epoch now.
//! 3. No section retiring since. `section_retires` was read before the
//!    record resolved; an answer is taken only while it is unchanged.
//! 4. Same pool memory. The range's `SlotMemory::for_pool_range`, read
//!    before it resolved, is read again (last) and must be equal.
//!
//! Only plain pool answers are kept: not typed, not pinned, not prepared or
//! parallel ones (those have their own guards), and none while the ledger,
//! the census or a pin setting is on (`pure_pass` decides). A taken answer
//! is written exactly as a prepared one (`prepared_pure`, `pure_write`)
//! and publishes the Pool stamp of its own `pool_memory`, equal to now.
//!
//! `shadow`: the memo is kept and looked up, every slot still resolves,
//! and an accepted memo answer is compared with the fresh one (counted,
//! the first difference logged). `1`/`on`: accepted answers are taken.
//!
//! The memo is direct-mapped by record key ([`LINES`]): a lookup reads one
//! line, an insert overwrites it, nothing is cleared or grows.
//!
//! TLC model (outside the repository, `w12-137/formal/OrdinaryMemo.tla`, `MC.cfg`):
//! no taken answer differs from what the record resolves to at that
//! moment; each guard above, dropped or read after resolving, is a
//! counterexample.
//!
//! W12-149 `VICTORY_METAL_DEFERRED_ORDINARY_V2` (default off). Why the
//! memo saved nothing live: a pure slot costs about 0.24 us to resolve and
//! 0.79 us to write (`MetalPureLean` of the heavy frames: 16,900 slots,
//! 14 ms a frame), and the write is cache misses: each slot touches its
//! stamp (96 bytes), heap entry, pool range and view table word at random
//! places of heaps of about a million slots. The memo skips part of the
//! resolve on a hit (it still reads the pool memory), and its probe and
//! insert cost every slot; `ordinary_v2_cost` measures it a net loss.
//!
//! `1`: the boundary's pure pass hints the cold lines of the slot
//! [`AHEAD`] requests on while it writes this one (`metal/pure_slots.rs`,
//! `Hints`): the misses of several slots overlap instead of following each
//! other. Hints read and change nothing the pass's answers depend on, so
//! every slot is written as before. The memo stays the W12-137 switch's.
//!
//! `shadow`: the hints, and the memo in shadow (every answer compared with
//! the fresh one) kept in a 4-way set-associative store ([`SETS`] sets of
//! [`WAYS`]), whose keys and epochs fill one cache line a set; the hints
//! are checked to have taken the pass's whole list. `_V2=shadow` keeps
//! the memo compare-only whatever `_FAST` says; with `_FAST=1` and
//! `_V2=1` the memo takes answers from the 4-way store. A hint reads no
//! descriptor (the record key is read only for the slot being written)
//! and names only lines inside the arrays it hints, read where they lie
//! now. TLC model: `scripts/formal/ordinary_memo_v2/`.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use super::metal_cbv_wt as cbv_wt;
use super::metal_record_prep2 as prep2;
use crate::descriptor::SlotMemory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

/// `VICTORY_METAL_DEFERRED_ORDINARY_FAST` or `_V2`: `1`, `on` or `true`
/// takes answers; `shadow` compares; anything else (unset) is off.
pub(crate) fn mode_for(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "on" | "true") => Mode::On,
        Some(v) if v == "shadow" => Mode::Shadow,
        _ => Mode::Off,
    }
}

const UNREAD: u8 = 0xff;
static MODE: AtomicU8 = AtomicU8::new(UNREAD);
static MODE_V2: AtomicU8 = AtomicU8::new(UNREAD);

/// Which store keeps a thread's answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Variant {
    /// W12-137: direct-mapped lines.
    V1,
    /// W12-149: 4-way sets, keys apart from answers.
    V2,
}

/// The memo's mode in the pass: `VICTORY_METAL_DEFERRED_ORDINARY_FAST`'s,
/// except that `_V2=shadow` always keeps it compare-only.
pub(crate) fn pass_mode() -> Mode {
    memo_mode(mode(), mode_v2())
}

pub(crate) fn memo_mode(fast: Mode, v2: Mode) -> Mode {
    if v2 == Mode::Shadow { Mode::Shadow } else { fast }
}

/// The store the memo keeps its answers in: 4-way with `_V2` set.
pub(crate) fn variant() -> Variant {
    if mode_v2() == Mode::Off { Variant::V1 } else { Variant::V2 }
}

/// `VICTORY_METAL_DEFERRED_ORDINARY_V2`: `1` or `shadow` (hints on), else off.
pub(crate) fn mode_v2() -> Mode {
    match MODE_V2.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Shadow,
        2 => Mode::On,
        _ => init_v2(),
    }
}

#[cold]
#[inline(never)]
fn init_v2() -> Mode {
    let mode = mode_for(std::env::var("VICTORY_METAL_DEFERRED_ORDINARY_V2").ok().as_deref());
    let code = match mode { Mode::Off => 0, Mode::Shadow => 1, Mode::On => 2 };
    if MODE_V2.compare_exchange(UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        match mode {
            Mode::On => tracing::info!("Metal: the pure pass hints the lines of the slots ahead (VICTORY_METAL_DEFERRED_ORDINARY_V2=1)"),
            Mode::Shadow => tracing::info!("Metal: the pure pass hints the slots ahead, checks their order, and compares pool answers kept in 4-way sets with fresh ones (VICTORY_METAL_DEFERRED_ORDINARY_V2=shadow)"),
            Mode::Off => {}
        }
    }
    mode
}

/// The switch, read from the environment once.
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Shadow,
        2 => Mode::On,
        _ => init(),
    }
}

#[cold]
#[inline(never)]
fn init() -> Mode {
    let mode = mode_for(std::env::var("VICTORY_METAL_DEFERRED_ORDINARY_FAST").ok().as_deref());
    let code = match mode { Mode::Off => 0, Mode::Shadow => 1, Mode::On => 2 };
    if MODE.compare_exchange(UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        match mode {
            Mode::On => tracing::info!("Metal: the pure pass reuses pool answers by record key (VICTORY_METAL_DEFERRED_ORDINARY_FAST=1)"),
            Mode::Shadow => tracing::info!("Metal: the pure pass compares pool answers kept by record key with fresh ones (VICTORY_METAL_DEFERRED_ORDINARY_FAST=shadow)"),
            Mode::Off => {}
        }
    }
    mode
}

/// Lines of the memo (a power of two): direct-mapped by record key, one
/// answer a line. A record whose line another record took is resolved
/// again; nothing is ever cleared (each line carries its own epoch).
pub(crate) const LINES: usize = 1 << 15;

/// V2: answers a set holds.
pub(crate) const WAYS: usize = 4;
/// V2: sets of the store (a power of two): as many answers as `LINES`.
pub(crate) const SETS: usize = LINES / WAYS;

/// Why a lookup gave no answer (or which answer it gave).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lookup {
    Hit,
    /// No answer for this record (never kept, or its line taken since).
    Absent,
    /// Kept under another `heap_epoch`.
    Epoch,
    /// A section began retiring since the answer resolved.
    Retire,
    /// The range's pool memory moved.
    Memory,
}

/// One line: an answer and the `heap_epoch` it resolved under (`answer.key`
/// is the line's tag; key `[0, 0]` is no record: an empty line).
#[derive(Clone, Copy)]
struct Line {
    epoch: u64,
    answer: prep2::Prepared,
}

const EMPTY: Line = Line {
    epoch: 0,
    answer: prep2::Prepared {
        key: [0, 0], entry: [0; 3], va: 0, bytes: 0, pool_memory: SlotMemory { title: 0, wrappers: 0 },
        retires: 0, table: (0, 0), sampled: None,
    },
};

/// V2: a set's record keys (packed, 0 for a free way) and the
/// `heap_epoch` each answer resolved under, in one cache line; the
/// answers themselves are apart (`Assoc::answers`, way by way).
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct Set {
    keys: [u64; WAYS],
    epochs: [u64; WAYS],
}

const _: () = assert!(size_of::<Set>() == 64);

struct Assoc {
    sets: Box<[Set]>,
    answers: Box<[prep2::Prepared]>,
    /// The way a full set gives up next (turns with every such insert).
    victim: usize,
}

enum Store {
    Direct(Box<[Line]>),
    Assoc(Assoc),
}

/// One submit thread's answers by record key.
pub(crate) struct Memo {
    store: Store,
    pub(crate) counts: Counts,
}

impl Default for Memo {
    fn default() -> Self {
        Self::new(Variant::V1)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) lookups: u64,
    pub(crate) hits: u64,
    pub(crate) absent: u64,
    pub(crate) stale_epoch: u64,
    pub(crate) stale_retire: u64,
    pub(crate) stale_memory: u64,
    pub(crate) inserted: u64,
    /// Inserts that took a line another record's live answer held.
    pub(crate) replaced: u64,
    pub(crate) compared: u64,
    pub(crate) mismatch: u64,
    /// Of `mismatch`: accepted answers whose fresh resolve fell back.
    pub(crate) fallback_mismatch: u64,
}

fn packed(key: [u32; 2]) -> u64 {
    u64::from(key[0]) | u64::from(key[1]) << 32
}

fn hash_of(key: [u32; 2], slots: usize) -> usize {
    (packed(key).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - slots.trailing_zeros())) as usize
}

fn line_of(key: [u32; 2]) -> usize {
    hash_of(key, LINES)
}

fn set_of(key: [u32; 2]) -> usize {
    hash_of(key, SETS)
}

/// The rules for an answer kept for its key under `kept_epoch`: the
/// epoch, then the retire count, then the pool memory (asked last).
fn judge(answer: prep2::Prepared, kept_epoch: u64, epoch: u64, retires: u64,
    memory: impl FnOnce(u64, u64) -> SlotMemory) -> Lookup {
    if kept_epoch != epoch {
        return Lookup::Epoch;
    }
    match cbv_wt::judge(Some(Ok(answer)), retires, memory).1 {
        cbv_wt::Verdict::Ready => Lookup::Hit,
        cbv_wt::Verdict::StaleRetire => Lookup::Retire,
        // `judge` of an answer for this key: memory, else nothing else.
        _ => Lookup::Memory,
    }
}

impl Memo {
    /// An empty memo keeping its answers in `variant`'s store.
    pub(crate) fn new(variant: Variant) -> Self {
        let store = match variant {
            Variant::V1 => Store::Direct(vec![EMPTY; LINES].into_boxed_slice()),
            Variant::V2 => Store::Assoc(Assoc {
                sets: vec![Set::default(); SETS].into_boxed_slice(),
                answers: vec![EMPTY.answer; SETS * WAYS].into_boxed_slice(),
                victim: 0,
            }),
        };
        Self { store, counts: Counts::default() }
    }

    pub(crate) fn variant(&self) -> Variant {
        match self.store {
            Store::Direct(_) => Variant::V1,
            Store::Assoc(_) => Variant::V2,
        }
    }

    /// The answer kept for `key`, if it stands now: kept under `epoch`
    /// (the heap epoch now), no section retiring since (`retires`, the
    /// count now), and its range's pool memory (`memory`, asked last) the
    /// one read before it resolved. A stale answer's line (way) is emptied.
    pub(crate) fn lookup(&mut self, key: [u32; 2], epoch: u64, retires: u64,
        memory: impl FnOnce(u64, u64) -> SlotMemory) -> (Option<prep2::Prepared>, Lookup) {
        self.counts.lookups += 1;
        let (found, why) = match &mut self.store {
            Store::Direct(lines) => {
                let line = &mut lines[line_of(key)];
                if key == [0, 0] || line.answer.key != key {
                    (None, Lookup::Absent)
                } else {
                    let why = judge(line.answer, line.epoch, epoch, retires, memory);
                    if why == Lookup::Hit { (Some(line.answer), why) } else {
                        *line = EMPTY;
                        (None, why)
                    }
                }
            }
            Store::Assoc(assoc) => {
                let word = packed(key);
                let at = set_of(key);
                let set = &mut assoc.sets[at];
                match set.keys.iter().position(|&kept| kept == word).filter(|_| word != 0) {
                    None => (None, Lookup::Absent),
                    Some(way) => {
                        // The epoch first, from the set's own line: a stale way
                        // never reads its answer's lines.
                        let why = if set.epochs[way] != epoch { Lookup::Epoch } else {
                            judge(assoc.answers[at * WAYS + way], epoch, epoch, retires, memory)
                        };
                        if why == Lookup::Hit { (Some(assoc.answers[at * WAYS + way]), why) } else {
                            set.keys[way] = 0;
                            (None, why)
                        }
                    }
                }
            }
        };
        match why {
            Lookup::Hit => self.counts.hits += 1,
            Lookup::Absent => self.counts.absent += 1,
            Lookup::Epoch => self.counts.stale_epoch += 1,
            Lookup::Retire => self.counts.stale_retire += 1,
            Lookup::Memory => self.counts.stale_memory += 1,
        }
        (found, why)
    }

    /// Keeps `answer`, resolved under heap epoch `epoch` (read before it
    /// resolved), in its record's line, or (V2) its record's way of its
    /// set: the one it had, else a free one, else one kept under another
    /// epoch, else the set's next victim.
    pub(crate) fn insert(&mut self, epoch: u64, answer: prep2::Prepared) {
        if answer.key == [0, 0] { return; }
        let replaced = match &mut self.store {
            Store::Direct(lines) => {
                let line = &mut lines[line_of(answer.key)];
                let replaced = line.answer.key != [0, 0] && line.answer.key != answer.key;
                *line = Line { epoch, answer };
                replaced
            }
            Store::Assoc(assoc) => {
                let word = packed(answer.key);
                let at = set_of(answer.key);
                let set = &mut assoc.sets[at];
                let way = set.keys.iter().position(|&kept| kept == word)
                    .or_else(|| set.keys.iter().position(|&kept| kept == 0))
                    .or_else(|| set.epochs.iter().position(|&kept| kept != epoch))
                    .unwrap_or_else(|| {
                        assoc.victim = (assoc.victim + 1) % WAYS;
                        assoc.victim
                    });
                let replaced = set.keys[way] != 0 && set.keys[way] != word;
                set.keys[way] = word;
                set.epochs[way] = epoch;
                assoc.answers[at * WAYS + way] = answer;
                replaced
            }
        };
        self.counts.replaced += u64::from(replaced);
        self.counts.inserted += 1;
    }

    /// Shadow: an accepted memo answer met the fresh one for the same slot.
    /// The pool memory may differ only by a change between the two reads.
    pub(crate) fn compare(&mut self, kept: &prep2::Prepared, fresh: &prep2::Prepared, index: u32) {
        self.counts.compared += 1;
        let same = kept.key == fresh.key && kept.entry == fresh.entry && kept.va == fresh.va
            && kept.bytes == fresh.bytes && kept.table == fresh.table && kept.sampled == fresh.sampled;
        if !same {
            self.counts.mismatch += 1;
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(slot = index, key = ?kept.key,
                kept = ?kept.entry, fresh = ?fresh.entry,
                "Metal: a pool answer kept by record key differs from the fresh one (first mismatch; counted as ordinary_memo mismatch)"));
        }
    }

    /// Shadow: an accepted memo answer whose slot's fresh resolve gave no
    /// plain pool answer to compare with (it fell back, or is typed or
    /// pinned): the kept answer stands for one the record no longer
    /// resolves to, so it counts as a mismatch.
    pub(crate) fn compare_missing(&mut self, kept: &prep2::Prepared, index: u32) {
        self.counts.compared += 1;
        self.counts.mismatch += 1;
        self.counts.fallback_mismatch += 1;
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(slot = index, key = ?kept.key, kept = ?kept.entry,
            "Metal: a pool answer kept by record key met a slot that no longer resolves to a plain pool answer (first; counted as ordinary_memo mismatch)"));
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        match &self.store {
            Store::Direct(lines) => lines.iter().filter(|line| line.answer.key != [0, 0]).count(),
            Store::Assoc(assoc) => assoc.sets.iter().map(|set| set.keys.iter().filter(|&&kept| kept != 0).count()).sum(),
        }
    }
}

/// A hint that the cache line at `at` is read or written soon. Never
/// faults and changes nothing a program can see, whatever `at` names (a
/// stale or past-the-end address included): the pass's answers do not
/// depend on it.
#[inline(always)]
pub(crate) fn prefetch(at: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` reads nothing architecturally and never faults.
    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(at.cast()) };
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` reads nothing architecturally and never faults.
    unsafe { std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) at, options(nostack, readonly, preserves_flags)) };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = at;
}

/// V2: how many requests ahead of the slot being written the pure pass
/// hints the slot's cold lines (descriptor, stamp, entry, pool range,
/// table word). Nothing of that slot is read until it is written.
pub(crate) const AHEAD: usize = 8;

thread_local! {
    static MEMO: std::cell::RefCell<Option<Box<Memo>>> = const { std::cell::RefCell::new(None) };
}

/// This thread's memo, for one pass (given back with [`give_back`]), in
/// the store the pass's mode keeps ([`variant`]).
pub(crate) fn take() -> Box<Memo> {
    take_variant(variant())
}

/// This thread's memo in `variant`'s store (a new one if it kept another).
pub(crate) fn take_variant(variant: Variant) -> Box<Memo> {
    MEMO.with(|memo| memo.borrow_mut().take())
        .filter(|memo| memo.variant() == variant)
        .unwrap_or_else(|| Box::new(Memo::new(variant)))
}

/// Ends a pass: its counts are added up, the memo kept for the next pass.
pub(crate) fn give_back(mut memo: Box<Memo>) {
    add(std::mem::take(&mut memo.counts));
    MEMO.with(|slot| *slot.borrow_mut() = Some(memo));
}

static HINTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static HINTS_LOGGED: AtomicU64 = AtomicU64::new(0);

/// A pass's hints: slots it took from the hints' list, passes checked
/// (shadow), and requests of checked passes the pass never took (a list
/// it left unfinished: 0 unless the pass stops early).
pub(crate) fn add_hints(taken: u64, checked: u64, unconsumed: u64) {
    if taken == 0 && checked == 0 && unconsumed == 0 { return; }
    for (total, n) in HINTS.iter().zip([taken, checked, unconsumed]) {
        total.fetch_add(n, Ordering::Relaxed);
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let secs = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let logged = HINTS_LOGGED.load(Ordering::Relaxed);
    if secs >= logged + LOG_SECS
        && HINTS_LOGGED.compare_exchange(logged, secs, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let t = HINTS.each_ref().map(|t| t.load(Ordering::Relaxed));
        tracing::info!("[vm-ordinary-v2] hinted_slots={} checked_passes={} unconsumed={}", t[0], t[1], t[2]);
    }
}

static TOTALS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
static LOGGED_SECS: AtomicU64 = AtomicU64::new(0);
const LOG_SECS: u64 = 10;

fn add(counts: Counts) {
    if counts == Counts::default() { return; }
    let each = [counts.lookups, counts.hits, counts.absent, counts.stale_epoch, counts.stale_retire,
        counts.stale_memory, counts.inserted, counts.replaced, counts.compared, counts.mismatch, counts.fallback_mismatch];
    for (total, n) in TOTALS.iter().zip(each) {
        total.fetch_add(n, Ordering::Relaxed);
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let secs = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let logged = LOGGED_SECS.load(Ordering::Relaxed);
    if secs >= logged + LOG_SECS
        && LOGGED_SECS.compare_exchange(logged, secs, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let t = TOTALS.each_ref().map(|t| t.load(Ordering::Relaxed));
        tracing::info!(
            "[vm-ordinary-memo] lookups={} hits={} absent={} stale_epoch={} stale_retire={} stale_memory={} inserted={} replaced={} compared={} mismatch={} fallback_mismatch={}",
            t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10]);
    }
}

#[cfg(test)]
#[path = "metal_ordinary_memo_tests.rs"]
mod tests;
